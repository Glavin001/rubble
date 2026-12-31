//! Where a crash scenario's energy comes from: the scenario run on the CPU reference one step
//! at a time, the mechanical energy after every step, and the steps in which it rises, split
//! by term, by beam and by node.
//!
//! `energy_probe -- ID|FILE.json [--set name=value ...] [--run K] [--top N] [--from MS] [--to MS]
//!  [--contact discrete|edge|continuous] [--match-recorder] [--ledger] [--quiet] [--loads]
//!  [--coarse COARSE_JSON] [--json FILE]`
//!
//! `--loads` adds per-link peak live trial force / current strength for finite-strength
//! JbeamPlain links in the first vehicle to the JSON report. Positive is compression.
//! These are pre-yield trial forces. Plastic relief can lower the force used to break.
//!
//! By default every step starts a new CPU frame. With `--match-recorder` the probe observes
//! every step but starts frames on the crash recorder's 4 ms boundaries. This keeps the
//! recorder's origin rebases and wing checks, which can affect the subsequent trajectory.
//! Choose the same contact mode, vehicle settings and jitter as the recording.
//!
//! Two energies, both after every step (2 kHz):
//! - **nodes and beams**: kinetic + gravitational + stored in the beams (as
//!   `crash_reference::metrics` counts them, without the raycast wheels);
//! - **the crash metric's**, `all.energy_gain_j`'s own sum (with the raycast wheels' springs and
//!   spin), read through the crash suite's own `Recorder`: one fed every step and one fed
//!   every [`cr::SAMPLE_STEPS`] steps as the crash report is (4 ms), so the two numbers say
//!   what the 4 ms samples hide.
//!
//! With `--ledger` the solver's `EnergyLedger` gives each step's work by source; the
//! self-contact pass's own net (its forces' work plus its position steps', `self + cshift`)
//! is the term that must never be positive.
//!
//! Prints: per 4 ms the terms; with `--ledger` (and not `--quiet`) each step's ledger change;
//! each step with a rise over 0.01 J; for the `--top` largest rises the beams whose stored
//! energy grew most, the nodes whose kinetic energy grew most and the nodes the contact's
//! position step moved most (name, part, mass, beams, Σk/m, how far, on the skin or not, the
//! nearest triangle of another part: what it was pushed off). `--coarse` names the nodes' parts
//! (the converted car's `coarse.json`). `--json FILE` writes the summary (one object) for the
//! conversion's acceptance (`tools/fe-import/fleet_accept.py s11probe`).
#[path = "energy_probe/loads.rs"]
mod loads;
use engine_softbody::crash_reference::metrics::beams::elastic;
use engine_softbody::crash_reference::metrics::Recorder;
use engine_softbody::crash_reference::{self as cr, Contact, CpuRunner, Jitter, Runner, DT};
use glam::Vec3;
use std::collections::HashMap;

const G: f64 = 9.81;

fn terms(v: &engine_softbody::explicit_beams::ExplicitBeams, x: &cr::Sample) -> (f64, f64, Vec<f64>, Vec<f64>) {
    let pos = &x.pos[0];
    let vel = &x.vel[0];
    let st = &x.beams[0];
    let ke: Vec<f64> = v.nodes.iter().zip(vel).map(|(n, u)| 0.5 * f64::from(n.mass) * f64::from(u.length_squared())).collect();
    let pe: f64 = v.nodes.iter().zip(pos).map(|(n, p)| f64::from(n.mass) * G * f64::from(p.y)).sum();
    let el: Vec<f64> = (0..v.beams.len().min(st.len())).map(|j| elastic(&v.beams, Some(v), j, st[j].rest, st[j].broken, pos)).collect();
    (ke.iter().sum(), pe, ke, el)
}

/// The crash metric's energy rise between two samples (its own sum, wheels included).
fn metric_rise(templates: &cr::Templates, built: &cr::Built, a: &cr::Sample, b: &cr::Sample) -> f64 {
    let mut r = Recorder::new(templates, built);
    r.push(a);
    r.push(b);
    r.finish().get("all.energy_gain_j").copied().unwrap_or(f64::NAN)
}

/// The raycast wheels' energy as the drive pass holds it (its own state, after the step): each
/// wheel on the ground stores ½k(l_max − l)² (and its bump stop's ½k_b(l_min − l)²), each
/// anti-roll bar with both wheels on the ground ½k_ar Δl² (the drive pass applies it only then),
/// and every wheel's spin ½Iω². The crash metric's own sum (`metrics::wheels`) casts the ray
/// to the ground whatever its length, so it also counts a bar whose wheel hangs off the ground.
fn drive_energy(v: &engine_softbody::explicit_beams::ExplicitBeams) -> f64 {
    let Some(d) = v.drive.as_deref() else { return 0.0 };
    let mut e = 0.0f64;
    for (s, c) in d.wheels.iter().zip(&d.config.wheels) {
        e += 0.5 * f64::from(c.inertia) * f64::from(s.omega).powi(2);
        if s.contact {
            e += 0.5 * f64::from(c.k) * f64::from((c.susp_max - s.length).max(0.0)).powi(2);
            if s.length < c.susp_min && c.bump_k > 0.0 {
                e += 0.5 * f64::from(c.bump_k) * f64::from(c.susp_min - s.length).powi(2);
            }
        }
    }
    for &(l, r, k) in &d.config.anti_roll {
        let (a, b) = (&d.wheels[l as usize], &d.wheels[r as usize]);
        if v.series_bar {
            // the bar always, and a hanging wheel's own spring (`explicit_bar::energy`)
            let (ca, cb) = (&d.config.wheels[l as usize], &d.config.wheels[r as usize]);
            e += engine_softbody::explicit_bar::energy([ca.k, cb.k], [ca.susp_max, cb.susp_max], k, [!a.contact, !b.contact], [a.length, b.length]);
        } else if a.contact && b.contact {
            e += 0.5 * f64::from(k) * f64::from(a.length - b.length).powi(2);
        }
    }
    e
}

/// The distance from `p` to the triangle (a, b, c) (closest point, Ericson 5.1.5).
fn tri_dist(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return p.distance(a);
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return p.distance(b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return p.distance(a + ab * (d1 / (d1 - d3)));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return p.distance(c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return p.distance(a + ac * (d2 / (d2 - d6)));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return p.distance(b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))));
    }
    let den = 1.0 / (va + vb + vc);
    p.distance(a + ab * (vb * den) + ac * (vc * den))
}

struct Rise {
    cshift: f64,
    t_ms: f64,
    dke: f64,
    dpe: f64,
    del: f64,
    full: f64,
    ledger: Option<Vec<f64>>,
    beams: Vec<(f64, usize)>,
    nodes: Vec<(f64, usize)>,
    shifted: Vec<(f32, usize)>,
    pos: Vec<Vec3>,
}

/// The car's names and per-node figures: name, part (from the converted car's `coarse.json`),
/// beams and Σk/m over its beams (the springs as the solver holds them), on the skin or not.
struct Info {
    names: Vec<String>,
    part_of: HashMap<String, String>,
    deg: Vec<usize>,
    ksum: Vec<f64>,
    mass: Vec<f32>,
    on_skin: Vec<bool>,
}

impl Info {
    fn new(coarse: Option<String>, desc: Option<&engine_softbody::desc::SoftVehicleDesc>, v: &engine_softbody::explicit_beams::ExplicitBeams) -> Result<Info, String> {
        let mut part_of = HashMap::new();
        if let Some(f) = coarse {
            let c: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&f).map_err(|e| format!("{f}: {e}"))?).map_err(|e| e.to_string())?;
            for n in c["nodes"].as_array().into_iter().flatten() {
                part_of.insert(n["name"].as_str().unwrap_or("").to_string(), n["part"].as_str().unwrap_or("").to_string());
            }
        }
        let nn = v.nodes.len();
        let (mut deg, mut ksum, mut on_skin) = (vec![0usize; nn], vec![0f64; nn], vec![false; nn]);
        for b in &v.beams {
            for i in [b.a as usize, b.b as usize].into_iter().filter(|&i| i < nn) {
                deg[i] += 1;
                ksum[i] += f64::from(b.k);
            }
        }
        for t in &v.triangles {
            for &k in &t.nodes {
                on_skin[k as usize] = true;
            }
        }
        let names = desc.map(|d| d.nodes.iter().map(|n| n.name.clone()).collect()).unwrap_or_default();
        Ok(Info { names, part_of, deg, ksum, mass: v.nodes.iter().map(|n| n.mass).collect(), on_skin })
    }
    fn name(&self, i: usize) -> String {
        self.names.get(i).cloned().unwrap_or_else(|| format!("#{i}"))
    }
    fn part(&self, i: usize) -> String {
        self.part_of.get(&self.name(i)).cloned().unwrap_or_else(|| "?".into())
    }
    fn k_over_m(&self, i: usize) -> f64 {
        self.ksum[i] / f64::from(self.mass[i]).max(1e-9)
    }
}

/// The `n` largest rises of `a` over `b`, with their index, largest first.
fn largest(a: &[f64], b: &[f64], n: usize) -> Vec<(f64, usize)> {
    let mut v: Vec<(f64, usize)> = a.iter().zip(b).enumerate().map(|(j, (x, y))| (x - y, j)).collect();
    v.sort_by(|p, q| q.0.total_cmp(&p.0));
    v.truncate(n);
    v
}

/// `--wheels`: each raycast wheel's suspension length (its bounds), load, contact, spin and
/// spin energy.
fn wheels_text(d: &engine_softbody::explicit_drive::Drive) -> String {
    let w: Vec<String> = d.wheels.iter().zip(&d.config.wheels).map(|(s, c)| format!("[len {:.4} ({:.3}-{:.3}) load {:.0} c {} om {:.1} spinE {:.2}]", s.length, c.susp_min, c.susp_max, s.load, u8::from(s.contact), s.omega, 0.5 * c.inertia * s.omega * s.omega)).collect();
    w.join(" ")
}

fn print_track(track: &[(String, usize)], x: &cr::Sample, t_ms: f64) {
    if !track.is_empty() && (-0.01..0.26).contains(&((t_ms / 10.0).round() * 10.0 - t_ms)) {
        println!("track t {t_ms:7.2} {}", track.iter().map(|(n, i)| format!("{n} {:.4?}", x.pos[0][*i])).collect::<Vec<_>>().join(" "));
    }
}

/// `--watch`: one node's state and its beams this step (`--track A,B`: named nodes' positions every 10 ms).
fn print_watch(v0: &engine_softbody::explicit_beams::ExplicitBeams, x: &cr::Sample, el: &[f64], w: usize, t_ms: f64, de: f64) {
    println!("watch t {t_ms:7.2} node {w} m {:.3} pos {:.4?} vel {:.3?} dE {de:+.3}", v0.nodes[w].mass, x.pos[0][w], x.vel[0][w]);
    for (j, b) in v0.beams.iter().enumerate().filter(|(_, b)| b.a as usize == w || b.b as usize == w) {
        let st = x.beams[0][j];
        let len = x.pos[0][b.a as usize].distance(x.pos[0][b.b as usize]);
        println!("   beam {j} {:?} {}-{} k {:.3e} rest0 {:.3} rest {:.4} len {:.4} broken {} el {:.2} strength {:.0} group {}", b.kind, b.a, b.b, b.k, b.rest0, st.rest, len, st.broken, el[j], b.strength, b.group);
    }
}

/// Contact prevents crossing: the collidable nodes inside a static box (the wall), a step
/// at a time: the deepest (m, and when, ms) and the node-steps over 0.5 mm inside.
#[derive(Default)]
struct Wall {
    deep: f32,
    deep_t: f64,
    steps: u32,
    /// The deepest node and where it was.
    node: usize,
    at: Vec3,
}

impl Wall {
    fn see(&mut self, v: &engine_softbody::explicit_beams::ExplicitBeams, boxes: &[(Vec3, Vec3)], pos: &[Vec3], t_ms: f64) {
        for (i, (nd, q)) in v.nodes.iter().zip(pos).enumerate() {
            if nd.has(engine_softbody::explicit_beams::NODE_NO_GROUND) {
                continue;
            }
            let inside = boxes.iter().map(|(c, h)| (*h - (*q - *c).abs()).min_element()).fold(0.0f32, f32::max);
            if inside > 0.0005 {
                self.steps += 1;
            }
            if inside > self.deep {
                (self.deep, self.deep_t, self.node, self.at) = (inside, t_ms, i, *q);
            }
        }
    }

    fn print(&self, info: &Info) {
        println!("nodes inside a static box (the wall): deepest {:.1} mm at {:.1} ms ({} at {:.3?}); {} node-steps over 0.5 mm inside", self.deep * 1e3, self.deep_t, info.name(self.node), self.at.to_array(), self.steps);
    }
}

/// The `top` largest rises: the ledger's terms, the beams whose stored energy grew most, the
/// nodes whose kinetic energy grew most, and the nodes the position step moved most with what
/// they were pushed off (the nearest triangle of another part, closest point; the wall).
fn print_top(rises: &[Rise], top: usize, v0: &engine_softbody::explicit_beams::ExplicitBeams, boxes: &[(Vec3, Vec3)], info: &Info) {
    let (name, part) = (|i: usize| info.name(i), |i: usize| info.part(i));
    for x in rises.iter().take(top) {
        println!("== t {:.2} ms rise {:+.3} J (metric {:+.3}, position step {:+.3})", x.t_ms, x.dke + x.dpe + x.del, x.full, x.cshift);
        if let Some(d) = &x.ledger {
            println!("  ledger: beams {:+.2} self {:+.2} cshift {:+.2} cnorm {:+.2} gvert {:+.2} ghor {:+.2} gshift {:+.2} | mech {:+.2}", d[2], d[3], d[9], d[5], d[7], d[8], d[10], d[12]);
        }
        for (d, j) in &x.beams {
            let b = &v0.beams[*j];
            println!("  beam {j:5} {:?} {}-{} ({} / {}) k {:.3e} rest0 {:.3} group {} dE {d:+.3}", b.kind, name(b.a as usize), name(b.b as usize), part(b.a as usize), part(b.b as usize), b.k, b.rest0, b.group);
        }
        for (d, i) in &x.nodes {
            let nd = &v0.nodes[*i];
            println!("  node {:>10} {:<10} m {:.3} beams {:2} sum k/m {:.2e} skin {} dKE {d:+.3}", name(*i), part(*i), nd.mass, info.deg[*i], info.k_over_m(*i), info.on_skin[*i]);
        }
        for (d, i) in &x.shifted {
            let nd = &v0.nodes[*i];
            let p = x.pos[*i];
            // what it was pushed off: the nearest triangle of another part, or the wall
            let mut near: Option<(f32, String)> = None;
            for t in &v0.triangles {
                if t.nodes.contains(&(*i as u32)) {
                    continue;
                }
                let tp = part(t.nodes[0] as usize);
                if tp == part(*i) && !info.part_of.is_empty() {
                    continue;
                }
                let dd = tri_dist(p, x.pos[t.nodes[0] as usize], x.pos[t.nodes[1] as usize], x.pos[t.nodes[2] as usize]);
                if near.as_ref().is_none_or(|(b, _)| dd < *b) {
                    near = Some((dd, format!("{} ({}, {}, {})", tp, name(t.nodes[0] as usize), name(t.nodes[1] as usize), name(t.nodes[2] as usize))));
                }
            }
            let wall = boxes.iter().map(|(c, h)| ((p - *c).abs() - *h).max_element()).fold(f32::INFINITY, f32::min);
            println!(
                "  shifted {:>10} {:<10} m {:.3} beams {:2} sum k/m {:.2e} skin {} moved {:.1} mm; nearest other-part triangle {:.0} mm: {}; wall {:.0} mm",
                name(*i),
                part(*i),
                nd.mass,
                info.deg[*i],
                info.k_over_m(*i),
                info.on_skin[*i],
                d * 1e3,
                near.as_ref().map_or(f32::NAN, |n| n.0 * 1e3),
                near.map_or(String::new(), |n| n.1),
                wall * 1e3
            );
        }
    }
}

/// --contact discrete|edge|continuous (edge, the crash suite default; continuous takes
/// DAT_RESPONSE=vel for velocity contact).
fn contact_flag(v: Option<String>) -> Result<Contact, String> {
    Ok(v.map(|x| Contact::from_name(&x).ok_or(format!("no contact setting {x}"))).transpose()?.unwrap_or(Contact::Edge))
}

fn scenario(id: &str, args: &[String]) -> Result<cr::CrashScenario, String> {
    let sets: Vec<_> = args.windows(2)
        .filter(|w| w[0] == "--set")
        .filter_map(|w| w[1].split_once('=').map(|(k, v)| (k.to_string(), v.to_string())))
        .collect();
    // `FILE.json`: a data scenario, as `crash_ref --scenario` takes it
    let s = if id.ends_with(".json") {
        let d: cr::ScenarioDesc = serde_json::from_str(&std::fs::read_to_string(id).map_err(|e| format!("{id}: {e}"))?).map_err(|e| format!("{id}: {e}"))?;
        d.check()?;
        d.scenario()
    } else {
        cr::get(id).ok_or(format!("no scenario {id}"))?
    };
    if sets.is_empty() {
        return Ok(s);
    }
    let (family, base) = s.family().ok_or("no family")?;
    s.with_values(&family.parse_onto(base, &sets)?)
}

fn runner(built: &cr::Built, match_recorder: bool, ledger: bool) -> Result<CpuRunner, String> {
    let mut r = CpuRunner::new(built);
    if match_recorder && r.0.sleep.is_some() {
        return Err("--match-recorder requires a CPU crash runner without vehicle sleep".into());
    }
    if ledger {
        r.0.enable_ledger();
    }
    Ok(r)
}

fn advance(r: &mut CpuRunner, k: usize, match_recorder: bool) -> Result<(), String> {
    // An awake CpuRunner runs the frame prologue once, then only world steps.
    // Let frame(1) handle that prologue on the first step of each recorded frame.
    if !match_recorder || (k - 1) % cr::SAMPLE_STEPS as usize == 0 {
        r.frame(1)?;
    } else {
        r.0.step();
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let flag = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let id = a.first().ok_or("ID")?;
    let s = scenario(id, &a)?;
    let run: usize = flag("--run").and_then(|x| x.parse().ok()).unwrap_or(0);
    let top: usize = flag("--top").and_then(|x| x.parse().ok()).unwrap_or(5);
    let from: f64 = flag("--from").and_then(|x| x.parse().ok()).unwrap_or(-1e9);
    let to: f64 = flag("--to").and_then(|x| x.parse().ok()).unwrap_or(1e9);
    let watch: Option<usize> = flag("--watch").and_then(|x| x.parse().ok());
    let quiet = a.iter().any(|x| x == "--quiet");
    let wheels_dbg = a.iter().any(|x| x == "--wheels");
    let templates = engine_softbody_authoring::crash_templates::templates_for(&s)?;
    let built = s.build(&templates, Jitter::run(run), contact_flag(flag("--contact"))?)?;
    let match_recorder = a.iter().any(|x| x == "--match-recorder");
    let ledger = a.iter().any(|x| x == "--ledger");
    let mut r = runner(&built, match_recorder, ledger)?;
    let design = &built.layout.bodies[0].design;
    let info = Info::new(flag("--coarse"), templates.get(design).map(|t| &t.desc), &built.fleet[0])?;
    let lg = |r: &CpuRunner| r.0.ledger.as_ref().map(|l| vec![l.w_gravity, l.w_air, l.w_beams, l.w_self_contact, l.w_slides, l.w_contact_normal, l.w_contact_friction, l.w_ground_vertical, l.w_ground_horizontal, l.w_contact_shift, l.w_ground_shift, l.discretisation, l.mechanical(), l.elastic, l.kinetic]);
    let track: Vec<(String, usize)> = flag("--track").map_or(Vec::new(), |v| v.split(',').filter_map(|n| info.names.iter().position(|x| x == n).map(|i| (n.to_string(), i))).collect());
    let mut pl = lg(&r);
    let n = s.samples(&built.layout) as usize * cr::SAMPLE_STEPS as usize;
    let v0 = built.fleet[0].clone();
    let mut prev = r.sample()?;
    let mut rec_step = Recorder::new(&templates, &built);
    let mut rec_4ms = Recorder::new(&templates, &built);
    rec_step.push(&prev);
    rec_4ms.push(&prev);
    let (mut pk, mut pp, mut pkn, mut pel) = terms(&v0, &prev);
    let mut emin = pk + pp + pel.iter().sum::<f64>();
    let (mut gain, mut wall) = (0.0f64, Wall::default());
    let mut rises: Vec<Rise> = Vec::new();
    // the self-contact pass's net work per step (its forces' and its position steps')
    let (mut worst_self_net, mut worst_self_net_t, mut self_net_pos_sum, mut worst_shift, mut worst_shift_t) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut worst_full = (0.0f64, 0.0f64);
    // nodes and beams plus the wheels as the drive pass holds them, every step and every 4 ms
    let mut e_drive_prev = pk + pp + pel.iter().sum::<f64>() + drive_energy(&r.0.vehicles[0]);
    let (mut dmin, mut dgain, mut d4min, mut d4gain, mut dworst, mut dworst_t, mut dsum) = (e_drive_prev, 0.0f64, e_drive_prev, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    // The same energy synchronised (leapfrog): the solver's step is kick then drift, so a
    // sample's velocity is half a step from its positions; the kinetic energy at the mean of
    // the velocities around a sample's positions removes the explicit step's own exchange
    // between kinetic and stored energy (large on a stiff node: ω·h up to 1.85), which no
    // force creates. Lagged one step: the state of step k − 1.
    let (mut s_prev, mut smin, mut sgain, mut s4min, mut s4gain, mut sworst, mut sworst_t, mut ssum) = (f64::NAN, f64::INFINITY, 0.0f64, f64::INFINITY, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut drive_last = drive_energy(&r.0.vehicles[0]);
    let mut full_pos_sum = 0.0f64;
    let mut loads = loads::Loads::new(&v0, a.iter().any(|x| x == "--loads"));
    for k in 1..=n {
        advance(&mut r, k, match_recorder)?;
        let x = r.sample()?;
        rec_step.push(&x);
        if k % cr::SAMPLE_STEPS as usize == 0 {
            rec_4ms.push(&x);
        }
        let (ke, pe, kn, el) = terms(&v0, &x);
        let es: f64 = el.iter().sum();
        let e = ke + pe + es;
        let t_ms = k as f64 * f64::from(DT) * 1e3;
        loads.observe(&r.0.vehicles[0], t_ms);
        wall.see(&v0, &built.layout.boxes, &x.pos[0], t_ms);
        let de = e - (pk + pp + pel.iter().sum::<f64>());
        let ed = e + drive_energy(&r.0.vehicles[0]);
        if k == 1 {
            // the drive pass's state is first written by the first step
            (e_drive_prev, dmin, d4min) = (ed, ed, ed);
        }
        if ed - e_drive_prev > dworst {
            (dworst, dworst_t) = (ed - e_drive_prev, t_ms);
        }
        if ed - e_drive_prev > 0.01 {
            dsum += ed - e_drive_prev;
        }
        e_drive_prev = ed;
        if k >= 2 {
            let ke_mid: f64 = v0.nodes.iter().zip(prev.vel[0].iter().zip(&x.vel[0])).map(|(nd, (a, b))| 0.125 * f64::from(nd.mass) * f64::from((*a + *b).length_squared())).sum();
            let es_prev = ke_mid + pp + pel.iter().sum::<f64>() + drive_last;
            if s_prev.is_finite() {
                let d = es_prev - s_prev;
                if d > sworst {
                    (sworst, sworst_t) = (d, t_ms - 0.5);
                }
                if d > 0.01 {
                    ssum += d;
                }
            }
            s_prev = es_prev;
            sgain = sgain.max(es_prev - smin);
            smin = smin.min(es_prev);
            if (k - 1) % cr::SAMPLE_STEPS as usize == 0 {
                s4gain = s4gain.max(es_prev - s4min);
                s4min = s4min.min(es_prev);
            }
        }
        drive_last = drive_energy(&r.0.vehicles[0]);
        dgain = dgain.max(ed - dmin);
        dmin = dmin.min(ed);
        if k % cr::SAMPLE_STEPS as usize == 0 {
            d4gain = d4gain.max(ed - d4min);
            d4min = d4min.min(ed);
        }
        if !quiet && k % 8 == 0 && t_ms >= from && t_ms <= to {
            println!("t {t_ms:7.1} ms  E {e:12.2}  KE {ke:12.2}  PE {pe:10.2}  el {es:10.2}  gain {gain:7.2}");
        }
        let l = lg(&r);
        let mut dl: Option<Vec<f64>> = None;
        if let (Some(a), Some(b)) = (&l, &pl) {
            let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
            let net = d[3] + d[9];
            if net > worst_self_net {
                (worst_self_net, worst_self_net_t) = (net, t_ms);
            }
            if d[9] > worst_shift {
                (worst_shift, worst_shift_t) = (d[9], t_ms);
            }
            self_net_pos_sum += net.max(0.0);
            if !quiet && t_ms >= from && t_ms <= to {
                let s: Vec<String> = d.iter().map(|x| format!("{x:+.2}")).collect();
                println!("ledger t {t_ms:7.2} [grav air beams self slides cnorm cfric gvert ghor cshift gshift disc | mech el ke] {}", s.join(" "));
            }
            dl = Some(d);
        }
        pl = l;
        if let Some(w) = watch.filter(|_| t_ms >= from && t_ms <= to) {
            print_watch(&v0, &x, &el, w, t_ms, de);
        }
        print_track(&track, &x, t_ms);
        gain = gain.max(e - emin);
        emin = emin.min(e);
        if let Some(d) = r.0.vehicles[0].drive.as_deref().filter(|_| wheels_dbg && t_ms >= from && t_ms <= to) {
            println!("wheels t {t_ms:7.2} metric {:+.3} nodes+beams {de:+.3} {}", metric_rise(&templates, &built, &prev, &x), wheels_text(d));
        }
        let cs = dl.as_ref().map_or(0.0, |d| d[9]);
        if (de > 0.01 || cs > 20.0) && t_ms >= from && t_ms <= to {
            let full = metric_rise(&templates, &built, &prev, &x);
            if full > worst_full.0 {
                worst_full = (full, t_ms);
            }
            full_pos_sum += full.max(0.0);
            let (bb, kk) = (largest(&el, &pel, 8), largest(&kn, &pkn, 8));
            let sh: Vec<f64> = r.0.vehicles[0].shift_applied.iter().map(|d| f64::from(d.length())).collect();
            let ss: Vec<(f32, usize)> = largest(&sh, &vec![0.0; sh.len()], 6).into_iter().filter(|x| x.0 > 0.0).map(|(d, i)| (d as f32, i)).collect();
            rises.push(Rise { cshift: cs, t_ms, dke: ke - pk, dpe: pe - pp, del: es - pel.iter().sum::<f64>(), full, ledger: dl, beams: bb, nodes: kk, shifted: ss, pos: x.pos[0].clone() });
        } else if de <= 0.01 {
            // a step the nodes-and-beams sum does not rise in can still rise by the wheels
            let full = metric_rise(&templates, &built, &prev, &x);
            if full > 0.01 {
                if full > worst_full.0 {
                    worst_full = (full, t_ms);
                }
                full_pos_sum += full;
            }
        }
        prev = x;
        (pk, pp, pkn, pel) = (ke, pe, kn, el);
    }
    if let Some(l) = &r.0.ledger {
        println!("ledger total: grav {:.1} air {:.1} beams {:.1} self {:.1} cnorm {:.1} cfric {:.1} gvert {:.1} ghor {:.1} cshift {:.1} gshift {:.1} mech {:.1} start {:.1} beam_dissipation {:.1}", l.w_gravity, l.w_air, l.w_beams, l.w_self_contact, l.w_contact_normal, l.w_contact_friction, l.w_ground_vertical, l.w_ground_horizontal, l.w_contact_shift, l.w_ground_shift, l.mechanical(), l.start, l.beam_dissipation());
    }
    let m_step = rec_step.finish().get("all.energy_gain_j").copied().unwrap_or(f64::NAN);
    let m_4ms = rec_4ms.finish().get("all.energy_gain_j").copied().unwrap_or(f64::NAN);
    let worst_nb = rises.iter().map(|x| x.dke + x.dpe + x.del).fold(0.0f64, f64::max);
    let sum_nb: f64 = rises.iter().map(|x| (x.dke + x.dpe + x.del).max(0.0)).sum();
    println!("gain {gain:.3} J (nodes and beams, per step); {} steps with a rise over 0.01 J; worst step {worst_nb:.3} J; rises sum {sum_nb:.3} J", rises.len());
    println!("crash metric (all.energy_gain_j, wheels included): per step {m_step:.3} J, at the 4 ms samples {m_4ms:.3} J; worst single step {:.3} J at {:.2} ms; rises sum {full_pos_sum:.3} J", worst_full.0, worst_full.1);
    println!("synchronised (leapfrog) nodes, beams and wheels: per step {sgain:.3} J, at the 4 ms samples {s4gain:.3} J; worst single step {sworst:.3} J at {sworst_t:.2} ms; rises sum {ssum:.3} J");
    println!("nodes, beams and the drive pass's wheels: per step {dgain:.3} J, at the 4 ms samples {d4gain:.3} J; worst single step {dworst:.3} J at {dworst_t:.2} ms; rises sum {dsum:.3} J");
    if ledger {
        println!("self-contact pass (self + cshift): worst step {worst_self_net:+.3} J at {worst_self_net_t:.2} ms, positive steps sum {self_net_pos_sum:.3} J; worst position step (cshift) {worst_shift:+.3} J at {worst_shift_t:.2} ms");
    }
    rises.iter().filter(|_| !quiet).for_each(|x| println!("rise t {:7.2} ms  dKE {:+9.3}  dPE {:+9.3}  del {:+9.3}  sum {:+8.3}  metric {:+8.3}", x.t_ms, x.dke, x.dpe, x.del, x.dke + x.dpe + x.del, x.full));
    // the largest rises first; a position step that stored over 20 J ranks by what it stored
    let key = |x: &Rise| (x.dke + x.dpe + x.del).max(x.cshift).max(x.full);
    rises.sort_by(|a, b| key(b).total_cmp(&key(a)));
    wall.print(&info);
    print_top(&rises, top, &v0, &built.layout.boxes, &info);
    if let Some(f) = flag("--json") {
        let worst = rises.first();
        let mut j = serde_json::json!({
            "scenario": id, "run": run, "wall_deep_m": wall.deep, "wall_deep_ms": wall.deep_t, "wall_node_steps": wall.steps,
            "match_recorder": match_recorder, "contact_removed_j": r.contact_removed(),
            "settings": a.windows(2).filter(|w| w[0] == "--set").map(|w| &w[1]).collect::<Vec<_>>(),
            "contact": flag("--contact").unwrap_or_else(|| "edge".to_owned()),
            "metric_4ms_j": m_4ms, "metric_step_j": m_step,
            "sync_4ms_j": s4gain, "sync_step_j": sgain, "sync_worst_step_j": sworst, "sync_worst_ms": sworst_t, "sync_rises_sum_j": ssum,
            "drive_4ms_j": d4gain, "drive_step_j": dgain, "drive_worst_step_j": dworst, "drive_worst_ms": dworst_t, "drive_rises_sum_j": dsum,
            "worst_step_j": worst_full.0, "worst_step_ms": worst_full.1, "rises_sum_j": full_pos_sum,
            "nodes_beams_gain_j": gain, "nodes_beams_worst_step_j": worst_nb,
            "self_net_worst_step_j": worst_self_net, "self_net_worst_ms": worst_self_net_t, "self_net_positive_sum_j": self_net_pos_sum,
            "cshift_worst_step_j": worst_shift,
            "ledger_cshift_j": r.0.ledger.as_ref().map(|l| l.w_contact_shift), "ledger_self_j": r.0.ledger.as_ref().map(|l| l.w_self_contact),
            "worst_rise_nodes": worst.map(|x| x.shifted.iter().map(|(d, i)| serde_json::json!({"node": info.name(*i), "part": info.part(*i), "mass": v0.nodes[*i].mass, "beams": info.deg[*i], "k_over_m": info.k_over_m(*i), "skin": info.on_skin[*i], "moved_m": d})).collect::<Vec<_>>()),
        });
        append_guard(&mut j, &r, v0.static_guard);
        loads.append(&mut j, &r.0.vehicles[0], &info);
        std::fs::write(&f, serde_json::to_string(&j).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn append_guard(j: &mut serde_json::Value, r: &CpuRunner, static_guard: bool) {
    if let Some(d) = &r.0.continuous {
        // This is a subset of contact_removed_j, not additional loss.
        j["ccd_guard"] = serde_json::json!({
            "static_guard": static_guard, "velocity": d.velocity,
            "wall_removed_j": -d.total.wall_ke, "wall_impulse_ns": d.total.wall_impulse.to_array(),
            "unresolved": d.total.ccd.unresolved, "wall_limit": d.total.wall_limit,
        });
    }
}
