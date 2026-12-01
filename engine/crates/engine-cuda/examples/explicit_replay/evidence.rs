//! Physics evidence for a contact-order option (docs/measurements/contact-order-options.md):
//! one saved moment (a portable fixture, as `explicit_replay`) run for many frames three
//! ways from the same state: the reference (today's levels), the option, and the reference
//! with one node nudged by `--nudge-mm` (default 0.02 mm), the scene's own sensitivity.
//!
//! `explicit_replay --evidence --fixture FILE --ab-switch order=SPEC [--ev-frames N]
//! [--ev-every E] [--perf-both MASK] [--steps S]` (matrix.py: `REPLAY_EXTRA="--evidence ..."`;
//! tools/contact-order/evidence.sh).
//!
//! Every E frames, per run: kinetic and gravitational energy, momentum, broken and bent
//! beams, the collision skins' edges through another car's triangles (crossings), the
//! levels the last pass used, each car's centre of mass. And the contact ledger of one
//! substep from that state: the substep with vehicle contact off and on (with the run's
//! order), the difference being what car-to-car contact did in it: its net impulse
//! (linear and angular; 0 to rounding when momentum is conserved), its work on the
//! kinetic energy (at most 0 when contact creates none) and its gross impulse.
//! The explicit frame alone: no World (rigid props stand still, drive inputs frozen), the
//! same for every run.
//!
//! Lines start `EV ` (matrix.py prints them).

use engine_cuda::{CudaExplicitBeams, CudaSnapshot};
use engine_exec::explicit_plan::{self as plan, portable::Portable};
use glam::{DVec3, Vec3};

use super::arg;

/// What a sample reads from the state.
#[derive(Clone, Default)]
pub struct Sample {
    ke: f64,
    pe: f64,
    p: DVec3,
    broken: usize,
    bent: usize,
    cross: usize,
    top: u32,
    owners: usize,
    com: Vec<DVec3>,
    /// Per car its centre of mass's velocity, kinetic energy and broken beams.
    car_v: Vec<DVec3>,
    car_ke: Vec<f64>,
    car_broken: Vec<usize>,
    pos: Vec<Vec<Vec3>>,
}

struct Fleet {
    /// Per vehicle its triangles (local node indices) and its skin's edges.
    tris: Vec<Vec<[usize; 3]>>,
    edges: Vec<Vec<[usize; 2]>>,
    mass: Vec<Vec<f32>>,
}

fn fleet(x: &mut CudaExplicitBeams) -> anyhow::Result<Fleet> {
    let lay = x.layout().clone();
    let st = x.download_words(plan::BIND_STATIC)?;
    let nodes: Vec<f32> = x
        .download_words(plan::BIND_NODES)?
        .into_iter()
        .map(f32::from_bits)
        .collect();
    let tri_base = lay.words[4] as usize;
    let mut tris = Vec::new();
    let mut edges = Vec::new();
    let mut mass = Vec::new();
    for (v, s) in lay.spans.iter().enumerate() {
        let off = st[(v * 4 + 1) * 4] as usize;
        let n0 = s.node_off as usize;
        let mut t = Vec::new();
        let mut e = std::collections::BTreeSet::new();
        for k in 0..s.tris as usize {
            let r = (tri_base + off + k) * 4;
            let tn = [
                st[r] as usize - n0,
                st[r + 1] as usize - n0,
                st[r + 2] as usize - n0,
            ];
            if tn.iter().any(|&i| i >= s.nodes as usize) {
                continue;
            }
            t.push(tn);
            for (a, b) in [(tn[0], tn[1]), (tn[1], tn[2]), (tn[2], tn[0])] {
                e.insert([a.min(b), a.max(b)]);
            }
        }
        tris.push(t);
        edges.push(e.into_iter().collect());
        mass.push(
            (0..s.nodes as usize)
                .map(|i| nodes[(n0 + i) * 12 + 3])
                .collect(),
        );
    }
    Ok(Fleet { tris, edges, mass })
}

/// Segment p0-p1 through triangle a b c (Möller–Trumbore on the segment).
fn seg_tri(p0: Vec3, p1: Vec3, a: Vec3, b: Vec3, c: Vec3) -> bool {
    let d = p1 - p0;
    let (e1, e2) = (b - a, c - a);
    let h = d.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-12 {
        return false;
    }
    let f = 1.0 / det;
    let s = p0 - a;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let q = s.cross(e1);
    let w = f * d.dot(q);
    if w < 0.0 || u + w > 1.0 {
        return false;
    }
    let t = f * e2.dot(q);
    t > 0.0 && t < 1.0
}

fn bbox(p: &[Vec3]) -> (Vec3, Vec3) {
    p.iter().fold(
        (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)),
        |(lo, hi), q| (lo.min(*q), hi.max(*q)),
    )
}

/// Every (edge of car a, triangle of car b) crossing, a ≠ b.
fn crossings(f: &Fleet, pos: &[Vec<Vec3>]) -> usize {
    let boxes: Vec<(Vec3, Vec3)> = pos.iter().map(|p| bbox(p)).collect();
    let mut n = 0;
    for a in 0..pos.len() {
        for b in 0..pos.len() {
            if a == b {
                continue;
            }
            let (lo, hi) = (boxes[a].0.max(boxes[b].0), boxes[a].1.min(boxes[b].1));
            if lo.cmpgt(hi).any() {
                continue;
            }
            let inside = |p: Vec3| p.cmpge(lo - 0.05).all() && p.cmple(hi + 0.05).all();
            let es: Vec<(Vec3, Vec3)> = f.edges[a]
                .iter()
                .map(|e| (pos[a][e[0]], pos[a][e[1]]))
                .filter(|(p, q)| inside(*p) || inside(*q))
                .collect();
            if es.is_empty() {
                continue;
            }
            for t in &f.tris[b] {
                let (ta, tb, tc) = (pos[b][t[0]], pos[b][t[1]], pos[b][t[2]]);
                let (tlo, thi) = (ta.min(tb).min(tc), ta.max(tb).max(tc));
                if !(inside(ta) || inside(tb) || inside(tc)) {
                    continue;
                }
                for (p, q) in &es {
                    if p.min(*q).cmpgt(thi).any() || p.max(*q).cmplt(tlo).any() {
                        continue;
                    }
                    if seg_tri(*p, *q, ta, tb, tc) {
                        n += 1;
                    }
                }
            }
        }
    }
    n
}

/// The levels the last pass used (contact_levels' words): the highest, and the owners.
fn levels(x: &mut CudaExplicitBeams) -> anyhow::Result<(u32, usize)> {
    let w = x.planner_mut().words;
    if w[plan::W_VV_FLEET_NEXT] == 0 {
        return Ok((0, 0));
    }
    let next = x.download_words(plan::BIND_NEXT)?;
    let (nv, pair_cap) = (w[1] as usize, w[49] as usize);
    let at = w[plan::W_VV_FLEET_NEXT] as usize + (nv + 1) + 6 * pair_cap + 5 * (nv + 1);
    let lv: Vec<(u32, u32)> = (0..nv)
        .map(|v| (next[at + 2 * nv + v], next[at + 5 * nv + v]))
        .filter(|&(h, l)| h > 0 && l > 0)
        .collect();
    Ok((lv.iter().map(|p| p.1).max().unwrap_or(0), lv.len()))
}

fn sample(x: &mut CudaExplicitBeams, f: &Fleet, with_cross: bool) -> anyhow::Result<Sample> {
    let pos = x.positions()?;
    let vel = x.velocities()?;
    let beams = x.beams()?;
    let mut s = Sample::default();
    for v in 0..pos.len() {
        let (mut m, mut c, mut mv, mut ke) = (0.0f64, DVec3::ZERO, DVec3::ZERO, 0.0);
        for i in 0..pos[v].len() {
            let mi = f64::from(f.mass[v][i]);
            let (p, q) = (pos[v][i].as_dvec3(), vel[v][i].as_dvec3());
            mv += mi * q;
            ke += 0.5 * mi * q.length_squared();
            s.ke += 0.5 * mi * q.length_squared();
            s.pe += mi * 9.81 * p.y;
            s.p += mi * q;
            m += mi;
            c += mi * p;
        }
        s.com.push(c / m.max(1e-9));
        s.car_v.push(mv / m.max(1e-9));
        s.car_ke.push(ke);
        s.car_broken
            .push(beams[v].iter().filter(|b| b.broken).count());
        s.broken += beams[v].iter().filter(|b| b.broken).count();
        s.bent += beams[v].iter().filter(|b| b.bent()).count();
    }
    if with_cross {
        s.cross = crossings(f, &pos);
    }
    (s.top, s.owners) = levels(x)?;
    s.pos = pos;
    Ok(s)
}

/// One substep's car-to-car contact from the state now, read from the accumulators it adds
/// to (fixed point, FIXED units a newton): one substep with vehicle contact off, the same
/// with it on (and the run's order); the accumulators' difference is the force car-to-car
/// contact put on each node (the next substep integrates it). Returns (net force's impulse
/// |N s|, gross impulse N s, net angular impulse about the fleet's centre |N m s|, its
/// work on the kinetic energy J: each node's m Δv · (v + Δv / 2), Δv = F dt / m, v the node's
/// velocity after the next substep's node phase without the contact: what the contact's
/// impulse changes the kinetic energy by, the other forces as they are).
/// Exact sums: momentum conserved means net 0 to the fixed point's rounding. Leaves the
/// state as it was.
fn ledger(
    x: &mut CudaExplicitBeams,
    f: &Fleet,
    order: u32,
    perf: u32,
) -> anyhow::Result<(f64, f64, f64, f64)> {
    const FIXED: f64 = 32.0;
    let dt = f64::from(engine_softbody::explicit_beams::STEP);
    let snap = x.snapshot()?;
    let lay = x.layout().clone();
    let total = lay
        .spans
        .iter()
        .map(|s| (s.node_off + s.nodes) as usize)
        .max()
        .unwrap_or(0);
    let one = |x: &mut CudaExplicitBeams, on: bool, steps: u32| -> anyhow::Result<Vec<u32>> {
        x.restore(&snap)?;
        x.planner_mut().set_perf_flags(perf);
        x.planner_mut().set_contact_order(order);
        x.set_vehicle_contact(on);
        x.frame(steps)?;
        let acc = x.download_words(plan::BIND_ACC)?;
        Ok(acc[..3 * total].to_vec())
    };
    let a1 = one(x, true, 1)?;
    let a0 = one(x, false, 1)?;
    let pos = x.positions()?;
    one(x, false, 2)?;
    let vel = x.velocities()?;
    x.restore(&snap)?;
    x.set_vehicle_contact(true);
    let (mut m_all, mut c) = (0.0, DVec3::ZERO);
    for v in 0..pos.len() {
        for i in 0..pos[v].len() {
            let m = f64::from(f.mass[v][i]);
            m_all += m;
            c += m * pos[v][i].as_dvec3();
        }
    }
    c /= m_all.max(1e-9);
    let (mut net, mut gross, mut ang, mut work) = (DVec3::ZERO, 0.0, DVec3::ZERO, 0.0);
    for (v, s) in lay.spans.iter().enumerate() {
        for i in 0..s.nodes as usize {
            let g = s.node_off as usize + i;
            let d = |k: usize| f64::from(a1[3 * g + k] as i32 - a0[3 * g + k] as i32) / FIXED;
            let force = DVec3::new(d(0), d(1), d(2));
            if force == DVec3::ZERO {
                continue;
            }
            let m = f64::from(f.mass[v][i]);
            let imp = force * dt;
            net += imp;
            gross += imp.length();
            ang += (pos[v][i].as_dvec3() - c).cross(imp);
            if m > 0.0 {
                let dv = imp / m;
                work += m * dv.dot(vel[v][i].as_dvec3() + 0.5 * dv);
            }
        }
    }
    Ok((net.length(), gross, ang.length(), work))
}

pub fn run() -> anyhow::Result<()> {
    let file = arg("--fixture").ok_or_else(|| anyhow::anyhow!("--fixture FILE"))?;
    let switch = arg("--ab-switch").unwrap_or_default();
    let spec = switch
        .strip_prefix("order=")
        .unwrap_or("colour")
        .to_string();
    let order = plan::contact_order_from(&spec)
        .ok_or_else(|| anyhow::anyhow!("--ab-switch order={spec}: none"))?;
    let frames: u32 = arg("--ev-frames")
        .and_then(|v| v.parse().ok())
        .unwrap_or(120);
    let every: u32 = arg("--ev-every")
        .and_then(|v| v.parse().ok())
        .unwrap_or(10)
        .max(1);
    let steps: u32 = arg("--steps").and_then(|v| v.parse().ok()).unwrap_or(34);
    let nudge_mm: f32 = arg("--nudge-mm")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.02);
    let cross_every: u32 = arg("--cross-every")
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
        .max(1);
    let p =
        Portable::from_bytes(&std::fs::read(&file)?).map_err(|e| anyhow::anyhow!("{file}: {e}"))?;
    let mut x = CudaExplicitBeams::from_portable(&p)?;
    let perf_both: u32 = arg("--perf-both")
        .and_then(|v| v.parse().ok())
        .unwrap_or(plan::PERF_LEVELS_ONCE | plan::PERF_LEVELS_ONCE_OFFSETS);
    let perf = x.planner_mut().perf_flags() | perf_both;
    let f = fleet(&mut x)?;
    let snap = x.snapshot()?;
    println!(
        "EV fixture {file} ({} vehicles, t {:.3}) on {}; option {spec} ({order}); {frames} frames of {steps} steps, a sample every {every}; nudge {nudge_mm} mm",
        p.header.layout.spans.len(),
        p.header.t,
        x.device_name()
    );
    // The reference and the option, each from the state and from the state with car k's
    // first node nudged (k = 1 ..= K): the spread of each.
    let nudges: usize = arg("--ev-nudges").and_then(|v| v.parse().ok()).unwrap_or(2);
    let verbose = std::env::args().any(|a| a == "--ev-verbose");
    let mut runs: Vec<(String, u32, Option<usize>)> = Vec::new();
    for (name, o) in [("ref", 0u32), ("opt", order)] {
        runs.push((name.to_string(), o, None));
        for k in 1..=nudges {
            runs.push((
                format!("{name}~{k}"),
                o,
                Some(k % p.header.layout.spans.len()),
            ));
        }
    }
    let mut all: Vec<Sum> = Vec::new();
    for (name, o, nudge) in runs {
        all.push(one_run(&mut x, &f, &snap, &p, &name, o, nudge, (perf, frames, every, steps, nudge_mm, cross_every, verbose))?);
    }
    let _ = (
        all[0].work_sum,
        all[0].work_max,
        all[0].created,
        all[0].net_rel_max,
        all[0].levels_mean,
        all[0].levels_max,
        all[0].cross_max,
    );
    // Each run's largest car-centre distance from the reference at each sample.
    let reference = all[0].samples.clone();
    let centre = |a: &Sample, b: &Sample| {
        a.com
            .iter()
            .zip(&b.com)
            .map(|(p, q)| (*p - *q).length())
            .fold(0.0, f64::max)
    };
    let n = reference.len();
    let picks: Vec<usize> = [n / 8, n / 4, n / 2, n - 1]
        .into_iter()
        .filter(|&k| k > 0)
        .collect();
    for run in &all[1..] {
        let d: Vec<String> = picks
            .iter()
            .map(|&k| format!("{:.3}", centre(&run.samples[k], &reference[k])))
            .collect();
        println!(
            "EV spread {}: largest car-centre distance from ref (m) at samples {:?}: {}",
            run.name,
            picks,
            d.join(" ")
        );
    }
    let group = |pre: &str| -> Vec<&Sum> {
        all.iter()
            .filter(|s| s.name == pre || s.name.starts_with(&format!("{pre}~")))
            .collect()
    };
    for (label, take) in [
        (
            "crossings mean",
            (|s: &Sum| s.cross_mean) as fn(&Sum) -> f64,
        ),
        ("final broken", |s: &Sum| {
            s.samples.last().unwrap().broken as f64
        }),
        ("final KE kJ", |s: &Sum| s.samples.last().unwrap().ke / 1e3),
        ("final KE+PE kJ", |s: &Sum| {
            (s.samples.last().unwrap().ke + s.samples.last().unwrap().pe) / 1e3
        }),
        ("contact work kJ", |s: &Sum| s.work_sum / 1e3),
        ("levels mean", |s: &Sum| s.levels_mean),
    ] {
        let fmt = |g: Vec<&Sum>| {
            g.iter()
                .map(|s| format!("{:.1}", take(s)))
                .collect::<Vec<_>>()
                .join(" ")
        };
        println!(
            "EV spread {label}: ref [{}] opt [{}]",
            fmt(group("ref")),
            fmt(group("opt"))
        );
    }
    Ok(())
}

/// What one run gives (the reference, the option, a nudged copy of either).
struct Sum {
    name: String,
    samples: Vec<Sample>,
    cross_mean: f64,
    cross_max: usize,
    work_sum: f64,
    work_max: f64,
    created: usize,
    net_rel_max: f64,
    levels_mean: f64,
    levels_max: u32,
}

/// One run from the state (car `nudge`'s first node nudged when given): samples, sums.
#[allow(clippy::too_many_arguments)]
fn one_run(
    x: &mut CudaExplicitBeams,
    f: &Fleet,
    snap: &engine_cuda::CudaSnapshot,
    p: &Portable,
    name: &str,
    o: u32,
    nudge: Option<usize>,
    (perf, frames, every, steps, nudge_mm, cross_every, verbose): (u32, u32, u32, u32, f32, u32, bool),
) -> anyhow::Result<Sum> {
    let x = x;
    x.restore(snap)?;
    if let Some(k) = nudge {
        let mut n: CudaSnapshot = x.snapshot()?;
        n.nudge_node(
            p.header.layout.spans[k].node_off as usize,
            Vec3::Y * nudge_mm * 1e-3,
        );
        x.restore(&n)?;
    }
    x.planner_mut().set_perf_flags(perf);
    x.planner_mut().set_contact_order(o);
    let mut out = Vec::new();
    let (mut work_sum, mut work_max, mut net_rel_max, mut created) =
        (0.0, f64::MIN, 0.0f64, 0usize);
    let t0 = std::time::Instant::now();
    let mut tops: Vec<u32> = Vec::new();
    for fr in 0..=frames {
        if fr % every == 0 || fr == frames {
            let k = fr / every;
            let smp = sample(x, &f, k % cross_every == 0 || fr == frames)?;
            let (net, gross, ang, work) = ledger(x, &f, o, perf)?;
            x.planner_mut().set_perf_flags(perf);
            x.planner_mut().set_contact_order(o);
            work_sum += work;
            work_max = work_max.max(work);
            if gross > 1.0 {
                net_rel_max = net_rel_max.max(net / gross);
            }
            if work > 1e-3 {
                created += 1;
            }
            let top_eff = if o & 7 == plan::CONTACT_ORDER_CAP {
                smp.top.min(o >> 3)
            } else {
                smp.top
            };
            if verbose || nudge.is_none() {
                println!(
                    "EV {name} frame {fr} t {:.3}: KE {:.1} J, KE+PE {:.1} J, |P| {:.1} Ns, broken {}, bent {}, crossings {}, levels {} (owners {}); substep contact: net {net:.2e} of gross {gross:.3e} Ns, angular {ang:.2e} Nms, work {work:+.3} J",
                    p.header.t + f64::from(fr * steps) / 2040.0,
                    smp.ke,
                    smp.ke + smp.pe,
                    smp.p.length(),
                    smp.broken,
                    smp.bent,
                    smp.cross,
                    top_eff,
                    smp.owners
                );
            }
            tops.push(top_eff);
            out.push(smp);
        }
        if fr < frames {
            x.frame(steps)?;
        }
    }
    x.wait()?;
    let later = &out[1.min(out.len() - 1)..];
    let cross_mean = later.iter().map(|s| s.cross as f64).sum::<f64>() / later.len() as f64;
    let cross_max = later.iter().map(|s| s.cross).max().unwrap_or(0);
    let busy: Vec<u32> = tops.iter().copied().filter(|&t| t > 0).collect();
    let levels_mean =
        busy.iter().map(|&t| f64::from(t)).sum::<f64>() / busy.len().max(1) as f64;
    let levels_max = tops.iter().copied().max().unwrap_or(0);
    let last = out.last().unwrap();
    if last.car_v.len() <= 4 {
        // (Small scenes: each car's outcome; a symmetric head-on's two cars mirror each
        // other in physics, whatever order the hits are applied in.)
        for (k, v) in last.car_v.iter().enumerate() {
            println!(
                "EV car {name} {k}: centre velocity ({:+.3}, {:+.3}, {:+.3}) m/s, KE {:.0} J, broken {}",
                v.x, v.y, v.z, last.car_ke[k], last.car_broken[k]
            );
        }
    }
    println!(
        "EV sum {name} ({:.0} s): crossings mean {cross_mean:.1} max {cross_max}; final KE {:.0} J, KE+PE {:.0} J, broken {}, bent {}; substep contact over {} samples: work sum {work_sum:+.1} J, max {work_max:+.4} J, samples creating > 1 mJ {created}, net/gross impulse max {net_rel_max:.2e}; levels with contact mean {levels_mean:.1} max {levels_max} {:?}",
        t0.elapsed().as_secs_f64(),
        last.ke,
        last.ke + last.pe,
        last.broken,
        last.bent,
        out.len(),
        tops
    );
    Ok(Sum {
        name: name.to_string(),
        samples: out,
        cross_mean,
        cross_max,
        work_sum,
        work_max,
        created,
        net_rel_max,
        levels_mean,
        levels_max,
    })
}
