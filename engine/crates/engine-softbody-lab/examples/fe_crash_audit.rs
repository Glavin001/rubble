//! Where a frontal crash's energy goes in a converted (FE import) car, beam by beam: the
//! scenario run on the CPU reference one 2 kHz step at a time, measuring only.
//!
//! `fe_crash_audit -- ID [--set name=value ...] [--run K] [--coarse coarse.json]
//!     [--yield-scale F] [--damp-scale F] [--ballast KG] [--json OUT]`
//!
//! Per step: the force on the static boxes (−d(Σ m v)/dt along the car's heading), the COM's
//! and the reference location's velocity, every beam's elastic energy (`metrics::beams::elastic`)
//! and plastic work (`metrics::beams::Plastic`, advanced every step), the solver's energy ledger.
//! At maximum crush (the COM's velocity along the heading first ≤ 0) and at the end: kinetic,
//! elastic by zone and role, plastic, damping (the ledger's beam dissipation less the plastic
//! work), contact and ground work; the yielded beams' stored energy F²/2k (the lattice's
//! elastic stroke at yield) against the steel's ½ F ε_y L; the forces the beams crossing
//! stations along the car carry (spring and damping apart); the crush along the car.
//!
//! The knobs are measurements only, applied to the built car in memory: `--yield-scale`
//! multiplies every yieldable beam's thresholds, `--damp-scale` every beam's damping,
//! `--ballast` adds mass to the cabin's nodes (as the tests' dummies and instruments). Nothing
//! here changes the converter, the solver or a committed car.
use engine_softbody::crash_reference::metrics::beams::{can_yield, elastic, Plastic};
use engine_softbody::crash_reference::metrics::{assign_zones, reference_nodes, SECTIONS};
use engine_softbody::crash_reference::{self as cr, Contact, CpuRunner, Jitter, Runner, Section, DT};
use glam::Vec3;
use serde_json::{json, Value};
use std::collections::BTreeMap;

const STEEL_EPS_Y: f64 = 0.002;

fn zone_name(s: Section) -> &'static str {
    SECTIONS.iter().find(|(x, _)| *x == s).map_or("other", |(_, n)| n)
}

struct Ctx<'a> {
    v0: &'a engine_softbody::explicit_beams::ExplicitBeams,
    zones: &'a [engine_softbody::crash_reference::metrics::Zone],
    role: &'a [String],
    part: &'a [String],
    rest: &'a [Vec3],
    mass: &'a [f64],
    stations: &'a [f32],
    refs: &'a [usize],
    nb: usize,
    zhi: f32,
    ref_rest_z: f64,
    h: glam::DVec3,
    impact: f64,
}

/// One moment's energies, yields, station forces and crush profile.
fn snapshot(c: &Ctx, x: &cr::Sample, plastic: &[Option<Plastic>], r: &CpuRunner, tag: &str) -> Value {
    let Ctx { v0, zones, role, part, rest, mass, stations, refs, nb, zhi, ref_rest_z, h, impact } = *c;
        let pos = &x.pos[0];
        let vel = &x.vel[0];
        let st = &x.beams[0];
        let ke: f64 = vel.iter().zip(mass).map(|(u, m)| 0.5 * m * f64::from(u.length_squared())).sum();
        let mut el_zone: BTreeMap<String, f64> = BTreeMap::new();
        let mut el_role: BTreeMap<String, f64> = BTreeMap::new();
        let mut el_rp: BTreeMap<String, [f64; 3]> = BTreeMap::new();
        let mut pl_z: BTreeMap<String, f64> = BTreeMap::new();
        let mut pl_zone: BTreeMap<String, f64> = BTreeMap::new();
        let mut pl_role: BTreeMap<String, f64> = BTreeMap::new();
        // Per zone: [stored in yielded beams, in loaded-at-threshold beams, F²/2k of the yielded,
        // steel ½Fε_yL of the yielded, beams that yield, beams that can, set p50 of the yielded]
        let mut yz: BTreeMap<String, [f64; 6]> = BTreeMap::new();
        let mut sets: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for j in 0..nb.min(st.len()) {
            let b = &v0.beams[j];
            let e = elastic(&v0.beams, Some(&v0), j, st[j].rest, st[j].broken, pos);
            let zn = zone_name(zones[j].section).to_string();
            *el_zone.entry(zn.clone()).or_default() += e;
            *el_role.entry(role[j].clone()).or_default() += e;
            let rp = format!("{}|{}|{}", role[j], part[j], zn);
            let q = el_rp.entry(rp).or_insert([0.0; 3]);
            q[0] += e;
            q[1] += plastic[j].as_ref().map_or(0.0, |p| p.work);
            q[2] += 1.0;
            let zm = 0.5 * (rest[b.a as usize].z + rest[b.b as usize].z);
            *pl_z.entry(format!("{zn}|{:.1}", ((zhi - zm) / 0.2).floor() * 0.2)).or_default() += plastic[j].as_ref().map_or(0.0, |p| p.work);
            if let Some(p) = &plastic[j] {
                *pl_zone.entry(zn.clone()).or_default() += p.work;
                *pl_role.entry(role[j].clone()).or_default() += p.work;
                let y = yz.entry(zn.clone()).or_default();
                y[5] += 1.0;
                let set = f64::from(st[j].rest) / f64::from(b.rest0) - 1.0;
                if set.abs() > 1e-3 && !st[j].broken {
                    y[4] += 1.0;
                    y[0] += e;
                    // Threshold now: the hardened one in the set's direction (tc·L0/L, tt·L/L0).
                    let f_y = if set < 0.0 { f64::from(b.tc) / (1.0 + set) } else { f64::from(b.tt) * (1.0 + set) };
                    let k = f64::from(b.k);
                    if k > 0.0 && f_y.is_finite() {
                        y[2] += f_y * f_y / (2.0 * k);
                        y[3] += 0.5 * f_y * STEEL_EPS_Y * f64::from(b.rest0);
                    }
                    sets.entry(zn.clone()).or_default().push(set);
                }
                let len = f64::from(pos[b.a as usize].distance(pos[b.b as usize]));
                let fs = f64::from(b.k) * (len - f64::from(st[j].rest));
                let thr = if fs < 0.0 { f64::from(b.tc) } else { f64::from(b.tt) };
                if fs.abs() >= 0.9 * thr && thr.is_finite() {
                    y[1] += e;
                }
            }
        }
        let p50 = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            if v.is_empty() { 0.0 } else { v[v.len() / 2] }
        };
        let yv: BTreeMap<String, Value> = yz
            .iter()
            .map(|(k, y)| {
                let mut ss = sets.get(k).cloned().unwrap_or_default();
                let abs_p50 = {
                    let mut a: Vec<f64> = ss.iter().map(|x| x.abs()).collect();
                    p50(&mut a)
                };
                let _ = p50(&mut ss);
                (k.clone(), json!({"stored_in_yielded_j": y[0], "stored_at_threshold_j": y[1], "yield_f2_over_2k_j": y[2], "steel_half_f_eps_l_j": y[3], "yielded": y[4], "yieldable": y[5], "set_abs_p50": abs_p50}))
            })
            .collect();
        // Station forces: beams whose rest z spans the station, their force along the heading,
        // spring and damping apart (compression positive).
        let mut stf: Vec<Value> = Vec::new();
        for &zs in stations {
            let (mut fsp, mut fdp, mut cnt) = (0.0f64, 0.0f64, 0);
            let mut by_zone: BTreeMap<String, f64> = BTreeMap::new();
            let mut by_part: BTreeMap<String, f64> = BTreeMap::new();
            for j in 0..nb.min(st.len()) {
                let b = &v0.beams[j];
                let (Some(ra), Some(rb)) = (rest.get(b.a as usize), rest.get(b.b as usize)) else { continue };
                if !((ra.z - zs) * (rb.z - zs) < 0.0) || st[j].broken || b.k == 0.0 {
                    continue;
                }
                let (pa, pb) = (pos[b.a as usize].as_dvec3(), pos[b.b as usize].as_dvec3());
                let d = pb - pa;
                let len = d.length();
                if len < 1e-6 {
                    continue;
                }
                let u = d / len;
                let e = len - f64::from(st[j].rest);
                let kind_ok = matches!(b.kind, engine_softbody::explicit_beams::ExplicitKind::JbeamPlain | engine_softbody::explicit_beams::ExplicitKind::Plain)
                    || (matches!(b.kind, engine_softbody::explicit_beams::ExplicitKind::JbeamSupport | engine_softbody::explicit_beams::ExplicitKind::Support) && e < 0.0)
                    || matches!(b.kind, engine_softbody::explicit_beams::ExplicitKind::JbeamBounded);
                if !kind_ok {
                    continue;
                }
                let dv = (vel[b.b as usize] - vel[b.a as usize]).as_dvec3().dot(u);
                let cos = u.dot(h).abs();
                // Compression positive, the component along the car.
                let sp = -f64::from(b.k) * e * cos;
                let dp = -f64::from(b.c) * dv * cos;
                fsp += sp;
                fdp += dp;
                cnt += 1;
                *by_zone.entry(zone_name(zones[j].section).to_string()).or_default() += sp + dp;
                *by_part.entry(format!("{}|{}", role[j], part[j])).or_default() += sp + dp;
            }
            stf.push(json!({"z": zs, "spring_n": fsp, "damp_n": fdp, "beams": cnt, "by_zone_n": by_zone, "by_role_part_n": by_part}));
        }
        // Crush along the car: each node's displacement along the heading relative to the
        // reference location, binned by its rest z (0.1 m).
        let rx = refs.iter().map(|&i| x.pos[0][i].as_dvec3().dot(h)).sum::<f64>() / refs.len().max(1) as f64;
        let mut bins: BTreeMap<i32, (f64, f64)> = BTreeMap::new();
        for (i, p) in pos.iter().enumerate() {
            let Some(q) = rest.get(i) else { continue };
            let k = ((zhi - q.z) / 0.1).floor() as i32;
            let e = bins.entry(k).or_default();
            e.0 += mass[i];
            // Shortening toward the reference location (positive: closer than at rest).
            e.1 += mass[i] * ((f64::from(q.z) - ref_rest_z) - (p.as_dvec3().dot(h) - rx));
        }
        let l = r.0.ledger.as_ref();
        let led = l.map_or(json!(null), |l| {
            json!({"w_beams": l.w_beams, "beam_dissipation": l.beam_dissipation(), "w_self_contact": l.w_self_contact, "w_contact_normal": l.w_contact_normal, "w_contact_friction": l.w_contact_friction, "w_contact_shift": l.w_contact_shift, "w_ground_vertical": l.w_ground_vertical, "w_ground_horizontal": l.w_ground_horizontal, "w_ground_shift": l.w_ground_shift, "w_air": l.w_air, "w_gravity": l.w_gravity, "w_slides": l.w_slides, "discretisation": l.discretisation, "kinetic": l.kinetic, "elastic": l.elastic, "elastic_start": l.elastic_start, "start": l.start})
        });
        let plast: f64 = plastic.iter().flatten().map(|p| p.work).sum();
        json!({"tag": tag, "t_ms": 1e3 * (f64::from(x.t) - impact), "ke_j": ke, "elastic_by_zone_j": el_zone, "elastic_by_role_j": el_role, "by_role_part": el_rp.iter().map(|(k, q)| (k.clone(), json!({"elastic_j": q[0], "plastic_j": q[1], "beams": q[2]}))).collect::<BTreeMap<_, _>>(),"plastic_by_zone_j": pl_zone, "plastic_by_zone_from_front_j": pl_z, "plastic_by_role_j": pl_role, "plastic_j": plast, "yield_by_zone": yv, "ledger": led, "stations": stf, "crush_profile": bins.iter().map(|(k, (m, s))| json!({"from_front_m": 0.1 * f64::from(*k), "mass_kg": m, "rel_disp_m": s / m})).collect::<Vec<_>>()})
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let flag = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let num = |k: &str, d: f64| flag(k).and_then(|x| x.parse::<f64>().ok()).unwrap_or(d);
    let sets: Vec<(String, String)> = a.windows(2).filter(|w| w[0] == "--set").filter_map(|w| w[1].split_once('=').map(|(k, v)| (k.to_string(), v.to_string()))).collect();
    let id = a.first().ok_or("ID")?;
    let mut s = cr::get(id).ok_or(format!("no scenario {id}"))?;
    if !sets.is_empty() {
        let (f, base) = s.family().ok_or("no family")?;
        let v = f.parse_onto(base, &sets)?;
        s = s.with_values(&v)?;
    }
    let run: usize = flag("--run").and_then(|x| x.parse().ok()).unwrap_or(0);
    let (ys, ds, ballast) = (num("--yield-scale", 1.0), num("--damp-scale", 1.0), num("--ballast", 0.0));
    let templates = engine_softbody_authoring::crash_templates::templates_for(&s)?;
    let mut built = s.build(&templates, Jitter::run(run), Contact::Edge)?;
    let body = built.layout.bodies[0].clone();
    let t = templates.get(&body.design).ok_or("no template")?;
    let rest: Vec<Vec3> = t.desc.nodes.iter().map(|n| Vec3::from(n.position)).collect();
    let names: Vec<String> = t.desc.nodes.iter().map(|n| n.name.clone()).collect();
    {
        let v = &mut built.fleet[0];
        for b in v.beams.iter_mut() {
            if can_yield(b) && ys != 1.0 {
                b.tc *= ys as f32;
                b.tt *= ys as f32;
                b.gate = b.tc.min(b.tt).min(b.strength);
            }
            b.c *= ds as f32;
        }
    }
    let zones = assign_zones(t, &built.fleet[0].beams, &rest);
    if ballast > 0.0 {
        // Spread over the cabin's nodes (a node is cabin when most of its beams are).
        let v = &mut built.fleet[0];
        let mut cab = vec![(0u32, 0u32); v.nodes.len()];
        for (b, z) in v.beams.iter().zip(&zones) {
            for n in [b.a as usize, b.b as usize] {
                cab[n].1 += 1;
                if z.section == Section::Cabin {
                    cab[n].0 += 1;
                }
            }
        }
        let pick: Vec<usize> = (0..v.nodes.len()).filter(|&i| cab[i].1 > 0 && 2 * cab[i].0 > cab[i].1 && rest.get(i).map_or(false, |p| p.y < 0.9)).collect();
        let m: f64 = pick.iter().map(|&i| f64::from(v.nodes[i].mass)).sum();
        for &i in &pick {
            let n = &mut v.nodes[i];
            n.mass *= (1.0 + ballast / m) as f32;
        }
        eprintln!("ballast {ballast} kg on {} cabin floor nodes ({m:.1} kg)", pick.len());
    }
    // Roles from the coarse car, by node name pair.
    let mut role_of: BTreeMap<(String, String), (String, String)> = BTreeMap::new();
    if let Some(f) = flag("--coarse") {
        let c: Value = serde_json::from_str(&std::fs::read_to_string(&f).map_err(|e| format!("{f}: {e}"))?).map_err(|e| e.to_string())?;
        for b in c["beams"].as_array().into_iter().flatten() {
            let (x, y) = (b["a"].as_str().unwrap_or("").to_string(), b["b"].as_str().unwrap_or("").to_string());
            let key = if x < y { (x, y) } else { (y, x) };
            role_of.insert(key, (b["role"].as_str().unwrap_or("?").to_string(), b["part"].as_str().unwrap_or("?").to_string()));
        }
    }
    let nb = built.fleet[0].beams.len();
    let role: Vec<String> = built.fleet[0]
        .beams
        .iter()
        .map(|b| {
            let (x, y) = (names.get(b.a as usize).cloned().unwrap_or_default(), names.get(b.b as usize).cloned().unwrap_or_default());
            let key = if x < y { (x, y) } else { (y, x) };
            role_of.get(&key).map_or_else(|| if role_of.is_empty() { "all".into() } else { "unmatched".into() }, |r| r.0.clone())
        })
        .collect();
    let part: Vec<String> = built.fleet[0]
        .beams
        .iter()
        .map(|b| {
            let (x, y) = (names.get(b.a as usize).cloned().unwrap_or_default(), names.get(b.b as usize).cloned().unwrap_or_default());
            let key = if x < y { (x, y) } else { (y, x) };
            role_of.get(&key).map_or_else(|| "?".into(), |r| r.1.clone())
        })
        .collect();
    // `--stop-gap-front G --stop-gap-rear G` (measurement): the engine's push-only stops engage
    // only after closing G (m): their rest length shortened by G, front (to a body node ahead
    // of the engine node) and rear apart. `--stop-k F` scales their spring.
    let (gf, gr, sk) = (num("--stop-gap-front", 0.0), num("--stop-gap-rear", 0.0), num("--stop-k", 1.0));
    if gf != 0.0 || gr != 0.0 || sk != 1.0 {
        let mut changed = 0;
        for (j, b) in built.fleet[0].beams.iter_mut().enumerate() {
            if role[j] != "stop" || part[j] != "engine" {
                continue;
            }
            let (za, zb) = (rest[b.a as usize].z, rest[b.b as usize].z);
            let (eng, other) = if names[b.a as usize].starts_with("eng") { (za, zb) } else { (zb, za) };
            let g = if other > eng { gf } else { gr } as f32;
            b.rest = (b.rest - g).max(0.01);
            b.rest0 = b.rest;
            b.k *= sk as f32;
            changed += 1;
        }
        eprintln!("engine stops changed: {changed} (gap front {gf} m, rear {gr} m, k x{sk})");
    }
    // `--part-yield PART[:ROLE]=F` (measurement, repeatable): that part's (and role's)
    // yieldable beams' thresholds × F.
    let part_yields: Vec<(String, Option<String>, f32)> = a
        .windows(2)
        .filter(|w| w[0] == "--part-yield")
        .filter_map(|w| {
            let (k, f) = w[1].split_once('=')?;
            let (p, r) = k.split_once(':').map_or((k.to_string(), None), |(p, r)| (p.to_string(), Some(r.to_string())));
            Some((p, r, f.parse().ok()?))
        })
        .collect();
    for (p, rl, f) in &part_yields {
        let mut changed = 0;
        for (j, b) in built.fleet[0].beams.iter_mut().enumerate() {
            if &part[j] == p && rl.as_ref().map_or(true, |r| &role[j] == r) && can_yield(b) {
                b.tc *= f;
                b.tt *= f;
                b.gate = b.tc.min(b.tt).min(b.strength);
                changed += 1;
            }
        }
        eprintln!("part yield {p}:{rl:?} x{f}: {changed} beams");
    }
    let v0 = built.fleet[0].clone();
    let ref_rest_z: f64 = reference_nodes(t).iter().filter_map(|&i| rest.get(i)).map(|p| f64::from(p.z)).sum::<f64>() / reference_nodes(t).len().max(1) as f64;
    let mass: Vec<f64> = v0.nodes.iter().map(|n| f64::from(n.mass)).collect();
    let mtot: f64 = mass.iter().sum();
    let h = body.heading().as_dvec3();
    let refs: Vec<usize> = reference_nodes(t).into_iter().filter(|&i| i < mass.len()).collect();
    let mut r = CpuRunner::new(&built);
    r.0.enable_ledger();
    let n = s.samples(&built.layout) * cr::SAMPLE_STEPS as usize;
    let impact = f64::from(built.layout.impact_s);
    let mut plastic: Vec<Option<Plastic>> = v0.beams.iter().map(|b| can_yield(b).then(|| Plastic::new(b))).collect();
    let mut x = r.sample()?;
    let p_of = |x: &cr::Sample| -> f64 { x.vel[0].iter().zip(&mass).map(|(u, m)| m * u.as_dvec3().dot(h)).sum() };
    let com_of = |x: &cr::Sample| -> f64 { x.pos[0].iter().zip(&mass).map(|(p, m)| m * p.as_dvec3().dot(h)).sum::<f64>() / mtot };
    let ref_v = |x: &cr::Sample| -> f64 { refs.iter().map(|&i| x.vel[0][i].as_dvec3().dot(h)).sum::<f64>() / refs.len().max(1) as f64 };
    let ref_x = |x: &cr::Sample| -> f64 { refs.iter().map(|&i| x.pos[0][i].as_dvec3().dot(h)).sum::<f64>() / refs.len().max(1) as f64 };
    let mut p_prev = p_of(&x);
    let (ke0, com0) = (0.5 * mtot * (p_prev / mtot).powi(2), com_of(&x));
    let mut hist: Vec<Value> = Vec::new();
    let mut t_max: Option<f64> = None;
    let mut snaps: BTreeMap<&str, Value> = BTreeMap::new();
    let mut contact_s: Option<f64> = None;
    let mut ref_x0 = ref_x(&x);
    let mut node0: Vec<f64> = Vec::new();
    // Stations along the car (rest z, forward +Z): every 0.1 m.
    let (zlo, zhi) = rest.iter().fold((f32::MAX, f32::MIN), |(l, hh), p| (l.min(p.z), hh.max(p.z)));
    let stations: Vec<f32> = (0..).map(|i| zhi - 0.05 - 0.1 * i as f32).take_while(|z| *z > zlo).collect();
    let ctx = Ctx { v0: &v0, zones: &zones, role: &role, part: &part, rest: &rest, mass: &mass, stations: &stations, refs: &refs, nb, zhi, ref_rest_z, h, impact };
    for k in 1..=n {
        r.frame(1)?;
        x = r.sample()?;
        x.t = (k as f64 * f64::from(DT)) as f32;
        let p = p_of(&x);
        let f = -(p - p_prev) / f64::from(DT);
        p_prev = p;
        let tt = f64::from(x.t);
        for (j, pl) in plastic.iter_mut().enumerate() {
            if let Some(pl) = pl {
                pl.advance(x.beams[0][j].rest);
            }
        }
        if contact_s.is_none() && f > 20_000.0 {
            contact_s = Some(tt);
            ref_x0 = ref_x(&x);
            node0 = x.pos[0].iter().map(|q| q.as_dvec3().dot(h)).collect();
        }
        let vcom = p / mtot;
        // `FE_AUDIT_TRACK=NODE,NODE` (measurement): every 5 ms each node's shortening against
        // the reference location (m, along the heading, from contact) and its speed (m/s)
        if let (Ok(tr), Some(c0)) = (std::env::var("FE_AUDIT_TRACK"), contact_s) {
            if k % 10 == 0 {
                let rd = ref_x(&x) - ref_x0;
                let row: Vec<String> = tr
                    .split(',')
                    .filter_map(|nm| names.iter().position(|n| n == nm).map(|i| (nm, i)))
                    .map(|(nm, i)| {
                        let d = x.pos[0][i].as_dvec3().dot(h) - node0[i];
                        format!("{nm} {:+.3} {:+.1}", rd - d, x.vel[0][i].as_dvec3().dot(h))
                    })
                    .collect();
                eprintln!("track {:5.1} ms ref {:.3}: {}", 1e3 * (tt - c0), rd, row.join("  "));
            }
        }
        if k % 2 == 0 {
            let l = r.0.ledger.as_ref().unwrap();
            hist.push(json!([1e3 * (tt - impact), f, vcom, ref_v(&x), com_of(&x) - com0, ref_x(&x) - ref_x0, l.kinetic, l.elastic, l.beam_dissipation(), plastic.iter().flatten().map(|p| p.work).sum::<f64>(), l.w_contact_normal + l.w_contact_friction + l.w_contact_shift + l.w_self_contact, l.w_ground_vertical + l.w_ground_horizontal + l.w_ground_shift]));
        }
        if t_max.is_none() && contact_s.is_some() && vcom <= 0.0 {
            t_max = Some(tt);
            snaps.insert("max_crush", snapshot(&ctx, &x, &plastic, &r, "max_crush"));
        }
        for (ms, tag) in [(10.0, "t10"), (20.0, "t20"), (30.0, "t30"), (40.0, "t40"), (50.0, "t50"), (60.0, "t60")] {
            if ((tt - impact) * 1e3 - ms).abs() < 0.25 {
                snaps.insert(tag, snapshot(&ctx, &x, &plastic, &r, tag));
            }
        }
    }
    snaps.insert("end", snapshot(&ctx, &x, &plastic, &r, "end"));
    let out = json!({
        "scenario": id, "run": run, "yield_scale": ys, "damp_scale": ds, "ballast_kg": ballast, "stop_gap_front": gf, "stop_gap_rear": gr, "stop_k": sk, "part_yield": part_yields.iter().map(|(p, r, f)| format!("{p}:{r:?}={f}")).collect::<Vec<_>>(),
        "mass_kg": mtot, "ke0_j": ke0, "impact_s": impact, "contact_ms": contact_s.map(|c| 1e3 * (c - impact)), "t_max_ms": t_max.map(|c| 1e3 * (c - impact)),
        "roles_matched": role.iter().filter(|r| r.as_str() != "unmatched").count(), "beams": nb,
        "hist_cols": ["t_ms", "box_force_n", "v_com", "v_ref", "com_disp", "ref_disp_from_contact", "ke", "elastic", "beam_dissipation", "plastic", "contact_work", "ground_work"],
        "hist": hist, "snapshots": snaps,
    });
    let text = serde_json::to_string(&out).map_err(|e| e.to_string())?;
    match flag("--json") {
        Some(f) => std::fs::write(&f, text).map_err(|e| format!("{f}: {e}"))?,
        None => println!("{text}"),
    }
    Ok(())
}
