//! The passenger cabin in a frontal crash, as a crash lab measures it: the scenario run on the
//! CPU reference one 2 kHz step at a time, every node's position and every beam's rest length,
//! force and plastic work written out for `tools/fe-import/fe_cabin.py` (gauges, intrusion,
//! plastic work by member and time, first yields). Measuring only.
//!
//! `fe_cabin -- ID [--set name=value ...] [--run K] [--coarse coarse.json] --out DIR
//!     [--ballast KG] [--yield-scale F] [--cabin-yield F] [--cabin-stiff] [--doors latched|removed]
//!     [--stops off] [--tension F] [--cabin-tension F]`
//!
//! `DIR/meta.json`: node names, rest positions (the template's frame: forward +Z, up +Y),
//! masses, each node's part (the coarse car's, else its beams' majority zone), every beam's
//! nodes, k, c, thresholds, kind, zone, role and part; the heading; the per-node Σk/m.
//! `DIR/nodes.f32`: every 2 steps (1 ms) t (ms from impact), the wall force (N, the mean over
//! the two steps of −d(Σ m v)/dt along the heading), then every node's world position.
//! `DIR/beams.f32`: every 4 steps (2 ms) t, then per beam its rest length, force (N,
//! compression positive) and plastic work (J).
//!
//! The knobs act on the built car in memory only (measurements, never proposals):
//! `--cabin-yield F` multiplies the thresholds of the cabin zone's yieldable beams;
//! `--cabin-stiff` raises each cabin beam's spring to the explicit budget (Σk/m at either
//! node at most [`CAP`]) with its damping × √ of the factor (the same damping ratio);
//! `--doors latched` makes every beam joining a door to the body unbreakable and unyielding,
//! `--doors removed` breaks them all at the start (the doors ride along unjoined);
//! `--stops off` breaks the engine's stops at the start (the coarse car's role `stop`, part
//! `engine`).
use engine_softbody::crash_reference::metrics::beams::{can_yield, Plastic};
use engine_softbody::crash_reference::metrics::{assign_zones, SECTIONS};
use engine_softbody::crash_reference::{self as cr, Contact, CpuRunner, Jitter, Runner, Section, DT};
use glam::Vec3;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::Write;

/// The explicit 2 kHz budget per node (rulebook S1).
const CAP: f64 = 8.5e6;

fn zone_name(s: Section) -> &'static str {
    SECTIONS.iter().find(|(x, _)| *x == s).map_or("other", |(_, n)| n)
}

/// Per node Σk/m (every unbroken beam with a spring).
fn sum_km(v: &engine_softbody::explicit_beams::ExplicitBeams) -> Vec<f64> {
    let mut s = vec![0.0f64; v.nodes.len()];
    for b in v.beams.iter().filter(|b| !b.broken) {
        for n in [b.a as usize, b.b as usize] {
            if n < s.len() {
                s[n] += f64::from(b.k.abs()) / f64::from(v.nodes[n].mass).max(1e-9);
            }
        }
    }
    s
}

/// The measuring knobs (module doc), applied to the built car; returns the notes and each
/// node's Σk/m before any stiffness change.
fn knobs(a: &[String], v: &mut engine_softbody::explicit_beams::ExplicitBeams, zones: &[engine_softbody::crash_reference::metrics::Zone], role: &[String], part: &[String], rest: &[Vec3], is_door: &dyn Fn(usize) -> bool) -> Result<(Vec<String>, Vec<f64>), String> {
    let flag = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let has = |k: &str| a.iter().any(|x| x == k);
    let num = |k: &str, d: f64| flag(k).and_then(|x| x.parse::<f64>().ok()).unwrap_or(d);
    let nn = v.nodes.len();
    let mut notes: Vec<String> = Vec::new();
    let ys = num("--yield-scale", 1.0) as f32;
    let cy = num("--cabin-yield", 1.0) as f32;
    for (j, b) in v.beams.iter_mut().enumerate() {
        let f = ys * if zones[j].section == Section::Cabin { cy } else { 1.0 };
        if can_yield(b) && f != 1.0 {
            b.tc *= f;
            b.tt *= f;
            b.gate = b.tc.min(b.tt).min(b.strength);
        }
    }
    if ys != 1.0 || cy != 1.0 {
        notes.push(format!("yields x{ys}, cabin yields x{cy}"));
    }
    // `--tension F` / `--cabin-tension F`: the tension threshold alone × F (every yieldable
    // beam / the cabin zone's), compression as built: a section yields in tension at σ_y·A, not
    // at its compressive mean crush force.
    let (tf, ctf) = (num("--tension", 1.0) as f32, num("--cabin-tension", 1.0) as f32);
    if tf != 1.0 || ctf != 1.0 {
        for (j, b) in v.beams.iter_mut().enumerate() {
            let f = tf * if zones[j].section == Section::Cabin { ctf } else { 1.0 };
            if can_yield(b) && f != 1.0 {
                b.tt *= f;
                b.gate = b.tc.min(b.tt).min(b.strength);
            }
        }
        notes.push(format!("tension yields x{tf}, cabin tension x{ctf}"));
    }
    let km0 = sum_km(v);
    if has("--cabin-stiff") {
        let fac: Vec<f64> = km0.iter().map(|s| if *s > 0.0 { (CAP / s).max(1.0) } else { 1.0 }).collect();
        let mut n = 0;
        for (j, b) in v.beams.iter_mut().enumerate() {
            if zones[j].section != Section::Cabin || b.k == 0.0 || b.broken {
                continue;
            }
            let f = fac[b.a as usize].min(fac[b.b as usize]);
            if f > 1.0 {
                b.k *= f as f32;
                b.c *= f.sqrt() as f32;
                n += 1;
            }
        }
        notes.push(format!("cabin stiffness to the budget: {n} beams raised"));
    }
    match flag("--doors").as_deref() {
        Some(m @ ("latched" | "removed")) => {
            let mut n = 0;
            for b in v.beams.iter_mut() {
                let (da, db) = (is_door(b.a as usize), is_door(b.b as usize));
                if da == db {
                    continue;
                }
                if m == "removed" {
                    b.broken = true;
                } else {
                    b.tc = f32::INFINITY;
                    b.tt = f32::INFINITY;
                    b.strength = f32::INFINITY;
                    b.gate = f32::INFINITY;
                }
                n += 1;
            }
            notes.push(format!("doors {m}: {n} beams joining a door to the rest"));
        }
        Some(x) => return Err(format!("--doors {x}: latched or removed")),
        None => {}
    }
    if flag("--stops").as_deref() == Some("off") {
        let mut n = 0;
        for (j, b) in v.beams.iter_mut().enumerate() {
            if role[j] == "stop" && part[j] == "engine" {
                b.broken = true;
                n += 1;
            }
        }
        notes.push(format!("engine stops off: {n}"));
    }
    let ballast = num("--ballast", 0.0);
    if ballast > 0.0 {
        // As fe_crash_audit: over the cabin's floor-level nodes, in proportion to their mass.
        let mut cab = vec![(0u32, 0u32); nn];
        for (b, z) in v.beams.iter().zip(zones) {
            for n in [b.a as usize, b.b as usize] {
                cab[n].1 += 1;
                if z.section == Section::Cabin {
                    cab[n].0 += 1;
                }
            }
        }
        let pick: Vec<usize> = (0..nn).filter(|&i| cab[i].1 > 0 && 2 * cab[i].0 > cab[i].1 && rest.get(i).map_or(false, |p| p.y < 0.9)).collect();
        let m: f64 = pick.iter().map(|&i| f64::from(v.nodes[i].mass)).sum();
        for &i in &pick {
            v.nodes[i].mass *= (1.0 + ballast / m) as f32;
        }
        notes.push(format!("ballast {ballast} kg on {} cabin floor nodes ({m:.1} kg)", pick.len()));
    }
    Ok((notes, km0))
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let flag = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let sets: Vec<(String, String)> = a.windows(2).filter(|w| w[0] == "--set").filter_map(|w| w[1].split_once('=').map(|(k, v)| (k.to_string(), v.to_string()))).collect();
    let id = a.first().ok_or("ID")?;
    let out = flag("--out").ok_or("--out DIR")?;
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let mut s = cr::get(id).ok_or(format!("no scenario {id}"))?;
    if !sets.is_empty() {
        let (f, base) = s.family().ok_or("no family")?;
        let v = f.parse_onto(base, &sets)?;
        s = s.with_values(&v)?;
    }
    let run: usize = flag("--run").and_then(|x| x.parse().ok()).unwrap_or(0);
    let templates = engine_softbody_authoring::crash_templates::templates_for(&s)?;
    let mut built = s.build(&templates, Jitter::run(run), Contact::Edge)?;
    let body = built.layout.bodies[0].clone();
    let t = templates.get(&body.design).ok_or("no template")?;
    let rest: Vec<Vec3> = t.desc.nodes.iter().map(|n| Vec3::from(n.position)).collect();
    let names: Vec<String> = t.desc.nodes.iter().map(|n| n.name.clone()).collect();
    let zones = assign_zones(t, &built.fleet[0].beams, &rest);
    // Roles and parts from the coarse car, by node name pair; node parts by name.
    let mut role_of: BTreeMap<(String, String), (String, String)> = BTreeMap::new();
    let mut node_part: BTreeMap<String, String> = BTreeMap::new();
    if let Some(f) = flag("--coarse") {
        let c: Value = serde_json::from_str(&std::fs::read_to_string(&f).map_err(|e| format!("{f}: {e}"))?).map_err(|e| e.to_string())?;
        for b in c["beams"].as_array().into_iter().flatten() {
            let (x, y) = (b["a"].as_str().unwrap_or("").to_string(), b["b"].as_str().unwrap_or("").to_string());
            let key = if x < y { (x, y) } else { (y, x) };
            role_of.insert(key, (b["role"].as_str().unwrap_or("?").to_string(), b["part"].as_str().unwrap_or("?").to_string()));
        }
        for n in c["nodes"].as_array().into_iter().flatten() {
            node_part.insert(n["name"].as_str().unwrap_or("").to_string(), n["part"].as_str().unwrap_or("").to_string());
        }
    }
    let nn = built.fleet[0].nodes.len();
    let nb = built.fleet[0].beams.len();
    let key_of = |b: &engine_softbody::explicit_beams::Beam| {
        let (x, y) = (names.get(b.a as usize).cloned().unwrap_or_default(), names.get(b.b as usize).cloned().unwrap_or_default());
        if x < y { (x, y) } else { (y, x) }
    };
    let role: Vec<String> = built.fleet[0].beams.iter().map(|b| role_of.get(&key_of(b)).map_or("?".into(), |r| r.0.clone())).collect();
    let part: Vec<String> = built.fleet[0].beams.iter().map(|b| role_of.get(&key_of(b)).map_or("?".into(), |r| r.1.clone())).collect();
    // A node's part: the coarse car's, else the majority zone of its beams.
    let mut zc = vec![BTreeMap::<&str, u32>::new(); nn];
    for (b, z) in built.fleet[0].beams.iter().zip(&zones) {
        for n in [b.a as usize, b.b as usize] {
            if n < nn {
                *zc[n].entry(zone_name(z.section)).or_default() += 1;
            }
        }
    }
    let npart: Vec<String> = (0..nn)
        .map(|i| {
            names.get(i).and_then(|n| node_part.get(n)).cloned().unwrap_or_else(|| zc[i].iter().max_by_key(|(_, c)| **c).map_or("?".into(), |(z, _)| format!("zone:{z}")))
        })
        .collect();
    let is_door = |i: usize| npart[i].starts_with("door") || npart[i] == "zone:door";
    let (notes, km0) = knobs(&a, &mut built.fleet[0], &zones, &role, &part, &rest, &is_door)?;
    for n in &notes {
        eprintln!("{n}");
    }
    let v0 = built.fleet[0].clone();
    let km1 = sum_km(&v0);
    let mass: Vec<f64> = v0.nodes.iter().map(|n| f64::from(n.mass)).collect();
    let mtot: f64 = mass.iter().sum();
    let h = body.heading().as_dvec3();
    let mut r = CpuRunner::new(&built);
    r.0.enable_ledger();
    let n = s.samples(&built.layout) * cr::SAMPLE_STEPS as usize;
    let impact = f64::from(built.layout.impact_s);
    let mut plastic: Vec<Option<Plastic>> = (0..nb).map(|j| can_yield(&v0.beams[j]).then(|| Plastic::of(&v0, j))).collect();
    let kind = |b: &engine_softbody::explicit_beams::Beam| format!("{:?}", b.kind);
    let meta = json!({
        "scenario": id, "run": run, "notes": notes, "mass_kg": mtot, "heading": [h.x, h.y, h.z], "impact_s": impact, "dt": DT,
        "nodes": (0..nn).map(|i| json!({"name": names.get(i).cloned().unwrap_or_default(), "rest": rest.get(i).map(|p| [p.x, p.y, p.z]), "mass": mass[i], "part": npart[i], "km0": km0[i], "km": km1[i]})).collect::<Vec<_>>(),
        "beams": (0..nb).map(|j| { let b = &v0.beams[j]; json!({"a": b.a, "b": b.b, "k": b.k, "c": b.c, "tc": if b.tc.is_finite() { Some(b.tc) } else { None }, "tt": if b.tt.is_finite() { Some(b.tt) } else { None }, "strength": if b.strength.is_finite() { Some(b.strength) } else { None }, "rest0": b.rest0, "kind": kind(b), "ty": format!("{:?}", b.ty), "zone": zone_name(zones[j].section), "role": role[j], "part": part[j], "yieldable": can_yield(b), "broken0": b.broken}) }).collect::<Vec<_>>(),
        "steps": n, "node_every": 2, "beam_every": 4,
    });
    std::fs::write(format!("{out}/meta.json"), serde_json::to_string(&meta).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let mut fnodes = std::io::BufWriter::new(std::fs::File::create(format!("{out}/nodes.f32")).map_err(|e| e.to_string())?);
    let mut fbeams = std::io::BufWriter::new(std::fs::File::create(format!("{out}/beams.f32")).map_err(|e| e.to_string())?);
    let put = |w: &mut std::io::BufWriter<std::fs::File>, x: f32| w.write_all(&x.to_le_bytes()).map_err(|e| e.to_string());
    let p_of = |v: &[engine_softbody::explicit_beams::Node]| -> f64 { v.iter().map(|q| f64::from(q.mass) * q.vel.as_dvec3().dot(h)).sum() };
    let mut p_prev = p_of(&r.0.vehicles[0].nodes);
    let mut fsum = 0.0;
    for k in 1..=n {
        r.frame(1)?;
        let veh = &r.0.vehicles[0];
        let p = p_of(&veh.nodes);
        fsum += -(p - p_prev) / f64::from(DT);
        p_prev = p;
        for (j, pl) in plastic.iter_mut().enumerate() {
            if let Some(pl) = pl {
                pl.advance(veh.beams[j].rest);
            }
        }
        let tms = 1e3 * (k as f64 * f64::from(DT) - impact);
        if k % 2 == 0 {
            put(&mut fnodes, tms as f32)?;
            put(&mut fnodes, (fsum / 2.0) as f32)?;
            fsum = 0.0;
            for q in veh.positions() {
                for c in [q.x, q.y, q.z] {
                    put(&mut fnodes, c)?;
                }
            }
        }
        if k % 4 == 0 {
            put(&mut fbeams, tms as f32)?;
            for (j, b) in veh.beams.iter().enumerate().take(nb) {
                put(&mut fbeams, b.rest)?;
                put(&mut fbeams, if b.broken { f32::NAN } else { b.force })?;
                put(&mut fbeams, plastic[j].as_ref().map_or(0.0, |p| p.work) as f32)?;
            }
        }
    }
    let l = r.0.ledger.as_ref();
    let led = l.map_or(json!(null), |l| json!({"w_beams": l.w_beams, "beam_dissipation": l.beam_dissipation(), "w_self_contact": l.w_self_contact, "kinetic": l.kinetic, "elastic": l.elastic, "start": l.start, "discretisation": l.discretisation}));
    std::fs::write(format!("{out}/ledger.json"), led.to_string()).map_err(|e| e.to_string())?;
    eprintln!("fe_cabin {id}: {n} steps, {nn} nodes, {nb} beams, {mtot:.0} kg -> {out}");
    Ok(())
}
