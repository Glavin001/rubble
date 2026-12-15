//! A finite-element car's neutral summary (`fe_model.py`'s `model.json`, `nodes.f32`,
//! `tris.u32`) reduced to a coarse car (`authoring::fe_import::reduce`), then fitted,
//! written and linted as `fe_emit` does. Writes `DIR/coarse.json`, `DIR/reduce_report.json`
//! and (unless `--coarse-only`) the vehicle folder `DIR/<name>/...` with `DIR/files.json`.
//!
//! ```bash
//! cargo run --release -p engine-softbody-lab --example fe_convert -- SUMMARY_DIR --out DIR [--nodes 550] [--hints FILE] [--name NAME] [--coarse-only] [--park SECONDS] [--skin-ply] [--visual VISUAL_DIR] [--groups FILE]
//! ```
//! `--visual VISUAL_DIR`: `fe_visual.py`'s output bound to the car's nodes and written with it
//! (`fe_import::bind`; `DIR/bind_report.json`). Without it, `fe_emit DIR/coarse.json --out DIR
//! --visual VISUAL_DIR` does the same afterwards.
//! Then `RUBBLE_LOCAL_MODS=<parent of DIR> crash_ref S11 --set car=local:<DIR's name>/<name>/<name>.pc`.
//! A hard lint failure is a non-zero exit (the folder is written anyway, for study).
//! `--skin-ply` also writes `DIR/skin.ply` (the collision skin, a colour per part) and
//! `DIR/fe_outer.ply` (the FE triangles of the skinned parts and glass), for a look.
//! `--groups FILE` writes which summary parts each group hosts (group name: part names).
//! Guide: `engine/docs/fe-import.md`, "The reduction".

use engine_softbody_authoring::authoring::fe_import::{self, classify::Hints, reduce, summary::Summary};
use engine_softbody_authoring::authoring::lint;
use std::path::{Path, PathBuf};

fn main() {
    if let Err(e) = run() {
        eprintln!("fe_convert: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let input = a
        .first()
        .filter(|x| !x.starts_with("--"))
        .ok_or("usage: fe_convert SUMMARY_DIR --out DIR [--nodes 550] [--hints FILE] [--name NAME] [--coarse-only]")?;
    let out = PathBuf::from(opt("--out").ok_or("--out DIR")?);
    let mut o = reduce::Options::default();
    if let Some(n) = opt("--nodes") {
        o.nodes = n.parse().map_err(|_| format!("--nodes {n}"))?;
    }
    if let Some(h) = opt("--hints") {
        let t = std::fs::read_to_string(&h).map_err(|e| format!("{h}: {e}"))?;
        o.hints = serde_json::from_str::<Hints>(&t).map_err(|e| format!("{h}: {e}"))?;
    }
    o.name = opt("--name");
    let t0 = std::time::Instant::now();
    let s = Summary::load(Path::new(input))?;
    let t_load = t0.elapsed().as_secs_f64();
    let r = reduce::reduce(&s, &o)?;
    let t_red = t0.elapsed().as_secs_f64() - t_load;
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let coarse = r.car.to_json();
    write(&out.join("coarse.json"), coarse.as_bytes())?;
    let mut rep = serde_json::to_value(&r.report).map_err(|e| e.to_string())?;
    println!(
        "{}: {} summary nodes, {} triangles read in {t_load:.1} s; reduced in {t_red:.1} s to {} nodes, {} beams, {} triangles, {} wheels, {:.2} kg",
        input,
        s.nodes.len(),
        s.tris.len(),
        r.car.nodes.len(),
        r.car.beams.len(),
        r.car.triangles.len(),
        r.car.wheels.len(),
        r.car.total_mass()
    );
    for (c, (n, kg)) in &r.report.classes {
        println!("  class {c}: {n} parts, {kg:.1} kg");
    }
    for g in &r.report.groups {
        println!("  group {}: {} nodes, {:.1} kg, node kg p50 {:.2}", g.name, g.nodes, g.kg, g.node_kg_p50);
    }
    let m = &r.report.mass;
    println!(
        "  mass {:.3} kg against {:.3} (nodes {:.2}, wheels {:.2}); CG error {:.1} mm; inertia error {:+.1} / {:+.1} / {:+.1} %",
        m.coarse_kg,
        m.summary_kg,
        m.nodes_kg,
        m.wheels_kg,
        m.cg_error_mm,
        100.0 * m.inertia_error[0],
        100.0 * m.inertia_error[1],
        100.0 * m.inertia_error[2]
    );
    for x in &r.report.rules {
        let p = match x.pass {
            Some(true) => "pass",
            Some(false) => "FAIL",
            None => "-",
        };
        println!("  {} {}: {} (band {}) {p}", x.id, x.quantity, x.value, x.band);
    }
    // the conversion audits (`fe_import::audit`, rulebook 12.ak-12.am): reported, not judged
    let cls = fe_import::classify::classify(&s, &o.hints)?;
    for f in fe_import::audit::run(&s, &cls, &r.car) {
        println!("  audit {}: {}", f.code, f.what);
    }
    if let Some(f) = opt("--groups") {
        // which summary parts each group hosts, its trim included (a fitter writes a twin's
        // lumps from them: a join's side is the group that hosts the part)
        let mut g: serde_json::Map<String, serde_json::Value> = cls.groups.iter().map(|g| (g.name.clone(), serde_json::json!([]))).collect();
        for (p, h) in cls.host.iter().enumerate() {
            if let fe_import::classify::Host::Group(k) = h {
                g[&cls.groups[*k].name].as_array_mut().unwrap().push(s.model.parts[p].name.clone().into());
            }
        }
        write(Path::new(&f), serde_json::to_string_pretty(&g).map_err(|e| e.to_string())?.as_bytes())?;
    }
    let k = &r.report.skin;
    println!(
        "  skin: {}; {} triangles (v1 hull {}), edge p50 {:.3} m; FE outer surface to skin mean {:.3} / p99 {:.3} / max {:.3} m (hull {:.3} / {:.3} / {:.3}); {} nodes left out; failing {:?}",
        k.method, k.triangles, k.hull_triangles, k.edge_p50_m, k.fe_to_skin[0], k.fe_to_skin[1], k.fe_to_skin[2], k.hull_fe_to_skin[0], k.hull_fe_to_skin[1], k.hull_fe_to_skin[2], k.left_out.len(), k.failing
    );
    for p in &k.parts {
        println!(
            "    {:<10} {:<8} skin nodes {:>3} (left out {}), triangles {:>3}, edge p50 {:.3}, holes {}, openings {}, slivers {}, surface {:.2} m2 (stand-ins {:.2}), FE to skin {:.3} / {:.3} / {:.3} m, lost {:.2} m2",
            p.part, p.method, p.skin_nodes, p.nodes_left_out, p.triangles, p.edge_p50_m, p.holes, p.openings, p.slivers, p.surface_m2, p.stand_in_m2, p.fe_to_skin_mean_m, p.fe_to_skin_p99_m, p.fe_to_skin_max_m, p.lost_m2
        );
    }
    if a.iter().any(|x| x == "--skin-ply") {
        skin_ply(&s, &o, &r.car, &out)?;
    }
    if a.iter().any(|x| x == "--coarse-only") {
        write(&out.join("reduce_report.json"), pretty(&rep).as_bytes())?;
        return fe_import::rule_gate::gate(&r.report.rules, &o.hints.waive);
    }
    let visual = opt("--visual").map(|d| fe_import::bind::load_visual(Path::new(&d))).transpose()?;
    let c = fe_import::convert_drawn(&coarse, visual.as_ref().map(|(g, i)| (g, &i[..])), &fe_import::bind::DrawOpts::of(&o.hints))?;
    print!("{}", c.fit.text());
    if let Some(b) = &c.bind {
        print!("{}", b.text());
        write(&out.join("bind_report.json"), pretty(&serde_json::to_value(b).map_err(|e| e.to_string())?).as_bytes())?;
    }
    lint::print(&format!("{}: lint (no render mesh)", c.car.name), &c.gate.findings);
    print!("{}", c.gate.summary(&c.car));
    let hard: Vec<String> = c
        .gate
        .findings
        .iter()
        .filter(|f| f.hard && f.level == lint::Level::Fail)
        .map(|f| format!("{}: {}", f.rule, f.value))
        .collect();
    rep["lint"] = serde_json::json!({ "hard_failures": hard, "omega_h": c.gate.omega_h, "fit_omega_h": c.fit.omega_h });
    write(&out.join("reduce_report.json"), pretty(&rep).as_bytes())?;
    for (p, data) in &c.files {
        write(&out.join(p), data)?;
    }
    println!("wrote {} ({} files); pc {}", out.display(), c.files.len(), fe_import::emit::pc_path(&c.car));
    if let Some(t) = opt("--park") {
        let secs: f64 = t.parse().map_err(|_| format!("--park {t}"))?;
        let (worst, at, broken, low) = park(&c.gate.desc, secs)?;
        println!("parked {secs} s: worst drift {:.2} mm at {at}, {broken} beams broken, lowest point {:.1} mm", worst * 1e3, low * 1e3);
        rep["park"] = serde_json::json!({ "seconds": secs, "worst_drift_m": worst, "at": at, "broken": broken });
        write(&out.join("reduce_report.json"), pretty(&rep).as_bytes())?;
    }
    if c.gate.hard > 0 {
        return Err(format!("{} hard lint failures: {hard:?}", c.gate.hard));
    }
    // every rulebook band rule met or waived by the hints with a reason (`rule_gate`)
    fe_import::rule_gate::gate(&r.report.rules, &o.hints.waive)?;
    Ok(())
}

/// Parked on raycast wheels for `secs` (CPU, as the tests do): the worst drift from the
/// design after a rigid fit (hub nodes left out), where, beams broken, the lowest point.
fn park(desc: &engine_softbody::desc::SoftVehicleDesc, secs: f64) -> Result<(f32, String, usize, f32), String> {
    use engine_softbody_authoring::vehicle_compare::{lowest_point, rigid_fit, settings};
    use glam::Vec3;
    let (mut sim, _) = engine_softbody::explicit_beams::ExplicitBeams::from_desc_jbeam_raycast(desc, Vec3::ZERO, Vec3::ZERO, settings())?;
    sim.surface_contact = true;
    let nd = desc.nodes.len();
    let design: Vec<Vec3> = desc.nodes.iter().map(|n| Vec3::from(n.position)).collect();
    let low = lowest_point(&sim);
    for n in &mut sim.nodes {
        n.pos.y += 0.02 - low;
    }
    for _ in 0..(secs * 2000.0).round() as usize {
        sim.step();
    }
    let now: Vec<Vec3> = (0..nd).map(|i| sim.origin + sim.nodes[i].pos).collect();
    if !now.iter().all(|p| p.is_finite()) {
        return Err("parked: a node is not finite".into());
    }
    let ids: Vec<u32> = (0..nd as u32).filter(|&i| !desc.nodes[i as usize].name.starts_with("hub")).collect();
    let fit = rigid_fit(&design, &now, &ids);
    let mut drift: Vec<(f32, u32)> = ids.iter().map(|&i| ((fit.to_rest(now[i as usize]) - design[i as usize]).length(), i)).collect();
    drift.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    for &(dd, i) in drift.iter().take(std::env::var("FE_DRIFT_ROWS").ok().and_then(|x| x.parse().ok()).unwrap_or(8)) {
        let v = fit.to_rest(now[i as usize]) - design[i as usize];
        println!("  drift {:.1} mm at {} {:?}: {:?}", dd * 1e3, desc.nodes[i as usize].name, design[i as usize], v);
    }
    let (w, at) = drift.first().copied().unwrap_or((0.0, 0));
    Ok((w, desc.nodes[at as usize].name.clone(), sim.beams.iter().filter(|b| b.broken).count(), lowest_point(&sim)))
}

/// `skin.ply` (the coarse car's collision triangles, a colour per part) and `fe_outer.ply`
/// (the FE triangles of the skinned groups' shells and of glass), ASCII.
fn skin_ply(s: &Summary, o: &reduce::Options, car: &fe_import::CoarseCar, out: &Path) -> Result<(), String> {
    use engine_softbody_authoring::authoring::fe_import::{classify, skin_surface};
    let at: std::collections::HashMap<&str, [f64; 3]> = car.nodes.iter().map(|n| (n.name.as_str(), n.pos)).collect();
    let parts: Vec<&str> = car.parts.iter().map(|p| p.name.as_str()).collect();
    let colour = |k: usize| {
        let h = (k as f64 * 0.618034) % 1.0;
        let f = |o: f64| (((h + o) * std::f64::consts::TAU).sin() * 0.5 + 0.5) * 200.0 + 40.0;
        [f(0.0) as u8, f(0.33) as u8, f(0.67) as u8]
    };
    let mut t = String::new();
    let n = car.triangles.len();
    t += &format!("ply\nformat ascii 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {n}\nproperty list uchar int vertex_indices\nend_header\n", 3 * n);
    for tr in &car.triangles {
        let c = colour(parts.iter().position(|p| *p == tr.part).unwrap_or(0));
        for nm in &tr.nodes {
            let p = at[nm.as_str()];
            t += &format!("{} {} {} {} {} {}\n", p[0], p[1], p[2], c[0], c[1], c[2]);
        }
    }
    for k in 0..n {
        t += &format!("3 {} {} {}\n", 3 * k, 3 * k + 1, 3 * k + 2);
    }
    write(&out.join("skin.ply"), t.as_bytes())?;
    let cls = classify::classify(s, &o.hints)?;
    let mut keep: Vec<usize> = cls.groups.iter().filter(|g| skin_surface::skinned(g.kind)).flat_map(|g| g.parts.iter().copied()).collect();
    keep.extend((0..s.model.parts.len()).filter(|&p| s.model.parts[p].is_glass() && s.model.parts[p].excluded.is_none()));
    keep.sort_unstable();
    keep.dedup();
    let tris: Vec<[u32; 3]> = keep.iter().flat_map(|&p| s.part_tris(p).map(|t| s.tris[t])).collect();
    let mut used: Vec<u32> = tris.iter().flatten().copied().collect();
    used.sort_unstable();
    used.dedup();
    let idx: std::collections::HashMap<u32, usize> = used.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let mut b: Vec<u8> = format!("ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nelement face {}\nproperty list uchar int vertex_indices\nend_header\n", used.len(), tris.len()).into_bytes();
    for &i in &used {
        for k in 0..3 {
            b.extend_from_slice(&s.nodes[i as usize][k].to_le_bytes());
        }
    }
    for tr in &tris {
        b.push(3);
        for &i in tr {
            b.extend_from_slice(&(idx[&i] as i32).to_le_bytes());
        }
    }
    write(&out.join("fe_outer.ply"), &b)
}

fn pretty(v: &serde_json::Value) -> String {
    let mut s = serde_json::to_string_pretty(v).unwrap();
    s.push('\n');
    s
}

fn write(p: &Path, b: &[u8]) -> Result<(), String> {
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    std::fs::write(p, b).map_err(|e| format!("{}: {e}", p.display()))
}
