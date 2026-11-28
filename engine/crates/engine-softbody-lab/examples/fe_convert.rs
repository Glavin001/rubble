//! A finite-element car's neutral summary (`fe_model.py`'s `model.json`, `nodes.f32`,
//! `tris.u32`) reduced to a coarse car (`authoring::fe_import::reduce`), then fitted,
//! written and linted as `fe_emit` does. Writes `DIR/coarse.json`, `DIR/reduce_report.json`
//! and (unless `--coarse-only`) the vehicle folder `DIR/<name>/...` with `DIR/files.json`.
//!
//! ```bash
//! cargo run --release -p engine-softbody-lab --example fe_convert -- SUMMARY_DIR --out DIR [--nodes 550] [--hints FILE] [--name NAME] [--coarse-only] [--park SECONDS]
//! ```
//! Then `RUBBLE_LOCAL_MODS=<parent of DIR> crash_ref S11 --set car=local:<DIR's name>/<name>/<name>.pc`.
//! A hard lint failure is a non-zero exit (the folder is written anyway, for study).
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
    if a.iter().any(|x| x == "--coarse-only") {
        write(&out.join("reduce_report.json"), pretty(&rep).as_bytes())?;
        return Ok(());
    }
    let c = fe_import::convert(&coarse)?;
    print!("{}", c.fit.text());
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
