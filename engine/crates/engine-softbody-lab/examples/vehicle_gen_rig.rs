//! Defaults to the stock Vehicle Kit midsize sedan (kit_midsize).
//! Rigs a vehicle design with crash physics (`authoring::rig`, the vehicle
//! rigger): builds the lattice on the design's render model, binds every render vertex
//! (`.rskin`) and writes a BeamNG mod folder (JBeam parts, `.pc`, the `.glb`,
//! the `.rskin`). Then it prints the car's mass, centre of mass and lattice.
//!
//! ```bash
//! cargo run --release -p engine-softbody-lab --example vehicle_gen_rig -- <design> [--params FILE] [--in DIR] [--out DIR] [--lite H]
//! cargo run --release -p engine-softbody-lab --example vehicle_gen_rig -- <design> --defaults   # its parameters as JSON
//! cargo run --release -p engine-softbody-lab --example vehicle_gen_rig -- --list | --list-json
//! ```
//! For kit designs, `--drawing` writes its parts and its drawing (`visual/<design>.glb`) alone, which is
//! all that the crash solver's films need, and `--audit` also saves the source summary and reduction report
//! beside the mod directory for `tools/vehicle-kit/audit.py`. Use a local --out.
//! A Rust-generator design also gets a lighter render (`<design>.lite.glb` and
//! `.lite.rskin`: its body meshed at edge `--lite` metres, default
//! `vg_input::LITE_EDGE`, bound to the same lattice; `--lite 0` for none), which the
//! vehicle lab draws on devices that cannot hold the full art. The physics files
//! are the same either way.
//! A design of the Rust generator (`engine-vehiclegen`: the sedan) is built
//! in memory from its parameters (`--params`, JSON; the designer page's);
//! the others read a Python build's `.glb` and `rig.json` from `--in`,
//! default `engine/tools/vehicle-gen/out/<design>` when it holds a build,
//! else `engine/scenes/vehicles/<design>`. The stock midsize goes to
//! `engine/crates/engine-webgpu/__mods/kit_midsize_new`. Other designs default to
//! `engine/crates/engine-webgpu/__mods/<design>` (gitignored), which the page
//! loads as `crash-lab.html?mod=/__mods/<design>&pc=<design>/<design>.pc&wheels=raycast`.
//! Guide: `engine/docs/generated-vehicles.md`.
use engine_softbody_authoring::authoring::gen2::rig as lattice;
use engine_softbody_authoring::authoring::rig;
use std::path::{Path, PathBuf};

fn pct(v: &mut [f32], q: f32) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f32 * q).round() as usize]
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if list(&a) {
        return Ok(());
    }
    // (the shipped ones, and those that only say what their parts hold)
    let kit: Vec<&str> = engine_vehiclegen::kit::wholes::WHOLES.iter().map(|w| w.name).filter(|n| engine_vehiclegen::kit::wholes::judged(n)).collect();
    let design = a.first().filter(|s| !s.starts_with("--")).cloned().unwrap_or_else(|| "kit_midsize".into());
    if a.iter().any(|x| x == "--defaults") && kit.contains(&design.as_str()) { println!("{{}}"); return Ok(()); } // (no overrides to the committed whole)
    if a.iter().any(|x| x == "--defaults") { println!("{}", engine_vehiclegen::default_params_json(&design)?); return Ok(()); } // (its parameters, for `--params`)
    let opt = |k: &str| {
        a.iter()
            .position(|x| x == k)
            .and_then(|i| a.get(i + 1))
            .cloned()
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let audit = a.iter().any(|x| x == "--audit");
    if audit && (!kit.contains(&design.as_str()) || opt("--out").is_none()) {
        return Err("--audit needs a kit design and an explicit --out directory".into());
    }
    let out: PathBuf = opt("--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let folder = if design == "kit_midsize" { "kit_midsize_new" } else { &design };
            root.join("crates/engine-webgpu/__mods").join(folder)
        });
    let params = opt("--params").map(|p| std::fs::read_to_string(p).expect("--params file"));
    if a.iter().any(|x| x == "--drawing") {
        return drawing(&design, &out);
    }
    if kit.contains(&design.as_str()) {
        return kit_design(&design, params.as_deref().unwrap_or("{}"), &out, audit);
    }
    let input_dir = opt("--in").map(PathBuf::from);
    let t0 = std::time::Instant::now();
    let inp = rig::DesignInput::find(&design, params.as_deref(), input_dir.as_deref())?;
    println!(
        "{design}: {} meshes, {} markers ({})",
        inp.model.parts.len(),
        inp.model.markers.len(),
        match &input_dir {
            Some(d) => d.display().to_string(),
            None if engine_vehiclegen::default_params_json(&design).is_ok() => {
                "the Rust generator, in memory".into()
            }
            None => "a Python build's rig.json".into(),
        }
    );
    let b = engine_softbody_authoring::authoring::gen2::vg_input::build(inp)?;
    let nv: usize = b.skin.meshes.iter().map(|m| m.verts.len()).sum();
    let ne: usize = b
        .skin
        .meshes
        .iter()
        .flat_map(|m| m.verts.iter())
        .map(|v| v.w.len())
        .sum();
    println!(
        "rigged and bound in {:.1} s; skins: {nv} vertices, {ne} entries ({:.1} per vertex)",
        t0.elapsed().as_secs_f32(),
        ne as f32 / nv.max(1) as f32
    );
    let lite_h: f64 = opt("--lite")
        .map(|v| v.parse().expect("--lite: an edge length in metres"))
        .unwrap_or(engine_softbody_authoring::authoring::gen2::vg_input::LITE_EDGE);
    let rust_design =
        input_dir.is_none() && engine_vehiclegen::default_params_json(&design).is_ok();
    let lite = if rust_design && lite_h > 0.0 {
        let t = std::time::Instant::now();
        let l = engine_softbody_authoring::authoring::gen2::vg_input::lite_art(
            &b,
            params.as_deref().unwrap_or(""),
            lite_h,
        )?;
        let lv: usize = l.1.meshes.iter().map(|m| m.verts.len()).sum();
        let le: usize =
            l.1.meshes
                .iter()
                .flat_map(|m| m.verts.iter())
                .map(|v| v.w.len())
                .sum();
        println!(
            "lighter render (body edge {lite_h} m) bound in {:.1} s: {lv} vertices, {le} entries ({:.1} per vertex)",
            t.elapsed().as_secs_f32(),
            le as f32 / lv.max(1) as f32
        );
        if std::env::var("VG_LITE_STATS").is_ok() {
            for (what, sk) in [("art", &b.skin), ("lighter", &l.1)] {
                let mut m: Vec<(usize, usize, &str)> = sk
                    .meshes
                    .iter()
                    .map(|m| {
                        (
                            m.verts.iter().map(|v| v.w.len()).sum(),
                            m.verts.len(),
                            m.name.as_str(),
                        )
                    })
                    .collect();
                m.sort_by(|a, b| b.cmp(a));
                println!(
                    "  {what}: the meshes with the most entries: {}",
                    m.iter()
                        .take(10)
                        .map(|(e, v, n)| format!("{n} {v} v {e} e"))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
            }
        }
        Some(l)
    } else {
        None
    };
    let files = engine_softbody_authoring::authoring::gen2::vg_input::files_with(&b, lite.as_ref());
    let mut bytes = 0usize;
    for (p, data) in &files {
        let path = out.join(p);
        std::fs::create_dir_all(path.parent().unwrap()).map_err(|e| e.to_string())?;
        std::fs::write(&path, data).map_err(|e| e.to_string())?;
        bytes += data.len();
    }
    println!(
        "wrote {} ({} files, {:.1} MB)",
        out.display(),
        files.len(),
        bytes as f32 / 1e6
    );

    let car = &b.rig.car;
    let hub = lattice::hub_extra(car);
    let total: f32 = car.nodes.iter().map(|n| n.mass).sum::<f32>() + hub.values().sum::<f32>();
    let com = car
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| n.p * (n.mass + hub.get(&i).copied().unwrap_or(0.0)))
        .sum::<glam::Vec3>()
        / total;
    let wb = b.input.rig.dims.wheelbase;
    println!(
        "mass {total:.1} kg (kerb {:.0}); centre of mass {:.0} mm behind the front axle ({:.1} % of the wheelbase), {:.0} mm up, {:+.0} mm left",
        b.input.physics.kerb,
        com.y * 1e3,
        100.0 * com.y / wb,
        com.z * 1e3,
        com.x * 1e3
    );
    println!(
        "nodes {} ({} contact-only), beams {}, triangles {}; omega_max*h {:.3}",
        car.nodes.len(),
        car.nodes.iter().filter(|n| n.contact).count(),
        car.beams.len(),
        car.tris.len(),
        car.omega_h
    );
    let rows = car.rows(&hub);
    for part in engine_softbody_authoring::authoring::gen2::build::Part::ALL {
        let ids: Vec<usize> = (0..car.nodes.len())
            .filter(|&i| car.nodes[i].part == part)
            .collect();
        if ids.is_empty() {
            continue;
        }
        let kg: f32 = ids.iter().map(|&i| car.nodes[i].mass).sum();
        let mut m: Vec<f32> = ids.iter().map(|&i| car.nodes[i].mass).collect();
        let mut rw: Vec<f32> = ids.iter().map(|&i| rows[i]).collect();
        println!(
            "  {:<12} {:>4} nodes {:>7.1} kg  node kg p50 {:.2}  row p50/max {:.2}/{:.2}",
            part.name().trim_start_matches("gen2_"),
            ids.len(),
            kg,
            pct(&mut m, 0.5),
            pct(&mut rw, 0.5),
            pct(&mut rw, 1.0)
        );
    }
    // The defined parts: what each asked for and what the step's bound left.
    let rep = engine_softbody_authoring::authoring::gen2::body2::report(car);
    if !rep.is_empty() {
        println!("defined beams: part, beams, rule sum k (N/m), built sum k, built / rule");
        let (mut rule, mut built) = (0.0, 0.0);
        for (name, n, kr, kb) in &rep {
            rule += kr;
            built += kb;
            if (kb / kr - 1.0).abs() > 0.005 || name == "shell" {
                println!("  {name:<20} {n:>4} {kr:>10.3e} {kb:>10.3e} {:.3}", kb / kr);
            }
        }
        println!(
            "  all {} parts: built / rule {:.3} (parts not listed: 1.000)",
            rep.len(),
            built / rule
        );
    }
    lint_written(&design, &files);
    Ok(())
}

/// `--list`: every vehicle (`engine_vehiclegen::vehicles`), one name per line. `--list-json`:
/// the index the web pages read (`__mods/designs.json`: name, title, folder, pc path, kit), in
/// that order: the generated designs, then the vehicle kit's shipped designs (built by
/// `fe_import::kit_car`). True when it listed.
fn list(a: &[String]) -> bool {
    let mut all = engine_vehiclegen::vehicles();
    all.sort_by_key(|v| v.name != "kit_midsize");
    if a.iter().any(|x| x == "--list") {
        for v in &all {
            println!("{}", v.name);
        }
        return true;
    }
    if a.iter().any(|x| x == "--list-json") {
        let rows: Vec<String> = all
            .iter()
            .map(|v| {
                let (n, t, k) = (v.name, v.title, v.kit);
                format!("{{\"name\":\"{n}\",\"title\":\"{t}\",\"folder\":\"{n}_new\",\"pc\":\"{n}/{n}.pc\",\"kit\":{k}}}")
            })
            .collect();
        println!("[{}]", rows.join(","));
        return true;
    }
    false
}

/// A kit design's parts and drawing alone, without reducing it.
fn drawing(design: &str, out: &Path) -> Result<(), String> {
    engine_softbody_authoring::authoring::gen2::fe_summary::write(design, "{}", out)?;
    println!("wrote {}", out.join("visual").display());
    Ok(())
}

/// A vehicle-kit design: built from its committed source into a car (`fe_import::kit_car`),
/// written as a mod folder and linted as the generated designs are.
fn kit_design(design: &str, params: &str, out: &Path, audit: bool) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let work = std::env::temp_dir().join(format!("rubble-kit-{design}-{}", std::process::id()));
    let car = engine_softbody_authoring::authoring::fe_import::kit_car::build_with_report(design, params, &work)
        .and_then(|(car, report)| {
            if audit {
                let dir = out.join("audit");
                std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                std::fs::copy(work.join("summary/model.json"), dir.join("model.json")).map_err(|e| e.to_string())?;
                let data = serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?;
                std::fs::write(dir.join("reduce_report.json"), data).map_err(|e| e.to_string())?;
            }
            Ok(car)
        });
    let _ = std::fs::remove_dir_all(&work);
    let car = car?;
    let mut bytes = 0usize;
    for (p, data) in &car.files {
        let path = out.join(p);
        std::fs::create_dir_all(path.parent().unwrap()).map_err(|e| e.to_string())?;
        std::fs::write(&path, data).map_err(|e| e.to_string())?;
        bytes += data.len();
    }
    println!("{}", car.log);
    println!("wrote {} ({} files, {:.1} MB; pc {}) in {:.1} s", out.display(), car.files.len(), bytes as f32 / 1e6, car.pc, t0.elapsed().as_secs_f32());
    lint_written(design, &car.files);
    Ok(())
}

/// The vehicle lint's rules that need no render skin (the collision skin's topology,
/// rest penetration, energy bombs) on what was just written: a defect shows here, at
/// build time (the full lint runs in CI: tests/generated_vehicle_lint.rs).
fn lint_written(design: &str, files: &[(String, Vec<u8>)]) {
    use engine_softbody_authoring::authoring::lint;
    let refs: Vec<(String, String)> = files
        .iter()
        .filter(|(p, _)| p.ends_with(".jbeam"))
        .map(|(p, b)| (p.clone(), String::from_utf8_lossy(b).into_owned()))
        .collect();
    let pc = files
        .iter()
        .find(|(p, _)| p.ends_with(".pc"))
        .map(|(_, b)| String::from_utf8_lossy(b).into_owned());
    let r: Vec<(&str, &str)> = refs.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    match engine_softbody::jbeam::load_jbeam(&r, pc.as_deref()) {
        Ok(desc) => {
            let mut f = lint::collision_skin(&desc);
            f.push(lint::rest_penetration(&desc));
            f.extend(lint::energy_bombs(&desc));
            let hard = lint::print(&format!("{design}: lint (no render skin)"), &f);
            if hard > 0 {
                println!("\nWARNING: {design} has {hard} hard lint failures (above); CI fails on new ones.");
            }
        }
        Err(e) => println!("lint: could not load what was written: {e}"),
    }
}
