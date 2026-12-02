//! The converted finite-element cars (`tools/fe-import`, `docs/handoff/fe-import.md`) on
//! the GPU against the CPU reference, bit for bit: each car into a wall at 56 km/h (400 ms)
//! and landing one side first (0.3 s), with surface contact, the three wall-contact switches
//! (`explicit_shift`, `explicit_guard`) and the anti-roll bar's series rule
//! (`explicit_bar`) on, the wide passes with bit-exact results.
//!
//! The cars are derived from the FE models and are not in the repository: the test reads
//! them from `RUBBLE_FE_CARS` (the acceptance run's folder, one `<model>/car` each, as
//! `tools/fe-import/fleet_accept.py` writes them) and skips without it.
//!
//!   RUBBLE_FE_CARS=$PWD/out/fe-import/y1 cargo test --release -p engine-webgpu --test fe_converted_gpu -- --nocapture

use engine_softbody::explicit_beams::{ExplicitBeams, StaticBox};
use engine_webgpu::{default_device, ExplicitBeamsGpu};
use glam::Vec3;

/// The converted cars under `RUBBLE_FE_CARS`: (model, its description).
fn cars() -> Vec<(String, engine_softbody::desc::SoftVehicleDesc)> {
    let Ok(root) = std::env::var("RUBBLE_FE_CARS") else {
        eprintln!("skipped: set RUBBLE_FE_CARS to the converted cars' folder");
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut models: Vec<_> = std::fs::read_dir(&root).expect("RUBBLE_FE_CARS").flatten().map(|e| e.path()).filter(|p| p.join("car/files.json").exists()).collect();
    models.sort();
    // `RUBBLE_FE_ONLY=camry`: that model alone.
    let only = std::env::var("RUBBLE_FE_ONLY").ok();
    models.retain(|m| only.as_deref().is_none_or(|o| m.file_name().is_some_and(|n| n == o)));
    for m in models {
        let base = m.join("car");
        let list: Vec<String> = serde_json::from_slice(&std::fs::read(base.join("files.json")).unwrap()).unwrap();
        let text = |f: &String| (f.clone(), String::from_utf8_lossy(&std::fs::read(base.join(f)).unwrap()).into_owned());
        let txt: Vec<(String, String)> = list.iter().filter(|f| f.ends_with(".jbeam")).map(text).collect();
        let pc = list.iter().find(|f| f.ends_with(".pc")).map(|f| text(f).1);
        let refs: Vec<(&str, &str)> = txt.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        let d = engine_softbody::jbeam::load_jbeam(&refs, pc.as_deref()).expect("load the converted car");
        out.push((m.file_name().unwrap().to_string_lossy().into_owned(), d));
    }
    out
}

/// The car with its lowest node `up` above the ground at `v`, every switch on.
fn spawn(d: &engine_softbody::desc::SoftVehicleDesc, up: f32, v: Vec3) -> ExplicitBeams {
    let low = d.nodes.iter().map(|n| n.position[1]).fold(f32::MAX, f32::min);
    let settings = engine_softbody_authoring::vehicle_compare::settings();
    let (mut s, _) = ExplicitBeams::from_desc_jbeam_raycast(d, Vec3::new(0.0, up - low, 0.0), v, settings).expect("spawn");
    s.surface_contact = true;
    (s.weighted_split, s.static_guard, s.budgeted_shift, s.series_bar) = (true, true, true, true);
    s
}

/// `frames` frames of `per` steps, the GPU beside the CPU: the frames at whose end every
/// node's position and velocity were the same bits, the first that was not, and the
/// largest distance (m).
fn beside(mut cpu: ExplicitBeams, frames: u32, per: u32) -> Option<(u32, Option<u32>, f32)> {
    let (_, device, queue) = default_device().ok()?;
    let mut gpu = ExplicitBeamsGpu::with_settings(&device, &queue, std::slice::from_ref(&cpu), None, None, true);
    gpu.set_vehicle_contact(false);
    // `RUBBLE_FE_WIDE=0`: one frame kernel a vehicle (the path a World with rigid bodies
    // takes), to measure it; the wide passes otherwise.
    if std::env::var("RUBBLE_FE_WIDE").as_deref() == Ok("0") {
        gpu.set_wide(false);
    } else {
        assert!(gpu.set_wide(true), "the wide passes");
    }
    let bits = |a: &[Vec3], b: &[Vec3]| a.iter().zip(b).all(|(x, y)| x.to_array().map(f32::to_bits) == y.to_array().map(f32::to_bits));
    let (mut same, mut first, mut apart) = (0, None, 0.0f32);
    for f in 0..frames {
        gpu.frame(per);
        gpu.wait();
        (0..per).for_each(|_| cpu.step());
        let (gp, gv) = (gpu.positions().remove(0), gpu.velocities().remove(0));
        let (cp, cv): (Vec<Vec3>, Vec<Vec3>) = (cpu.positions(), cpu.nodes.iter().map(|n| n.vel).collect());
        if bits(&gp, &cp) && bits(&gv, &cv) {
            same += 1;
        } else if first.is_none() {
            first = Some(f);
        }
        apart = gp.iter().zip(&cp).map(|(a, b)| (*a - *b).length()).fold(apart, f32::max);
    }
    Some((same, first, apart))
}

#[test]
fn converted_cars_match_the_cpu_into_a_wall_and_through_a_landing() {
    let mut failed = Vec::new();
    for (model, d) in cars() {
        // 400 ms from 5 cm off the wall at 56 km/h: the crush and the rebound.
        let mut crash = spawn(&d, 0.02, Vec3::Z * (56.0 / 3.6));
        let front = crash.positions().iter().map(|p| p.z).fold(f32::MIN, f32::max);
        crash.boxes.push(StaticBox::centered(Vec3::new(0.0, 1.0, front + 0.05 + 1.0), Vec3::new(3.0, 2.0, 1.0)));
        crash.finish();
        let (nodes, beams) = (crash.nodes.len(), crash.beams.len());
        // 0.3 s from 0.25 m up, rolling at 1 rad/s: its bars with no, one and both wheels down.
        let mut landing = spawn(&d, 0.25, Vec3::ZERO);
        landing.finish();
        for n in &mut landing.nodes {
            n.vel.y += n.pos.x;
        }
        let mut cpu = crash.clone();
        (0..800).for_each(|_| cpu.step());
        let (broken, bent) = cpu.damage();
        for (what, car, frames) in [("into the wall", crash, 400), ("landing", landing, 300)] {
            let Some((same, first, apart)) = beside(car, frames, 2) else {
                eprintln!("skipped: no GPU adapter");
                return;
            };
            eprintln!(
                "{model} ({nodes} nodes, {beams} beams) {what}: {same} of {frames} frames of two steps bit for bit with the CPU{}; at most {:.3e} mm apart{}",
                first.map_or(String::new(), |f| format!(", the first that is not: {f}")),
                apart * 1e3,
                if what == "into the wall" { format!("; the CPU's crash broke {broken} beams and bent {bent}") } else { String::new() }
            );
            if same != frames {
                failed.push(format!("{model} {what}"));
            }
        }
    }
    assert!(failed.is_empty(), "not bit for bit with the CPU: {failed:?}");
}
