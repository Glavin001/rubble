//! Isolate CPU response modes from one verified Vehicle Lab pair launch.
//! From engine/ with NumPy, set PY to an absolute interpreter path.
//! KIT_CORNER_RIG="$PWD/out/mirror-dev/skin2" KIT_PAIR_TRACE="$PWD/out/ccfix/review/head25/head.nodes.json" \
//! cargo test --profile fast -p engine-softbody-authoring --test kit_pair_contact -- --ignored --nocapture
//! Set DAT_RESPONSE=vel on a separate run to compare the CPU's velocity response.
//!
//! KIT_HUB_AXLES=1 exercises the same wheel-plane option as Vehicle Lab.
//! Initial positions, velocities and driver commands only. CPU comparison
//! settings, raycast wheels and continuous contact run forward independently.
//! Centre-of-mass distance includes fragments. A growing distance can reflect
//! debris or rebound. Use pair_drive.py for the WebGPU powered withdrawal verdict.
mod kit_corner_fixture;
use engine_softbody::{
    explicit_beams::{ExplicitBeams, STEP},
    explicit_contact::{Dat, ExplicitBeamsWorld},
    explicit_drive::DriveInput,
};
use engine_softbody_authoring::vehicle_compare::settings;
use glam::Vec3;
use serde_json::{json, Value};
use std::{env, fs, path::Path, process::Command};

fn recording() -> Value {
    let path = env::var_os("KIT_PAIR_TRACE").expect("set KIT_PAIR_TRACE");
    // The validator matches the full rig digest, scene, steps and phase order.
    // A recorded failure (status 1 with a report) is useful input here.
    let check = Command::new(env::var_os("PY").unwrap_or_else(|| "python3".into()))
        .arg("-I")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/vehicle-kit/pair_drive.py"))
        .arg(env::var_os("KIT_CORNER_RIG").expect("set KIT_CORNER_RIG"))
        .arg(&path)
        .arg("--json")
        .output()
        .unwrap();
    let report: Value = serde_json::from_slice(&check.stdout).unwrap_or_else(|_| {
        panic!(
            "pair_drive.py failed: {}",
            String::from_utf8_lossy(&check.stderr)
        )
    });
    assert!(matches!(check.status.code(), Some(0 | 1)));
    let trace: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    assert_eq!(report["rigDigest"], trace["rigDigest"]);
    println!("{}  {}", trace["rigDigest"], trace["query"]);
    trace
}

fn desc(files: &[(String, Vec<u8>)]) -> engine_softbody::desc::SoftVehicleDesc {
    let text = |ext: &str| {
        files
            .iter()
            .filter(|(p, _)| p.ends_with(ext))
            .map(|(p, b)| (p.as_str(), std::str::from_utf8(b).unwrap()))
            .collect::<Vec<_>>()
    };
    engine_softbody::jbeam::load_jbeam(&text(".jbeam"), Some(text(".pc")[0].1)).unwrap()
}

fn spawn(cars: &[Value], desc: &engine_softbody::desc::SoftVehicleDesc) -> ExplicitBeamsWorld {
    let mut world = ExplicitBeamsWorld::new(
        cars.iter()
            .map(|car| {
                let (mut s, _) = ExplicitBeams::from_desc_jbeam_raycast(
                    desc,
                    Vec3::ZERO,
                    Vec3::ZERO,
                    settings(),
                )
                .unwrap();
                let words: Vec<f32> = serde_json::from_value(car["n"].clone()).unwrap();
                assert_eq!(words.len(), 12 * s.nodes.len() + 4);
                let origin = Vec3::from_slice(&words[words.len() - 4..]);
                for (node, data) in s.nodes.iter_mut().zip(words.chunks_exact(12)) {
                    node.pos = origin + Vec3::from_slice(data);
                    node.vel = Vec3::from_slice(&data[4..]);
                }
                if env::var("KIT_HUB_AXLES").as_deref() == Ok("1") {
                    s.drive.as_mut().expect("raycast drive").config.hub_axles = true;
                }
                s.surface_contact = true;
                s.edge_contact = true;
                s
            })
            .collect(),
    );
    let mut dat = Dat::new(0.08, 0.85);
    dat.measure_energy = true;
    world.continuous = Some(dat);
    world
}

fn report(world: &ExplicitBeamsWorld, peak: usize, phase: &Value) {
    let dat = world.continuous.as_ref().unwrap();
    let c = &dat.total;
    let centre = |s: &ExplicitBeams| {
        s.origin
            + s.nodes.iter().map(|n| n.pos * n.mass).sum::<Vec3>()
                / s.nodes.iter().map(|n| n.mass).sum::<f32>()
    };
    let drives: Vec<_> = world
        .vehicles
        .iter()
        .map(|s| {
            let d = s.drive.as_ref().unwrap();
            let load = d.wheels.iter().map(|w| w.load).sum::<f32>();
            let wheel_axis_error: Vec<_> = d
                .wheels
                .iter()
                .zip(&d.config.wheels)
                .map(|(state, cfg)| {
                    // This zero-steering replay checks the final drive record against
                    // the current line between hub samples. The drive ran one tick
                    // earlier. The two may also differ by the static alignment.
                    let axis = s.nodes[cfg.node1 as usize].pos - s.nodes[cfg.node2 as usize].pos;
                    assert!(axis.is_finite() && state.axle.is_normalized());
                    axis.normalize_or_zero()
                        .dot(state.axle)
                        .abs()
                        .min(1.)
                        .acos()
                        .to_degrees()
                })
                .collect();
            json!({"throttle": d.smoothed[0], "forward_mps": d.speed, "load_n": load,
                   "hub_axles": d.config.hub_axles, "wheel_axis_error_deg": wheel_axis_error})
        })
        .collect();
    println!(
        "{}",
        json!({"end_phase":phase, "velocity_mode":dat.velocity, "steps":c.steps,
        "centre_distance_m":(centre(&world.vehicles[0])-centre(&world.vehicles[1])).length(),
        "drive":drives, "peak_sampled_crossings":peak, "unresolved":c.ccd.unresolved,
        "initial_ke_j":c.ke_start, "impulse_work_j":c.contact_work, "mechanical_change_j":c.contact_de,
        "kinetic_change_j":c.spec_ke})
    );
}

#[test]
#[ignore = "requires a matched pair recording and kit export"]
fn compare_pair_response() {
    let trace = recording();
    let frames = trace["data"].as_array().unwrap();
    let mut world = spawn(
        frames[0]["cars"].as_array().unwrap(),
        &desc(&kit_corner_fixture::files()),
    );
    let dt = STEP * engine_softbody::STEP_DIV as f32;
    let mut peak = 0;
    let mut steps = 0;
    for (i, frame) in frames.iter().enumerate().skip(1) {
        for (k, s) in world.vehicles.iter_mut().enumerate() {
            let car = &frame["cars"][k];
            s.set_drive_input(DriveInput {
                forward: car["forward"].as_f64().unwrap() as f32,
                brake: car["brake"].as_f64().unwrap() as f32,
                ..Default::default()
            });
        }
        // Vehicle Lab sample i stores the control used since sample i-1.
        let end = (frame["t"].as_f64().unwrap() / f64::from(dt)).round() as usize;
        while steps < end {
            world.step();
            steps += 1;
        }
        peak = peak.max(world.mesh_crossings());
        if i + 1 == frames.len() || frames[i + 1]["phase"] != frame["phase"] {
            report(&world, peak, &frame["phase"]);
        }
    }
    assert!(world
        .vehicles
        .iter()
        .flat_map(|v| &v.nodes)
        .all(|n| n.pos.is_finite() && n.vel.is_finite()));
    assert_eq!(world.continuous.unwrap().total.steps as usize, steps);
}

// Keep CPU evidence distinct from the recorded GPU states. Reuse only the
// verified launch and driver commands, including when changing the rig.
#[path = "kit_pair_contact/setback.rs"]
mod setback;

#[path = "kit_pair_contact/hub_drive.rs"]
mod hub_drive;
