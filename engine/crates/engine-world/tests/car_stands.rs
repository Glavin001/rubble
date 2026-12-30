//! A car of 50 pieces and 115 joints on wide ground, alone, in the real `World` step: standing,
//! and sliding at 15 m/s with its wheels locked. Nothing hits it, so nothing of it may break.
//!
//! It lost 114 of them within a second, of two causes: the load path's sweeps swung a new load
//! past what it settles to (the wheels' joints to 1.09 of their strength, 0.57 at rest: two
//! broke), and a wheel now and then touched the ground at the ground's far rim, 200 m off
//! (`engine-oracles/tests/convex_slang_cpu.rs` has that one alone; it broke the rest). The
//! control puts the first back (`STRESS_LOAD_PATH_MOMENTUM=constant`).
#![cfg(feature = "stress")]

use rubble::*;
use stress_ref::wrecking::{Aim, Structure, BALLS};

/// The most a joint may carry of its strength in the first moments, standing: what it settles
/// to and a quarter more. (Set before the run, as in stress-ref `load_path.rs`'s test.)
const SWING: f32 = 1.25;

/// The car for a second: the joints broken, and the most a joint carried after each step.
fn alone(speed: f32) -> (usize, Vec<f32>) {
    let still = stress_ref::vehicles::Placement { at: [0.0; 3], heading: 0.0 };
    let aim = Aim { target: [0.0; 3], direction: [1.0, 0.0, 0.0] };
    let base = Structure { key: "car", title: "car", chunks: Vec::new(), bonds: Vec::new(), aim, ball: BALLS[0], charges: Vec::new() };
    let pack = stress_ref::vehicles::compose("car", "car", base, Vec::new(), &[(stress_ref::vehicles::car("car"), still, None)]).to_pack();
    let desc = DestructibleAssetDesc::from_pack(&serde_json::to_vec(&pack).unwrap()).unwrap();
    let solver = desc.solver_for(StrengthModel::LoadPath).expect("a stress source");
    let def = WorldDef { capacity: stress_rubble::default_capacity(), gravity: [0.0, -9.81, 0.0], solver, enable_sleep: false, contacts: ContactStorage::Canonical, ..WorldDef::default() };
    let mut w = World::new(GpuContext::Default, &def).unwrap();
    w.set_stress_view(true);
    let ground = w.create_body(&BodyDef { position: [0.0, -0.5, 0.0], ..BodyDef::default() }).unwrap();
    w.create_box_shape(ground, &ShapeDef::default(), [200.0, 0.5, 200.0]).unwrap();
    let asset = w.create_destructible_asset(&desc).unwrap();
    let car = w
        .create_destructible(&DestructibleDef {
            model: StrengthModel::LoadPath,
            fracture: FractureOptions { impact_response: Some(ImpactResponse { pulse: ImpactPulse::Window, scale_pct: 100 }), ..FractureOptions::default() },
            asleep: false,
            ..DestructibleDef::new(asset)
        })
        .unwrap();
    if speed != 0.0 {
        let body = w.destructible_chunk_body(car, 0).unwrap();
        w.body_set_linear_velocity(body, [speed, 0.0, 0.0]).unwrap();
    }
    let (mut broken, mut load) = (0, Vec::new());
    for k in 0..60 {
        for e in &w.step_sync().unwrap().destruction_events {
            if let DestructionEvent::BondsBroken { bonds, .. } = e {
                broken += bonds.len();
            }
        }
        let runs = w.stress_runs();
        assert!(runs.len() == 1 && runs[0].profile == "load_path" && runs[0].in_step && runs[0].error == 0, "step {k}: {runs:?}");
        load.push(w.destructible_chunk_stress(car).unwrap().unwrap().iter().flatten().copied().fold(0.0, f32::max));
    }
    (broken, load)
}

#[test]
fn a_car_alone_keeps_its_joints() {
    let peak = |l: &[f32]| l.iter().copied().fold(0.0, f32::max);
    let (broken, load) = alone(0.0);
    let rest = load[59];
    println!("standing: {broken} joints broken, load {rest:.3} at rest, {:.3} at most", peak(&load));
    assert_eq!(broken, 0, "a standing car");
    assert!(peak(&load) <= SWING * rest, "it carries {} on the way to {rest}", peak(&load));
    assert!(load[15..].iter().all(|l| (l - rest).abs() <= 0.05 * rest), "settled in a quarter of a second: {load:?}");

    let (broken, load) = alone(15.0);
    println!("sliding at 15 m/s: {broken} joints broken, load {:.3} at most", peak(&load));
    assert_eq!(broken, 0, "a sliding car");

    std::env::set_var("STRESS_LOAD_PATH_MOMENTUM", "constant");
    let (broken, load) = alone(0.0);
    println!("standing, the recurrence: {broken} joints broken, load {:.3} at most", peak(&load));
    assert!(broken > 0, "the control: the constant recurrence breaks a standing car");
}
