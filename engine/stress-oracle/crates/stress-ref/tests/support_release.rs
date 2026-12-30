//! A load transfer can break an otherwise adequate hanger.
mod common;

use stress_ref::{
    builders,
    scene::{ChunkSelector, EventDesc, ProbeKind, SectionComponent},
};

const WEIGHT: f64 = 2.0 * 9.81; // 100 mm cube at 2000 kg/m³
const CUT: f64 = 0.01;

#[test]
fn support_release_can_overload_a_surviving_joint() {
    let mut runs = Vec::new();
    let mut sudden = Vec::new();
    for (duration, capacity) in [(0.0, 1.25), (0.1, 1.25), (0.0, 1.75)] {
        // Reverse the original compressive benchmark. Withdraw the lower prop,
        // leaving the upper bond in tension. Only the prop is scripted.
        let mut scene = builders::support_loss(duration, "hanger");
        scene.sim.fracture = true;
        scene.metrics.clear();
        scene.benchmark = None;
        scene.events = vec![EventDesc::RemoveChunks {
            time: CUT,
            duration,
            body: "stack".into(),
            chunks: ChunkSelector::Group("lower".into()),
        }];
        let mat = scene.materials.get_mut("rock").unwrap();
        mat.tensile_strength = capacity * WEIGHT / 0.01;
        // Synthetic brittle joint. Separation energy below the stored elastic
        // energy at failure (F²/2k, k = EA/L = 10⁸ N/m).
        mat.fracture_energy.tension = 1e-5;
        scene.probes = vec![
            builders::probe(
                "tension",
                ProbeKind::SectionForce {
                    body: "stack".into(),
                    point: [0.0, 0.0, 0.2],
                    normal: [0.0, 0.0, 1.0],
                    region: None,
                    component: SectionComponent::Normal,
                },
            ),
            builders::probe(
                "drop",
                ProbeKind::ChunkDisplacement {
                    body: "stack".into(),
                    chunk: 1,
                    axis: [0.0, 0.0, -1.0],
                },
            ),
        ];
        let obs = common::run(&scene);
        let t = &obs.probes["tension"];
        let d = &obs.probes["drop"];
        assert_eq!(t.t, d.t);
        assert!(t.t.windows(2).all(|p| p[0] < p[1]));
        assert!(t.v.iter().chain(&d.v).all(|v| v.is_finite()));
        if duration == 0.0 {
            sudden.push(t.clone());
        }
        let stack = &obs.bodies["stack"];
        let load = &stack[1];
        assert!(stack[0].removed && !load.removed && !stack[2].removed);
        let peak = t.range_after(CUT).unwrap().1;
        let end = *t.v.last().unwrap();
        // Remaining spring receives an extra W/2. The damped step response
        // overshoots that increment by exp(-πζ/sqrt(1-ζ²)). A slow ramp
        // transfers W/2 quasi-statically. Allow the original benchmark's 1%.
        let zeta = 0.02_f64;
        let overshoot = (-zeta * std::f64::consts::PI / (1.0 - zeta * zeta).sqrt()).exp();
        let predicted = if duration == 0.0 {
            1.0 + 0.5 * overshoot
        } else {
            1.0
        };
        let fails = predicted > capacity;
        println!(
            "release {duration} s, limit {} N, peak {peak} N, final {end} N, drop {} m",
            capacity * WEIGHT,
            d.v.last().unwrap()
        );
        assert!((t.at(CUT - 0.001).unwrap() / WEIGHT - 0.5).abs() < 1e-6);
        assert_eq!(load.detached, fails);
        assert_eq!(load.fragment != stack[2].fragment, fails);
        if fails {
            // Allow for the sub-ms fracture delay relative to the 290 ms fall.
            assert!(peak <= capacity * WEIGHT);
            assert_eq!(end, 0.0);
            let dt = obs.end_time - CUT;
            assert!((-load.velocity[2] / (9.81 * dt) - 1.0).abs() < 0.01);
            assert!((-load.displacement[2] / (0.5 * 9.81 * dt * dt) - 1.0).abs() < 0.01);
        } else {
            assert!((peak / WEIGHT - predicted).abs() < 0.01);
            assert!((end / WEIGHT - 1.0).abs() < 1e-5);
            assert!((d.v.last().unwrap() * 1e8 / WEIGHT - 1.0).abs() < 1e-5);
        }
        runs.push(serde_json::json!({
            "duration":duration, "capacity":capacity*WEIGHT, "prediction":predicted*WEIGHT,
            "peak":peak, "detached":load.detached, "time":t.t, "force":t.v, "drop":d.v,
        }));
    }
    // Both joints see the same load until the first sample over the weak
    // capacity. Check the complete lead-up so an early scripted break fails.
    let weak = &sudden[0];
    let strong = &sudden[1];
    let cross = strong.v.iter().position(|&f| f > 1.25 * WEIGHT).unwrap();
    assert!(strong.t[cross] > CUT && strong.t[cross] < CUT + 0.0005);
    for i in 0..cross {
        assert!((weak.t[i] - strong.t[i]).abs() < 1e-10);
        assert!((weak.v[i] - strong.v[i]).abs() < 1e-6);
    }
    assert!((weak.t[cross] - strong.t[cross]).abs() < 1e-10);
    assert!(weak.v[cross..].iter().all(|&f| f == 0.0));

    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            std::path::Path::new(&dir).join("release.json"),
            serde_json::to_vec(&runs).unwrap(),
        )
        .unwrap();
    }
}
