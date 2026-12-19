//! Isolate metal springback from contact losses. Two free masses approach through a
//! crush member. No wall, contact, damper, or prescribed motion. Their common fall
//! cancels in the axial equation. Evaluate the first unloading only.
use super::{beam, law, spawn, Plastic, Vec3, MIN_REST_FLOOR};

#[test]
fn springback_returns_only_the_stored_energy_and_keeps_momentum() {
    // k = 1 MN/m, P = 10 kN, Q = 4 kN, 30 mm drop, 100 mm plastic stroke.
    // Specify the turning point (permanent shortening s, force F), then launch
    // with exactly Wp(s) + F²/2k in the closing mode. Wp is the trapezoid
    // under the drop plus the rectangle on the plateau. Past densification
    // all additional energy goes into the spring and comes back on unloading.
    for (phase, set_mm, force_kn, work_j) in [
        ("elastic", 0.0, 5.0, 0.0),
        ("softening", 15.0, 7.0, 127.5),
        ("plateau", 60.0, 4.0, 330.0),
        ("densified", 100.0, 20.0, 490.0),
    ] {
        let stored = 0.5 * force_kn * force_kn;
        let incident = work_j + stored;
        // Both mass pairs have the same reduced mass (100 kg). Translating the
        // slow and fast assemblies must not change the energy available to crush.
        for (a, b, drift) in [(200.0, 200.0, 0.0), (125.0, 500.0, 8.0)] {
            let relative = (2.0_f64 * incident / 100.0).sqrt() as f32;
            let member = beam(
                0,
                1,
                1e6,
                0.0,
                10e3,
                0.2,
                Some(law(4e3, 0.03, MIN_REST_FLOOR, 0.0)),
            );
            let mut s = spawn(&[(Vec3::ZERO, a), (0.5 * Vec3::Z, b)], vec![member]);
            s.nodes[0].vel.z = drift + relative * b / (a + b);
            s.nodes[1].vel.z = drift - relative * a / (a + b);
            let mut plastic = Plastic::of(&s, 0);
            let mut max_mm = 0.0_f64;
            let mut returned = None;
            for _ in 0..400 {
                s.step();
                plastic.advance(s.beams[0].rest);
                let (u, v) = (s.nodes[0].vel.z, s.nodes[1].vel.z);
                let dp = a * (u - drift) + b * (v - drift);
                assert!(
                    dp.abs() < 0.01,
                    "{phase}: axial momentum changed by {dp} N s"
                );
                let length = s.nodes[1].pos.z - s.nodes[0].pos.z;
                max_mm = max_mm.max(1000.0 * f64::from(0.5 - length));
                if v > u && length >= s.beams[0].rest {
                    returned = Some(50.0 * f64::from(v - u).powi(2));
                    break;
                }
            }
            let returned = returned.expect("no unload to the new rest length");
            let residual_mm = 1000.0 * f64::from(0.5 - s.beams[0].rest);
            println!("{phase} ({a}/{b} kg) {incident:.2} J in, {:.2} J plastic, {returned:.2} J returned, {max_mm:.3} mm peak, {residual_mm:.3} mm set", plastic.work);
            // The explicit samples bracket the zero-force crossing at 2 kHz.
            assert!(
                (returned - stored).abs() < 0.01 * stored,
                "{phase}: returned {returned} J"
            );
            assert!(
                (plastic.work - work_j).abs() < 0.001 * incident,
                "{phase}: plastic {} J",
                plastic.work
            );
            assert!(
                (max_mm - set_mm - force_kn).abs() < 0.1,
                "{phase}: peak {max_mm} mm"
            );
            assert!(
                (residual_mm - set_mm).abs() < 0.1,
                "{phase}: set {residual_mm} mm"
            );
        }
    }
}
