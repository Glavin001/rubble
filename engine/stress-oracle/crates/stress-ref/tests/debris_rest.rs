//! B2 debris control. Two unbonded blocks stack on a fixed footing.
//! The upper block starts at rest on the lower one or drops 0.1 mm onto it.
//! Check both contact forces independently of the solver's contact reports.
#[path = "debris_rest/edge.rs"]
mod edge;
use stress_ref::{
    builders::*,
    math::Vec3,
    scene::{Methods, Support},
    world::World,
};

#[test]
fn loose_stack_transmits_weight_after_impact() {
    for gap in [0., 1e-4] {
        let mut s = new_scene("debris rest", "Two loose concrete cubes on a footing");
        s.sim.methods = Methods::proven();
        s.sim.methods.set("finite_surface_crush", true).unwrap();
        s.sim.gravity_prestress = false;
        let g = -s.gravity[2];
        let side = 0.2_f64;
        let m = oracle_concrete(None);
        let mass = m.density * side.powi(3);
        let weight = mass * g;
        let k = m.youngs_modulus * side / (1. - m.poisson_ratio.powi(2));
        let yield_force = m.compressive_strength * side.powi(2);
        // The available gravitational energy is well below yield, even if
        // both contacts compressed by the yield displacement.
        let yield_travel = yield_force / k;
        assert!(weight * (gap + 3. * yield_travel) < 0.1 * yield_force * yield_travel);

        // Undamped stiffness matrix k [[2,-1],[-1,1]]. Use its slow mode
        // as a clock, not the numerical solver's suggested substep.
        let omega = ((3. - 5_f64.sqrt()) / 2. * k / mass).sqrt();
        let period = std::f64::consts::TAU / omega;
        // Resolve impact work as well as the much slower settling envelope.
        const SAMPLES: usize = 2048;
        s.sim.frame_dt = period / SAMPLES as f64;
        let fall = (2. * gap / g).sqrt();
        let landing = (fall / s.sim.frame_dt).ceil() as usize;

        s.materials.insert("wall".into(), m);
        for (name, z) in [("footing", 0.), ("lower", side), ("upper", 2. * side + gap)] {
            let mut b = chunk(Vec3::Z * z, Vec3::splat(side / 2.), "wall");
            if z == 0. {
                b.support = Support::Fixed;
            }
            s.bodies.push(body(name, vec![b], vec![]));
        }
        let mut w = World::new(&s);
        let mut max_error = 0_f64;
        let mut peak_speed = 0_f64;
        let mut peak_reaction = 0_f64;
        for step in 1..=landing + 20 * SAMPLES {
            w.step_frame();
            // The support also carries the equal-mass footing itself.
            let reaction = w.solver.reaction_world(0, 0).0.z - weight;
            assert!(reaction.is_finite());
            peak_reaction = peak_reaction.max(reaction);
            if step == landing / 2 {
                // No load from the upper block before it lands.
                assert!((reaction / weight - 1.).abs() < 0.001);
                let v = w.snapshot().chunks[2].velocity[2];
                assert!((v + g * w.solver.time).abs() < g * s.sim.frame_dt);
            }
            if step < landing + 18 * SAMPLES {
                continue;
            }
            let state = w.snapshot();
            assert_eq!(state.chunks.len(), 3);
            assert!(state.bonds.is_empty());
            max_error = max_error.max((reaction / (2. * weight) - 1.).abs());
            for (pair, expected) in state.chunks.windows(2).zip([2. * weight, weight]) {
                // The square overlap sections at depth z have area (side-2z)^2.
                // Integrate over depth to infer static force from position.
                let d = side - (pair[1].center[2] - pair[0].center[2]);
                assert!(d > 0. && d < yield_travel);
                let force = k * d * (1. - 2. * d / side + 4. / 3. * (d / side).powi(2));
                max_error = max_error.max((force / expected - 1.).abs());
                let v = Vec3::from_array(pair[1].velocity).norm();
                assert!(v.is_finite());
                peak_speed = peak_speed.max(v);
            }
        }
        let work = w.snapshot().energy.contact_dissipation;
        // Gravity supplies W gap plus (2W)^2/k + W^2/k from settlement.
        // Half the latter remains as elastic energy. The neglected variation
        // in cross section is smaller than 1 ppm at these static pressures.
        let expected_work = weight * gap + 2.5 * weight.powi(2) / k;
        println!("gap {gap} m, peak reaction {peak_reaction} N, contact dissipation {work} J (expected {expected_work} J), final relative force error {max_error}, max speed {peak_speed} m/s");
        // Allow 1% for integrated dissipation across many contact substeps.
        assert!((work - expected_work).abs() < 0.01 * expected_work);
        // Substantial dynamic transfer in the drop, no yielding in either case.
        if gap > 0. {
            assert!(peak_reaction > 4. * weight);
        }
        assert!(peak_reaction < yield_force);
        // For two full periods demand 0.1% force balance and motion
        // below the speed scale of a 0.1% static-deflection oscillation.
        assert!(max_error < 0.001);
        assert!(peak_speed < 0.001 * omega * weight / k);
    }
}

/// A loose block straddling a support edge. In one layout its centre is
/// 75 mm inside the edge, in the other 50 mm beyond it. Reverse both
/// offsets to check the sign of the contact moment.
#[test]
fn a_loose_block_tips_only_beyond_the_support_edge() {
    let mut cases = Vec::new();
    for x in [0.025_f64, -0.025, 0.15, -0.15] {
        let mut s = new_scene("debris edge", "A concrete block on a ledge");
        s.sim.methods = Methods::proven();
        s.sim.methods.set("finite_surface_crush", true).unwrap();
        s.sim.gravity_prestress = false;
        let g = -s.gravity[2];
        let side = 0.2_f64;
        let h = side / 2.;
        let m = oracle_concrete(None);
        let weight = m.density * side.powi(3) * g;
        let k = m.youngs_modulus * side / (1. - m.poisson_ratio.powi(2));
        let d = x.abs() - h;
        let duration = 0.04;
        // Weight moment / inertia about the edge (parallel-axis theorem).
        let alpha = g * d / (side.powi(2) / 6. + d * d + h * h);
        let theta = 0.5 * alpha * duration * duration;
        if d > 0. {
            // Sticking is possible: |a_x| < mu (g + a_z) at release.
            assert!(alpha * h < m.friction * (g - alpha * d));
        }
        s.sim.frame_dt = 1e-5;
        s.materials.insert("wall".into(), m);
        let mut base = chunk(Vec3::ZERO, Vec3::splat(h), "wall");
        base.support = Support::Fixed;
        let top = chunk(Vec3::new(x, 0., side), Vec3::splat(h), "wall");
        s.bodies.push(body("footing", vec![base], vec![]));
        s.bodies.push(body("block", vec![top], vec![]));
        let mut w = World::new(&s);
        let mut samples = Vec::new();
        let interval = duration / 10.;
        let span = (interval / s.sim.frame_dt).round() as usize;
        let mut trace = edge::Trace::new(&w);
        for i in 1..=10 * span {
            w.step_frame();
            if i % 10 == 0 {
                trace.record(&w);
            }
            if i >= 8 * span && i % span == 0 {
                let state = w.snapshot();
                let b = &state.chunks[1];
                let angle = x.signum() * b.rotation[0][2].atan2(b.rotation[2][2]);
                samples.push((angle, b.center));
            }
        }
        let state = w.snapshot();
        let b = &state.chunks[1];
        let angle = samples[2].0;
        let dx = x.signum() * (b.center[0] - x);
        let dz = side - b.center[2];
        println!(
            "x {x}, angle {angle}, dx {dx}, dz {dz}, contact dissipation {} J",
            state.energy.contact_dissipation
        );
        let mut run = serde_json::json!({
            "offsetM":x, "sideM":side, "weightN":weight, "gravityMS2":g, "frames":trace.frames
        });
        if d < 0. {
            // Resultant inside middle third, the whole footprint can bear.
            let width = side - x.abs();
            let e = x.abs() / 2.;
            assert!(e < width / 6.);
            // Linear pressure distribution on a rectangular patch. Its
            // second area moment times stiffness per area resists W e.
            let area_k = k / side.powi(2);
            let tilt = weight * e / (area_k * side * width.powi(3) / 12.);
            let drop = weight / (area_k * side * width) + tilt * e;
            run["equilibriumRad"] = tilt.into();
            for &(a, p) in &samples {
                assert!((a / tilt - 1.).abs() < 0.001);
                assert!(((side - p[2]) / drop - 1.).abs() < 0.001);
            }
            // Bound motion by four static compressions at the centre.
            assert!(h * angle.abs() < 4. * weight / k);
            assert!(dx.abs() < 4. * weight / k);
            assert!(dz > 0. && dz < 4. * weight / k);
        } else {
            // Independent late-time moment balance about the pivot.
            // Allow 2% for finite contact width and the 4 ms difference.
            let p = samples[1].1;
            let lever = x.signum() * p[0] - h;
            let r2 = lever.powi(2) + (p[2] - h).powi(2);
            let expected = g * lever / (side.powi(2) / 6. + r2);
            let observed = (angle - 2. * samples[1].0 + samples[0].0) / interval.powi(2);
            run["releaseAcceleration"] = alpha.into();
            run["accelerationAt36ms"] = observed.into();
            run["rigidPivotAt36ms"] = expected.into();
            println!("angular acceleration {observed} rad/s², rigid pivot {expected} rad/s²");
            assert!((observed / expected - 1.).abs() < 0.02);
            // The rigid-pivot estimate is local. The lever increases by
            // h theta (<5%) and the compliant contact patch also contributes
            // an initial moment as it narrows to the edge. Allow 10%.
            assert!((angle / theta - 1.).abs() < 0.1);
            assert!((dx / (h * theta) - 1.).abs() < 0.1);
            assert!((dz / (d * theta) - 1.).abs() < 0.1);
        }
        cases.push(run);
    }
    edge::write(cases);
}
