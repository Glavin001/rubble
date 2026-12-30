// A connected tip has the same instantaneous inverse mass as an
// independent particle. The spring transmits force only on later kicks.
use super::*;

#[test]
fn imported_spring_first_strike() {
    use crate::explicit_contact::ExplicitBeamsWorld;
    for reverse in [false, true] {
        for miss in [false, true] {
            let original = imported_scene((reverse, true), &[0.01], false, None, 0.0107);
            let mut bodies = original.vehicles;
            let point = 1 - usize::from(reverse);
            let tip = usize::from(reverse);
            let start = DVec3::new(if miss { 1. } else { 0. }, 0., 0.0102);
            let mut ends = [start, start + 2. * DVec3::Z];
            if reverse {
                ends.reverse();
            }
            let mut spring = fixture(&ends, -DVec3::Z);
            spring.ground = -1000.;
            spring.settings.drag = false;
            spring.surface_contact = true;
            spring.two_body_contact = true;
            spring.finish();
            bodies[point] = spring;
            let mut w = ExplicitBeamsWorld::new(bodies);
            w.continuous = original.continuous;
            w.step();
            let taps = &w.continuous.as_ref().unwrap().laminate_hits;
            let nodes = &w.vehicles[point].nodes;
            assert!((nodes[1 - tip].vel.z + 1.).abs() < 1e-6);
            if miss {
                assert!(taps.is_empty());
                assert!((nodes[tip].vel.z + 1.).abs() < 1e-6);
                continue;
            }
            assert_eq!(taps.len(), 1);
            assert_eq!(taps[0].0, point);
            let tap = taps[0].1;
            assert_eq!(tap.node, tip);
            assert!((tap.time - 0.0002).abs() < 1e-9);
            // 1 kg at each node. Inverse effective mass 1 + 3/8.
            assert!(tap.impulse.distance(DVec3::Z * (16. / 11.)) < 1e-6);
            assert!((nodes[tip].vel.z - 5. / 11.).abs() < 1e-6);
            assert!((nodes[tip].pos.z - (0.01 + 0.0003 * 5. / 11.)).abs() < 1e-7);
            for (n, impulse) in w.vehicles[1 - point].nodes.iter().zip([-4., -4., -8.]) {
                assert!((n.vel.z - impulse / 11.).abs() < 1e-6);
            }
        }
    }
}

// Load a 2 m long spring with 0.5 m compression. During the 0.5 ms kick
// each 1 kg end gets 16000 * 0.5 * 0.0005 = 4 m/s in opposite directions.
// In particular a departing tip at +1 becomes an incoming tip at -3.
// Reflecting this -3 would add J*(1+3)/2 work to the contact ledger.
#[test]
fn imported_spring_reversal() {
    use crate::explicit_contact::ExplicitBeamsWorld;
    for v0 in [1., -1.] {
        for gap in [0.00075, 0.003] {
            let original = imported_scene((false, true), &[0.01], false, None, 0.0107);
            let mut bodies = original.vehicles;
            let start = DVec3::new(0., bodies[0].nodes[2].pos.y as f64 - 1., 0.01 + gap);
            let mut spring = fixture(&[start, start + 2. * DVec3::Z], DVec3::Z * v0);
            spring.ground = -1000.;
            spring.settings.drag = false;
            spring.surface_contact = true;
            spring.two_body_contact = true;
            let beam = &mut spring.beams[0];
            beam.k = 16000.;
            beam.tc = 1e5;
            beam.tt = 1e5;
            beam.gate = 1e5;
            beam.rest = 2.5;
            beam.rest0 = 2.5;
            spring.finish();
            // ExplicitBeams consumes the force held from the previous
            // drift. Seed the equal and opposite compression at start.
            spring.nodes[0].force.z = -8000.;
            spring.nodes[1].force.z = 8000.;
            bodies[1] = spring;
            let mut w = ExplicitBeamsWorld::new(bodies);
            w.continuous = original.continuous;
            w.step();
            let taps = &w.continuous.as_ref().unwrap().laminate_hits;
            let nodes = &w.vehicles[1].nodes;
            assert!((nodes[1].vel.z as f64 - (v0 + 4.)).abs() < 3e-6);
            if gap > 0.0025 {
                assert!(taps.is_empty());
                assert!((nodes[0].vel.z as f64 - (v0 - 4.)).abs() < 3e-6);
                continue;
            }
            // Zero centered work requires v_rel(end) = -v_rel(start).
            // For the reversal, the full drift must leave 0.25 mm clear.
            let j = (4. - 2. * v0) / (1. + 3. / 8.);
            assert_eq!(taps.len(), 1);
            let tap = taps[0].1;
            assert_eq!(tap.node, 0);
            assert!(tap.impulse.distance(DVec3::Z * j) < 5e-6);
            let mut relative_speed = nodes[0].vel.z as f64;
            let mut clearance = nodes[0].pos.z as f64 - 0.01;
            for (support, weight) in w.vehicles[0].nodes.iter().zip([0.25, 0.25, 0.5]) {
                relative_speed -= weight * support.vel.z as f64;
                clearance -= weight * support.pos.z as f64;
                assert!((support.vel.z as f64 + weight * j).abs() < 5e-6);
            }
            assert!((relative_speed + v0).abs() < 5e-6);
            assert!((clearance - (gap - v0 * 0.0005)).abs() < 1e-8);
        }
    }
}

// The point has no spring. A uniform 4 kN load on each 1 kg support
// accelerates the glass by +2 m/s in one step. With the point approaching
// at 1 m/s, closing changes from 1 to 3 m/s. Full post-kick restitution
// would generate centered work of 48/11 J. The passive impulse is 32/11.
#[test]
fn loaded_pane_against_free_point() {
    use crate::explicit_contact::ExplicitBeamsWorld;
    for reverse in [false, true] {
        for gap in [0.00075, 0.002] {
            let original = imported_scene((reverse, true), &[0.01], false, None, 0.0117);
            let mut w = ExplicitBeamsWorld::new(original.vehicles);
            w.continuous = original.continuous;
            let carrier = usize::from(reverse);
            let point = 1 - carrier;
            w.vehicles[point].nodes[0].pos.z = 0.01 + gap;
            for q in &mut w.vehicles[carrier].nodes {
                q.force.z = 4000.;
            }
            w.enable_ledger();
            w.step();
            let taps = &w.continuous.as_ref().unwrap().laminate_hits;
            let q = w.vehicles[point].nodes[0];
            let j = if gap < 0.0015 {
                assert_eq!(taps.len(), 1);
                assert!((taps[0].1.time - 0.00025).abs() < 1e-9);
                assert!((taps[0].1.impulse.z - 32. / 11.).abs() < 1e-6);
                32. / 11.
            } else {
                assert!(taps.is_empty());
                0.
            };
            assert!((q.vel.z - (-1. + j)).abs() < 1e-6);
            let mut sep = q.pos.z - 0.01;
            let mut rel = q.vel.z;
            for (node, w) in w.vehicles[carrier].nodes.iter().zip([0.25, 0.25, 0.5]) {
                assert!((node.vel.z - (2. - w * j)).abs() < 1e-6);
                sep -= w * node.pos.z;
                rel -= w * node.vel.z;
            }
            if j > 0. {
                assert!((rel - 1.).abs() < 1e-6);
                assert!((sep - 0.00025).abs() < 1e-8);
            } else {
                assert!((sep - 0.0005).abs() < 1e-8);
            }
            assert!(w.ledger.as_ref().unwrap().w_continuous.abs() < 1e-6);
        }
    }
}

// A horizontal point strike at 50 m/s. The exact impulse is
// 100 / (1/10 + 3/8) = 4000/19 N s. Independent nearest rounding of
// all four final velocities adds 0.502 mJ. Check actual f32 kinetic
// energy, centered contact work, the recoil on each node, and flight.
#[test]
fn rounded_impulse_is_passive() {
    use crate::explicit_contact::ExplicitBeamsWorld;
    for reverse in [false, true] {
        let original = imported_scene((reverse, true), &[0.], false, None, 0.1);
        let mut bodies = original.vehicles;
        let c = usize::from(reverse);
        let tip = &mut bodies[1 - c].nodes[0];
        // The fixture already holds the previous step's gravity.
        tip.force *= 10.;
        tip.mass = 10.;
        tip.pos.z = 0.0125;
        tip.vel.z = -50.;
        bodies[1 - c].finish();
        let mut w = ExplicitBeamsWorld::new(bodies);
        w.continuous = original.continuous;
        w.enable_ledger();
        w.step();
        let [(_, tap)] = w.continuous.as_ref().unwrap().laminate_hits.as_slice() else {
            panic!("expected one tap")
        };
        let j = 4000. / 19.;
        let eps = f32::EPSILON as f64;
        assert!((tap.time - 0.00025).abs() < 1e-10);
        assert!(
            (tap.impulse.z - j).abs() <= 2. * eps * j,
            "{tap:?} expected {j}"
        );
        let tip = w.vehicles[1 - c].nodes[0];
        let v = tip.vel.z as f64;
        let mut work = 5. * (v * v - 2500.);
        let mut momentum = 10. * (v + 50.);
        let mut clearance = tip.pos.z as f64;
        for (n, r) in w.vehicles[c].nodes.iter().zip([0.25, 0.25, 0.5]) {
            let q = n.vel.z as f64;
            assert!((q + j * r).abs() < 3. * eps * j * r);
            work += 0.5 * q * q;
            momentum += q;
            clearance -= r * n.pos.z as f64;
        }
        assert!(momentum.abs() <= eps * 500.);
        assert!((clearance - 0.0125).abs() < 1e-8);
        // At most two downward f32 neighbors and velocity rounding.
        let allowance = 3. * eps * j * 50.;
        assert!((-allowance..=0.).contains(&work), "{work}");
        assert!((-allowance..=0.).contains(&w.ledger.as_ref().unwrap().w_continuous));
    }
}
