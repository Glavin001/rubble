// A smaller glass triangle occupies the middle of a larger door
// triangle. Its center is 0.1 mm outboard from the frame. Glass
// vertices are weighted combinations of the door's three vertices.
use super::*;

#[test]
fn tempered_window_opens_but_frame_stays() {
    use crate::explicit_contact::ExplicitBeamsWorld;
    for reverse in [false, true] {
        for x in [0., 0.4] {
            for damage in [0, 1, 2, 3] {
                let mut w = imported_scene((reverse, true), &[0.0001], false, Some(0.), 0.001);
                let c = usize::from(reverse);
                let b = &mut w.vehicles[c];
                let pane = std::sync::Arc::make_mut(&mut b.laminates[0]);
                let center = [0.25, 0.25, 0.5];
                for s in &mut pane.vertices {
                    for (j, a) in &mut s.weights {
                        a.x = (a.x + center[*j]) * 0.5;
                    }
                }
                // Exact powers of two distinguish equality from >.
                pane.temper(1. / 64.);
                let beam = &mut b.beams[0];
                match damage {
                    1 => beam.rest = beam.rest0 * (1. + 1. / 64.),
                    2 => beam.rest = beam.rest0 * (1. + 2. / 64.),
                    3 => beam.broken = true,
                    _ => (),
                }
                let tip = &mut w.vehicles[1 - c].nodes[0];
                tip.pos.x = x;
                tip.pos.z = 0.0003;
                let mut w2 = ExplicitBeamsWorld::new(w.vehicles);
                w2.continuous = w.continuous;
                w2.step();
                let n = &w2.vehicles[1 - c].nodes[0];
                let hits = &w2.continuous.as_ref().unwrap().laminate_hits;
                if x > 0. {
                    // Outside glass, the steel is still an obstacle.
                    assert!(hits.is_empty());
                    assert!(n.vel.z > 0. && n.pos.z > 0.);
                } else if damage >= 2 {
                    assert!(hits.is_empty());
                    assert_eq!(n.vel.z, -1.);
                    assert!((n.pos.z + 0.0002).abs() < 1e-8);
                } else {
                    let [(_, tap)] = hits.as_slice() else {
                        panic!("miss {damage}");
                    };
                    assert!((tap.time - 0.0002).abs() < 1e-8);
                    assert!((tap.impulse.z - 16. / 11.).abs() < 1e-6);
                    assert!((n.vel.z - 5. / 11.).abs() < 1e-6);
                }
            }
        }
    }
}

// The full-step free drift would finish 2 nm beyond the glass. Rounding
// that position before adding recoil can switch sides. A second drift
// must leave the triangle, including after a coordinate reflection.
#[test]
fn near_endpoint_strike_leaves_once() {
    for side in [1., -1.] {
        let speed = 5.;
        let start = 1.0025f32;
        let free = start as f64 - speed * STEP as f64;
        let height = free + 2e-9;
        let z = side * DVec3::Z;
        let mut w = imported_scene((false, true), &[height * side], false, None, 1.1);
        let tip = &mut w.vehicles[1].nodes[0];
        tip.pos.z = start * side as f32;
        tip.vel.z = (-speed * side) as f32;
        w.step();
        let taps = &w.continuous.as_ref().unwrap().laminate_hits;
        assert_eq!(taps.len(), 1);
        let j = 16. / 11. * speed;
        assert!(taps[0].1.impulse.distance(z * j) < 1e-5);
        // q = free + J*(h - t_hit), unit point mass.
        let expected = (free + j * 2e-9 / speed) as f32;
        assert_eq!(w.vehicles[1].nodes[0].pos.z, side as f32 * expected);
        w.step();
        assert!(w.continuous.as_ref().unwrap().laminate_hits.is_empty());
        assert!((w.vehicles[1].nodes[0].vel.z as f64 - side * (j - speed)).abs() < 1e-5);
    }
}

// Crossing a shared diagonal is still within the opening. A missing
// neighbor, the actual perimeter or a fold of the projected panel
// all invalidate the certificate and keep the coarse frame active.
#[test]
fn swept_aperture_distinguishes_rim_from_diagonal() {
    let mut pane = plane(DVec3::ZERO, false);
    pane.faces = vec![[0, 1, 2], [0, 2, 3]];
    let sweep = |start: f64, end: f64| {
        [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)].map(|(x, y)| {
            (
                DVec3::new(x - start, y, 1.),
                DVec3::new(x - end, y, -1.),
                0.,
            )
        })
    };
    for n in [DVec3::Z, -DVec3::Z] {
        assert!(pane.contains_path(&sweep(-0.5, 0.5), n));
        assert!(pane.contains_path(&sweep(0., 0.5), n));
        assert!(!pane.contains_path(&sweep(-0.5, 1.), n));
        assert!(!pane.contains_path(&sweep(-0.5, 1.1), n));
        let mut fold = sweep(-0.5, 0.5);
        fold[2].1 = fold[0].1;
        assert!(!pane.contains_path(&fold, n));
        let mut bent = sweep(-0.5, 0.5);
        bent[1].2 = 0.6;
        assert!(!pane.contains_path(&bent, n));
    }
    pane.faces.remove(0);
    assert!(!pane.contains_path(&sweep(-0.5, 0.5), DVec3::Z));
}

// Two otherwise identical vehicles may share immutable geometry, but
// cannot share a fracture. Reversing a beam's plastic extension does
// not restore the original pane. Reloading the initial state does.
#[test]
fn reverse_yield_preserves_release_only_in_damaged_clone() {
    use std::sync::Arc;
    let mut w = imported_scene((false, true), &[0.0001], false, Some(0.), 0.01);
    let car = &mut w.vehicles[0];
    Arc::make_mut(&mut car.laminates[0]).temper(1. / 64.);
    let saved = car.clone();
    let r = car.beams[0].rest0;
    car.beams[0].rest = r * (1. + 1. / 64.);
    car.step_rest();
    assert!(Arc::ptr_eq(&car.laminates[0], &saved.laminates[0]));
    car.beams[0].rest = r * (1. - 2. / 64.);
    car.step_rest();
    assert!(car.shattered_tempered_group(&[0]));
    assert!(!car.shattered_tempered_group(&[1]));
    assert!(!saved.shattered_tempered_group(&[0]));
    car.beams[0].rest = r;
    let broken = car.clone();
    car.step_rest();
    assert!(Arc::ptr_eq(&car.laminates[0], &broken.laminates[0]));
    assert!(!car.laminates[0].intact(car));
    w.vehicles[1].nodes[0].pos.z = 0.0003;
    let tip = w.vehicles[1].clone();
    w.step();
    assert!(w.continuous.as_ref().unwrap().laminate_hits.is_empty());
    assert_eq!(w.vehicles[1].nodes[0].vel.z, -1.);
    let mut restored = crate::explicit_contact::ExplicitBeamsWorld::new(vec![saved, tip]);
    restored.continuous = w.continuous;
    restored.step();
    assert_eq!(restored.continuous.as_ref().unwrap().laminate_hits.len(), 1);
    assert!(restored.vehicles[1].nodes[0].vel.z > 0.);
}
