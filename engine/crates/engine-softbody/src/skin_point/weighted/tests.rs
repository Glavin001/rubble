use super::*;

fn plane(offset: DVec3, reverse: bool) -> WeightedContact {
    // p interpolates each of the three corners; u and v are the two edges.
    let vertices = (0..3)
        .map(|i| {
            let weights = (0..3)
                .map(|j| {
                    (
                        j,
                        DVec3::new((i == j) as u8 as f64, [-1., 1., 0.][j], [-1., 0., 1.][j]),
                    )
                })
                .collect();
            WeightedVertex::new(weights, offset).unwrap()
        })
        .collect();
    WeightedContact::new(
        vertices,
        vec![if reverse { [1, 0, 2] } else { [0, 1, 2] }],
        vec![0],
    )
    .unwrap()
}

#[test]
fn rotating_offset_crosses_twice_between_clear_endpoints() {
    // Frame x=(1,0,t), y=(0,1,0). Offset by one along the unit
    // normal. The plane crosses (0,1/4,z+0.4t) at sqrt(1+t²)=z+0.4t.
    // Both endpoint samples miss it. A chord through the two vertex
    // poses also misses it. Moving the point down to z=.90 misses for real.
    for reverse in [false, true] {
        let pane = plane(DVec3::Z, reverse);
        for z in [0.90, 0.99] {
            let x = [DVec3::ZERO, DVec3::X, DVec3::Y].map(|p| p - DVec3::new(0., 0.25, z));
            let v = [DVec3::ZERO, DVec3::Z, DVec3::ZERO].map(|q| q - 0.4 * DVec3::Z);
            let result = pane.first(&x, &v, 0., 1.);
            if z < 0.91 {
                assert!(result.is_none());
                continue;
            }
            let t = (0.4 * z - (z * z - 0.84).sqrt()) / 0.84;
            let hit = result.unwrap();
            assert!((hit.time - t).abs() < 1e-13);
            assert!(hit.normal.distance(DVec3::new(t, 0., -1.).normalize()) < 1e-13);
            assert!(hit.bary.iter().all(|&w| w > 0.));
        }
    }
}

#[test]
fn eccentric_load_preserves_force_couple_and_work() {
    let x = [DVec3::ZERO, DVec3::X, DVec3::Y];
    let f = DVec3::new(3., 5., -7.);
    for z in [-0.25, 0., 0.25] {
        let offset = DVec3::new(0.12, -0.17, z);
        let pane = plane(offset, false);
        let vertex = &pane.vertices[0];
        let mut row = [DVec3::ZERO; 3];
        vertex.scatter(vertex.basis(&x), f, &mut row);
        let torque = x
            .into_iter()
            .zip(row)
            .map(|(p, r)| p.cross(r))
            .sum::<DVec3>();
        assert!(row.into_iter().sum::<DVec3>().distance(f) < 1e-14);
        assert!(torque.distance(offset.cross(f)) < 1e-14);
        // Lift the x edge. At zero tilt, rotation about -Y takes the
        // offset point at speed (−z,0,x). Stretch alone does no work.
        assert!((row[1].z - f.dot(DVec3::new(-z, 0., offset.x))).abs() < 1e-14);
        assert_eq!(row[1].x, 0.);
    }
}

#[test]
fn finite_face_and_first_arrival() {
    let mut pane = plane(DVec3::ZERO, false);
    pane.vertices.extend(plane(DVec3::Z, false).vertices);
    pane.faces.push([3, 4, 5]);
    for px in [0.25, 0.8] {
        let x = [DVec3::ZERO, DVec3::X, DVec3::Y].map(|p| p - DVec3::new(px, 0.25, 2.));
        let v = [3. * DVec3::Z; 3];
        let hit = pane.first(&x, &v, 0., 1.);
        if px == 0.25 {
            let hit = hit.unwrap();
            assert_eq!(hit.face, 1);
            assert!((hit.time - 1. / 3.).abs() < 1e-14);
        } else {
            assert!(hit.is_none());
        }
        assert!(pane.first(&x, &[-v[0]; 3], 0., 1.).is_none());
    }
}

// Exercise the actual drift adapter with physical nodes and a live beam.
// Only the collision surface is offset. No carrier triangle can answer
// for the flexbody if the solver misses it.
fn fixture(x: &[DVec3], v: DVec3) -> ExplicitBeams {
    use crate::explicit_beams::{Beam, ExplicitKind, ExplicitType, Node};
    let mut car = ExplicitBeams::empty(Default::default());
    car.nodes = x
        .iter()
        .map(|p| Node {
            mass: 1.,
            pos: p.as_vec3(),
            vel: v.as_vec3(),
            force: Vec3::ZERO,
            flags: NODE_CONTACTER,
            friction: 0.,
        })
        .collect();
    if x.len() > 1 {
        car.beams.push(Beam::new(
            0,
            1,
            ExplicitKind::Plain,
            ExplicitType::Deformable,
            1000.,
            0.,
            2.,
            100.,
            1e5,
            0.,
        ));
    }
    car.finish();
    car
}

#[test]
fn shared_recoil() {
    let h = f64::from(STEP);
    for reverse in [false, true] {
        for delayed in [false, true] {
            for weak in [false, true] {
                if delayed && weak {
                    continue;
                }
                // Put the three supports 1/8 m behind the contact plane.
                // The normal reaction is collinear with this offset.
                let offset = 0.125 * DVec3::Z;
                let a = fixture(
                    &[
                        DVec3::new(-1., -1., 0.),
                        DVec3::new(1., -1., 0.),
                        DVec3::Y * if delayed { 2. } else { 1. },
                    ]
                    .map(|p| p - offset),
                    DVec3::ZERO,
                );
                let speed = if delayed {
                    2.
                } else if weak {
                    0.125
                } else {
                    1.
                };
                let tip = |x, z, v: f64| fixture(&[DVec3::new(x, 0., z)], -v * DVec3::Z);
                let mut bodies = vec![
                    a,
                    tip(if delayed { 0. } else { -0.25 }, h / 4., 1.),
                    tip(0.25, if delayed { 1.25 * h } else { speed * h / 4. }, speed),
                ];
                let (l, r) = if reverse {
                    bodies.swap(1, 2);
                    (2, 1)
                } else {
                    (1, 2)
                };
                let x: Vec<Vec<Vec3>> = bodies
                    .iter()
                    .map(|b| b.nodes.iter().map(|n| n.pos).collect())
                    .collect();
                let mut v: Vec<Vec<Vec3>> = bodies
                    .iter()
                    .map(|b| b.nodes.iter().map(|n| n.vel).collect())
                    .collect();
                let free = v.clone();
                let mut end = x.clone();
                for i in [l, r] {
                    end[i][0] += v[i][0] * STEP;
                }
                let mut pane = plane(offset, reverse);
                pane.respond(&bodies, &x, &mut end, &mut v);
                // Simultaneous inverse masses are 45/32 diagonal and
                // 11/32 shared. The weak tip unloads with no attraction.
                // A prior central strike instead gives all supports
                // -1/2 m/s. The next tip closes at 3/2 m/s at t=3h/4.
                let (j, k, wl, wr) = if delayed {
                    (
                        1.5,
                        288. / 131.,
                        [1. / 3.; 3],
                        [5. / 24., 11. / 24., 8. / 24.],
                    )
                } else {
                    let (j, k) = if weak {
                        (64. / 45., 0.)
                    } else {
                        (8. / 7., 8. / 7.)
                    };
                    (
                        j,
                        k,
                        [3. / 8., 1. / 8., 4. / 8.],
                        [1. / 8., 3. / 8., 4. / 8.],
                    )
                };
                let drift = if delayed { 0.25 } else { 0.75 };
                assert_eq!(pane.impacts().len(), if weak { 1 } else { 2 });
                for (point, amount, fraction) in [(l, j, 0.25), (r, k, 1. - drift)] {
                    let event = pane.impacts().iter().find(|(b, _)| *b == point);
                    if amount == 0. {
                        assert!(event.is_none());
                    } else {
                        let (_, tap) = event.unwrap();
                        assert!((tap.time - fraction * h).abs() < 3e-11);
                        assert!(tap.impulse.distance(amount * DVec3::Z) < 1e-12);
                    }
                }
                let mut energy = 0f64;
                for body in 0..3 {
                    for i in 0..x[body].len() {
                        let (left, right) = if body == 0 {
                            (-wl[i], -wr[i])
                        } else if body == l {
                            (1., 0.)
                        } else {
                            (0., 1.)
                        };
                        let dv = left * j + right * k;
                        let expected = free[body][i].as_dvec3() + dv * DVec3::Z;
                        let p = x[body][i].as_dvec3()
                            + h * (free[body][i].as_dvec3()
                                + (0.75 * left * j + drift * right * k) * DVec3::Z);
                        assert!(
                            v[body][i].as_dvec3().distance(expected) < 2e-7,
                            "{delayed} {weak} {reverse} {body}:{i} {:?} {expected:?} {:?}",
                            v[body][i],
                            pane.impacts()
                        );
                        assert!(end[body][i].as_dvec3().distance(p) < 1e-8);
                        energy += 0.5
                            * (v[body][i].as_dvec3().length_squared()
                                - free[body][i].as_dvec3().length_squared());
                    }
                }
                assert!(energy.abs() < 4e-7);

                // The elastic drift has no external forces. At half speed
                // two steps must trace the same path, even when the second
                // impact moves into a different step. Reuse the adapter to
                // check that no contact leaks into the next drift.
                let mut pos = x;
                let mut slow = free;
                for b in [l, r] {
                    slow[b][0] *= 0.5;
                }
                for step in 0..2 {
                    let mut next = pos.clone();
                    for (xs, vs) in next.iter_mut().zip(&slow) {
                        for (p, u) in xs.iter_mut().zip(vs) {
                            *p += STEP * *u;
                        }
                    }
                    pane.respond(&bodies, &pos, &mut next, &mut slow);
                    let count = if delayed {
                        1
                    } else if step == 0 {
                        if weak {
                            1
                        } else {
                            2
                        }
                    } else {
                        0
                    };
                    assert_eq!(pane.impacts().len(), count);
                    pos = next;
                }
                for b in 0..3 {
                    for i in 0..pos[b].len() {
                        assert!(pos[b][i].distance(end[b][i]) < 4e-8);
                        assert!((2. * slow[b][i]).distance(v[b][i]) < 2e-7);
                    }
                }
            }
        }
    }
}

// Free point against a unit-mass support at each corner. The material
// coordinate is (1/4,1/4,1/2), hence J=2/(1+1/16+1/16+1/4)=16/11 N s.
// Translate through the same plane under gravity in either insertion order.
fn imported_scene(
    (reverse, paint): (bool, bool),
    heights: &[f64],
    broken: bool,
    frame: Option<f32>,
    start: f64,
) -> crate::explicit_contact::ExplicitBeamsWorld {
    use crate::explicit_beams::Triangle;
    use crate::explicit_contact::{Dat, ExplicitBeamsWorld};
    let mut car = fixture(
        &[DVec3::new(-1., -1., 0.), DVec3::new(1., -1., 0.), DVec3::Y],
        DVec3::ZERO,
    );
    car.laminates = heights
        .iter()
        .map(|&z| std::sync::Arc::new(plane(DVec3::Z * z, reverse)))
        .collect();
    car.beams[0].broken = broken;
    if let Some(offset) = frame {
        car.contact_offset = vec![offset; 3];
        car.triangles.push(Triangle {
            nodes: [0, 1, 2],
            wait: 0,
            idle: 0,
        });
    }
    let point = fixture(&[DVec3::Z * start], -DVec3::Z);
    let mut bodies = vec![car, point];
    if reverse {
        bodies.reverse();
    }
    for b in &mut bodies {
        // The prediction assumes no drag between launch and impact.
        b.settings.drag = false;
        b.surface_contact = true;
        b.two_body_contact = true;
        b.ground = -1000.;
        b.vehicle_contact_range = Some(0.0005);
        b.finish();
    }
    let mut w = ExplicitBeamsWorld::new(bodies);
    let mut d = Dat::new(0.08, 0.85);
    d.velocity = true;
    d.paint = paint;
    d.surface_impacts = true;
    d.velocity_restitution = 1.;
    w.continuous = Some(d);
    w.step();
    w
}

#[test]
fn imported_earliest_and_release() {
    for (reverse, paint) in [(false, false), (false, true), (true, false), (true, true)] {
        let car = usize::from(reverse);
        let point = 1 - car;
        let mut depths = [0.0099, 0.0100];
        if reverse {
            depths.reverse()
        }
        let mut w = imported_scene((reverse, paint), &depths, false, None, 0.0102);
        let hits = &w.continuous.as_ref().unwrap().laminate_hits;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, point);
        assert!((hits[0].1.time - 0.0002).abs() < 1e-9);
        assert!((w.vehicles[point].nodes[0].vel.z - 5. / 11.).abs() < 1e-6);
        for (n, expected) in w.vehicles[car].nodes.iter().zip([-4., -4., -8.]) {
            assert!((n.vel.z - expected / 11.).abs() < 1e-6);
        }
        w.step();
        assert!(w.continuous.as_ref().unwrap().laminate_hits.is_empty());
        let free = imported_scene((reverse, paint), &depths, true, None, 0.0102);
        assert!(free.continuous.as_ref().unwrap().laminate_hits.is_empty());
        assert_eq!(free.vehicles[point].nodes[0].vel.z, -1.);
    }
}

#[test]
fn imported_nearer_frame_wins() {
    // The unconstrained path crosses the frame at 0.1 ms then the pane
    // at 0.3 ms. The frame must intercept it before the pane can respond.
    for (reverse, paint) in [(false, false), (false, true), (true, false), (true, true)] {
        let point = usize::from(!reverse);
        let bare = imported_scene((reverse, paint), &[], false, Some(0.), 0.0001);
        let w = imported_scene((reverse, paint), &[-0.0002], false, Some(0.), 0.0001);
        assert!(bare.vehicles[point].nodes[0].vel.z > 0.);
        assert!(w.continuous.as_ref().unwrap().laminate_hits.is_empty());
        for (a, b) in bare.vehicles.iter().zip(&w.vehicles) {
            for (p, q) in a.nodes.iter().zip(&b.nodes) {
                assert_eq!((p.pos, p.vel), (q.pos, q.vel));
            }
        }
    }
}

#[test]
fn imported_nearer_pane_wins() {
    // Both free-flight sweeps cross. Testing the entire unconstrained step
    // against the frame first would bury the pane behind its own supports.
    for (reverse, paint) in [(false, false), (false, true), (true, false), (true, true)] {
        let point = usize::from(!reverse);
        let w = imported_scene((reverse, paint), &[0.0002], false, Some(0.), 0.0003);
        let hits = &w.continuous.as_ref().unwrap().laminate_hits;
        assert_eq!(hits.len(), 1);
        assert!((hits[0].1.time - 0.0001).abs() < 1e-9);
        assert!((w.vehicles[point].nodes[0].vel.z - 5. / 11.).abs() < 1e-6);
        assert!(w.vehicles[point].nodes[0].pos.z > 0.0002);
        // Moving only the frame's paint must not move the material
        // bindings with it. The same pane still wins at 0.1 ms.
        let shifted = imported_scene((reverse, paint), &[0.0002], false, Some(0.0001), 0.0003);
        let first = &shifted.continuous.as_ref().unwrap().laminate_hits;
        assert_eq!(first.len(), 1);
        assert!((first[0].1.time - 0.0001).abs() < 1e-9);
        assert!((shifted.vehicles[point].nodes[0].vel.z - 5. / 11.).abs() < 1e-6);
        // Move the frame through the pane. The bare nodes still sit
        // behind the pane, but the physical surface now shields it.
        let shield = imported_scene((reverse, paint), &[0.0002], false, Some(0.00025), 0.0003);
        assert!(shield.continuous.as_ref().unwrap().laminate_hits.is_empty());
        assert!(shield.vehicles[point].nodes[0].vel.z > 0.);
    }
}

#[test]
fn coplanar_sliding_is_not_a_strike() {
    let x = [DVec3::ZERO, DVec3::X, DVec3::Y].map(|p| p - DVec3::new(0.25, 0.25, 0.));
    for reverse in [false, true] {
        let pane = plane(DVec3::ZERO, reverse);
        assert!(pane.first(&x, &[DVec3::X; 3], 0., 0.1).is_none());
    }
}

#[test]
fn imported_approach_still_clear_after_one_step() {
    // The point is well inside the candidate search radius. At 1 m/s
    // the first drift covers 0.5 of the 0.6 mm gap. Only the next
    // drift can transfer momentum. Compare every state to free flight.
    for (reverse, paint) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut w = imported_scene((reverse, paint), &[0.001], false, Some(0.), 0.0016);
        let bare = imported_scene((reverse, paint), &[], false, Some(0.), 0.0016);
        assert!(w.continuous.as_ref().unwrap().laminate_hits.is_empty());
        for (a, b) in bare.vehicles.iter().zip(&w.vehicles) {
            for (p, q) in a.nodes.iter().zip(&b.nodes) {
                assert_eq!((p.pos, p.vel), (q.pos, q.vel));
            }
        }
        let point = usize::from(!reverse);
        assert_eq!(w.vehicles[point].nodes[0].vel.z, -1.);
        w.step();
        let hits = &w.continuous.as_ref().unwrap().laminate_hits;
        assert_eq!(hits.len(), 1);
        assert!((hits[0].1.time - 0.0001).abs() < 1e-9);
        assert!((w.vehicles[point].nodes[0].vel.z - 5. / 11.).abs() < 1e-6);
    }
}

// A separate spring never enters the pane's support or the probe path.
// Its presence must not send the free point straight through the glass.
#[test]
fn imported_probe_with_separate_spring() {
    use crate::explicit_contact::ExplicitBeamsWorld;
    for reverse in [false, true] {
        let mut original = imported_scene((reverse, true), &[0.01], false, None, 0.0107);
        let mut bodies = original.vehicles.clone();
        let mut spring = fixture(&[4. * DVec3::X, 6. * DVec3::X], -DVec3::Z);
        spring.ground = -1000.;
        spring.settings.drag = false;
        spring.surface_contact = true;
        spring.two_body_contact = true;
        spring.finish();
        bodies.insert(1, spring);
        let mut mixed = ExplicitBeamsWorld::new(bodies);
        mixed.continuous = original.continuous.clone();
        mixed.step();
        original.step();
        let taps = &mixed.continuous.as_ref().unwrap().laminate_hits;
        assert_eq!(taps.len(), 1);
        assert_eq!(taps[0].0, if reverse { 0 } else { 2 });
        assert!((taps[0].1.time - 0.0002).abs() < 1e-9);
        for (k, other) in [0, 2].into_iter().enumerate() {
            assert_eq!(mixed.vehicles[other].nodes, original.vehicles[k].nodes);
        }
        assert_eq!(mixed.vehicles[1].nodes[0].vel.z, -1.);
    }
}

#[path = "spring.rs"]
mod spring;

#[path = "window.rs"]
mod window;
