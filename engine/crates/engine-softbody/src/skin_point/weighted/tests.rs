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
