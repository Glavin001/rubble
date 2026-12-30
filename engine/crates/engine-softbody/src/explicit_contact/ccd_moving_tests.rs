use super::*;
use crate::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, Node, Triangle};

// A unit XY triangle turns its +Z offset towards a free YZ plate.
// A -X impulse J on the point at z=1/4 gives a -Y moment J/4.
// The two unit masses on the X edge take -J/4 and +J/4 in Z.
// The plate receives +J/3 per corner. Place the plate so J=1/4
// just reaches contact, by direct rotation of the resulting edge.
#[test]
fn turning_point_loads_free_face() {
    let h = 0.0005_f32;
    // The fourth trial has the same forward drift but the opposite
    // incoming half-step. An impulse would add centred work.
    for (rate, prior, hit) in [
        (8., 8., true),
        (-8., -8., false),
        (2., 2., false),
        (8., -8., false),
    ] {
        for reverse in [false, true] {
            let j = 0.25;
            let dx = 1. + h * j;
            let dz = h * (8. - 0.5 * j);
            let gap = 0.25 * dz / dx.hypot(dz) - h * j * (1. + 1. / 3.);
            let center = Vec3::new(gap, 0., 0.25);
            let x = vec![
                vec![Vec3::ZERO, Vec3::X, Vec3::Y],
                vec![
                    center - Vec3::Y - Vec3::Z,
                    center + Vec3::Y - Vec3::Z,
                    center + 2. * Vec3::Z,
                ],
            ];
            let mut cars = vec![ExplicitBeams::empty(ExplicitBeamsSettings::default()); 2];
            let mut free = vec![vec![Vec3::ZERO; 3]; 2];
            free[0][1].z = -rate;
            let mut pre = free.clone();
            pre[0][1].z = -prior;
            let mut end = x.clone();
            for (i, c) in cars.iter_mut().enumerate() {
                for k in 0..3 {
                    end[i][k] += h * free[i][k];
                    c.nodes.push(Node {
                        pos: end[i][k],
                        vel: free[i][k],
                        mass: 1.,
                        force: Vec3::ZERO,
                        flags: 0,
                        friction: 0.,
                    });
                }
                c.triangles.push(Triangle {
                    nodes: [0, 1, 2],
                    wait: 0,
                    idle: 0,
                });
            }
            cars[0].contact_offset = vec![0.25, 0., 0.];
            let mut off = vec![vec![Vec3::ZERO; 3]; 2];
            off[0][0].z = 0.25;
            let mut warm = Warm {
                vf: free.clone(),
                moving_start: x.clone(),
                ..Default::default()
            };
            warm.moving_start[0][0] += off[0][0];
            let mut v = free.clone();
            let mut pair = CcdPair {
                nn: 3,
                k: [(1, 0), (1, 1), (1, 2), (0, 0)],
                covered: 0,
                xi: 0.,
            };
            if reverse {
                pair.k.swap(1, 2);
            }
            let mut stats = CcdStats::default();
            constrain(
                &[pair],
                Geometry {
                    off: &off,
                    gap: 0.,
                    rotating: Some(&cars),
                    fresh_only: false,
                },
                &x,
                &mut end,
                &mut v,
                &[vec![1.; 3], vec![1.; 3]],
                h,
                &pre,
                &mut warm,
                &mut stats,
            );
            if !hit {
                assert_eq!(v, free);
                assert_eq!(stats.work_rows, 0.);
                assert_eq!(stats.ke, 0.);
                assert!(warm.touched_next.is_empty());
                continue;
            }
            let mut expected = free.clone();
            expected[0][0] = Vec3::new(-j, 0., -j / 4.);
            expected[0][1].z += j / 4.;
            expected[1].fill(Vec3::X * (j / 3.));
            let mut work = 0.;
            for i in 0..2 {
                for k in 0..3 {
                    assert!((v[i][k] - expected[i][k]).length() < 1e-6, "{v:?}");
                    assert!((end[i][k] - x[i][k] - h * v[i][k]).length() < 1e-7);
                    work += 0.5 * (expected[i][k].length_squared() - free[i][k].length_squared());
                }
            }
            assert!((stats.ke - f64::from(work)).abs() < 2e-6);
            assert!(work < 0. && (stats.work_rows - f64::from(work)).abs() < 2e-6);
        }
    }
}

#[test]
fn finite_witnesses() {
    let [x, y, z] = [DVec3::X, DVec3::Y, DVec3::Z];
    for d in [-0.125, 0.125] {
        let a = d * z;
        let (n, g, w) = frame(2, [-x, x, a - y, a + y]).unwrap();
        assert_eq!((n, g, w), (z, d, [-0.5, -0.5, 0.5, 0.5]));
        assert!(frame(2, [-x, x, a + y, a + 2. * y]).is_none());
        assert!(frame(2, [x, 2. * x, a - y, a + y]).is_none());
        assert!(frame(2, [-x, x, a - x, a + x]).is_none());
        assert!(frame(3, [DVec3::ZERO, x, y, x + y + a]).is_none());
    }
}

// Two unit masses per edge. The offsets on the X edge have
// symmetric fans so their direction stays exactly +Z. In h seconds
// close h/2 of clearance with 1 m/s relative speed. The minimum
// impulse is (1 - 1/2) / (1/2 + 1/2) = 0.5 N s, split equally.
// Moving the receiving edge outside the first one's extent must
// remove the response, even though the infinite lines still cross.
#[test]
fn perpendicular_edges_share_impulse() {
    let h = 0.0005;
    let offset = 1. / 1024.;
    for shift in [0., 2.] {
        for reverse in [false, true] {
            let center = Vec3::Z * (offset + 0.5 * h) + Vec3::X * shift;
            let x = vec![
                vec![-Vec3::X, Vec3::X, Vec3::Y, -Vec3::Y],
                vec![center - Vec3::Y, center + Vec3::Y],
            ];
            let free = vec![vec![Vec3::Z; 4], vec![Vec3::ZERO; 2]];
            let mut end = x.clone();
            let mut cars = vec![ExplicitBeams::empty(ExplicitBeamsSettings::default()); 2];
            for (i, c) in cars.iter_mut().enumerate() {
                for (k, pos) in end[i].iter_mut().enumerate() {
                    *pos += h * free[i][k];
                    c.nodes.push(Node {
                        pos: *pos,
                        vel: free[i][k],
                        mass: 1.,
                        force: Vec3::ZERO,
                        flags: 0,
                        friction: 0.,
                    });
                }
            }
            cars[0].contact_offset = vec![offset, offset, 0., 0.];
            for nodes in [[0, 1, 2], [1, 0, 3]] {
                cars[0].triangles.push(Triangle {
                    nodes,
                    wait: 0,
                    idle: 0,
                });
            }
            let mut warm = Warm {
                vf: free.clone(),
                moving_start: x.clone(),
                ..Default::default()
            };
            let mut off = vec![vec![Vec3::ZERO; 4], vec![Vec3::ZERO; 2]];
            for k in 0..2 {
                off[0][k].z = offset;
                warm.moving_start[0][k] += off[0][k];
            }
            let mut v = free.clone();
            let mut pair = CcdPair {
                nn: 2,
                k: [(0, 0), (0, 1), (1, 0), (1, 1)],
                covered: 0,
                xi: 0.,
            };
            if reverse {
                pair.k.swap(0, 1);
            }
            let mut stats = CcdStats::default();
            constrain(
                &[pair],
                Geometry {
                    off: &off,
                    gap: 0.,
                    rotating: Some(&cars),
                    fresh_only: false,
                },
                &x,
                &mut end,
                &mut v,
                &[vec![1.; 4], vec![1.; 2]],
                h,
                &free,
                &mut warm,
                &mut stats,
            );
            if shift != 0. {
                assert_eq!(v, free);
                assert_eq!(stats.work_rows, 0.);
                continue;
            }
            for k in 0..2 {
                assert!((v[0][k] - 0.75 * Vec3::Z).length() < 1e-6);
                assert!((v[1][k] - 0.25 * Vec3::Z).length() < 1e-6);
                assert!(end[0][k].z + offset <= end[1][k].z);
            }
            assert_eq!(&v[0][2..], &free[0][2..]);
            assert!((stats.work_rows + 0.375).abs() < 1e-6);
            assert!((stats.ke + 0.375).abs() < 1e-6);
        }
    }
}

// The plane crossing is exactly halfway through the drift. The point
// starts outside the face and finishes inside in both trials.
#[test]
fn finite_entry_is_decided_at_the_root() {
    for reverse in [false, true] {
        for (start, hit) in [(-0.125, true), (-0.5, false)] {
            let trajectory = |t: f32| {
                let u = f64::from(t);
                let p = DVec3::new(start + (0.25 - start) * u, 0.25, 1. - 2. * u);
                let mut x = [DVec3::ZERO, DVec3::X, DVec3::Y, p];
                if reverse {
                    x.swap(1, 2);
                }
                x
            };
            let x = trajectory(0.);
            assert!(frame(3, x).is_none() && frame(3, trajectory(1.)).is_some());
            let event = entry(3, x, trajectory(1.), false, trajectory);
            assert_eq!(event.is_some(), hit);
            if let Some(e) = event {
                assert_eq!(e.initial.abs(), 1.);
                let mut force = DVec3::ZERO;
                let mut torque = DVec3::ZERO;
                for (p, w) in x.into_iter().zip(e.w) {
                    let f = e.n.as_dvec3() * f64::from(w);
                    force += f;
                    torque += p.cross(f);
                }
                assert!(force.length() < 1e-7 && torque.length() < 1e-7);
            }
        }
    }
}

// Two line segments meet at x=0 at t=1/2 only in the first trial.
// Both endpoint projections are outside. Reversing either edge
// must leave the normal impulse direction unchanged.
#[test]
fn edge_traverses_entire_feature() {
    for start in [-2., -6.] {
        for reverse in 0..4 {
            let trajectory = |t: f32| {
                let u = f64::from(t);
                let p = DVec3::new(start + (2. - start) * u, 0., 1. - 2. * u);
                let mut x = [-DVec3::X, DVec3::X, p - DVec3::Y, p + DVec3::Y];
                if reverse & 1 != 0 {
                    x.swap(0, 1);
                }
                if reverse & 2 != 0 {
                    x.swap(2, 3);
                }
                x
            };
            assert!(frame(2, trajectory(0.)).is_none() && frame(2, trajectory(1.)).is_none());
            let event = entry(2, trajectory(0.), trajectory(1.), false, trajectory);
            assert_eq!(event.is_some(), start == -2.);
            if let Some(e) = event {
                assert!(e.n.distance((Vec3::Z - Vec3::X).normalize()) < 1e-7);
                let normal = entry(2, trajectory(0.), trajectory(1.), true, trajectory).unwrap();
                assert_eq!(normal.n, Vec3::Z);
                assert_eq!(normal.w, [-0.5, -0.5, 0.5, 0.5]);
            }
        }
    }
}
