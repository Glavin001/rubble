use super::*;

// A remote chain of ten rods, including a singular isolation control.
// Its endpoints close axially, with no strain or angular momentum,
// so rigid motion and the exact normal solution coincide for it.
// Its presence cannot make the perpendicular pair lose free strain.
#[test]
fn independent_chain_does_not_erase_strain() {
    check_free_strain(true, false, false);
}

#[test]
fn settled_rods_keep_strain_when_a_distant_chain_stalls() {
    check_free_strain(false, true, true);
    check_free_strain(false, true, false);
}

#[test]
fn ordinary_velocity_fallback_is_independent_of_a_remote_impact() {
    check_free_strain(false, false, false);
}

fn check_free_strain(moving_enabled: bool, isolate_settled: bool, redundant: bool) {
    for reverse in [false, true] {
        let (mut x, mut pre, mut v) = rods();
        let mut pairs = vec![pair(2)];
        for i in 0..10 {
            let dir = if i % 2 == 0 { Vec3::X } else { Vec3::Y };
            let dz = i as f32 - 4.5;
            for side in [-1., 1.] {
                x.push(5. * Vec3::X + side * dir + dz * GAP * Vec3::Z);
                let speed = -2. * dz * Vec3::Z;
                pre.push(speed);
                v.push(speed);
            }
            if i < 9 {
                pairs.push(CcdPair {
                    k: [4, 5, 6, 7].map(|j| (0, 2 * i + j)),
                    ..pair(2)
                });
            }
        }
        // Include a redundant constraint in the isolation control so
        // the direct system remains singular even with dense storage.
        if redundant {
            pairs.push(pairs[5].clone());
        }
        if reverse {
            pairs.reverse();
        }
        let mut end = [drift(&x, &v)];
        let mut post = [v.clone()];
        let mut warm = Warm {
            vf: post.to_vec(),
            moving_enabled,
            isolate_settled,
            zone_trace: Some(vec![]),
            ..Default::default()
        };
        let m = [vec![1.; x.len()]];
        let mut st = CcdStats::default();
        resolve(
            &pairs,
            std::slice::from_ref(&x),
            &mut end,
            &mut post,
            &m,
            &m,
            H,
            u32::from(isolate_settled),
            0,
            Some(16),
            &mut st,
            std::slice::from_ref(&pre),
            0.,
            Some(&mut warm),
            None,
            None,
            None,
        );
        // Chain loss 2*(1+9+25+49+81)=330 J, isolated pair 8 J.
        assert!((st.ke + 338.).abs() < 1e-4);
        assert!((st.work_zones + st.work_rows + 338.).abs() < 1e-4);
        if !isolate_settled {
            assert_eq!((st.ke, st.work_zones), (-338., -338.));
        }
        let trace = warm.zone_trace.unwrap();
        assert_eq!(trace.len() as u64, st.rigid_projections);
        if isolate_settled && !redundant {
            assert!(trace.is_empty());
        } else {
            assert_eq!(trace.len(), 1);
            assert_eq!(trace[0].members.len(), 20);
            assert!(trace[0].members.iter().all(|m| m.body == 0 && m.node >= 4));
            if !isolate_settled {
                assert_eq!(trace[0].increment(), -330.);
            }
        }
        check_rods(&x, &pre, &v, &end[0][..4], &post[0][..4]);
        assert_eq!(&post[0][4..], &[Vec3::ZERO; 20]);
        assert_eq!(&end[0][4..], &x[4..]);
        assert_eq!((st.dp, st.dl, st.unresolved), (0., 0., 0));
    }
}

// Two symmetric impacts accelerate the middle rods towards each
// other at 6 m/s. In H they close 3 mm. Test one and two units of
// available travel (1.953125 and 3.90625 mm). Center the rods so the
// two initial contacts and both final gaps are exactly representable.
#[test]
fn redirected_load_requires_a_new_group() {
    redirected(false);
    redirected(true);
}

fn redirected(moving_enabled: bool) {
    for room in [GAP, 2. * GAP] {
        let mut x = vec![];
        let mut free = vec![];
        let z = (GAP + room) * 0.5;
        for (i, (center, speed)) in [(-z - GAP, 6.), (-z, 0.), (z, 0.), (z + GAP, -6.)]
            .into_iter()
            .enumerate()
        {
            let dir = if i % 2 == 0 { Vec3::X } else { Vec3::Y };
            for sign in [-1., 1.] {
                x.push(sign * dir + center * Vec3::Z);
                free.push(speed * Vec3::Z);
            }
        }
        let pairs = [0, 2, 4].map(|offset| CcdPair {
            k: [0, 1, 2, 3].map(|i| (0, i + offset)),
            ..pair(2)
        });
        let collide = |end: &State| {
            pairs
                .iter()
                .enumerate()
                .filter_map(|(q, p)| detect(p, &x, end).first().map(|&(_, t)| (q, t)))
                .collect::<Vec<_>>()
        };
        let mut post = [free.clone()];
        let mut end = [drift(&x, &free)];
        let mut warm = Warm {
            vf: post.to_vec(),
            moving_enabled,
            ..Default::default()
        };
        let m = [vec![1.; 8]];
        let mut st = CcdStats::default();
        assert_eq!(
            collide(&end).iter().map(|p| p.0).collect::<Vec<_>>(),
            vec![0, 2]
        );
        let clear = super::super::independent::project(
            &pairs,
            std::slice::from_ref(&x),
            &mut end,
            &mut post,
            &m,
            &m,
            H,
            &mut st,
            &collide,
            std::slice::from_ref(&free),
            &mut warm,
        );
        // A dormant middle row links the two pairs. Only the opt-in
        // moving-surface solver attempts provisional isolation here.
        if !moving_enabled || room < 6. * H {
            assert!(clear.is_empty());
            assert_eq!(post[0], free);
            assert_eq!(end[0], drift(&x, &free));
            assert_eq!((st.zones, st.zone_nodes), (0, 0));
            assert!(warm.touched_next.is_empty() && warm.next.is_empty());
        } else {
            assert_eq!(clear.into_keys().collect::<Vec<_>>(), vec![0, 2]);
            assert_eq!((st.zones, st.zone_nodes), (2, 8));
            for (i, v) in post[0].iter().enumerate() {
                assert_eq!(*v, Vec3::Z * if i < 4 { 3. } else { -3. });
            }
        }
    }
}

// Ten free 2 kg rods in a line. A compressive force kick turns on a
// closing speed of 2 m/s at each interface. An independent transverse
// oscillation reverses speed, -3 to +3 m/s. No normal impulse may arrest
// this oscillation. Contact does zero centred work on initially resting
// normals, and loses only the 330 J of axial kinetic energy.
#[test]
fn pressed_chain_keeps_transverse_strain() {
    for reverse in [false, true] {
        let (mut x, mut pre, mut free, mut pairs) = (vec![], vec![], vec![], vec![]);
        for i in 0..10 {
            let dir = if i % 2 == 0 { Vec3::X } else { Vec3::Y };
            let z = i as f32 - 4.5;
            for sign in [-1., 1.] {
                let stretch = 3. * sign * dir;
                x.push(sign * dir + z * GAP * Vec3::Z);
                pre.push(-stretch);
                free.push(stretch - 2. * z * Vec3::Z);
            }
            if i < 9 {
                pairs.push(CcdPair {
                    k: [0, 1, 2, 3].map(|j| (0, 2 * i + j)),
                    ..pair(2)
                });
            }
        }
        if reverse {
            pairs.reverse();
        }
        let mut end = [drift(&x, &free)];
        let mut post = [free.clone()];
        let mut warm = Warm {
            vf: post.to_vec(),
            refine_pressed: true,
            ..Default::default()
        };
        let m = [vec![1.; x.len()]];
        let mut st = CcdStats::default();
        resolve(
            &pairs,
            std::slice::from_ref(&x),
            &mut end,
            &mut post,
            &m,
            &m,
            H,
            8,
            0,
            Some(16),
            &mut st,
            std::slice::from_ref(&pre),
            0.,
            Some(&mut warm),
            None,
            None,
            None,
        );
        assert_eq!((st.dp, st.dl, st.unresolved), (0., 0., 0));
        assert_eq!((st.ke, st.work_rows + st.work_zones), (-330., 0.));
        for (i, v) in post[0].iter().enumerate() {
            assert_eq!(*v, -pre[i]);
            assert_eq!(end[0][i], x[i] + H * *v);
        }
        for p in pairs {
            let i = p.k[0].1 as usize / 2 + 1;
            // Measure the impulse at each cut from both sides' momenta.
            // Cached multipliers alone omit the rounded unit normal.
            let gained =
                |range: std::ops::Range<usize>| range.map(|k| post[0][k] - free[k]).sum::<Vec3>();
            let expected = (2 * i * (10 - i)) as f32 * Vec3::Z;
            assert_eq!(gained(0..2 * i), -expected);
            assert_eq!(gained(2 * i..20), expected);
            assert!(warm.touched_next.contains(&p.k));
            if std::env::var("DAT_NOWARM").is_err() {
                assert!((warm.next[&p.k] - expected.z).abs() <= f32::EPSILON * expected.z);
            }
        }
    }
}

#[test]
fn coupled_load_preserves_both_strain_modes() {
    // A 2 kg rod at offset z has free normal speed -2z. Summing
    // momenta across cut i gives 2i(n-i) N s. Summing kinetic losses
    // gives n(n²-1)/3 J, but the axial speeds both before the kick
    // and after contact vanish, so centered contact work is zero.
    // The independent collision alone contributes -8 J.
    for n in [9, 10, 18] {
        for reverse in [false, true] {
            let (mut x, mut pre, mut free) = rods();
            let mut pairs = vec![pair(2)];
            for i in 0..n {
                let dir = if i % 2 == 0 { Vec3::X } else { Vec3::Y };
                let z = i as f32 - (n - 1) as f32 / 2.;
                for sign in [-1., 1.] {
                    let stretch = 3. * sign * dir;
                    x.push(5. * Vec3::X + sign * dir + z * GAP * Vec3::Z);
                    pre.push(-stretch);
                    free.push(stretch - 2. * z * Vec3::Z);
                }
                if i + 1 < n {
                    pairs.push(CcdPair {
                        k: [4, 5, 6, 7].map(|j| (0, 2 * i + j)),
                        ..pair(2)
                    });
                }
            }
            if reverse {
                pairs.reverse();
            }
            let mut end = [drift(&x, &free)];
            let mut post = [free.clone()];
            let mut warm = Warm {
                vf: post.to_vec(),
                zone_trace: Some(vec![]),
                ..Default::default()
            };
            let m = [vec![1.; x.len()]];
            let mut st = CcdStats::default();
            resolve(
                &pairs,
                std::slice::from_ref(&x),
                &mut end,
                &mut post,
                &m,
                &m,
                H,
                8,
                0,
                None,
                &mut st,
                std::slice::from_ref(&pre),
                0.,
                Some(&mut warm),
                None,
                None,
                None,
            );
            check_rods(&x, &pre, &free, &end[0][..4], &post[0][..4]);
            assert_eq!(st.work_rows + st.work_zones, -8.);
            assert_eq!(st.ke, -8. - (n * (n * n - 1) / 3) as f64);
            assert_eq!((st.dp, st.unresolved), (0., 0));
            // st.dl compares two rounded endpoints. Check the impulse
            // torque instead at the common, undrifted configuration.
            let torque = (4..x.len())
                .map(|i| x[i].as_dvec3().cross((post[0][i] - free[i]).as_dvec3()))
                .sum::<DVec3>();
            assert_eq!(torque, DVec3::ZERO);
            assert!(warm.zone_trace.unwrap().is_empty());
            assert_eq!(st.rigid_projections, 0);
            assert_eq!(&end[0][4..], &drift(&x, &post[0])[4..]);
            for i in 4..x.len() {
                assert_eq!(post[0][i], -pre[i]);
            }
            for i in 1..n {
                let cut = (4 + 2 * i) as usize;
                let impulse = (2 * i * (n - i)) as f32 * Vec3::Z;
                let gained = |range: std::ops::Range<usize>| {
                    range.map(|k| post[0][k] - free[k]).sum::<Vec3>()
                };
                assert_eq!(gained(4..cut), -impulse);
                assert_eq!(gained(cut..x.len()), impulse);
            }
        }
    }
}
