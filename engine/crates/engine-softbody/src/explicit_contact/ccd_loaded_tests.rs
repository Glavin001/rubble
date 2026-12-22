//! The ordinary eight-round velocity path, including stale warm starts.
//! Calling the small normal solver alone would miss the early exit when
//! an approximate impulse makes the next sweep report no hits.
use super::*;

#[test]
fn layered_bumper_preserves_strain_and_balances_each_interface() {
    for order in [[0, 1, 2], [2, 1, 0], [0, 2, 1]] {
        for seed in [None, Some(1.), Some(-1.)] {
            for releasing in [false, true] {
                check_layers(order, seed, releasing);
            }
        }
    }
}

fn check_layers(order: [u32; 3], seed: Option<f32>, releasing: bool) {
    // Two 16 kg reinforcements and two 2 kg covers. Each rod has
    // two equal masses and contacts its neighbours at its midpoint.
    // Inward velocities 3,1,-1,-3 give zero total momentum. With all
    // normal speeds equal after compression, the cut impulses must
    // be the incoming partial sums 48,50,48 N s. The kinetic loss is
    // 16*3² + 2*1² = 146 J. A transverse strain reversal under the
    // force kick is orthogonal to every normal, and must survive.
    let (mut x, mut pre, mut free, mut mass) = (vec![], vec![], vec![], vec![]);
    for i in 0..4 {
        let dir = if i % 2 == 0 { Vec3::X } else { Vec3::Y };
        let z = i as f32 - 1.5;
        for sign in [-1., 1.] {
            let transverse = 3. * sign * dir;
            let normal = if releasing { 2. * z } else { -2. * z } * Vec3::Z;
            x.push(sign * dir + z * GAP * Vec3::Z);
            pre.push(normal - transverse);
            free.push(normal + transverse);
            mass.push(if i == 0 || i == 3 { 8. } else { 1. });
        }
    }
    let pairs = order.map(|i| CcdPair {
        k: [0, 1, 2, 3].map(|j| (0, 2 * i + j)),
        ..pair(2)
    });
    let mut end = [drift(&x, &free)];
    let mut post = [free.clone()];
    let mut warm = Warm {
        vf: post.to_vec(),
        measure_rows: true,
        zone_trace: Some(vec![]),
        ..Default::default()
    };
    let cuts = [48., 50., 48.];
    if let Some(offset) = seed {
        for (p, i) in pairs.iter().zip(order) {
            warm.prev.insert(p.k, cuts[i as usize] + offset);
        }
    }
    let inv = [mass.iter().map(|&m| 1. / m).collect()];
    let mut st = CcdStats::default();
    resolve(
        &pairs,
        std::slice::from_ref(&x),
        &mut end,
        &mut post,
        std::slice::from_ref(&mass),
        &inv,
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
    assert!(warm.zone_trace.unwrap().is_empty());
    assert_eq!(
        (st.unresolved, st.dp, st.dl, st.work_zones),
        (0, 0., 0., 0.)
    );
    if releasing {
        assert_eq!(post[0], free);
        assert_eq!(end[0], drift(&x, &free));
        assert!(warm.next.is_empty() && warm.touched_next.is_empty());
        assert_eq!((st.ke, st.work_rows), (0., 0.));
        return;
    }
    // At most three pivots, two endpoint shares per rod. Allow
    // roundoff in the f64 solve even for the zero normal speeds.
    let error = 64. * f64::EPSILON;
    let mut work = 0.;
    for (i, v) in post[0].iter().enumerate() {
        assert!(f64::from(v.z).abs() <= 3. * error);
        assert_eq!(v.with_z(0.), free[i].with_z(0.));
        assert_eq!(end[0][i], x[i] + H * *v);
        work += 0.5 * f64::from(mass[i]) * (*v - free[i]).as_dvec3().dot((*v + pre[i]).as_dvec3());
    }
    assert_eq!((work, st.ke, st.work_rows), (-146., -146., -146.));
    assert!((st.largest_loss.unwrap().work + 50.).abs() <= 50. * error);
    let gain = |range: std::ops::Range<usize>| {
        range
            .map(|i| (post[0][i].as_dvec3() - free[i].as_dvec3()) * f64::from(mass[i]))
            .sum::<DVec3>()
    };
    for (p, i) in pairs.iter().zip(order) {
        let j = cuts[i as usize];
        let k = 2 * (i as usize + 1);
        let expected = f64::from(j) * DVec3::Z;
        assert!(gain(0..k).distance(-expected) <= 50. * error);
        assert!(gain(k..8).distance(expected) <= 50. * error);
        assert_eq!(end[0][k].z - end[0][k - 1].z, GAP);
        assert!(warm.touched_next.contains(&p.k));
        if std::env::var("DAT_NOWARM").is_err() {
            assert_eq!(warm.next[&p.k], j);
        }
    }
}

// A separating pair is admissible only when its impulse is zero.
// Conversely a zero impulse cannot excuse continued closing. All three
// cases have a positive final geometric gap in this step.
#[test]
fn loaded_velocity_certificate_distinguishes_overpush_from_release() {
    let p = pair(2);
    let (x, pre, free) = rods();
    let m = [vec![1.; 4]];
    let entry = [free];
    let row = Row::new(&p, &[x], &entry, &m, &m, H).unwrap();
    let warm = Warm {
        vf: entry.to_vec(),
        ..Default::default()
    };
    let accepted = |speed: f32, j: f64| {
        let post = [entry[0]
            .iter()
            .enumerate()
            .map(|(i, v)| v.with_z(if i < 2 { -speed / 2. } else { speed / 2. }))
            .collect()];
        row.certify_loaded(
            &p,
            j,
            std::slice::from_ref(&pre),
            &entry,
            &post,
            &warm,
            &mut None,
        )
    };
    assert!(accepted(0., 4.));
    assert!(accepted(0.001, 0.));
    assert!(!accepted(0.001, 4.001));
    assert!(!accepted(-0.001, 0.));
    assert!(!accepted(-0.001, 3.999));
}

// A free pair reaches the separation limit partway through the drift.
// This remote hit cannot change what the already compressed stack does.
// Two 2 kg rods close at 4 m/s. The gap permits 2 m/s of drift, so each
// gives up 1 m/s. The impulse is 2 N s and the loss is 2 × ½ × 2 × (2² − 1²) = 6 J.
#[test]
fn finite_travel_cannot_unload_a_remote_stack() {
    for reverse in [false, true] {
        let (mut x, mut pre, mut free) = (vec![], vec![], vec![]);
        let mut pairs = vec![];
        for i in 0..12 {
            let dir = if i % 2 == 0 { Vec3::X } else { Vec3::Y };
            let z = i as f32 - 4.5;
            let other = i as f32 - 10.5;
            let origin = if i < 10 {
                Vec3::X * 5. + z * GAP * Vec3::Z
            } else {
                other * (4. * H) * Vec3::Z
            };
            let speed = if i < 10 { -2. * z } else { -4. * other };
            for sign in [-1., 1.] {
                x.push(origin + sign * dir);
                pre.push(if i < 10 {
                    -3. * sign * dir
                } else {
                    speed * Vec3::Z
                });
                free.push(speed * Vec3::Z + if i < 10 { 3. * sign * dir } else { Vec3::ZERO });
            }
            if i != 9 && i != 11 {
                pairs.push(CcdPair {
                    k: [0, 1, 2, 3].map(|j| (0, 2 * i + j)),
                    xi: if i == 10 { 2. * H } else { GAP },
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
        assert_eq!(end[0], drift(&x, &post[0]));
        assert_eq!(end[0][22].z - end[0][20].z, 2. * H);
        assert_eq!((st.dp, st.unresolved), (0., 0));
        for i in 0..20 {
            assert_eq!(post[0][i], -pre[i]);
        }
        for i in 20..24 {
            assert_eq!(post[0][i], 0.5 * free[i]);
        }
        assert_eq!(st.ke, -336.);
        assert_eq!(st.work_rows, -6.);
        assert_eq!(st.rigid_projections, 0);
    }
}
