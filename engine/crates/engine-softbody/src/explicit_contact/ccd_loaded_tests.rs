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
        16,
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
