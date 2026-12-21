use super::super::{resolve, slide};
use super::*;

const H: f32 = 0.0005;
const GAP: f32 = 1. / 512.;
const SPIN: f32 = 32.;

fn pair(nn: usize) -> CcdPair {
    CcdPair {
        k: [(0, 0), (0, 1), (0, 2), (0, 3)],
        nn,
        xi: GAP,
        covered: 0,
    }
}

fn drift(x: &[Vec3], v: &[Vec3]) -> Vec<Vec3> {
    x.iter().zip(v).map(|(&x, &v)| x + v * H).collect()
}

// Reversing symmetric in-plane strain over the kick does no work.
// A rigid projection suppresses the +3 m/s mode and thereby adds
// 4*(3^2)/2 = 18 J of staggered work, despite a drop in kinetic energy.
fn rods() -> (Vec<Vec3>, Vec<Vec3>, Vec<Vec3>) {
    let r = [-Vec3::X, Vec3::X, -Vec3::Y, Vec3::Y];
    let normal = [2., 2., -2., -2.].map(|v| v * Vec3::Z);
    let state = |speed| {
        (0..4)
            .map(|i| SPIN * Vec3::Z.cross(r[i]) + speed * r[i] + normal[i])
            .collect()
    };
    let x = (0..4).map(|i| r[i] - normal[i] * GAP * 0.25).collect();
    (x, state(-3.), state(3.))
}

fn detect(p: &CcdPair, x: &[Vec3], b: &State) -> Vec<(usize, f32)> {
    slide::detect(
        p,
        p.k.map(|(_, i)| x[i as usize]),
        p.k.map(|(_, i)| b[0][i as usize]),
        true,
        false,
    )
    .into_iter()
    .map(|t| (0, t))
    .collect()
}

fn check_rods(x: &[Vec3], pre: &[Vec3], free: &[Vec3], end: &[Vec3], post: &[Vec3]) {
    let mut work = 0.;
    let mut l = DVec3::ZERO;
    for i in 0..4 {
        let v = free[i].with_z(0.);
        assert_eq!(post[i], v);
        assert_eq!(end[i], x[i] + H * v);
        l += end[i].as_dvec3().cross(v.as_dvec3());
        work += 0.5 * (pre[i] + v).dot(v - free[i]);
    }
    // Effective mass 1 kg, relative speed 4 m/s. The transverse
    // strain and spin are orthogonal to the 4 N s contact impulse.
    assert_eq!(work, -8.);
    assert_eq!(post.iter().copied().sum::<Vec3>(), Vec3::ZERO);
    assert!(l.distance(4. * f64::from(SPIN) * DVec3::Z) < 1e-5);
}

#[test]
fn spinning_edges_lose_only_approach() {
    let (x, pre, free) = rods();
    let p = pair(2);
    let mut end = [drift(&x, &free)];
    let mut post = [free.clone()];
    let mut warm = Warm {
        vf: post.to_vec(),
        ..Default::default()
    };
    let hit = |b: &State| detect(&p, &x, b);
    let m = [vec![1.; 4]];
    assert!(project(
        std::slice::from_ref(&p),
        std::slice::from_ref(&x),
        &mut end,
        &mut post,
        &m,
        &m,
        H,
        &mut CcdStats::default(),
        &hit,
        std::slice::from_ref(&pre),
        &mut warm
    ));
    check_rods(&x, &pre, &free, &end[0], &post[0]);
    assert!(warm.touched_next.contains(&p.k));
}

// Zero row rounds deliberately route the entire collision to the
// fallback. Exercise the default CPU response end to end.
#[test]
fn normal_fallback_preserves_angular_momentum() {
    let (x, pre, free) = rods();
    let mut end = [drift(&x, &free)];
    let mut post = [free.clone()];
    let mut warm = Warm {
        vf: post.to_vec(),
        ..Default::default()
    };
    let m = [vec![1.; 4]];
    let mut st = CcdStats::default();
    resolve(
        &[pair(2)],
        std::slice::from_ref(&x),
        &mut end,
        &mut post,
        &m,
        &m,
        H,
        0,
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
    eprintln!(
        "zones {} KE {} J work {} J dp {} dl {}",
        st.zones, st.ke, st.work_zones, st.dp, st.dl
    );
    assert_eq!((st.zones, st.zone_nodes, st.unresolved), (1, 4, 0));
    if std::env::var("DAT_NOWARM").is_err() {
        assert_eq!(warm.next.get(&pair(2).k), Some(&4.));
    }
    assert_eq!((st.ke, st.work_zones), (-8., -8.));
    assert_eq!((st.dp, st.dl), (0., 0.));
    check_rods(&x, &pre, &free, &end[0], &post[0]);
}

#[test]
fn unequal_triangle_and_point_share_speed() {
    // Barycentric weights 1/4, 1/4, 1/2, masses 1, 1, 2. Effective
    // mass of the triangle is 4 kg, equal to that of the point.
    for n in [Vec3::Z, -Vec3::Z, Vec3::Y, -Vec3::X] {
        let t = if n.x.abs() > 0. { Vec3::Y } else { Vec3::X };
        let b = n.cross(t);
        let x = vec![-t - b, t - b, b, n * GAP];
        let p = pair(3);
        let pre = [vec![Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, -4. * n]];
        let mut post = pre.clone();
        let mut end = [drift(&x, &pre[0])];
        let mut warm = Warm {
            vf: pre.to_vec(),
            ..Default::default()
        };
        let m = [vec![1., 1., 2., 4.]];
        let inv = [vec![1., 1., 0.5, 0.25]];
        assert!(project(
            std::slice::from_ref(&p),
            std::slice::from_ref(&x),
            &mut end,
            &mut post,
            &m,
            &inv,
            H,
            &mut CcdStats::default(),
            &|b| detect(&p, &x, b),
            &pre,
            &mut warm
        ));
        assert_eq!(post[0], vec![-2. * n; 4]);
        assert_eq!((end[0][3] - end[0][0]).dot(n), GAP);
    }
}

#[test]
fn unsafe_candidates_never_commit() {
    for reason in ["work", "tilt", "coupled", "redirect", "anchor", "rounding"] {
        let (x, mut pre, mut free) = rods();
        if reason == "work" {
            for v in &mut pre {
                v.z = -v.z;
            }
        }
        if reason == "tilt" {
            free[0].z += 1.;
            free[1].z -= 1.;
        }
        // An impulse of 2 m/s is smaller than the ULP on the
        // rapidly translating pair of nodes. It cannot be committed
        // on the other side alone.
        if reason == "rounding" {
            for (i, v) in free.iter_mut().enumerate() {
                v.z = if i < 2 { 67_108_864. } else { 67_108_860. };
            }
            pre.clone_from(&free);
        }
        let mut post = [free.clone()];
        let before = [drift(&x, &free)];
        let mut end = before.clone();
        let mut warm = Warm {
            vf: post.to_vec(),
            ..Default::default()
        };
        let m = [vec![1.; 4]];
        let mut inv = m.clone();
        if reason == "anchor" {
            inv[0][0] = 0.;
        }
        let hit = |b: &State| {
            if reason == "coupled" || (reason == "redirect" && b != before) {
                vec![(0, 0.), (1, 0.)]
            } else {
                vec![(0, 0.)]
            }
        };
        assert!(
            !project(
                &[pair(2), pair(2)],
                &[x],
                &mut end,
                &mut post,
                &m,
                &inv,
                H,
                &mut CcdStats::default(),
                &hit,
                &[pre],
                &mut warm
            ),
            "{reason}"
        );
        assert_eq!(post[0], free);
        assert_eq!(end, before);
        assert!(warm.touched_next.is_empty());
    }
}

// Three crossing struts. The two contacts share the middle strut.
// With no tangential traction each member keeps its own axial strain.
// For three masses of 2 kg at (6, 0, -3) m/s, momentum gives 1 m/s
// in common. The two impulses are 10 and 8 N s. Loss = 45 - 3 J.
#[test]
fn simultaneous_normals_preserve_free_strain() {
    for axis in [Vec3::Z, -Vec3::X, Vec3::Y] {
        let tangent = if axis.x == 0. { Vec3::X } else { Vec3::Y };
        let mut x = vec![];
        let mut pre = vec![];
        let mut expected = vec![];
        for (i, speed) in [6., 0., -3.].into_iter().enumerate() {
            let dir = if i == 1 { axis.cross(tangent) } else { tangent };
            for side in [-1., 1.] {
                let strain = side * (i + 1) as f32 * dir;
                x.push(side * dir + (i as f32 - 1.) * GAP * axis);
                pre.push(strain + speed * axis);
                expected.push(strain + axis);
            }
        }
        let m = [vec![1.; 6]];
        for reverse in [false, true] {
            let mut pairs = [pair(2), pair(2)];
            pairs[1].k = [(0, 2), (0, 3), (0, 4), (0, 5)];
            if reverse {
                pairs.reverse();
            }
            let mut end = [drift(&x, &pre)];
            let mut post = [pre.clone()];
            let mut warm = Warm {
                vf: post.to_vec(),
                ..Default::default()
            };
            let mut st = CcdStats::default();
            // Force the same fallback used after unresolved row rounds.
            resolve(
                &pairs,
                std::slice::from_ref(&x),
                &mut end,
                &mut post,
                &m,
                &m,
                H,
                0,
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
            assert_eq!(st.unresolved, 0);
            assert_eq!(post[0], expected);
            // CPU drift applies the contact kick to the rounded free endpoint.
            for (i, free_end) in drift(&x, &pre).into_iter().enumerate() {
                assert_eq!(end[0][i], free_end + (expected[i] - pre[i]) * H);
            }
            for p in &pairs {
                assert!(
                    support(
                        2,
                        p.k.map(|(_, i)| end[0][i as usize].as_dvec3()),
                        axis.as_dvec3()
                    ) >= f64::from(GAP)
                );
            }
            assert_eq!(st.work_zones, -42.);
            if std::env::var("DAT_NOWARM").is_err() {
                for p in &pairs {
                    let impulse = if p.k[0].1 == 0 { 10. } else { 8. };
                    assert_eq!(warm.next.get(&p.k), Some(&impulse));
                }
            }
            // Both contacts must release on a separating drift despite
            // the retained impulses from the loaded step.
            warm.prev = std::mem::take(&mut warm.next);
            warm.touched_prev = std::mem::take(&mut warm.touched_next);
            let free = expected
                .iter()
                .enumerate()
                .map(|(i, v)| *v + axis * (i / 2) as f32)
                .collect::<Vec<_>>();
            warm.vf = vec![free.clone()];
            let mut after = [drift(&end[0], &free)];
            let mut v = [free.clone()];
            resolve(
                &pairs,
                &end,
                &mut after,
                &mut v,
                &m,
                &m,
                H,
                8,
                0,
                Some(16),
                &mut st,
                std::slice::from_ref(&free),
                0.,
                Some(&mut warm),
                None,
                None,
                None,
            );
            assert_eq!(v[0], free);
            assert_eq!(after[0], drift(&end[0], &free));
            assert!(warm.touched_next.is_empty());
        }
    }
}

// Two unit inverse masses in each row, one shared. The stronger
// impulse can separate the other contact entirely. A bilateral solve
// would give the other row an attractive impulse of -4/3 N s.
#[test]
fn unilateral_active_sets() {
    assert_eq!(two(2., 2., 1., 6., 1.), Some([3., 0.]));
    assert_eq!(two(2., 2., 1., 1., 6.), Some([0., 3.]));
    assert_eq!(two(2., 2., 1., -1., 0.), Some([0., 0.]));
    assert_eq!(two(2., 2., 1., f64::NAN, 1.), None);
    // A hit can also close the other, initially parting contact.
    assert_eq!(two(2., 2., -1., 7., -2.), Some([4., 1.]));
    // Unequal masses with two loaded contacts, and dependent rows.
    assert_eq!(two(0.75, 0.75, -0.25, 5., 5.), Some([10., 10.]));
    assert_eq!(two(1., 1., 1., 3., 3.), None);
    assert_eq!(two(1., 1., 1. - f64::EPSILON, 3., 3.), None);
}

// Four perpendicular crossing rods with masses 2,4,4,2 kg, each split
// equally at its ends. All contacts start at the numerical boundary.
// No normal momentum remains in the centre-of-mass frame, and there
// is no torque about any midpoint. Cutting after successive rods gives
// 24, 40 and 24 N s. The relative normal energy is 352 J. A rigid zone
// would wrongly remove each rod's independent extension as well.
#[test]
fn unequal_four_rod_chain_keeps_transverse_strain() {
    let masses = [1., 2., 2., 1.];
    let mass = [masses
        .into_iter()
        .flat_map(|m| [m, m])
        .collect::<Vec<f32>>()];
    let inv = [mass[0].iter().map(|&m| 1. / m).collect::<Vec<_>>()];
    for z in [Vec3::Z, -Vec3::X] {
        let mut x = vec![];
        let mut free = vec![];
        let mut expected = vec![];
        for (i, v) in [12., 4., -4., -12.].into_iter().enumerate() {
            let dir = if i % 2 == 0 {
                Vec3::Y
            } else {
                z.cross(Vec3::Y)
            };
            for side in [-1., 1.] {
                let strain = (1. + i as f32) * side * dir;
                x.push(side * dir + z * ((i as f32 - 2.) * GAP));
                free.push(strain + v * z);
                expected.push(strain);
            }
        }
        // Giving the joining row last requires merging two existing groups.
        for order in [[0, 1, 2], [0, 2, 1], [2, 1, 0]] {
            let pairs = order.map(|i| {
                let mut p = pair(2);
                p.k = [0, 1, 2, 3].map(|j| (0, 2 * i + j));
                p
            });
            let mut end = [drift(&x, &free)];
            let mut post = [free.clone()];
            let mut warm = Warm {
                vf: post.to_vec(),
                ..Default::default()
            };
            let mut st = CcdStats::default();
            resolve(
                &pairs,
                std::slice::from_ref(&x),
                &mut end,
                &mut post,
                &mass,
                &inv,
                H,
                0,
                0,
                Some(16),
                &mut st,
                std::slice::from_ref(&free),
                0.,
                Some(&mut warm),
                None,
                None,
                None,
            );
            assert_eq!((st.zones, st.zone_nodes, st.unresolved), (1, 8, 0));
            assert_eq!((st.ke, st.work_zones), (-352., -352.));
            for i in 0..8 {
                assert_eq!(post[0][i] - z * z.dot(post[0][i]), expected[i]);
                assert!(z.dot(post[0][i]).abs() <= 32. * f64::EPSILON as f32 * 12.);
            }
            for p in &pairs {
                assert!(
                    support(
                        2,
                        p.k.map(|(_, i)| end[0][i as usize].as_dvec3()),
                        z.as_dvec3()
                    ) >= f64::from(GAP)
                );
                assert!(warm.touched_next.contains(&p.k));
                if std::env::var("DAT_NOWARM").is_err() {
                    let impulse = if p.k[0].1 == 2 { 40. } else { 24. };
                    assert_eq!(warm.next.get(&p.k), Some(&impulse));
                }
            }
        }
    }
}

// Two points (2 kg at -3 m/s, 1 kg at -6 m/s) strike a 9 kg plate.
// Momentum sets -1 m/s, so 4 and 5 N s go into the plate. Barycentric
// interpolation places 9/4, 13/4 and 14/4 N s at its vertices, exactly
// proportional to their masses. The plate outruns the slower third point.
// No impulse should draw that point back into contact.
#[test]
fn loaded_plate_releases_weaker_point() {
    let x = vec![
        Vec3::ZERO,
        Vec3::X,
        Vec3::Y,
        Vec3::new(0.5, 0.25, GAP),
        Vec3::new(0.25, 0.5, GAP),
        Vec3::new(0.25, 0.25, GAP),
    ];
    let free = [0., 0., 0., -3., -6., -0.5]
        .map(|speed| speed * Vec3::Z)
        .to_vec();
    let mass = [vec![2.25, 3.25, 3.5, 2., 1., 1.]];
    let inv = [mass[0].iter().map(|&m| 1. / m).collect::<Vec<_>>()];
    let pairs = [3, 4, 5].map(|index| {
        let mut p = pair(3);
        p.k[3].1 = index;
        p
    });
    let mut post = [free.clone()];
    let mut end = [drift(&x, &free)];
    let mut warm = Warm {
        vf: post.to_vec(),
        ..Default::default()
    };
    let mut st = CcdStats::default();
    let hit = |b: &State| {
        pairs
            .iter()
            .enumerate()
            .filter_map(|(i, p)| detect(p, &x, b).first().map(|&(_, t)| (i, t)))
            .collect::<Vec<_>>()
    };
    assert_eq!(hit(&end).len(), 3);
    resolve(
        &pairs,
        std::slice::from_ref(&x),
        &mut end,
        &mut post,
        &mass,
        &inv,
        H,
        0,
        0,
        Some(16),
        &mut st,
        std::slice::from_ref(&free),
        0.,
        Some(&mut warm),
        None,
        None,
        None,
    );
    assert_eq!((st.zones, st.zone_nodes, st.unresolved), (1, 6, 0));
    assert_eq!((st.ke, st.work_zones), (-21., -21.));
    assert_eq!(post[0][..5], [-Vec3::Z; 5]);
    assert_eq!(post[0][5], free[5]);
    assert!(end[0][5].z - end[0][0].z > GAP);
    assert_eq!(warm.touched_next.len(), 2);
    assert!(!warm.touched_next.contains(&pairs[2].k));
    if std::env::var("DAT_NOWARM").is_err() {
        assert_eq!(warm.next.get(&pairs[0].k), Some(&4.));
        assert_eq!(warm.next.get(&pairs[1].k), Some(&5.));
        assert!(!warm.next.contains_key(&pairs[2].k));
    }
}

// A leaning end of one member breaks the supporting-plane proof even
// when the midpoint impulses solve the algebra. An over-budget chain
// must go to the existing fallback whole, with no partially solved rows.
#[test]
fn uncertified_groups_leave_state_unchanged() {
    for count in [3, group::LIMIT + 1] {
        let mut x = vec![];
        let mut v = vec![];
        let mut pairs = vec![];
        for i in 0..=count {
            let dir = if i % 2 == 0 { Vec3::X } else { Vec3::Y };
            for side in [-1., 1.] {
                x.push(side * dir + GAP * i as f32 * Vec3::Z);
                v.push((count as f32 - 2. * i as f32) * Vec3::Z);
            }
            if i < count {
                let mut p = pair(2);
                p.k = [0, 1, 2, 3].map(|j| (0, 2 * i as u32 + j));
                pairs.push(p);
            }
        }
        if count == 3 {
            v[0].z += 0.25;
            v[1].z -= 0.25;
        }
        let mut end = [drift(&x, &v)];
        let mut post = [v.clone()];
        let mut warm = Warm {
            vf: post.to_vec(),
            ..Default::default()
        };
        let mut st = CcdStats::default();
        let m = [vec![1.; x.len()]];
        let hit = |b: &State| {
            pairs
                .iter()
                .enumerate()
                .filter_map(|(i, p)| detect(p, &x, b).first().map(|&(_, t)| (i, t)))
                .collect::<Vec<_>>()
        };
        assert_eq!(hit(&end).len(), count);
        assert!(!project(
            &pairs,
            std::slice::from_ref(&x),
            &mut end,
            &mut post,
            &m,
            &m,
            H,
            &mut st,
            &hit,
            std::slice::from_ref(&v),
            &mut warm
        ));
        assert_eq!(end[0], drift(&x, &v));
        assert_eq!(post[0], v);
        assert_eq!((st.zones, st.zone_nodes), (0, 0));
        assert!(warm.next.is_empty() && warm.touched_next.is_empty());
    }
}

// Two independent, simultaneous chains. The eight-row bound belongs to
// each connected group. It must survive merging groups at the last row.
#[test]
fn independent_full_chains_keep_free_motion() {
    const LINKS: usize = 8;
    let mut x = vec![];
    let mut v = vec![];
    let mut expected = vec![];
    for centre in [-3., 3.] {
        for i in 0..=LINKS {
            let dir = if i % 2 == 0 { Vec3::X } else { Vec3::Y };
            for side in [-1., 1.] {
                let dz = i as f32 - 4.;
                x.push(centre * Vec3::X + side * dir + dz * GAP * Vec3::Z);
                let strain = side * dir;
                v.push(strain - 2. * dz * Vec3::Z);
                expected.push(strain);
            }
        }
    }
    let m = [vec![1.; x.len()]];
    let mut pairs = vec![];
    for i in [0, 2, 4, 6, 1, 5, 7, 3] {
        for offset in [0, 18] {
            let mut p = pair(2);
            p.k = [0, 1, 2, 3].map(|j| (0, offset + 2 * i + j));
            pairs.push(p);
        }
    }
    let mut end = [drift(&x, &v)];
    let mut post = [v.clone()];
    let mut warm = Warm {
        vf: post.to_vec(),
        ..Default::default()
    };
    let mut st = CcdStats::default();
    resolve(
        &pairs,
        std::slice::from_ref(&x),
        &mut end,
        &mut post,
        &m,
        &m,
        H,
        0,
        0,
        Some(16),
        &mut st,
        std::slice::from_ref(&v),
        0.,
        Some(&mut warm),
        None,
        None,
        None,
    );
    assert_eq!((st.zones, st.zone_nodes, st.unresolved), (2, 36, 0));
    // Each 2 kg rod contributes (8−2i)² J of normal energy.
    assert_eq!((st.ke, st.work_zones), (-480., -480.));
    for (out, free) in post[0].iter().zip(expected) {
        assert_eq!(out.truncate(), free.truncate());
        assert!(out.z.abs() <= 64. * f64::EPSILON as f32 * 8.);
    }
    for pair in pairs {
        let i = (pair.k[0].1 % 18) / 2 + 1;
        // Sum the momenta above each cut independently.
        assert!(warm.touched_next.contains(&pair.k));
        if std::env::var("DAT_NOWARM").is_err() {
            assert_eq!(warm.next[&pair.k], (2 * i * (9 - i)) as f32);
        }
    }
}

// A mass lands exactly on the diagonal of a plate. Both finite
// triangles detect it. The same edge load must not suppress the
// extension of the edge or impart momentum to either unused corner.
#[test]
fn shared_diagonal_transmits_one_load() {
    for reverse in [false, true] {
        for stretch in [4., 0.] {
            let x = vec![-Vec3::X, Vec3::X, Vec3::Y, -Vec3::Y, GAP * Vec3::Z];
            let speeds = |u: f32| {
                vec![
                    2. * Vec3::Z - u * Vec3::X,
                    2. * Vec3::Z + u * Vec3::X,
                    Vec3::ZERO,
                    Vec3::ZERO,
                    -2. * Vec3::Z,
                ]
            };
            let free = speeds(stretch);
            let pre = speeds(-stretch);
            let mut post = [free.clone()];
            let mut end = [drift(&x, &free)];
            let m = [vec![1., 1., 1., 1., 2.]];
            let im = [vec![1., 1., 1., 1., 0.5]];
            let mut pairs = [[0, 1, 2, 4], [1, 0, 3, 4]].map(|ids| CcdPair {
                k: ids.map(|i| (0, i)),
                ..pair(3)
            });
            if reverse {
                pairs.reverse();
            }
            let mut warm = Warm {
                vf: post.to_vec(),
                moving_enabled: true,
                ..Default::default()
            };
            let mut st = CcdStats::default();
            assert!(pairs.iter().all(|p| !detect(p, &x, &end).is_empty()));
            resolve(
                &pairs,
                std::slice::from_ref(&x),
                &mut end,
                &mut post,
                &m,
                &im,
                H,
                0,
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
            // Two 2 kg sides close at 4 m/s. J=4 N s and loss=8 J.
            // Stretch reverses in the force kick, so it does zero work.
            let expected = free.iter().map(|v| v.with_z(0.)).collect::<Vec<_>>();
            assert_eq!(
                (st.ke, st.work_zones),
                (-8., -8.),
                "stretch {stretch}, post {post:?}"
            );
            assert_eq!(post[0], expected);
            assert_eq!(end[0], drift(&x, &expected));
            assert_eq!((st.dp, st.dl, st.unresolved), (0., 0., 0));
            assert!(pairs.iter().all(|p| warm.touched_next.contains(&p.k)));
            if std::env::var("DAT_NOWARM").is_err() {
                assert_eq!(warm.next.values().sum::<f32>(), 4.);
            }
        }
    }
}

// The normal and effective mass alone do not identify a load. A
// different node or even a last-bit change of the weights matters.
#[test]
fn coincident_support_requires_identical_load_and_both_clearances() {
    let x = vec![-Vec3::X, Vec3::X, Vec3::Y, -Vec3::Y, GAP * Vec3::Z];
    // The second unused corner is closing too fast to certify. The
    // shared edge impulse alone cannot keep the whole face clear.
    let v = vec![
        2. * Vec3::Z,
        2. * Vec3::Z,
        Vec3::ZERO,
        3. * Vec3::Z,
        -2. * Vec3::Z,
    ];
    let pairs = [[0, 1, 2, 4], [1, 0, 3, 4]].map(|ids| CcdPair {
        k: ids.map(|i| (0, i)),
        ..pair(3)
    });
    let m = [vec![1., 1., 1., 1., 2.]];
    let im = [vec![1., 1., 1., 1., 0.5]];
    let start = std::slice::from_ref(&x);
    let pre = std::slice::from_ref(&v);
    let [a, mut b] = pairs
        .each_ref()
        .map(|p| Row::new(p, start, pre, &m, &im, H).unwrap());
    assert!(a.same_load(&b));
    b.k.swap(0, 2);
    assert!(!a.same_load(&b));
    b.k.swap(0, 2);
    b.w[0] += f64::EPSILON;
    assert!(!a.same_load(&b));
    let mut end = [drift(&x, &v)];
    let mut post = [v.clone()];
    let mut warm = Warm {
        vf: post.to_vec(),
        moving_enabled: true,
        ..Default::default()
    };
    let hit = |b: &State| {
        pairs
            .iter()
            .enumerate()
            .filter_map(|(i, p)| detect(p, &x, b).first().map(|&(_, t)| (i, t)))
            .collect::<Vec<_>>()
    };
    assert_eq!(hit(&end).len(), 2);
    assert!(!project(
        &pairs,
        start,
        &mut end,
        &mut post,
        &m,
        &im,
        H,
        &mut CcdStats::default(),
        &hit,
        pre,
        &mut warm
    ));
    assert_eq!(end[0], drift(&x, &v));
    assert_eq!(post[0], v);
    assert!(warm.next.is_empty() && warm.touched_next.is_empty());
}

#[path = "ccd_independent_tests.rs"]
mod independent;

#[test]
fn independent_sliders_on_one_wall_are_not_a_large_cluster() {
    // More contacts than a coupled direct solve permits. Distinct masses
    // give an independently known reaction. A new hit vetoes ALL output.
    let count = group::LIMIT + 1;
    let mut x = vec![-Vec3::X - Vec3::Y, Vec3::X - Vec3::Y, Vec3::Y];
    let mut free = vec![Vec3::ZERO; 3];
    let mut masses = vec![1.; 3];
    let mut inverse = vec![0.; 3];
    let mut pairs = vec![];
    for i in 0..count {
        x.push(GAP * Vec3::Z + (i as f32 / 32.) * Vec3::X);
        free.push(Vec3::Y - 4. * Vec3::Z);
        let mass = (i + 1) as f32;
        masses.push(mass);
        inverse.push(1. / mass);
        pairs.push(CcdPair {
            k: [(0, 0), (0, 1), (0, 2), (0, 3 + i as u32)],
            ..pair(3)
        });
    }
    let before = [drift(&x, &free)];
    let mut end = before.clone();
    let mut post = [free.clone()];
    let mut st = CcdStats::default();
    let mut warm = Warm {
        vf: post.to_vec(),
        measure_rows: true,
        ..Default::default()
    };
    for reject in [true, false] {
        let hits = |b: &State| {
            let len = if reject && b != before {
                count + 1
            } else {
                count
            };
            (0..len).map(|q| (q, 0.)).collect()
        };
        let ok = project(
            &pairs,
            std::slice::from_ref(&x),
            &mut end,
            &mut post,
            std::slice::from_ref(&masses),
            std::slice::from_ref(&inverse),
            H,
            &mut st,
            &hits,
            std::slice::from_ref(&free),
            &mut warm,
        );
        assert_eq!(ok, !reject);
        if reject {
            assert_eq!(end, before);
            assert_eq!(post[0], free);
            assert_eq!(st.fixed_row_impulse, DVec3::ZERO);
            assert!(warm.next.is_empty() && warm.touched_next.is_empty());
            assert_eq!(st.zones, 0);
        }
    }
    assert_eq!(st.zones, count as u64);
    assert_eq!(
        st.fixed_row_impulse,
        -2. * (count * (count + 1)) as f64 * DVec3::Z
    );
    for i in 3..x.len() {
        assert_eq!(post[0][i], Vec3::Y);
        assert_eq!(end[0][i], x[i] + H * Vec3::Y);
    }
}

#[path = "ccd_loaded_tests.rs"]
mod loaded;
