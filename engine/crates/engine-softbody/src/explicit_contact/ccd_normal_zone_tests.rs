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
        16,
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
