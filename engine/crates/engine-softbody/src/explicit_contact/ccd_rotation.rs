use glam::{DMat3, DVec3, Vec3};

/// Solve Iω = L after scaling I by its second moment. The original
/// determinant has units kg³ m⁶ and cannot determine rank on its own.
/// For collinear nodes I = S (Id − uuᵀ), S = Σ m |r|². L is orthogonal
/// to the line u. L/S is the minimum-norm spin, including the observable
/// rotation around either transverse axis.
pub(super) fn small_zone_spin(
    nodes: &[(usize, u32)],
    x: &[Vec<Vec3>],
    v: &[Vec<Vec3>],
    masses: &[Vec<f32>],
) -> Vec3 {
    moments(nodes, x, v, masses).2.as_vec3()
}

fn moments(
    nodes: &[(usize, u32)],
    x: &[Vec<Vec3>],
    v: &[Vec<Vec3>],
    masses: &[Vec<f32>],
) -> (DVec3, DVec3, DVec3) {
    let (b0, n0) = nodes[0];
    let origin = x[b0][n0 as usize].as_dvec3();
    let boost = v[b0][n0 as usize].as_dvec3();
    let samples = || {
        nodes.iter().map(|&(b, n)| {
            let j = n as usize;
            (
                x[b][j].as_dvec3() - origin,
                v[b][j].as_dvec3() - boost,
                f64::from(masses[b][j]),
            )
        })
    };
    let (mut mass, mut centre, mut drift) = (0., DVec3::ZERO, DVec3::ZERO);
    for (p, speed, m) in samples() {
        mass += m;
        centre += p * m;
        drift += speed * m;
    }
    centre /= mass;
    drift /= mass;
    let mut moment = 0.;
    let mut outer = DMat3::ZERO;
    let mut angular = DVec3::ZERO;
    for (p, speed, m) in samples() {
        let r = p - centre;
        moment += m * r.length_squared();
        outer += DMat3::from_cols(r * r.x, r * r.y, r * r.z) * m;
        angular += r.cross(speed - drift) * m;
    }
    centre += origin;
    drift += boost;
    if moment == 0. {
        return (centre, drift, DVec3::ZERO);
    }
    let mobility = mobility(outer, moment);
    (centre, drift, mobility * (angular / moment))
}

/// The inverse of the inertia over the second moment. For a line of nodes, the inverse across it.
fn mobility(outer: DMat3, moment: f64) -> DMat3 {
    let inertia = DMat3::IDENTITY - outer * moment.recip();
    if inertia.determinant() <= 32. * f64::EPSILON {
        DMat3::IDENTITY
    } else {
        inertia.inverse()
    }
}

pub(super) fn precise_zone(
    nodes: &[(usize, u32)],
    x0: &[Vec<Vec3>],
    x1: &mut [Vec<Vec3>],
    v: &mut [Vec<Vec3>],
    m: &[Vec<f32>],
    h: f32,
) -> bool {
    let (centre, drift, omega) = moments(nodes, x0, v, m);
    let dt = f64::from(h);
    if omega.length() * dt > 1. {
        return false;
    }
    let rotation = glam::DQuat::from_scaled_axis(dt * omega);
    for &(b, i) in nodes {
        let j = i as usize;
        let r = x0[b][j].as_dvec3() - centre;
        x1[b][j] = (centre + drift * dt + rotation * r).as_vec3();
        v[b][j] = (drift + omega.cross(r)).as_vec3();
    }
    true
}

/// The most a zone's own motion is followed in one step (rad): past it the motion is not known to
/// the bar on energy, and the caller counts the zone as unresolved.
const FURTHEST: f64 = 500.;

/// A zone that turns by more than a radian in the step, as two edges pressed along each other do:
/// they lie within a millimetre of one line, and what is left of their speeds spins them about it
/// at tens of thousands of radians a second. It moves as the free rigid body it is. The momentum
/// about its centre stays as it was and the spin follows from it as the body turns, so momentum,
/// spin and energy are those of the projection, and no node goes farther than its speed takes it.
/// Nothing in the zone can cross, however far it turns. False past [`FURTHEST`]: not moved.
pub(super) fn turning_zone(
    nodes: &[(usize, u32)],
    x0: &[Vec<Vec3>],
    x1: &mut [Vec<Vec3>],
    v: &mut [Vec<Vec3>],
    m: &[Vec<f32>],
    h: f32,
) -> bool {
    let (centre, drift, omega) = moments(nodes, x0, v, m);
    let arm = |&(b, i): &(usize, u32)| {
        (
            x0[b][i as usize].as_dvec3() - centre,
            f64::from(m[b][i as usize]),
        )
    };
    let (mut moment, mut outer, mut angular) = (0., DMat3::ZERO, DVec3::ZERO);
    for (r, m) in nodes.iter().map(arm) {
        moment += m * r.length_squared();
        outer += DMat3::from_cols(r * r.x, r * r.y, r * r.z) * m;
        angular += r.cross(omega.cross(r)) * m;
    }
    let dt = f64::from(h);
    let far = omega.length() * dt;
    if moment == 0. || !(far <= FURTHEST) {
        return false;
    }
    let (inverse, momentum) = (mobility(outer, moment), angular / moment);
    let spin = |q: glam::DQuat| q * (inverse * (q.conjugate() * momentum));
    // q' = (spin, 0) q / 2, by the fourth-order Runge-Kutta rule at a twentieth of a radian.
    let rate = |q: glam::DQuat| glam::DQuat::from_vec4((spin(q) * 0.5).extend(0.)) * q;
    let steps = (far / 0.05).ceil();
    let step = dt / steps;
    let mut q = glam::DQuat::IDENTITY;
    for _ in 0..steps as u32 {
        let at = |d: glam::DQuat, by: f64| (q + d * by).normalize();
        let a = rate(q);
        let b = rate(at(a, 0.5 * step));
        let c = rate(at(b, 0.5 * step));
        let d = rate(at(c, step));
        q = at(a + (b + c) * 2. + d, step / 6.);
    }
    let omega = spin(q);
    for &(b, i) in nodes {
        let j = i as usize;
        let r = q * (x0[b][j].as_dvec3() - centre);
        x1[b][j] = (centre + drift * dt + r).as_vec3();
        v[b][j] = (drift + omega.cross(r)).as_vec3();
    }
    true
}

/// Two bonnet edges of 0.8 m, half a millimetre apart, struck past each other at 20 m/s: 40 rad a
/// step about their common line. As in the 56 km/h head-on that let them through.
#[test]
fn two_edges_along_each_other_turn_about_their_line_without_crossing() {
    let ids = [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(b, i): (usize, u32)| (b, i));
    let gap = Vec3::new(0., 3.0e-4, -2.0e-4);
    let edge = [Vec3::new(-0.4, 0.8, 0.), Vec3::new(0.4, 0.803, -0.004)];
    let x0 = [
        edge.to_vec(),
        edge.map(|p| p + gap + Vec3::Z * p.x * 1e-3).to_vec(),
    ];
    let m = [vec![0.7, 0.5], vec![0.6, 0.8]];
    let start = [
        vec![Vec3::new(-3., 8., 9.), Vec3::new(2., 5., -7.)],
        vec![Vec3::new(3., -4., -8.), Vec3::new(-1., 3., 12.)],
    ];
    let (mut x1, mut v) = (x0.clone(), start.clone());
    assert!(
        !precise_zone(&ids, &x0, &mut x1, &mut v, &m, 0.0005),
        "within a radian: no case for this"
    );
    assert!(turning_zone(&ids, &x0, &mut x1, &mut v, &m, 0.0005));
    let sums = |x: &[Vec<Vec3>], v: &[Vec<Vec3>]| {
        ids.iter()
            .fold((DVec3::ZERO, DVec3::ZERO, 0.), |s, &(b, i)| {
                let i = i as usize;
                let (p, u, m) = (x[b][i].as_dvec3(), v[b][i].as_dvec3(), f64::from(m[b][i]));
                (
                    s.0 + u * m,
                    s.1 + p.cross(u) * m,
                    s.2 + 0.5 * m * u.length_squared(),
                )
            })
    };
    let (a, b) = (sums(&x0, &start), sums(&x1, &v));
    assert!((a.0 - b.0).length() < 1e-5, "momentum {} to {}", a.0, b.0);
    // (the drift of the centre carries no spin of its own, so the sums about the origin agree)
    assert!((a.1 - b.1).length() < 1e-5, "spin {} to {}", a.1, b.1);
    assert!(b.2 <= a.2, "energy {} to {}", a.2, b.2);
    let far =
        |x: &[Vec<Vec3>], p: (usize, usize), q: (usize, usize)| x[p.0][p.1].distance(x[q.0][q.1]);
    let side = |x: &[Vec<Vec3>]| {
        let [a, b, c, d] = [x[0][0], x[0][1], x[1][0], x[1][1]].map(|p| p.as_dvec3());
        (b - a).cross(d - c).dot(c - a)
    };
    for p in ids {
        for q in ids {
            let (p, q) = ((p.0, p.1 as usize), (q.0, q.1 as usize));
            assert!(
                (far(&x0, p, q) - far(&x1, p, q)).abs() < 5e-7,
                "{p:?} to {q:?} changed"
            );
        }
        assert!(x1[p.0][p.1 as usize].distance(x0[p.0][p.1 as usize]) < 0.0005 * 20.);
    }
    assert!(side(&x0) * side(&x1) > 0., "through each other");
}

/// The centre lies three quarters of one f32 ULP from the first
/// endpoint. Rounding the centre before taking moments shifts both
/// endpoints' transverse velocities, creating a net impulse.
#[test]
fn translated_rod_preserves_momentum_about_a_sub_ulp_centre() {
    let ids = [(0, 0), (0, 1)];
    let x0 = [vec![Vec3::X * 4096., Vec3::X * (4096. + 1. / 2048.)]];
    let m = [vec![128., 384.]];
    let r = [-3., 1.].map(|a| Vec3::X * (a / 8192.));
    let drift = Vec3::new(3., -2., 1.);
    let omega = Vec3::new(0., 3., 4.);
    let expected = r.map(|a| drift + omega.cross(a));
    let mut x1 = x0.clone();
    let mut v = [r.map(|a| drift + omega.cross(a) - 5. * a).to_vec()];
    let initial = v.clone();
    assert!(!precise_zone(&ids, &x0, &mut x1, &mut v, &m, 0.25));
    assert_eq!(v, initial);
    assert_eq!(x1, x0);
    assert!(precise_zone(&ids, &x0, &mut x1, &mut v, &m, 0.0005));
    assert_eq!(v[0], expected);
    let moments = |v: &[Vec<Vec3>]| {
        let p = |i: usize| v[0][i].as_dvec3() * f64::from(m[0][i]);
        (
            p(0) + p(1),
            r[0].as_dvec3().cross(p(0)) + r[1].as_dvec3().cross(p(1)),
        )
    };
    assert_eq!(moments(&v), moments(&initial));
}
