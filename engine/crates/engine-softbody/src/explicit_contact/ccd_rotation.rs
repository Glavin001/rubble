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
    let inertia = DMat3::IDENTITY - outer * moment.recip();
    let rhs = angular / moment;
    let omega = if inertia.determinant() <= 32. * f64::EPSILON {
        rhs
    } else {
        inertia.inverse() * rhs
    };
    (centre, drift, omega)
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
