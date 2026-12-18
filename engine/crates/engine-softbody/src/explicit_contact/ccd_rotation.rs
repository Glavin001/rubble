use glam::Vec3;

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
    use glam::{DMat3, DVec3};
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
    if moment == 0. {
        return Vec3::ZERO;
    }
    let inertia = DMat3::IDENTITY - outer * moment.recip();
    let rhs = angular / moment;
    if inertia.determinant() <= 32. * f64::EPSILON {
        rhs.as_vec3()
    } else {
        (inertia.inverse() * rhs).as_vec3()
    }
}
