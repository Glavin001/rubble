//! A zone in pure rigid motion needs zero internal impulse. Spin is
//! observable even for a line of nodes, except about the line itself.
use super::*;

fn check(points: [Vec3; 4], mass: f32, omega: Vec3, translation: Vec3) {
    let ids = [(0, 0), (0, 1), (0, 2), (0, 3)];
    let h = 0.0005;
    let x0 = vec![points.to_vec()];
    let mut x1 = x0.clone();
    let u = Vec3::new(0.25, -0.125, 0.5);
    let initial = points.map(|p| u + omega.cross(p - translation));
    let mut vel = vec![initial.to_vec()];
    assert!(rigid_zone(
        &ids,
        &x0,
        &mut x1,
        &mut vel,
        &[vec![mass; 4]],
        &[vec![1. / mass; 4]],
        h
    ));
    let rotate = glam::DQuat::from_scaled_axis(omega.as_dvec3() * f64::from(h));
    for (j, p) in points.iter().enumerate() {
        let expected = translation.as_dvec3()
            + rotate * (*p - translation).as_dvec3()
            + u.as_dvec3() * f64::from(h);
        assert!(
            vel[0][j].distance(initial[j]) < 2e-6,
            "rigid velocity {:?} changed to {:?}",
            initial[j],
            vel[0][j]
        );
        assert!(
            x1[0][j].as_dvec3().distance(expected) < 5e-7,
            "wrong rigid drift"
        );
    }
}

#[test]
fn rigid_rotation_survives_scale_and_rank() {
    let origin = Vec3::new(0.5, 0.25, -1.);
    for scale in [0.125, 0.00390625] {
        for mass in [1., 0.0078125] {
            let points = [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y].map(|p| origin + p * scale);
            check(points, mass, Vec3::new(4., -2., 1.), origin);
        }
    }
    for line in [Vec3::X, Vec3::new(1., 2., -1.)] {
        check(
            [-3., -1., 1., 3.].map(|x| origin + line * (x / 64.)),
            1.,
            Vec3::new(2., 3., 4.),
            origin,
        );
    }
    check(
        [-3., -1., 1., 3.].map(|x| origin + Vec3::new(3., 5., -7.) * (x / 64.)),
        7.3,
        Vec3::new(2., 3., 4.),
        origin,
    );
    check([origin; 4], 1., Vec3::Y, origin);
}

// Symmetric unequal masses on a line approaching their common centre.
// Projection removes only the axial closing speed, leaving L and P alone.
#[test]
fn rotating_rod_loses_only_axial_energy() {
    let ids = [(0, 0), (0, 1), (0, 2), (0, 3)];
    let m = [1., 3., 3., 1.];
    let drift = Vec3::new(0.25, -0.125, 0.5);
    let omega = Vec3::new(0., 3., 4.);
    let r = [-3., -1., 1., 3.].map(|a| Vec3::X * (a / 64.));
    let initial = r.map(|p| drift + omega.cross(p) - 5. * p);
    let mut vel = vec![initial.to_vec()];
    let x = vec![r.to_vec()];
    assert!(rigid_zone(
        &ids,
        &x,
        &mut x.clone(),
        &mut vel,
        &[m.to_vec()],
        &[m.map(|a| 1. / a).to_vec()],
        0.0005
    ));
    let mut loss = 0.;
    for j in 0..4 {
        let expected = drift + omega.cross(r[j]);
        assert!(vel[0][j].distance(expected) < 2e-6);
        loss += 0.5 * m[j] * (initial[j].length_squared() - vel[0][j].length_squared());
    }
    // 1/2 * 5² * (2*9 + 2*3) / 64² J
    assert!((loss - 300. / 4096.).abs() < 1e-6);
}
