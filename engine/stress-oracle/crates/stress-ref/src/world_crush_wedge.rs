//! Integrate the distributed normal dashpot on an inclined contact.
//! The footprint is a rectangle but the overlapping volume is a triangular
//! prism. The projected area centre is L/6 away from the volume centre.
use super::*;

#[test]
fn distributed_pressure_uses_the_patch_centroid() {
    let (width, length, height) = (0.2, 0.3, 0.003);
    let block = Polytope::cuboid(
        Vec3::ZERO,
        Mat3::IDENTITY,
        Vec3::new(length / 2., width / 2., height / 2.),
        OWNER_A,
    );
    let mut law = LayerLaw {
        coupled_rocking: true,
        k_n: 1e8,
        k_t: 0.,
        restitution: 0.5,
        friction: 0.,
        m_red: 10.,
        i_red: 1.,
        elastic_scale: 1.,
        elastic: None,
    };
    let log = law.restitution.ln();
    let zeta = -log / (std::f64::consts::PI.powi(2) + log * log).sqrt();
    let c = 2. * zeta * (law.k_n * width * length * law.m_red).sqrt();
    let dt = 1e-5;
    for sign in [-1., 1., 0.] {
        let normal = Vec3::new(sign * height / length, 0., 1.);
        let wedge = if sign == 0. {
            block.clone()
        } else {
            block.clip(normal / normal.norm(), 0., OWNER_B)
        };
        let patch = LayerContact::with_normal(&wedge, Vec3::Z).unwrap();
        let arm = sign * length / 6.;
        let second = length * length / 12. + arm * arm;
        let height_mean = if sign == 0. { height } else { height / 2. };
        let preload = law.k_n * width * length * height_mean;
        assert!((patch.centroid.x + arm).abs() < 1e-14);
        law.elastic = None;
        for (vz, wy) in [(-0.2, 0.), (0., 1.), (-0.2, 1.), (0.2, -1.)] {
            // The local outward velocity at x from the volume centroid
            // is vz - wy*x. Integrate force, moment and heat separately.
            let force = preload - c * (vz - wy * arm);
            let moment = c * (arm * vz - second * wy);
            let heat = c * (vz * vz - 2. * vz * wy * arm + second * wy * wy) * dt;
            let result = layer_force(
                &law,
                &patch,
                Vec3::Z * vz,
                Vec3::Y * wy,
                Stick::default(),
                dt,
            );
            assert!((result.force - Vec3::Z * force).norm() < 1e-8);
            assert!(
                (result.moment - Vec3::Y * moment).norm() < 1e-9,
                "sign {sign} vz {vz} wy {wy}: got {:?}, expected y torque {moment}",
                result.moment
            );
            assert!((result.dissipated - heat).abs() < 1e-12);
        }
        // For a uniform preload, prescribe pure opening at twice
        // the cancellation speed. No tension or residual couple.
        law.elastic = Some(Elastic {
            force: preload,
            moment: -Vec3::Y * (arm * preload),
            stored: preload * height_mean / 2.,
        });
        let vz = 2. * preload / c;
        let off = layer_force(&law, &patch, Vec3::Z * vz, Vec3::ZERO, Stick::default(), dt);
        assert_eq!((off.force, off.moment), (Vec3::ZERO, Vec3::ZERO));
        assert!((off.dissipated - preload * vz * dt).abs() < 1e-10);
    }
}
