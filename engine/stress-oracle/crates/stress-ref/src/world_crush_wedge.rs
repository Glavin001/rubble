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
        bulk_stiffness: None,
        rolling_inertia: None,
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

/// A uniform pressure field has a single work coordinate. Rotating about
/// the centre of a rectangular footprint has zero first-order volume rate.
/// Combined translation and rotation at the same volume rate must produce
/// the same pressure wrench. The angle and handedness can change the arm.
#[test]
fn uniform_pressure_resists_only_the_volume_rate() {
    let (width, length, height) = (0.2, 0.3, 0.003);
    let stock = 0.4 * width;
    let area = length * width;
    let block = Polytope::cuboid(
        Vec3::ZERO,
        Mat3::IDENTITY,
        Vec3::new(length / 2., width / 2., height / 2.),
        OWNER_A,
    );
    let modulus = 1e8;
    let preload = 1e4;
    let k = modulus * area * area / stock;
    let mass = 10.;
    let restitution: f64 = 0.5;
    let log = restitution.ln();
    let zeta = -log / (std::f64::consts::PI.powi(2) + log * log).sqrt();
    let c = 2. * zeta * (mass * k).sqrt();
    let dt = 1e-5;
    for sign in [-1., 1.] {
        let normal = Vec3::new(sign * height / length, 0., 1.);
        let wedge = block.clip(normal / normal.norm(), 0., OWNER_B);
        let patch = LayerContact::with_normal(&wedge, Vec3::Z).unwrap();
        let arm = sign * length / 6.;
        let law = LayerLaw {
            bulk_stiffness: Some(k),
            rolling_inertia: None,
            coupled_rocking: true,
            k_n: modulus,
            k_t: 0.,
            restitution,
            friction: 0.,
            m_red: mass,
            i_red: 1.,
            elastic_scale: 1.,
            elastic: Some(Elastic {
                force: preload,
                moment: -Vec3::Y * (preload * arm),
                stored: preload * preload / (2. * k),
            }),
        };
        for rate in [0., -0.2, 0.2, 2. * preload / c] {
            for wy in [-1., 0., 1.] {
                let vz = rate + arm * wy;
                let result = layer_force(
                    &law,
                    &patch,
                    Vec3::Z * vz,
                    Vec3::Y * wy,
                    Stick::default(),
                    dt,
                );
                let f = (preload - c * rate).max(0.);
                assert!((result.force - Vec3::Z * f).norm() < 1e-8);
                assert!(
                    (result.moment + Vec3::Y * (f * arm)).norm() < 1e-9,
                    "rate {rate}, expected {}, got {}",
                    -f * arm,
                    result.moment.y
                );
                assert!((result.dissipated - (preload - f) * rate * dt).abs() < 1e-12);
                assert!(result.dissipated >= 0.);
            }
        }
    }
}

/// Same footprint and lever as the settling wall block, with the pressure
/// patch centred and fully seated. Instantaneous rolling keeps the mean
/// normal velocity zero. Opposite sides still do work against the damper.
#[test]
fn rolling_at_constant_load_resists_both_axes() {
    let (length, width, half_height) = (0.4_f64, 0.2, 0.23);
    let area = length * width;
    let mass = area * 2. * half_height * 2400.;
    let weight = mass * 9.81;
    let modulus = 1e8;
    let depth = weight / (modulus * area);
    let restitution: f64 = 0.5;
    let log = restitution.ln();
    let damping = -2. * log * (mass * modulus * area).sqrt()
        / (std::f64::consts::PI.powi(2) + log * log).sqrt();
    let law = LayerLaw {
        bulk_stiffness: None,
        rolling_inertia: None,
        coupled_rocking: true,
        k_n: modulus,
        k_t: 0.,
        restitution,
        friction: 0.,
        m_red: mass,
        i_red: 1.,
        elastic_scale: 1.,
        elastic: None,
    };
    let dt = 1e-5;
    for yaw in [0., 0.73] {
        let frame = Quat::from_axis_angle(Vec3::Z, yaw).to_mat3();
        let patch = Polytope::cuboid(
            Vec3::ZERO,
            frame,
            Vec3::new(length, width, depth) * 0.5,
            OWNER_A,
        );
        let contact = LayerContact::with_normal(&patch, Vec3::Z).unwrap();
        for (wx, wy) in [
            (0., 0.),
            (0.01, 0.),
            (0., 0.01),
            (-0.01, 0.02),
            (0.01, -0.02),
        ] {
            let w = frame * Vec3::new(wx, wy, 0.);
            let r = -Vec3::Z * half_height;
            let v_centre = -w.cross(r);
            let out = layer_force(
                &law,
                &contact,
                v_centre + w.cross(r),
                w,
                Stick::default(),
                dt,
            );
            // v_normal = wx*y - wy*x. Integral of x*y vanishes.
            // The two mean squares are L²/12 and W²/12, so the torque
            // at equal rates must differ by a factor of four.
            let moment = frame
                * Vec3::new(
                    -damping * wx * width * width / 12.,
                    -damping * wy * length * length / 12.,
                    0.,
                );
            let heat = damping * dt * ((wx * width).powi(2) + (wy * length).powi(2)) / 12.;
            assert!((out.force - Vec3::Z * weight).norm() < 1e-9);
            assert!((out.moment - moment).norm() < 1e-11);
            assert!((out.dissipated - heat).abs() < 1e-15);
            let power = out.force.dot(v_centre) + (out.moment + r.cross(out.force)).dot(w);
            assert!((power * dt + heat).abs() < 1e-15);
        }
    }
}

/// A shallow, partly loaded face has a moving edge. At constant compressed
/// volume V = w s L²/2, where s is the slope, the support line x=L/2
/// follows L ∝ 1/√s. Differentiate that line at fixed load to predict
/// angular stiffness. Use the same uniform reduced mass distribution as
/// the translational dashpot. Units are SI throughout.
#[test]
fn rolling_wedge_uses_the_moving_edge_tangent() {
    let width = 0.2;
    let load = 866.4192;
    let mass = 44.16;
    let restitution: f64 = 0.2;
    let log = restitution.ln();
    let zeta = -log / (std::f64::consts::PI.powi(2) + log * log).sqrt();
    for (length, slope) in [(0.39, 0.007), (0.28, 0.014)] {
        let height = slope * length;
        let volume = width * slope * length * length / 2.;
        let x = |s: f64| 0.5 * (2. * volume / (s * width)).sqrt();
        let ds = slope * 1e-5;
        let angular = load * (x(slope - ds) - x(slope + ds)) / (2. * ds);
        let inertia = mass * length * length / 12.;
        let damping = 2. * zeta * (angular * inertia).sqrt();
        for sign in [-1., 1.] {
            let block = Polytope::cuboid(
                Vec3::ZERO,
                Mat3::IDENTITY,
                Vec3::new(length, width, height) * 0.5,
                OWNER_A,
            );
            let n = Vec3::new(sign * slope, 0., 1.);
            let wedge = block.clip(n / n.norm(), 0., OWNER_B);
            let patch = LayerContact::with_normal(&wedge, Vec3::Z).unwrap();
            let arm = sign * length / 6.;
            let law = LayerLaw {
                bulk_stiffness: None,
                rolling_inertia: Some(inertia),
                coupled_rocking: true,
                k_n: 5e10,
                k_t: 0.,
                restitution,
                friction: 0.,
                m_red: mass,
                i_red: 1.,
                elastic_scale: 1.,
                elastic: Some(Elastic {
                    force: load,
                    moment: -Vec3::Y * (load * arm),
                    stored: 0.5 * load * load / (5e10 * width * length),
                }),
            };
            for rate in [-3e-5, 3e-5] {
                let dt = 1e-5;
                let outcome = layer_force(
                    &law,
                    &patch,
                    Vec3::Z * (arm * rate),
                    Vec3::Y * rate,
                    Stick::default(),
                    dt,
                );
                let moment = outcome.moment.y + load * arm;
                assert!((outcome.force.z - load).abs() < 1e-9);
                assert!(
                    (moment + damping * rate).abs() < 1e-10,
                    "expected {} N m, observed {moment} N m",
                    -damping * rate
                );
                assert!((outcome.dissipated - damping * rate * rate * dt).abs() < 1e-17);
            }
        }
    }
}
