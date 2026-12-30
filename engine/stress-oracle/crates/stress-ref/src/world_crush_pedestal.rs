use super::*;

pub(super) fn pedestal(spatial: bool) {
    let mut s = new_scene("pedestal", "Rolling on a fully seated crushed joint");
    s.sim.methods = crate::scene::Methods::proven();
    s.sim.methods.set("finite_volume_crush", true).unwrap();
    let m = oracle_concrete(None);
    let h = Vec3::new(0.2, 0.1, 0.23);
    let support = h + Vec3::new(0.025, 0.025, 0.);
    let area = 4. * h.x * h.y;
    let load = 2. * h.z * area * m.density * (-s.gravity[2]);
    let stroke = 2. * m.fracture_energy.compression / m.compressive_strength;
    let k =
        m.youngs_modulus * area / ((1. - m.poisson_ratio.powi(2)) * (h.norm() + support.norm()));
    let d = stroke + load / k;
    s.materials.insert("wall".into(), m);
    let mut lower = chunk(-Vec3::Z * support.z, support, "wall");
    lower.support = Support::Fixed;
    s.bodies.push(body("support", vec![lower], vec![]));
    s.bodies
        .push(body("block", vec![chunk(Vec3::Z * h.z, h, "wall")], vec![]));
    let w = World::new(&s);
    let a = w.chunk_box(0, 0);
    let pa = polytope_of(&a, OWNER_A);
    for angle in [-0.002_f64, 0., 0.002] {
        let b = OBox {
            center: Vec3::Z * ((h.z - d) * angle.cos()),
            rotation: Quat::from_axis_angle(Vec3::Y, angle).to_mat3(),
            ..w.chunk_box(1, 0)
        };
        let pb = polytope_of(&b, OWNER_B);
        let volume = pa.intersect(&pb).mass_properties().unwrap().volume;
        assert!((volume / area - d).abs() < 1e-12);
        // Previously crushed corner is clear. Only the bulk carries load.
        let mut budget = Budget::new(area, 0.);
        if spatial {
            let flat = OBox {
                center: Vec3::Z * (h.z - stroke),
                ..w.chunk_box(1, 0)
            };
            budget.capture(
                &a,
                &flat,
                &pa.intersect(&polytope_of(&flat, OWNER_B)),
                Vec3::Z,
            );
        }
        let tip = Stick {
            budget: Some(budget),
            crushed: stroke,
            indent: 3. * stroke,
            ..Default::default()
        };
        let (_, p, out, _) = pair_layer_contact(
            &w.solver,
            &s,
            ContactKey::Pair(0, 0, 1, 0),
            tip,
            (&a, Some(&pa)),
            (&b, Some(&pb)),
            w.substep_dt(),
        )
        .unwrap();
        let torque = -((p - b.center).cross(out.force) + out.moment);
        if spatial {
            // On the tilted base at material coordinate x, the immersed
            // thickness is d + x tan(theta). Integrate 1, x and z over
            // the prism and differentiate at FIXED centre height.
            let (sin, cos) = angle.sin_cos();
            let t = angle.tan();
            let dd = -(h.z - d) * t;
            let r = h.x * h.x / 3.;
            let bx = r * t;
            let dbx = r / (cos * cos);
            let bz = 0.5 * (d * d + r * t * t) - h.z * d;
            let dbz = (d - h.z) * dd + t * dbx;
            let ax = cos * bx + sin * bz;
            let dax = cos * (dbx + bz) + sin * (dbz - bx);
            let mut expected = 0.;
            let mut energy = 0.;
            for (u, du) in [
                (ax / support.x, dax / support.x),
                (bx / h.x, dbx / h.x),
                (0., 0.),
                (0., 0.),
            ] {
                for sign in [-1., 1.] {
                    let over = (d + sign * u - stroke).max(0.);
                    expected -= k / 8. * over * (dd + sign * du);
                    energy += k / 16. * over * over;
                }
            }
            println!(
                "Spatial tilt {angle} rad. Expected {expected} N m, measured {}, stored {} J",
                torque.y, out.stored
            );
            assert!((out.stored - energy).abs() < 1e-8);
            assert!((torque - Vec3::Y * expected).norm() < 1e-6);
            if angle != 0. {
                assert!(torque.y * angle < 0.);
            } else {
                assert!((out.force + Vec3::Z * load).norm() < 1e-5);
            }
            continue;
        }
        // The immersed prism cuts the horizontal surface over A/cos θ.
        let normal_load = load / angle.cos();
        let expected = normal_load * (h.z - d) * angle.sin();
        println!(
            "Tilt {angle} rad. Predicted uniform pressure moment {expected} N m, observed {}",
            torque.y
        );
        assert!((out.force + Vec3::Z * normal_load).norm() < 1e-5);
        assert!((torque - Vec3::Y * expected).norm() < 1e-7);
    }
}
