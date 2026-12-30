use super::*;

fn tyre(axis: Vec3) -> Tyre {
    Tyre {
        x: [-axis * 0.125, axis * 0.125],
        mass: [24.0, 5.0],
        radius: 0.32,
        half: 0.105,
    }
}

fn wall(plane: f32) -> StaticBox {
    StaticBox {
        lo: Vec3::new(-1., -1., plane),
        hi: Vec3::new(1., 1., plane + 0.001),
    }
}

#[test]
fn two_shoulders_stop_at_the_face_without_spending_tangential_energy() {
    let tyre = tyre(Vec3::X);
    // Thin enough to cross in one step. Keep the available free travel.
    let obstacle = wall(tyre.radius + STEP * 6.);
    let v = [Vec3::new(3., 2., 20.); 2];
    let dp = tyre.contact(v, Vec3::Z, obstacle).unwrap();
    for i in 0..2 {
        let out = v[i] + dp[i] / tyre.mass[i];
        assert!((out - Vec3::new(3., 2., 6.)).length() < 1e-4, "{out:?}");
        assert!(tyre.radius + STEP * out.z <= obstacle.lo.z + f32::EPSILON);
    }
}

#[test]
fn oblique_contact_has_the_moment_of_the_hit_and_only_spends_normal_work() {
    let axis = Vec3::new(0.8, 0., 0.6);
    let tyre = tyre(axis);
    let normal = Vec3::Z;
    let shoulder = tyre.half * axis + tyre.radius * Vec3::new(-0.6, 0., 0.8);
    let v = [Vec3::new(2., -3., 20.); 2];
    let dp = tyre
        .contact(v, normal, wall(shoulder.z + STEP * 2.))
        .unwrap();
    let impulse = dp[0] + dp[1];
    assert!(impulse.z < 0.);
    assert!(impulse.cross(normal).length() < 1e-4);
    let torque = tyre.x[0].cross(dp[0]) + tyre.x[1].cross(dp[1]);
    assert!((torque - shoulder.cross(impulse)).length() < 1e-4);
    let loss = -dot(v, dp)
        - 0.5 * (dp[0].length_squared() / tyre.mass[0] + dp[1].length_squared() / tyre.mass[1]);
    let inverse_mass = (dp[0].length_squared() / tyre.mass[0]
        + dp[1].length_squared() / tyre.mass[1])
        / impulse.length_squared();
    assert!(
        loss > 0. && loss <= 0.5 * 20. * 20. / inverse_mass + 0.001,
        "{loss}"
    );
}

#[test]
fn finite_face_clearance_retreat_and_existing_overlap_are_force_free() {
    let tyre = tyre(Vec3::X);
    let v = [Vec3::Z * 20.; 2];
    let mut obstacle = wall(tyre.radius);
    assert_eq!(
        tyre.contact(v, Vec3::Z, wall(tyre.radius + STEP * 22.)),
        None
    );
    assert_eq!(tyre.contact(v, Vec3::Z, wall(tyre.radius - 0.01)), None);
    assert_eq!(tyre.contact(v.map(|x| -x), Vec3::Z, obstacle), None);
    obstacle.lo.x = tyre.half + 0.001;
    assert_eq!(tyre.contact(v, Vec3::Z, obstacle), None);
}

#[test]
fn rotating_axle_stays_in_contact_across_steps() {
    // S11 108 km/h half-wall, left front, +27 ms. After the initial
    // strike the axle turns while loaded. The tangent-plane-only solve
    // puts this shoulder just inside and the next step can miss it.
    let tyre = Tyre {
        x: [
            Vec3::new(0.69712484, 0.35421783, 3.6041613),
            Vec3::new(0.945263, 0.354692, 3.603386),
        ],
        radius: 0.3362,
        half: 0.105,
        mass: [29.3345, 9.7885],
    };
    let v = [
        Vec3::new(-6.9116335, 3.3204248, 0.7182843),
        Vec3::new(-4.060412, -0.056151748, 0.8184012),
    ];
    let plane = 3.9403;
    let dp = tyre.contact(v, Vec3::Z, wall(plane)).unwrap();
    let x = [0, 1].map(|k| tyre.x[k] + STEP * (v[k] + dp[k] / tyre.mass[k]));
    let axis = (x[1] - x[0]).normalize();
    let radius = tyre.radius * (1. - axis.z * axis.z).sqrt();
    let support = (x[0].z + x[1].z) * 0.5 + (radius + tyre.half * axis.z.abs());
    assert!(support <= plane, "{support}");
    let next = Tyre { x, ..tyre };
    assert!(next.contact([Vec3::Z; 2], Vec3::Z, wall(plane)).is_some());
}

#[test]
fn ground_allows_tyre_travel_then_stops_the_metal_rim() {
    let mut rim = tyre(Vec3::X);
    rim.radius = 0.2;
    rim.half = 0.10;
    let h = -3.125;
    let v = [Vec3::new(16., -10., 2.); 2];
    rim.x.iter_mut().for_each(|p| p.y = h + 0.25);
    assert!(rim.contact(v, Vec3::NEG_Y, ground(h)).is_none());
    rim.x
        .iter_mut()
        .for_each(|p| p.y = h + rim.radius + 3. * STEP);
    let dp = rim.contact(v, Vec3::NEG_Y, ground(h)).unwrap();
    for i in 0..2 {
        let out = v[i] + dp[i] / rim.mass[i];
        assert_eq!((out.x, out.z), (16., 2.));
        assert!((out.y + 3.).abs() < 0.001);
        assert!((rim.x[i].y + STEP * out.y - rim.radius - h).abs() < 1e-6);
    }
    assert!(rim.contact(v.map(|u| -u), Vec3::NEG_Y, ground(h)).is_none());
}

#[test]
fn upright_rim_is_a_late_stop_and_preserves_tangential_motion() {
    // The face lies between the metal and the outer radius. With no
    // pneumatic model the rim alone can spend no energy at this depth.
    let tyre = tyre(Vec3::X);
    let rim = Tyre {
        radius: 0.20,
        half: 0.10,
        ..tyre
    };
    let v = [Vec3::new(18., -3., 23.); 2];
    let obstacle = wall(0.27);
    assert!(rim.contact(v, Vec3::Z, obstacle).is_none());
    let plane = rim.radius + STEP * 5.;
    let dp = rim.contact(v, Vec3::Z, wall(plane)).unwrap();
    let mut loss = 0.;
    for i in 0..2 {
        let after = v[i] + dp[i] / rim.mass[i];
        assert!((after - Vec3::new(18., -3., 5.)).length() < 1e-4);
        assert!(rim.radius + STEP * after.z <= plane + f32::EPSILON);
        loss += 0.5 * rim.mass[i] * (v[i].length_squared() - after.length_squared());
    }
    let target = 0.5 * (rim.mass[0] + rim.mass[1]) * (23. * 23. - 5. * 5.);
    assert!((loss - target).abs() < 0.01);
}
