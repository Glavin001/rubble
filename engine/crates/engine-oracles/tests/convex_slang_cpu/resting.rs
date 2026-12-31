//! Hulls and boxes at rest on a face.
use super::*;

#[test]
fn resting_box_on_hull_gives_four_point_face_manifold() {
    let mut s = Scene::new();
    let base = s.body(Vec3::ZERO, Quat::IDENTITY);
    s.add(base, Shape::Hull(ConvexHull::cuboid(Vec3::new(2.0, 0.5, 2.0)), 1.0), Vec3::ZERO, Quat::IDENTITY);
    let top = s.body(Vec3::new(0.1, 0.5 + 0.25 - 0.004, -0.05), Quat::from_rotation_y(0.3));
    s.add(top, Shape::Box(Vec3::new(0.4, 0.25, 0.3)), Vec3::ZERO, Quat::IDENTITY);
    let cands = s.candidates(&Default::default());
    let out = run(&s, &cands);
    check(&s, &cands, &out, "resting box");
    assert_eq!(out.contacts.len(), 4, "box face on hull face keeps four corners");
    for c in &out.contacts {
        assert!((Vec3::from_array(c.normal) - Vec3::Y).length() < 1e-4);
        assert!((c.c0_n - MARGIN + 0.004).abs() < 1e-4, "depth {}", c.c0_n - MARGIN);
    }
}

/// A wheel on one flat of its tread, a brick and a plank, standing on ground 400 m across.
/// Their level edges and the ground's rim give the ground's normal again as their cross
/// product, and only round-off separates that axis from the ground's face. A contact is one
/// place: its two points differ along the normal alone, and lie on the piece. (One wheel in
/// twenty got its contact on the rim, 200 m from a parked car: the friction row then pulled
/// it sideways at the limit, and the load at the points' middle turned it with 5e5 N m,
/// which broke the car.)
#[test]
fn a_piece_on_wide_ground_touches_it_under_itself() {
    let half_ground = 200.0f32;
    let flat = std::f32::consts::PI / 12.0;
    let on_its_tread = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2) * Quat::from_rotation_y(flat);
    let pieces = [
        ("wheel", Shape::Hull(prism(12, 0.32, 0.1), 1.0), 0.32 * flat.cos(), 0.42, on_its_tread),
        ("brick hull", Shape::Hull(ConvexHull::cuboid(Vec3::new(0.2, 0.1, 0.1)), 1.0), 0.1, 0.25, Quat::IDENTITY),
        ("brick", Shape::Box(Vec3::new(0.2, 0.1, 0.1)), 0.1, 0.25, Quat::IDENTITY),
        ("plank", Shape::Box(Vec3::new(2.0, 0.02, 0.1)), 0.02, 2.01, Quat::IDENTITY),
    ];
    let mut bad = Vec::new();
    for (name, shape, height, reach, stands) in pieces {
        let mut seed = 5u32;
        let (mut far, mut few, mut worst) = (0, 0, 0.0f32);
        for _ in 0..300 {
            let mut s = Scene::new();
            s.flags = FLAGS_STRIKE_WINDOW;
            let ground = s.body(Vec3::new(0.0, -0.5, 0.0), Quat::IDENTITY);
            let g = s.add(ground, Shape::Box(Vec3::new(half_ground, 0.5, half_ground)), Vec3::ZERO, Quat::IDENTITY);
            // Gaps and tilts from round-off (1e-8) to 1e-4, either way.
            let mut tiny = || (rng(&mut seed) - 0.5).signum() * 10f32.powf(-8.0 + 4.0 * rng(&mut seed));
            let (gap, tilt) = (tiny(), Vec3::new(tiny(), 0.0, tiny()));
            let at = Vec3::new((rng(&mut seed) - 0.5) * 40.0, height + gap, (rng(&mut seed) - 0.5) * 40.0);
            // Half of them square to the ground's edges.
            let heading = if rng(&mut seed) < 0.5 { 0.0 } else { rng(&mut seed) * std::f32::consts::TAU };
            let body = s.body(at, Quat::from_scaled_axis(tilt) * Quat::from_rotation_y(heading) * stands);
            let p = s.add(body, shape.clone(), Vec3::ZERO, Quat::IDENTITY);
            s.bodies[body as usize].linear_vel = [0.0, -0.1, 0.0];
            s.bodies[body as usize].flags |= BODY_CCD;
            let out = run_narrowphase(&s, &[(g, p)]);
            let contacts = pair_contacts(&s, &out, g, p);
            // Two boxes meet only once they touch (`collideBoxes`); a hull's flat a hair above
            // the ground keeps its corners' contacts.
            few += u32::from(contacts.len() < 3 && matches!(shape, Shape::Hull(..)));
            let apart = contacts.iter().map(|&(a, b, n, _)| ((b - a) - n * (b - a).dot(n)).length()).fold(0.0f32, f32::max);
            worst = worst.max(apart);
            far += u32::from(apart > 1e-3 || contacts.iter().any(|c| (c.1 - at).length() > reach));
        }
        eprintln!("300 of {name}: {far} touch elsewhere (points up to {worst} m apart), {few} on fewer than 3 points");
        if (far, few) != (0, 0) {
            bad.push((name, far, few));
        }
    }
    assert!(bad.is_empty(), "(piece, contacts off it, lying flat on fewer than 3 points): {bad:?}");
}
