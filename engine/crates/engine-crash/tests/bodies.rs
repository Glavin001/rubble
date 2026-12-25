//! Rigid bodies against exact answers, and against sheets.

use engine_crash::{crossing::in_step, Material, Model, Sim};
use glam::{DQuat, DVec3};

/// A spinning plate's axis circles its steady angular momentum at the textbook rate L/I₁.
#[test]
fn a_spinning_plate_wobbles_as_euler_says() {
    let mut m = Model::default();
    let part = m.part("plate");
    let (body, _) = m.block([1.0, 2.0, 3.0], [0.4, 0.1, 0.4], 20.0, 1e-3, part);
    let b = &mut m.bodies[body as usize];
    // Twice as hard to turn about its own axis (y) as about the others, nearly.
    let (across, along) = (b.inertia[0], b.inertia[1]);
    b.spin = [8.0, 30.0, 0.0];
    b.velocity = [3.0, 0.0, 0.0];
    let mut s = Sim::new(&m);
    let (p0, l0) = s.momentum();
    let e0 = s.kinetic();
    let l = DVec3::new(across * 8.0, along * 30.0, 0.0);
    let dt = 1.0 / 16000.0;
    for _ in 0..16000 {
        s.step(dt);
    }
    // R(t) = turn(L/I₁ · t about L) · turn(spin about its own axis left over).
    let own = 30.0 * (1.0 - along / across);
    let theory = DQuat::from_scaled_axis(l / across) * DQuat::from_rotation_y(own);
    let off = theory.angle_between(s.frames.all[0].turn);
    println!(
        "after {:.1} turns, {:.4} degrees off",
        l.length() / across / std::f64::consts::TAU,
        off.to_degrees()
    );
    assert!(off < 1e-3, "{off}");
    let (p, l) = s.momentum();
    assert!((p - p0).length() < 1e-9 && (l - l0).length() < 1e-9 * l0.length());
    assert!((s.kinetic() / e0 - 1.0).abs() < 1e-6);
    assert!((s.x[0] - s.frames.all[0].x).length() < 0.29);
}

/// A tilted block's corner strikes a slippery wall. Nothing can absorb the blow, so it leaves
/// as a perfectly elastic one: J = 2 v / (1/m + r×n · I⁻¹ r×n). Short steps, because the formula
/// has no time for the block to turn while it touches.
#[test]
fn a_corner_blow_is_elastic() {
    let mut m = Model::default();
    let steel = m.material(Material::mild());
    let part = m.part("all");
    let wall = m.sheet(
        [-0.5, 0.0, -0.5],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        1,
        1,
        2e-3,
        steel,
        part,
    );
    m.fixed.extend(&wall);
    let (kg, size) = (50.0, [0.3, 0.2, 0.25]);
    let (_, ids) = m.block([0.0; 3], size, kg, 2e-3, part);
    let tilt = DQuat::from_euler(glam::EulerRot::XYZ, 0.5, 0.3, 0.6);
    let low = ids
        .iter()
        .map(|&i| (tilt * DVec3::from(m.points[i as usize])).y)
        .fold(0.0, f64::min);
    let up = DVec3::Y * (0.02 - low);
    for &i in &ids {
        m.points[i as usize] = (tilt * DVec3::from(m.points[i as usize]) + up).to_array();
    }
    let b = &mut m.bodies[0];
    let own = glam::DMat3::from_diagonal(DVec3::new(b.inertia[0], b.inertia[1], b.inertia[2]));
    let r = glam::DMat3::from_quat(tilt);
    let i = r * own * r.transpose();
    b.inertia = [
        i.x_axis.x, i.y_axis.y, i.z_axis.z, i.x_axis.y, i.y_axis.z, i.z_axis.x,
    ];
    b.at = up.to_array();
    b.velocity = [1.0, -10.0, 0.5];
    let mut s = Sim::new(&m);
    s.contact.rough.0.fill(0.0);
    let corner = *ids
        .iter()
        .min_by(|a, b| s.x[**a as usize].y.total_cmp(&s.x[**b as usize].y))
        .unwrap();
    let e0 = s.kinetic();
    while s.time < 0.004 {
        s.step(1.0 / 256000.0);
    }
    let f = &s.frames.all[0];
    let arm = DVec3::from(m.points[corner as usize]) - up;
    let a = arm.cross(DVec3::Y);
    let j = 2.0 * 10.0 / (1.0 / kg + a.dot(i.inverse() * a));
    // It tumbles on afterwards, so its spin wanders; its angular momentum does not.
    let (v, l) = (DVec3::new(1.0, -10.0 + j / kg, 0.5), a * j);
    println!(
        "{:?} against {v:?}; {:?} against {l:?}; energy {:.6}",
        f.v,
        f.whirl,
        s.kinetic() / e0
    );
    assert!((f.v - v).length() < 0.01 * 10.0);
    assert!((f.whirl - l).length() < 0.01 * l.length());
    assert!((s.kinetic() / e0 - 1.0).abs() < 1e-3);
}

/// Solid blocks thrown at each other, and at a sheet that dents, at car-crash speeds: nothing
/// crosses, momentum and spin stay, contact takes nothing but friction.
#[test]
fn blocks_and_sheets_at_speed() {
    let mut m = Model::default();
    let steel = m.material(Material::mild());
    let part = m.part("all");
    let sheet = m.sheet(
        [-0.4, -0.4, 0.0],
        [0.8, 0.0, 0.0],
        [0.0, 0.8, 0.0],
        6,
        6,
        1e-3,
        steel,
        part,
    );
    m.set_velocity(sheet, [0.0, 0.0, 5.0]);
    for (at, v, spin) in [
        ([0.05, 0.02, 0.4], [0.0, 0.0, -50.0], [20.0, 10.0, 0.0]),
        ([-0.03, 0.06, -0.5], [2.0, 0.0, 50.0], [0.0, -30.0, 5.0]),
        ([0.36, 0.05, 0.45], [-55.0, 0.0, 0.0], [0.0, 0.0, 60.0]),
    ] {
        let (b, _) = m.block(at, [0.25, 0.2, 0.15], 40.0, 2e-3, part);
        m.bodies[b as usize].velocity = v;
        m.bodies[b as usize].spin = spin;
    }
    let mut s = Sim::new(&m);
    let dt = 0.9 * s.stable_step();
    let tris: Vec<[u32; 3]> = m.tris.iter().map(|t| t.v).collect();
    let (p0, l0) = s.momentum();
    while s.time < 0.02 {
        let from = s.x.clone();
        s.step(dt);
        let c = in_step(&tris, &from, &s);
        assert!(c.is_empty(), "{:.3} ms: {:?}", s.time * 1e3, c[0]);
    }
    let l = s.ledger;
    let share = |e: f64| 100.0 * e / l.start;
    println!(
        "bent {:.1} %, friction {:.1} %, contact {:.4} %, gap {:.3} %, outside {:.5} %, {} pressed",
        share(l.plastic),
        share(l.friction),
        share(l.contact),
        share(l.gap()),
        share(l.outside),
        s.contact.tally.pressing
    );
    assert!(l.plastic > 0.0 && share(l.contact).abs() < 0.1 && share(l.gap()).abs() < 1.0);
    assert!(share(l.outside).abs() < 1e-6);
    let (p, turn) = s.momentum();
    let off = [
        (p - p0).length() / 2000.0,
        (turn - l0).length() / l0.length(),
    ];
    println!("momentum off by {:.1e}, spin by {:.1e}", off[0], off[1]);
    // The metal's forces are 32-bit.
    assert!(off[0] < 1e-8 && off[1] < 1e-6, "{off:?}");
}

/// Two things in the same place have no sides: say so, do not guess.
#[test]
#[should_panic(expected = "surfaces touch as the run starts")]
fn a_scene_that_starts_touching_is_refused() {
    let mut m = Model::default();
    let part = m.part("all");
    m.block([0.0; 3], [0.2; 3], 10.0, 1e-3, part);
    m.block([0.2, 0.03, 0.01], [0.2; 3], 10.0, 1e-3, part);
    Sim::new(&m).step(1e-5);
}
