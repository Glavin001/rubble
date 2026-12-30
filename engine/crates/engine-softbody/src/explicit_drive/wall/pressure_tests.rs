use super::*;
use crate::explicit_drive::wall::Rim;
use glam::Vec3;

const RIM: Rim = Rim {
    radius: 0.2,
    half: 0.1,
};

fn authored() -> JbeamPressureWheel {
    let mut pw = JbeamPressureWheel {
        node2: 1,
        ..Default::default()
    };
    for (name, value) in [
        ("pressurePSI", 32.),
        ("radius", 0.3362),
        ("tireWidth", 0.21),
    ] {
        pw.values.insert(name.into(), value);
    }
    pw
}

fn cell() -> Chamber {
    Chamber::new(&authored(), 0.3362, 0.21, RIM).unwrap()
}

fn patch(plane: f32) -> StaticBox {
    StaticBox {
        lo: Vec3::new(-1., -1., plane),
        hi: Vec3::new(1., 1., plane + 0.1),
    }
}

#[test]
fn only_matching_inflated_wheels() {
    let mut p = authored();
    assert!(Chamber::new(&p, 0.33, 0.21, RIM).is_none());
    assert!(Chamber::new(&p, 0.3362, 0.2, RIM).is_none());
    p.flags.insert("hasTire".into(), false);
    assert!(Chamber::new(&p, 0.3362, 0.21, RIM).is_none());
    p.flags.clear();
    for value in [0., -1., f32::NAN, f32::INFINITY] {
        p.values.insert("pressurePSI".into(), value);
        assert!(Chamber::new(&p, 0.3362, 0.21, RIM).is_none());
    }
    p.values.remove("pressurePSI");
    assert!(Chamber::new(&p, 0.3362, 0.21, RIM).is_none());
}

#[test]
fn face_load_is_pressure_times_area_and_off_before_touch() {
    let ch = cell();
    let x = [-DVec3::X * 0.125, DVec3::X * 0.125];
    let zero = ch.load(x, &patch(ch.radius as f32));
    assert_eq!(zero.energy, 0.);
    assert_eq!(zero.force, [DVec3::ZERO; 2]);
    let p = ch.load(x, &patch(0.25));
    let chord = 2. * (ch.radius.powi(2) - 0.25f64.powi(2)).sqrt();
    let dv = (ch.radius.powi(2) * (0.25 / ch.radius).acos() - 0.125 * chord) * 2. * ch.half;
    let gauge = ch.absolute * ch.volume / (ch.volume - dv) - ATMOSPHERE as f64;
    assert!(gauge > 32. * PSI as f64);
    let expected = DVec3::NEG_Z * chord * ch.half * gauge;
    for f in p.force {
        assert!((expected - f).length() < 1e-8);
    }
}

#[test]
fn oblique_force_and_moment_equal_work_gradient() {
    let ch = cell();
    for (axis, plane) in [
        (DVec3::new(0.8, 0., 0.6), 0.28),
        (DVec3::new(0.9, 0.32, -0.25), 0.25),
        (DVec3::X, 0.25),
    ] {
        let x = [-axis * 0.125, axis * 0.125];
        let wall = patch(plane);
        let load = ch.load(x, &wall);
        let total = load.force[0] + load.force[1];
        assert_eq!(total.truncate().length(), 0.);
        assert!(total.z < 0.);
        for i in 0..2 {
            for d in [DVec3::X, DVec3::Y, DVec3::Z] {
                let energy = |step| {
                    let mut shifted = x;
                    shifted[i] += d * step;
                    ch.load(shifted, &wall).energy
                };
                let diff = (energy(-1e-6) - energy(1e-6)) / 2e-6;
                assert!(
                    (diff - load.force[i].dot(d)).abs() < 1e-3,
                    "{diff} {:?}",
                    load.force[i].dot(d)
                );
            }
        }
    }
}

#[test]
#[should_panic(expected = "does not cover")]
fn no_full_patch_on_a_post() {
    let mut w = patch(0.25);
    w.hi.x = 0.08;
    cell().load([-DVec3::X * 0.125, DVec3::X * 0.125], &w);
}

#[test]
fn free_wheel_releases_load_without_an_added_damper() {
    // Two equal 20 kg hubs, no spin, beams or other forces. At this
    // incident speed the tyre rebounds before the rim reaches the wall.
    let ch = cell();
    let wall = patch(0.35);
    let h = crate::explicit_beams::STEP as f64;
    let mut pos = 0.;
    let mut speed = 5.;
    let mut peak = 0.0f64;
    for _ in 0..200 {
        let x = [-0.125, 0.125].map(|a| DVec3::new(a, 0., pos));
        let load = ch.load(x, &wall);
        peak = peak.max(load.energy);
        speed += h * (load.force[0].z + load.force[1].z) / 40.;
        pos += h * speed;
        assert!(pos + (RIM.radius as f64) < wall.lo.z as f64);
    }
    assert!(peak > 490. && speed < 0. && pos < 0.);
    let residual = 0.5 * 40. * speed * speed - 500.;
    println!("2 kHz free tyre, 500 J initial, {peak:.4} J peak gas, {residual:+.4} J residual");
    assert!(residual.abs() < 1.);
}
