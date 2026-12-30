//! `World::set_motion_totals`: the bodies' mass, momentum and energy added up on the GPU are
//! what the host gets from the bodies themselves, on every platform, while bodies come and go.
use rubble::*;

fn world() -> World {
    let def = WorldDef { capacity: WorldCapacity { max_bodies: 9000, max_colliders: 9000, ..WorldCapacity::default() }, enable_sleep: false, ..WorldDef::default() };
    let mut w = World::new(GpuContext::Default, &def).unwrap();
    w.set_motion_totals(true);
    w
}

fn step(w: &mut World) -> MotionTotals {
    w.step().unwrap();
    w.poll_blocking().unwrap().pop().unwrap().motion_totals.expect("a step that ran has its totals")
}

/// The same sums on the host, in f64.
fn by_hand(w: &World) -> (u32, [f64; 6]) {
    let (mut n, mut s) = (0, [0.0f64; 6]);
    for b in w.sim().download_bodies().iter().filter(|b| b.inv_mass > 0.0 && b.flags & 2 == 0) {
        let (m, v) = (1.0 / f64::from(b.inv_mass), b.linear_vel.map(f64::from));
        let spin = glam::Quat::from_array(b.orientation).conjugate() * glam::Vec3::from(b.angular_vel);
        let turning: f64 = (0..3).filter(|&a| b.inv_inertia[a] > 0.0).map(|a| f64::from(spin[a]).powi(2) / f64::from(b.inv_inertia[a])).sum();
        let v2: f64 = v.iter().map(|x| x * x).sum();
        n += 1;
        (0..3).for_each(|a| s[a] += m * v[a]);
        s[3] += m;
        s[4] += 0.5 * (m * v2 + turning);
        s[5] = s[5].max(v2.sqrt());
    }
    (n, s)
}

fn agree(w: &World, t: MotionTotals) {
    let (n, s) = by_hand(w);
    assert_eq!(t.bodies, n);
    let got = [t.momentum[0], t.momentum[1], t.momentum[2], t.mass, t.kinetic_energy, t.fastest];
    // A sum of 64 terms three deep, in f32: within 2e-5 of the largest it could be.
    let most = [s[3] * s[5], s[3] * s[5], s[3] * s[5], s[3], s[4], s[5]];
    for (k, (g, h)) in got.iter().zip(s).enumerate() {
        assert!((f64::from(*g) - h).abs() <= 2e-5 * most[k].max(1e-6), "sum {k}: {g} on the GPU, {h} from the bodies");
    }
}

fn ball(w: &mut World, at: [f32; 3], v: [f32; 3], mass: f32) -> BodyId {
    let b = w.create_body(&BodyDef { linear_velocity: v, ..BodyDef::dynamic(at) }).unwrap();
    let density = mass / (4.0 / 3.0 * std::f32::consts::PI * 0.125);
    w.create_sphere_shape(b, &ShapeDef { density, ..ShapeDef::default() }, [0.0; 3], 0.5).unwrap();
    b
}

#[test]
fn the_totals_follow_the_bodies_as_they_come_and_go() {
    let mut w = world();
    assert_eq!(step(&mut w), MotionTotals::default(), "nothing in the world");
    // Past two levels of the sum (64 x 64 bodies), each with a velocity of its own.
    let balls: Vec<_> = (0..5000).map(|i| {
        let (x, z) = ((i % 100) as f32, (i / 100) as f32);
        ball(&mut w, [2.0 * x, 50.0, 2.0 * z], [x * 0.1, 0.0, -z * 0.2], 1.0 + (i % 7) as f32)
    }).collect();
    let before = step(&mut w);
    assert_eq!(before.bodies, 5000);
    agree(&w, before);
    // One step's fall is m g h, less nothing: nothing touches.
    let after = step(&mut w);
    agree(&w, after);
    let (fell, g) = (after.momentum[1] - before.momentum[1], w.sim().params().gravity_y);
    let expected = before.mass * g / 60.0;
    assert!((fell - expected).abs() < 1e-3 * expected.abs(), "momentum gained {fell}, m g h {expected}");
    for b in &balls[..1200] {
        w.destroy_body(*b).unwrap();
    }
    let fewer = step(&mut w);
    assert_eq!(fewer.bodies, 3800);
    agree(&w, fewer);
    ball(&mut w, [0.0, 90.0, 0.0], [0.0, 0.0, 200.0], 500.0);
    let more = step(&mut w);
    assert_eq!(more.bodies, 3801);
    assert!((more.fastest - 200.0).abs() < 0.5);
    agree(&w, more);
}

#[test]
fn a_collision_keeps_the_momentum_and_gains_no_energy() {
    let mut w = world();
    w.set_gravity([0.0; 3]).unwrap();
    ball(&mut w, [-3.0, 5.0, 0.0], [8.0, 0.0, 0.0], 40.0);
    ball(&mut w, [3.0, 5.2, 0.1], [-5.0, 0.0, 0.0], 10.0);
    let start = step(&mut w);
    let mut least = start.kinetic_energy;
    for _ in 0..60 {
        let t = step(&mut w);
        // (Against the start: a contact in progress holds energy like a spring and gives it back.)
        assert!(t.kinetic_energy <= start.kinetic_energy * (1.0 + 1e-5), "energy rose from {} to {} J", start.kinetic_energy, t.kinetic_energy);
        least = least.min(t.kinetic_energy);
        for a in 0..3 {
            assert!((t.momentum[a] - start.momentum[a]).abs() < 0.02 * start.momentum[0], "momentum {:?}, was {:?}", t.momentum, start.momentum);
        }
    }
    assert!(least < 0.9 * start.kinetic_energy, "they never met");
}

#[test]
fn off_costs_nothing_and_says_nothing() {
    let mut w = world();
    w.set_motion_totals(false);
    ball(&mut w, [0.0, 5.0, 0.0], [0.0; 3], 1.0);
    w.step().unwrap();
    assert!(w.poll_blocking().unwrap().pop().unwrap().motion_totals.is_none());
}
