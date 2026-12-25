//! What holds things together: its load, its strength, and what happens when it lets go.

use engine_crash::model::{Anchor, Mount, Section, Spot, Tie, Weld};
use engine_crash::{crossing::in_step, Material, Model, Sim};
use glam::DVec3;

const DT: f64 = 1.0 / 16000.0;

/// A block of `kg` and `size` at `at`.
fn block(m: &mut Model, at: [f64; 3], size: [f64; 3], kg: f64) -> u32 {
    let part = m.part("block");
    m.block(at, size, kg, 1e-3, part).0
}
fn spot(at: [f64; 3], normal: [f64; 3], pull: f64, shear: f64) -> Spot {
    Spot {
        at,
        normal,
        pull,
        shear,
        open: [1e-3; 2],
        rate: 0.0,
    }
}

/// A shelf on a wall: four spots, 0.1 m apart in y and z, carry its weight and stop it tipping.
fn shelf(strength: f64) -> Sim {
    let mut m = Model::default();
    let wall = block(&mut m, [-0.11, 0.0, 0.0], [0.2; 3], 1.0);
    m.bodies[wall as usize].fixed = true;
    let shelf = block(&mut m, [0.21, 0.0, 0.0], [0.4, 0.2, 0.2], 10.0);
    let spots = [[-0.05, -0.05], [0.05, -0.05], [0.05, 0.05], [-0.05, 0.05]];
    m.welds.push(Weld {
        bodies: [wall, shelf],
        spots: spots
            .map(|[y, z]| spot([0.0, y, z], [1.0, 0.0, 0.0], strength, strength))
            .into(),
    });
    let mut s = Sim::new(&m);
    s.gravity = DVec3::new(0.0, 0.0, -10.0);
    s
}

#[test]
fn a_weld_knows_its_load() {
    let mut s = shelf(1e6);
    for _ in 0..100 {
        s.step(DT);
    }
    let [f, t] = s.joints.seams[0].load;
    println!("{f:?} N, {t:?} N m");
    assert!((f - DVec3::new(0.0, 0.0, 100.0)).length() < 1e-9);
    assert!((t - DVec3::new(0.0, -21.0, 0.0)).length() < 1e-9);
    assert!(s.frames.all.len() == 1);
}

/// The shelf tips about its lower spots, pressed shut, and the upper two pull, 0.1 m above them.
/// The lower ones have their strength left to carry the weight, 50 N each, and to pry a little.
#[test]
fn a_weld_tears_at_its_strength() {
    let (up, pry) = (f64::hypot(0.1, 0.008), 0.008);
    let (least, most) = (21.0 / (2.0 * up + 2.0 * pry), 21.0 / (2.0 * up));
    for (strength, torn) in [(1.02 * most, 0), (0.98 * least, 4)] {
        let mut s = shelf(strength);
        for _ in 0..16000 {
            s.step(DT);
        }
        println!(
            "{strength:.1} N a spot: {} spots torn, {} frames",
            s.joints.torn[0],
            s.frames.all.len()
        );
        assert_eq!(s.joints.torn[0], torn);
        let fell = s.frames.all.last().unwrap().x.z;
        assert!(if torn > 0 { fell < -3.0 } else { fell == 0.0 });
    }
}

/// Four blocks welded in a ring, tumbling too fast for their welds: they fly apart and lose
/// nothing.
#[test]
fn flying_apart_loses_nothing() {
    let mut m = Model::default();
    let at = [[0.2, 0.0], [0.0, 0.2], [-0.2, 0.0], [0.0, -0.2]];
    let mut ids = Vec::new();
    for (k, [x, y]) in at.into_iter().enumerate() {
        let kg = [3.0, 1.0, 5.0, 2.0][k];
        ids.push(block(&mut m, [x, y, 0.0], [0.1, 0.15, 0.08], kg));
    }
    let (v, spin) = (DVec3::new(20.0, 3.0, -5.0), DVec3::new(10.0, 5.0, 60.0));
    for &b in &ids {
        let b = &mut m.bodies[b as usize];
        b.velocity = (v + spin.cross(b.at.into())).to_array();
        b.spin = spin.to_array();
    }
    for k in 0..4 {
        let (a, b) = (
            DVec3::from(m.bodies[k].at),
            DVec3::from(m.bodies[(k + 1) % 4].at),
        );
        let n = (b - a).to_array();
        // One weld is weaker, so the ring opens first and then breaks up.
        let f = if k == 2 { 300.0 } else { 900.0 };
        m.welds.push(Weld {
            bodies: [ids[k], ids[(k + 1) % 4]],
            spots: vec![spot(((a + b) * 0.5).to_array(), n, f, f)],
        });
    }
    let mut s = Sim::new(&m);
    let (p0, l0) = s.momentum();
    let e0 = s.kinetic();
    let mut frames = 1;
    for _ in 0..1600 {
        s.step(DT);
        if s.frames.all.len() != frames {
            frames = s.frames.all.len();
            println!("{:.2} ms: {frames} frames", s.time * 1e3);
        }
    }
    let ((p, l), e) = (s.momentum(), s.kinetic());
    let off = [
        (p - p0).length() / p0.length(),
        (l - l0).length() / l0.length(),
        (e / e0 - 1.0).abs(),
    ];
    println!("momentum, spin, energy off by {off:?}; {:?}", s.ledger);
    assert!(frames > 2);
    assert!(off[0] < 1e-12 && off[1] < 1e-12 && off[2] < 1e-5, "{off:?}");
}

/// A rail is welded to a plate at two stations and carries a weight on its free end. The plate
/// holds both stations still, but the rail goes on between them: the welds take the turning load
/// by one pushing up and the other down, as they would in a car, and hardly by prying.
#[test]
fn a_rail_shares_what_its_welds_carry() {
    let (apart, out, kg) = (0.15, 0.4, 30.0);
    let mut m = Model::default();
    let plate = block(&mut m, [0.075, -0.1, 0.0], [0.2, 0.05, 0.1], 1.0);
    m.bodies[plate as usize].fixed = true;
    let (steel, part) = (m.material(Material::mild()), m.part("rail"));
    let section = m.section(Section::boxed(0.05, 0.08, 1.5e-3));
    let path = [0.0, apart, apart + out].map(|x| [x, 0.0, 0.0]);
    let (at, _) = m.member(&path, [0.0, 1.0, 0.0], section, steel, part);
    m.bodies[at[2] as usize].mass = kg;
    m.bodies[at[2] as usize].inertia = [0.01, 0.01, 0.01, 0.0, 0.0, 0.0];
    for k in 0..2 {
        m.welds.push(Weld {
            bodies: [plate, at[k]],
            spots: vec![spot([path[k][0], -0.04, 0.0], [0.0, 1.0, 0.0], 8e3, 8e3)],
        });
    }
    let mut s = Sim::new(&m);
    s.damping = 0.5;
    s.gravity = DVec3::new(0.0, -10.0, 0.0);
    // The mean over some swings: the weight at rest on it.
    let (mut sum, n) = ([[DVec3::ZERO; 2]; 2], 16000);
    for _ in 0..n {
        s.step(DT);
        for (a, seam) in sum.iter_mut().zip(&s.joints.seams) {
            *a = [
                a[0] + seam.load[0] / n as f64,
                a[1] + seam.load[1] / n as f64,
            ];
        }
    }
    let [inner, outer] = sum;
    println!("{inner:.1?} and {outer:.1?}");
    assert_eq!(s.joints.torn, [0, 0]);
    // Both together: the weight and the rail's own, and their lever about the inner weld.
    let own = 10.0 * 0.26 * 1.5e-3 * 7850.0 * (apart + out);
    let weight = 10.0 * kg + own;
    let up = inner[0].y + outer[0].y;
    let turn = apart * outer[0].y + inner[1].z + outer[1].z;
    assert!((up / weight - 1.0).abs() < 0.02, "{up} N");
    let lever = (weight - 0.5 * own) * (apart + out);
    assert!((turn / lever - 1.0).abs() < 0.02, "{turn} N m of {lever}");
    let prying = (inner[1].z.abs() + outer[1].z.abs()) / lever;
    assert!(prying < 0.1, "{prying} of it by prying");
}

/// A block on four rubber mounts bounces at the textbook pitch and keeps its energy.
#[test]
fn a_mounted_engine_bounces_at_its_own_pitch() {
    let mut m = Model::default();
    let ground = block(&mut m, [0.0, 0.0, -0.3], [1.0, 1.0, 0.2], 1.0);
    m.bodies[ground as usize].fixed = true;
    let engine = block(&mut m, [0.0, 0.0, 0.2], [0.5, 0.4, 0.4], 200.0);
    m.bodies[engine as usize].velocity = [0.0, 0.0, 0.5];
    for [x, y] in [[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]] {
        let ends = [Anchor::Body(ground), Anchor::Body(engine)];
        m.mounts
            .push(Mount::rubber(ends, [x, y, 0.0], 3e5, 1e5, 1e3));
    }
    let mut s = Sim::new(&m);
    s.damping = 0.0;
    let (mut up, mut crossings) = (true, Vec::new());
    let mut gap: f64 = 0.0;
    while s.time < 0.5 {
        s.step(DT);
        let z = s.frames.all[1].x.z - 0.2;
        if up && z < 0.0 {
            crossings.push(s.time);
        }
        up = z >= 0.0;
        gap = gap.max(s.ledger.gap().abs() / s.ledger.start);
    }
    let n = crossings.len() - 1;
    let pitch = n as f64 / (crossings[n] - crossings[0]);
    let theory = (4.0 * 3e5f64 / 200.0).sqrt() / std::f64::consts::TAU;
    println!("{pitch:.3} Hz, theory {theory:.3}; gap {gap:.1e}");
    assert!((pitch / theory - 1.0).abs() < 0.01);
    assert!(gap < 1e-3);
}

/// A door on two hinges swings about them freely, right round, and on nothing else.
#[test]
fn a_door_swings_on_its_hinges() {
    let mut m = Model::default();
    let post = block(&mut m, [0.0, 0.0, -0.7], [0.1, 0.1, 0.2], 1.0);
    m.bodies[post as usize].fixed = true;
    let door = block(&mut m, [0.5, 0.0, 0.0], [0.9, 0.04, 1.0], 25.0);
    // About the hinges' line at x = 0, starting at 4 rad/s.
    m.bodies[door as usize].spin = [0.0, 0.0, 4.0];
    m.bodies[door as usize].velocity = [0.0, 2.0, 0.0];
    for z in [-0.4, 0.4] {
        let ends = [Anchor::Body(post), Anchor::Body(door)];
        m.mounts.push(Mount::hinge(
            ends,
            [0.0, 0.0, z],
            [0.0, 0.0, 1.0],
            2e4,
            100.0,
        ));
    }
    let mut s = Sim::new(&m);
    let e0 = s.kinetic();
    // Half a turn and a bit: 3.4 rad.
    while s.time < 0.85 {
        s.step(DT);
    }
    let f = &s.frames.all[1];
    let turned = 2.0 * f.turn.z.atan2(f.turn.w);
    let load = s.mounts[0].load();
    let pull = DVec3::new(load[0], load[1], load[2]).length();
    println!(
        "turned {turned:.4} rad, tilted {:.1e}, energy {:.6}, hinge carries {pull:.1} N",
        f.turn.x.hypot(f.turn.y),
        s.kinetic() / e0
    );
    assert!((turned - 3.4).abs() < 0.01);
    assert!(f.turn.x.hypot(f.turn.y) < 1e-3);
    assert!((s.kinetic() / e0 - 1.0).abs() < 1e-3);
    // m ω² r, shared by two.
    assert!((pull / (0.5 * 25.0 * 16.0 * 0.5) - 1.0).abs() < 0.05);
}

/// Pulled slowly with a force that grows, a mount gives way at its strength, takes the work it
/// was given to take, and breaks.
#[test]
fn a_mount_yields_and_breaks() {
    let mut m = Model::default();
    let wall = block(&mut m, [0.0, 0.0, 0.2], [0.2; 3], 1.0);
    m.bodies[wall as usize].fixed = true;
    let load = block(&mut m, [0.0, 0.0, -0.2], [0.2; 3], 50.0);
    let ends = [Anchor::Body(wall), Anchor::Body(load)];
    m.mounts
        .push(Mount::rubber(ends, [0.0; 3], 1e6, 600.0, 30.0));
    let mut s = Sim::new(&m);
    let mut at = 0.0;
    while !s.mounts[0].broken {
        // 50 kg reach 600 N at 12 m/s².
        s.gravity.z = -10.0 * s.time;
        let load = s.mounts[0].load()[2].abs();
        at = f64::max(at, load);
        s.step(DT);
        assert!(s.time < 3.0);
    }
    let l = s.ledger;
    println!(
        "held {at:.1} N, broke at {:.2} s after {:.1} J; gap {:.2} J",
        s.time,
        l.plastic,
        l.gap()
    );
    assert!((at / 600.0 - 1.0).abs() < 1e-6 && s.time > 1.2);
    assert!((l.plastic - 30.0).abs() < 1.0);
    assert!(l.gap().abs() < 0.1);
}

/// Six light things in a row on a wall, held by nothing but mounts that should not give, fall
/// sideways and are caught. They have all of what a step can carry to be held by, so they hardly
/// give, and the row swings without gaining anything.
#[test]
fn light_things_are_held_firmly() {
    const KG: f64 = 0.1;
    const G: f64 = 300.0;
    let mut m = Model::default();
    let wall = block(&mut m, [0.0; 3], [0.1; 3], 1.0);
    m.bodies[wall as usize].fixed = true;
    let mut last = wall;
    for k in 1..=6 {
        let x = 0.11 * k as f64;
        let next = block(&mut m, [x, 0.0, 0.0], [0.1; 3], KG);
        let ends = [Anchor::Body(last), Anchor::Body(next)];
        let f = Mount::FIRM;
        m.mounts.push(Mount {
            stiff: [f; 6],
            ..Mount::rubber(ends, [x - 0.055, 0.0, 0.0], f, f, f)
        });
        last = next;
    }
    let mut s = Sim::new(&m);
    s.gravity.y = -G;
    let end = |s: &Sim| {
        s.frames.all[s.frames.parts[last as usize].frame as usize]
            .x
            .y
    };
    let (mut low, mut gap): (f64, f64) = (0.0, 0.0);
    while s.time < 0.2 {
        s.step(DT);
        low = low.min(end(&s));
        gap = gap.max(s.ledger.gap().abs());
    }
    let work = 6.0 * KG * G * -low;
    println!(
        "its end sinks {:.2} mm, books off by {gap:.1e} of {work:.1e} J",
        low * -1e3
    );
    // With a fixed small share for mounts it was 0.4 m.
    assert!(low > -0.02);
    assert!(gap < 0.01 * work);
}

/// A rider's belt on a small bracket: 50 kg thrown forward on a damped spring pull it out by half a
/// metre, sideways too. However far that is, it does not whip the bracket about, and whichever end
/// of the mount comes first, the books balance.
#[test]
fn a_far_drawn_mount_does_not_whip_its_bracket() {
    const KG: f64 = 50.0;
    const V: f64 = 50.0;
    for first in [false, true] {
        let mut m = Model::default();
        let wall = block(&mut m, [0.0, -0.06, 0.0], [0.1; 3], 1.0);
        m.bodies[wall as usize].fixed = true;
        let bracket = block(&mut m, [0.0; 3], [0.05, 0.015, 0.05], 0.3);
        let rider = block(&mut m, [0.0, 0.3, 0.0], [0.3, 0.5, 0.3], KG);
        m.bodies[rider as usize].velocity = [0.2 * V, 0.0, V];
        let f = Mount::FIRM;
        m.mounts.push(Mount {
            stiff: [f; 6],
            ..Mount::rubber([wall, bracket].map(Anchor::Body), [0.0; 3], f, f, f)
        });
        let pitch = std::f64::consts::TAU * 14.0;
        let drag = 2.0 * 0.3 * KG * pitch;
        let ends = [bracket, rider].map(Anchor::Body);
        let ends = if first { [ends[1], ends[0]] } else { ends };
        m.mounts.push(Mount {
            drag: [drag, drag, drag, 0.0, 0.0, 0.0],
            ..Mount::rubber(ends, [0.0; 3], KG * pitch * pitch, f, f)
        });
        let mut s = Sim::new(&m);
        let of = |s: &Sim, b: u32| s.frames.all[s.frames.parts[b as usize].frame as usize].clone();
        let (mut far, mut spin, mut gap, start) = (0.0f64, 0.0f64, 0.0f64, 0.5 * KG * V * V);
        while s.time < 0.1 {
            s.step(DT);
            far = far.max(of(&s, rider).x.z);
            spin = spin.max(of(&s, bracket).spin.length());
            gap = gap.max(s.ledger.gap().abs());
        }
        println!(
            "{far:.2} m, bracket {spin:.0} rad/s, books off by {:.1e}",
            gap / start
        );
        assert!(far > 0.3 && spin < 100.0 && gap < 0.005 * start);
    }
}

/// A panel spot-welded along a rail is struck beside it: it peels off weld by weld,
/// then is a thing of its own that the rail can hit. Nothing crosses, and the books balance.
#[test]
fn a_panel_peels_off_a_rail() {
    let mut m = Model::default();
    let steel = m.material(Material::mild());
    let (rail, panel) = (m.part("rail"), m.part("panel"));
    let section = m.section(Section::boxed(0.06, 0.06, 1.5e-3));
    let n = 6;
    let path: Vec<[f64; 3]> = (0..=n).map(|i| [0.15 * i as f64, 0.0, 0.0]).collect();
    let (stations, _) = m.member(&path, [0.0, 1.0, 0.0], section, steel, rail);
    // Its first row lies on the rail's top wall, a hair of paint between them.
    let z = 0.03 + 0.5 * (1.5e-3 + 0.8e-3) + 1e-4;
    let ids = m.sheet(
        [0.0, 0.0, z],
        [0.9, 0.0, 0.0],
        [0.0, 0.6, 0.0],
        n,
        4,
        0.8e-3,
        steel,
        panel,
    );
    for (i, &body) in stations.iter().enumerate() {
        // A rail as heavy as the rest of a car.
        let b = &mut m.bodies[body as usize];
        (b.mass, b.inertia) = (100.0, [2.0, 2.0, 2.0, 0.0, 0.0, 0.0]);
        // Three spots to a station, as a mild 0.8 mm sheet holds them.
        let mut hold = spot([0.0; 3], [0.0, 0.0, 1.0], 3.0 * 2.5e3, 3.0 * 3.5e3);
        hold.at = m.points[ids[i] as usize];
        hold.open = [0.8e-3; 2];
        let point = ids[i];
        m.ties.push(Tie {
            point,
            body,
            hold: Some(hold),
        });
    }
    let hammer = m.part("hammer");
    let (b, _) = m.block([0.2, 0.22, -0.1], [0.25, 0.15, 0.15], 40.0, 2e-3, hammer);
    m.bodies[b as usize].velocity = [0.0, -3.0, 30.0];
    let mut s = Sim::new(&m);
    let dt = 0.9 * s.stable_step();
    s.fit(dt);
    let tris: Vec<[u32; 3]> = m.tris.iter().map(|t| t.v).collect();
    let ((p0, l0), mut torn) = (s.momentum(), 0);
    while s.time < 0.015 {
        let from = s.x.clone();
        s.step(dt);
        let c = in_step(&tris, &from, &s);
        assert!(c.is_empty(), "{:.3} ms: {:?}", s.time * 1e3, c[0]);
        if s.joints.torn[1] != torn {
            torn = s.joints.torn[1];
            println!("{:.2} ms: {torn} torn", s.time * 1e3);
        }
    }
    let l = s.ledger;
    let share = |e: f64| 100.0 * e / l.start;
    println!(
        "bent {:.1} %, friction {:.1} %, contact {:.4} %, gap {:.3} %, {} stopped",
        share(l.plastic),
        share(l.friction),
        share(l.contact),
        share(l.gap()),
        s.contact.tally.stopped
    );
    let (p, turn) = s.momentum();
    let off = [
        (p - p0).length() / p0.length(),
        (turn - l0).length() / l0.length(),
    ];
    println!(
        "momentum off by {:.1e}, spin by {:.1e}, {} steps",
        off[0], off[1], s.steps
    );
    assert!(torn >= 3, "{torn}");
    assert!(share(l.contact).abs() < 0.1 && share(l.gap()).abs() < 1.0);
    assert!(off[0] < 1e-6 && off[1] < 1e-6, "{off:?}");
}
