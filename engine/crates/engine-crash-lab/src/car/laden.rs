//! What a car carries when it is crashed: people in its front seats, and ballast behind.
//!
//! A tested car weighs 100 to 300 kg more than an empty one, and people do not stop with it: their
//! belts and bags let them go on for a quarter of a metre, so the car first stops without them
//! and is then pushed on by them.

use super::mounts::G;
use super::scale::weigh;
use engine_crash::model::{Anchor, Body, Model, Mount};
use glam::DVec3;

/// A car as it is tested (kg).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Load {
    /// The driver, on the left, and who sits beside.
    pub riders: [f64; 2],
    /// All in all. What the car and its riders lack of it is ballast in the boot.
    pub all: f64,
}

/// A belted rider swings in belts, bag and seat at about 7 Hz: they stop within 0.2 to 0.3 m at
/// 40 to 50 g. Assumed: and give back a third of their speed.
const SWING: f64 = 7.0;
const DAMPED: f64 = 0.3;
/// A seat is this much stiffer upright than belts are, and a rider's middle so far above its feet
/// (m). Their upper body, which is held by the pillar and the bag, is taken to be down there too.
const UPRIGHT: f64 = 10.0;
const HIGH: f64 = 0.2;
/// How far from their middle a rider's mass is (m).
const ROUND: f64 = 0.25;

/// Seats and loads a car. It stands as high as before: its springs are set for the load.
pub fn laden(mut m: Model, load: &Load) -> Model {
    let empty = weigh(&m);
    let mut added = Vec::new();
    for (kg, side) in load.riders.into_iter().zip([1.0, -1.0]) {
        if kg > 0.0 {
            added.push((seat(&mut m, kg, side), kg));
        }
    }
    let ballast = load.all - empty.kg - load.riders.iter().sum::<f64>();
    assert!(ballast >= 0.0, "it weighs {} kg empty", empty.kg);
    let boot = boot(&m);
    let each = ballast / boot.len() as f64;
    for i in boot {
        m.lumps.push((i, each));
        added.push((m.points[i as usize].into(), each));
    }
    preload(&mut m, &added);
    m
}

/// The corners of the members of a part whose name begins so, by their bodies.
fn along<'a>(m: &'a Model, name: &'a str) -> impl Iterator<Item = (u32, DVec3)> + 'a {
    let of = m.members.iter();
    let of = of.filter(move |l| m.parts[l.part as usize].starts_with(name));
    // Those that lie across the car.
    let across = of.filter(|l| (l.at[0][0] - l.at[1][0]).abs() > (l.at[0][2] - l.at[1][2]).abs());
    across.flat_map(|l| l.ends.into_iter().zip(l.at.map(DVec3::from)))
}

/// Puts a rider on the two members that cross the floor under a front seat; returns where.
fn seat(m: &mut Model, kg: f64, side: f64) -> DVec3 {
    let mut on: Vec<(u32, DVec3)> = along(m, "floor_cross_member")
        .filter(|(_, p)| p.x * side > 0.0)
        .collect();
    on.sort_by_key(|o| o.0);
    on.dedup_by_key(|o| o.0);
    assert!(on.len() > 3, "no members to put a seat on");
    let span = |c: usize| {
        let all = || on.iter().map(|o| o.1[c]);
        (all().fold(f64::MAX, f64::min) + all().fold(f64::MIN, f64::max)) / 2.0
    };
    let (x, z) = (span(0), span(2));
    let mut feet = Vec::new();
    for rear in [false, true] {
        let mut row: Vec<_> = on.iter().filter(|o| (o.1.z < z) == rear).collect();
        row.sort_by(|a, b| (a.1.x - x).abs().total_cmp(&(b.1.x - x).abs()));
        feet.extend(row.into_iter().take(2).copied());
    }
    let mid = feet.iter().map(|f| f.1).sum::<DVec3>() / feet.len() as f64;
    let at = mid + DVec3::Y * HIGH;
    let turns = kg * ROUND * ROUND;
    m.bodies.push(Body {
        at: at.into(),
        mass: kg,
        inertia: [turns, turns, turns, 0.0, 0.0, 0.0],
        ..Default::default()
    });
    let rider = m.bodies.len() as u32 - 1;
    let fast = std::f64::consts::TAU * SWING;
    let (stiff, drag) = (kg * fast * fast, 2.0 * DAMPED * kg * fast);
    let share = 1.0 / feet.len() as f64;
    for (body, foot) in feet {
        const F: f64 = Mount::FIRM;
        let (k, c) = (stiff * share, drag * share);
        let ends = [Anchor::Body(body), Anchor::Body(rider)];
        m.mounts.push(Mount {
            stiff: [k, UPRIGHT * k, k, 0.0, 0.0, 0.0],
            drag: [c, c, c, 0.0, 0.0, 0.0],
            ..Mount::rubber(ends, foot.into(), k, F, F)
        });
    }
    at
}

/// The corners of the floor behind the rear axle.
fn boot(m: &Model) -> Vec<u32> {
    let floor = |t: &&engine_crash::model::Tri| m.parts[t.part as usize] == "rear_floor_c";
    let tris: Vec<_> = m.tris.iter().filter(floor).collect();
    let z = |i: u32| m.points[i as usize][2];
    let hub = m.parts.iter().position(|p| p == "wheel_rl");
    let of = |t: &&engine_crash::model::Tri| Some(t.part as usize) == hub;
    let wheel: Vec<f64> = m.tris.iter().filter(of).map(|t| z(t.v[0])).collect();
    let axle = wheel.iter().sum::<f64>() / wheel.len() as f64;
    let mut all: Vec<u32> = tris.iter().flat_map(|t| t.v).collect();
    all.retain(|&i| z(i) < axle);
    all.sort_unstable();
    all.dedup();
    assert!(!all.is_empty(), "no floor behind the rear axle");
    all
}

/// Sets the springs of the axles for what was added, by where it is.
fn preload(m: &mut Model, added: &[(DVec3, f64)]) {
    let spring = |h: &&mut Mount| h.slack[1] > 0.0 && matches!(h.ends[1], Anchor::Body(_));
    let mut struts: Vec<&mut Mount> = m.mounts.iter_mut().filter(spring).collect();
    let z = |h: &Mount| h.at[2];
    let mid = struts.iter().map(|h| z(h)).sum::<f64>() / struts.len() as f64;
    let mean = |front: bool| {
        let of = struts.iter().map(|h| z(h)).filter(|&z| (z > mid) == front);
        let (n, sum) = of.fold((0.0, 0.0), |(n, s), z| (n + 1.0, s + z));
        sum / n
    };
    let axles = [mean(false), mean(true)];
    let far = axles[1] - axles[0];
    let share = |z: f64| (z - axles[0]) / far;
    let front: f64 = added.iter().map(|(p, kg)| share(p.z) * kg).sum();
    let rear: f64 = added.iter().map(|(p, kg)| (1.0 - share(p.z)) * kg).sum();
    for h in &mut struts {
        let kg = 0.5 * if h.at[2] > mid { front } else { rear };
        h.slack[1] += kg * G / h.stiff[1];
    }
}
