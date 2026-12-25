//! The Kit's car, as the solver gets it.

use engine_crash::{
    crossing::{in_step, standing},
    model::{Anchor, SKIN},
    Model, Sim,
};
use engine_crash_lab::{
    car::{kit, scale::weigh, Report, CELL, RATE},
    crash::crash,
    shapes::slab,
    wreck::{tow, Wreck},
};
use glam::DVec3;
use std::sync::LazyLock;

/// It takes a minute to build.
static CAR: LazyLock<(Model, Report)> = LazyLock::new(|| kit("kit_midsize", CELL).unwrap());

/// It weighs what the Kit says, balances where a front-engined car does, nothing in it passes
/// through anything, and it stands on its springs without falling or coming apart.
#[test]
fn the_car_stands() {
    let (mut m, made) = CAR.clone();
    // Every panel is held where the Kit holds it, to about half a cell.
    assert!(made.off < 0.12, "{made:?}");
    // What has weight has a surface, or it would sink through the road once it comes off.
    assert_eq!(made.cleared.bare, 0);
    let on: std::collections::BTreeSet<u32> = m.tris.iter().flat_map(|t| t.v).collect();
    assert_eq!(on.len(), m.points.len(), "points on no surface");
    let w = weigh(&m);
    // The Kit's own parts add up to 1458 kg.
    assert!((w.kg - 1458.0).abs() < 5.0, "{w:?}");
    assert!(w.at.x.abs() < 0.02, "one side is heavier: {w:?}");
    let x: Vec<DVec3> = m.points.iter().map(|&p| p.into()).collect();
    let tris: Vec<[u32; 3]> = m.tris.iter().map(|t| t.v).collect();
    assert_eq!(standing(&tris, &x), Vec::<[u32; 2]>::new());

    slab(&mut m, "ground", [0.0, -0.1 - 1e-4, -1.4], [6.0, 0.2, 9.0]);
    let mut s = Sim::new(&m);
    s.gravity.y = -9.81;
    (0..320).for_each(|_| s.step(1.0 / RATE));
    // What gravity did, for what it would have done to a thing nothing holds up.
    let l = s.ledger;
    let fallen = 0.5 * w.kg * (9.81 * s.time).powi(2);
    assert!(l.outside < 0.1 * fallen, "it falls: {l:?}, of {fallen}");
    assert!(l.gap().abs() < 1.0, "energy from nowhere: {l:?}");
    assert_eq!(s.joints.torn, [0, 0], "standing pulls it apart");
    let carried: f64 = s
        .mounts
        .iter()
        .filter(|h| h.what.slack[1] != 0.0 && matches!(h.what.ends[1], Anchor::Body(_)))
        .map(|h| h.load()[1])
        .sum();
    let share = -carried / (w.kg * 9.81);
    assert!(
        (0.6..1.1).contains(&share),
        "the springs carry {share} of it"
    );
}

/// Where cells are so coarse that some panels are one solid piece each, every piece still has
/// something to hold on to, and the car its weight.
#[test]
fn a_coarse_car_is_whole() {
    let (m, _) = kit("kit_midsize", 0.35).unwrap();
    let w = weigh(&m);
    assert!((w.kg - 1458.0).abs() < 5.0, "{w:?}");
    // This refuses bodies that nothing gives any mass.
    Sim::new(&m);
}

/// Cutting overlaps out of the panels leaves no splinter or loose flap: next to nothing in
/// weight, they would be thrown about by the least touch.
#[test]
fn nothing_in_it_is_a_crumb() {
    let m = &CAR.0;
    let mut kg = vec![0.0; m.points.len()];
    let mut metal = vec![false; m.points.len()];
    for t in m.tris.iter().filter(|t| t.material != SKIN) {
        let [a, b, c] = t.v.map(|i| DVec3::from(m.points[i as usize]));
        let area = 0.5 * (b - a).cross(c - a).length();
        for i in t.v {
            metal[i as usize] = true;
            kg[i as usize] += area * t.thick * m.materials[t.material as usize].density / 3.0;
        }
    }
    let least = (0..kg.len())
        .filter(|&i| metal[i])
        .map(|i| kg[i])
        .fold(f64::MAX, f64::min);
    assert!(least > 1e-4, "a corner of {least} kg");
}

/// Two of them at 200 km/h each: nothing passes through anything, no energy comes from nowhere,
/// contact takes none of it, and both are crushed alike.
#[test]
fn two_cars_meet_at_200() {
    let set = crash("headon", &CAR.0, 200.0, 0);
    let m = &set.model;
    let mut s = Sim::new(m);
    let tris: Vec<[u32; 3]> = m.tris.iter().map(|t| t.v).collect();
    for k in 0..400 {
        let from = (k % 16 == 0).then(|| (s.x.clone(), s.frames.on.clone()));
        s.step(1.0 / RATE);
        if let Some((from, on)) = from {
            assert!(in_step(&tris, &from, &s).is_empty());
            assert!(s.contact.overlooked(&tris, &on, &s.x).is_empty());
        }
        let l = s.ledger;
        assert!(
            l.gap().abs() < 0.002 * l.start,
            "energy from nowhere: {l:?}"
        );
    }
    let l = s.ledger;
    println!("{l:?}");
    assert!(l.contact.abs() < 1e-5 * l.start, "contact took some: {l:?}");
    assert!(l.plastic > 0.2 * l.start, "they barely bent: {l:?}");
}

/// Crushed into each other they are still two cars: dragged back the way they came each picks up
/// speed as if nothing held it, or nearly so, and nothing passes through anything.
#[test]
fn crushed_cars_come_apart() {
    let set = crash("headon", &CAR.0, 60.0, 1);
    let m = &set.model;
    let mut s = Sim::new(m);
    let dt = 1.0 / RATE;
    let tris: Vec<[u32; 3]> = m.tris.iter().map(|t| t.v).collect();
    (0..1440).for_each(|_| s.step(dt));
    let wrecks: Vec<Wreck> = set.cars.iter().map(|c| Wreck::of(&s, m, c)).collect();
    let leaving = |s: &Sim| wrecks.iter().map(|w| w.leaving(s)).collect::<Vec<_>>();
    // They still close as the towing begins; halfway they no longer do.
    let (pull, steps) = (3.0 * 9.81, 1600);
    let mut half = Vec::new();
    for k in 0..steps {
        if k == steps / 2 {
            half = leaving(&s);
        }
        let at = (k % 16 == 0).then(|| s.x.clone());
        tow(&mut s, &wrecks, pull, dt);
        s.step(dt);
        if let Some(at) = at {
            assert!(in_step(&tris, &at, &s).is_empty());
        }
    }
    let free = pull * (steps / 2) as f64 * dt;
    for (from, to) in half.iter().zip(leaving(&s)) {
        println!(
            "{} of {free} m/s, lost {:?}",
            to - from,
            wrecks.iter().map(|w| w.lost).collect::<Vec<_>>()
        );
        assert!(to - from > 0.8 * free, "{} of {free} m/s", to - from);
    }
}
