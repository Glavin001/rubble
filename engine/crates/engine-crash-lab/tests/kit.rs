//! The Kit's car, as the solver gets it.

use engine_crash::{
    crossing::{standing, Before},
    model::{Anchor, Wall, SKIN},
    Model, Sim,
};
use engine_crash_lab::{
    car::{kit, laden::laden, scale::weigh, Report, CELL, RATE},
    crash::{crash, load},
    door::{push, LEAST},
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
    // The towers that the front springs stand under hang on every wall they are welded to, also
    // where the metal at a weld was in another panel's way.
    for h in made
        .hung
        .iter()
        .filter(|h| h.part.starts_with("strut_tower"))
    {
        assert!(h.far < 0.7 * CELL, "{h:?}");
    }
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
    // Steel's yield point is where it keeps 0.2 %.
    let bent = s.strain().into_iter().fold(0.0, f32::max);
    assert!(bent < 2e-3, "standing bends it for good: {bent}");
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

/// The boxes pressed into the rear panel and the shelf, which hold the tail up, and into the upper
/// rails are members with their own sections, not sheets that fold under nothing.
#[test]
fn boxes_in_panels_are_members() {
    let m = &CAR.0;
    for name in [
        "rear_panel_c",
        "parcel_shelf_c",
        "upper_rail_l",
        "upper_rail_r",
    ] {
        let own = m.parts.iter().position(|p| *p == format!("{name}_box"));
        let own = own.unwrap_or_else(|| panic!("no box in {name}"));
        assert!(m.members.iter().any(|l| l.part as usize == own), "{name}");
    }
}

/// So are the frames round the doors' windows, which the Kit has as strips 2.4 to 5.2 mm thick: tubes
/// from the belt line up and over the glass, as heavy as those strips.
#[test]
fn window_frames_are_members() {
    let m = &CAR.0;
    for (name, kg) in [
        ("door_front_inner_l_3", 1.88),
        ("door_front_inner_r_3", 1.88),
        ("door_rear_inner_l_2", 3.61),
        ("door_rear_inner_r_2", 3.51),
    ] {
        let own = m.parts.iter().position(|p| p == name).unwrap() as u16;
        let sheet = |t: &&engine_crash::model::Tri| t.part == own && t.material != SKIN;
        assert_eq!(m.tris.iter().filter(sheet).count(), 0, "{name}");
        let [mut long, mut has] = [0.0; 2];
        for l in m.members.iter().filter(|l| l.part == own) {
            let [a, b] = l.at.map(DVec3::from);
            let wall = |w: &Wall| (w.to[0] - w.from[0]).hypot(w.to[1] - w.from[1]) * w.thick;
            let walls: f64 = m.sections[l.section as usize].walls.iter().map(wall).sum();
            long += a.distance(b);
            has += a.distance(b) * walls * 7890.0;
        }
        println!("{name}: {long:.2} m, {has:.2} kg in its walls");
        assert!((1.5..2.2).contains(&long), "{name} is {long} m long");
        assert!((has / kg - 1.0).abs() < 0.1, "{name} has {has} kg of {kg}");
    }
}

/// Where cells are so coarse that some panels are one solid piece each, every piece still has
/// something to hold on to, and the car its weight. Beyond half a metre it loses no part for it:
/// doors, hood and all are as large.
#[test]
fn a_coarse_car_is_whole() {
    let metal = |cell: f64| {
        let (m, _) = kit("kit_midsize", cell).unwrap();
        let w = weigh(&m);
        assert!((w.kg - 1458.0).abs() < 5.0, "{w:?}");
        // This refuses bodies that nothing gives any mass.
        Sim::new(&m);
        let at = |i: u32| DVec3::from(m.points[i as usize]);
        let own = m.tris.iter().filter(|t| t.material != SKIN);
        own.map(|t| {
            0.5 * (at(t.v[1]) - at(t.v[0]))
                .cross(at(t.v[2]) - at(t.v[0]))
                .length()
        })
        .sum::<f64>()
    };
    let [_, half, more] = std::thread::scope(|s| {
        [0.35, 0.5, 0.7]
            .map(|cell| s.spawn(move || metal(cell)))
            .map(|t| t.join().unwrap())
    });
    assert!((more / half - 1.0).abs() < 0.05, "{half} m² and {more} m²");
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

/// Clearing overlaps throws away next to none of its metal, and no whole part: the beam over the
/// windscreen went once, for crossing the roof by a millimetre.
#[test]
fn clearing_it_loses_no_part() {
    let (m, report) = &*CAR;
    let at = |i: u32| DVec3::from(m.points[i as usize]);
    let mut metal = 0.0;
    let mut beam = false;
    for t in m.tris.iter().filter(|t| t.material != SKIN) {
        let [a, b, c] = t.v.map(at);
        metal += 0.5 * (b - a).cross(c - a).length();
        beam |= m.parts[t.part as usize] == "header_front_c";
    }
    assert!(beam, "no beam over the windscreen");
    let lost = report.cleared.area / metal;
    assert!(lost < 0.01, "{lost} of its metal is gone");
}

/// Tail lamps are held near both ends. One hung by a corner once, and swung like a flap.
#[test]
fn its_lamps_do_not_swing() {
    for name in ["tail_lamp_l", "tail_lamp_r"] {
        let lamp = CAR.1.hung.iter().find(|h| h.part == name);
        let lamp = lamp.unwrap_or_else(|| panic!("nothing holds {name}"));
        assert!(lamp.holds > 1 && lamp.far < 0.5 * lamp.reach, "{lamp:?}");
    }
}

/// Its windows are as thick as a car's, only the windscreen has a layer that holds it, and each is
/// one pane that would fall to dice whole.
#[test]
fn its_windows_are_glass() {
    let m = &CAR.0;
    let mut panes = 0;
    for (p, name) in m.parts.iter().enumerate() {
        let own: Vec<_> = m.tris.iter().filter(|t| t.part as usize == p).collect();
        if own.is_empty() || !name.starts_with("glass") {
            continue;
        }
        panes += 1;
        for t in &own {
            let holds = m.materials[t.material as usize].breaks.unwrap().film > 0.0;
            assert_eq!(holds, name.starts_with("glass_windshield"), "{name}");
            assert!((2.5e-3..6e-3).contains(&t.thick), "{name}: {} m", t.thick);
        }
        let mut pane: std::collections::BTreeSet<u32> = own[0].v.into();
        for _ in &own {
            let next = own.iter().filter(|t| t.v.iter().any(|i| pane.contains(i)));
            let next: Vec<u32> = next.flat_map(|t| t.v).collect();
            pane.extend(next);
        }
        assert!(
            own.iter().all(|t| pane.contains(&t.v[0])),
            "{name} is in pieces"
        );
    }
    assert!(panes >= 6, "{panes}");
}

/// Nothing hangs so that it can turn freely: a boot lid's brackets were hung on the car by a hinge
/// each and joined to no lid, and a battery could roll about the line between its two bolts.
#[test]
fn nothing_in_it_can_spin() {
    let m = &CAR.0;
    let mut metal = vec![false; m.points.len()];
    for t in m.tris.iter().filter(|t| t.material != SKIN) {
        t.v.iter().for_each(|&i| metal[i as usize] = true);
    }
    // The pins of each body, and whether anything else holds it: a spot on a sheet is as stiff as it
    // is wide (`pivot.rs`), but on one or two pins it rolls.
    let mut held: Vec<(Vec<DVec3>, bool)> = vec![(Vec::new(), false); m.bodies.len()];
    for t in m.ties.iter().filter(|t| metal[t.point as usize]) {
        held[t.body as usize].1 = true;
    }
    for h in &m.mounts {
        for e in h.ends {
            if let Anchor::Body(b) = e {
                held[b as usize].0.push(h.at.into());
                held[b as usize].1 |= h.stiff[3..].iter().any(|&k| k > 0.0);
            }
        }
    }
    let joined = (m.members.iter().map(|l| l.ends))
        .chain(m.webs.iter().map(|w| w.bodies))
        .chain(m.welds.iter().map(|w| w.bodies));
    for b in joined.flatten() {
        held[b as usize].1 = true;
    }
    let pinned = |(_, h): &(usize, &(Vec<DVec3>, bool))| !h.1 && !h.0.is_empty();
    for (b, (at, _)) in held.iter().enumerate().filter(pinned) {
        let far = at.iter().map(|p| *p - at[0]);
        let line = far
            .max_by(|p, q| p.length().total_cmp(&q.length()))
            .unwrap();
        let off = |p: &DVec3| (*p - at[0]).reject_from(line).length() > 5e-3;
        assert!(
            line.length() > 5e-3 && at.iter().any(off),
            "body {b} of {} kg at {:?} turns on {at:?}",
            m.bodies[b].mass,
            m.bodies[b].at
        );
    }
}

/// Its doors take what the law asks of every car's, without doing it by some means that makes
/// energy: 49 CFR 571.214, S6.
#[test]
fn its_doors_are_strong_enough() {
    std::thread::scope(|scope| {
        for door in ["door_front", "door_rear"] {
            scope.spawn(move || {
                let p = push(&CAR.0, door, RATE);
                println!(
                    "{door}: {:.0?} N for {LEAST:.0?}; gap {:.4}",
                    p.force, p.gap
                );
                assert!(p.force.iter().zip(LEAST).all(|(f, least)| *f > least));
                assert!(p.gap.abs() < 1e-3, "energy off by {}", p.gap);
            });
        }
    });
}

/// Two of them at 200 km/h each: nothing passes through anything, no energy comes from nowhere,
/// contact takes none of it, and both are crushed alike.
#[test]
fn two_cars_meet_at_200() {
    let set = crash("headon", &CAR.0, 200.0, 0);
    let m = &set.model;
    let mut s = Sim::new(m);
    // What two engines have in a blow is not on the books until it is over, a step later.
    let mut gap = 0.0f64;
    for k in 0..400 {
        let was = (k % 16 == 0).then(|| Before::of(&s));
        s.step(1.0 / RATE);
        if let Some(was) = was {
            assert!(was.crossed(&s).is_empty() && was.overlooked(&s).is_empty());
            assert!(standing(&s.contact.awake(&s.faces()), &s.x).is_empty());
        }
        let l = s.ledger;
        let was = std::mem::replace(&mut gap, l.gap());
        assert!(
            was.abs().min(gap.abs()) < 0.0005 * l.start,
            "energy from nowhere: {l:?}"
        );
    }
    let l = s.ledger;
    println!("{l:?}");
    assert!(l.contact.abs() < 1e-5 * l.start, "contact took some: {l:?}");
    assert!(l.plastic > 0.2 * l.start, "they barely bent: {l:?}");
}

/// Crushed into each other they are still two cars: dragged back the way they came, before long
/// each picks up speed as if nothing held it, or nearly so, and nothing passes through anything.
/// Not at once: a bracket of one may have caught behind a tube of the other, and has to slip off.
#[test]
fn crushed_cars_come_apart() {
    let set = crash("headon", &CAR.0, 60.0, 1);
    let m = &set.model;
    let mut s = Sim::new(m);
    let dt = 1.0 / RATE;
    (0..1440).for_each(|_| s.step(dt));
    let wrecks: Vec<Wreck> = set.cars.iter().map(|c| Wreck::of(&s, m, c)).collect();
    let lost: Vec<f64> = wrecks.iter().map(|w| w.lost).collect();
    let (pull, steps) = (3.0 * 9.81, 800);
    let free = pull * steps as f64 * dt;
    let leaving = |s: &Sim| wrecks.iter().map(|w| w.leaving(s)).fold(f64::MAX, f64::min);
    let mut gains = Vec::new();
    while gains.last().is_none_or(|&g| g < 0.9 * free) {
        assert!(
            gains.len() < 8,
            "they stay hooked: {gains:.2?} of {free:.2} m/s"
        );
        let was = leaving(&s);
        for k in 0..steps {
            let was = (k % 16 == 0).then(|| Before::of(&s));
            tow(&mut s, &wrecks, pull, dt);
            s.step(dt);
            if let Some(was) = was {
                assert!(was.crossed(&s).is_empty());
            }
        }
        gains.push(leaving(&s) - was);
    }
    println!("{gains:.2?} of {free:.2} m/s every 50 ms, lost {lost:.0?} kg");
}

/// Loaded as for a test it weighs what that car did, stands as still and as high as it did empty,
/// and its riders swing to and fro in their belts as people do in a crash.
#[test]
fn a_loaded_car_stands_as_high() {
    let load = load("wall");
    let mut m = laden(CAR.0.clone(), &load);
    let w = weigh(&m);
    assert!((w.kg - load.all).abs() < 0.01, "{w:?}");
    // The tests' cars balanced 1.325 and 1.194 m behind their front axle.
    assert!((-1.33..-1.15).contains(&w.at.z), "{w:?}");
    slab(&mut m, "ground", [0.0, -0.1 - 1e-4, -1.4], [6.0, 0.2, 9.0]);
    let mut s = Sim::new(&m);
    s.gravity.y = -9.81;
    // Each a trunk, two legs and two arms; the ground came last.
    let last = s.frames.parts.len() - 1;
    let riders = [last - 10..last - 5, last - 5..last];
    let high = |s: &Sim| {
        let all = s.x[..CAR.0.points.len()].iter().map(|p| p.y);
        all.sum::<f64>() / CAR.0.points.len() as f64
    };
    let was = high(&s);
    while s.time < 0.2 {
        s.step(1.0 / RATE);
    }
    println!("{w:?}, stands {:.1} mm lower", (was - high(&s)) * 1e3);
    assert!((was - high(&s)).abs() < 5e-3);
    assert_eq!(s.joints.torn, [0, 0], "its load pulls it apart");
    for (r, kg) in riders.into_iter().zip([78.0, 49.0]) {
        let of = r.map(|p| &s.frames.all[s.frames.parts[p].frame as usize]);
        assert!(of.clone().all(|f| f.v.length() < 0.05), "a rider goes");
        let all: f64 = of.map(|f| f.mass).sum();
        assert!((all - kg).abs() < 1e-3, "{all} kg");
    }
}
