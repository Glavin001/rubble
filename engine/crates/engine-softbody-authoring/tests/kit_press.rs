//! Nothing in a car is a block that cannot give: a press closes on it slowly, down, along and across
//! (`engine_softbody::press`), and the force must stay within what the machines that do it have.
//!
//! * Car balers have 100 to 300 t. The usual one pushes with 150 to 163 t, by its makers, on car bodies, which come to it
//!   stripped; here the whole car goes in, with its engine, wheels, tank and battery, so it gets the strongest: 2.94 MN.
//! * A mobile crusher closes to 24 inches (0.61 m) with 1.41 MN, by its maker. That is no limit here:
//!   `kit_midsize` takes 1.2 to 1.4 MN there, whole.
//!
//! The force at one gap is not one number: how the parts slip past each other as they pack changes it by a third and
//! more between runs that differ in nothing but the solver's iterations. Blocks for an engine and a tank give 5 MN and more. What one
//! part alone may hold is rule B16's (1.87 MN, a press that cracks bare engines).
//!
//! It stops at a third of the height, a quarter of the length and a third of the width. A real baler goes further, with less:
//! links of 0.25 to 0.6 m that never get shorter than 0.1 m (`MIN_REST`) cannot fold as fine as sheet does, so a packed
//! car here holds about twice what a real one does.
//!
//! At every step's end no colliding node is past a plate and no surface passes through another.
//! The control is a shipped car with its engine and tank made blocks again, as every one of them once was: it stops the plate.
use engine_softbody::crash_reference::Template;
use engine_softbody::explicit_beams::STEP;
use engine_softbody::press::{Press, Way};
use engine_softbody_authoring::crash_templates::template;
use engine_vehiclegen::kit::wholes::SHIPPED;
use std::sync::OnceLock;

/// The most the machine has (N).
const BALER: f64 = 2.94e6;
/// How far it closes, as a share of the car's size along it.
const SHUT: [(Way, f32); 3] = [(Way::Top, 0.33), (Way::Nose, 0.25), (Way::Side, 0.35)];
/// The plate's speed (m/s), and how far it goes between two readings of its mean force (m).
const SPEED: f32 = 2.0;
const LINE: f32 = 0.1;

/// Press `t` one way: what stopped the machine, or nothing.
fn stands(car: &str, t: &Template, way: Way, share: f32) -> Option<String> {
    let mut p = Press::new(t, way, SPEED).unwrap();
    let to = share * p.size;
    let steps = (LINE / SPEED / STEP) as usize;
    let mut peak = (0.0, p.gap());
    while p.gap() > to {
        p.run(steps);
        let gap = p.gap();
        let (past, crossed) = (p.past(), p.world.mesh_crossings());
        if p.force > peak.0 {
            peak = (p.force, gap);
        }
        // (a number that is not one stops it too)
        if !(p.force <= BALER && past < 1.0e-3 && crossed == 0) {
            return Some(format!("{car} {way:?} at {gap:.2} m: {:.0} kN (at most {:.0}), {:.1} mm past a plate, {crossed} crossings", p.force * 1e-3, BALER * 1e-3, past * 1e3));
        }
    }
    println!("{car} {way:?} closes to {:.2} m: at most {:.0} kN, at {:.2} m; {:.0} kJ", p.gap(), peak.0 * 1e-3, peak.1, p.work * 1e-3);
    None
}

/// The cars the Kit ships, each built once.
fn shipped() -> &'static [(&'static str, Template)] {
    static CARS: OnceLock<Vec<(&'static str, Template)>> = OnceLock::new();
    CARS.get_or_init(|| {
        std::thread::scope(|s| {
            let built: Vec<_> = SHIPPED.iter().map(|&n| s.spawn(move || (n, template(n).unwrap_or_else(|e| panic!("{n}: {e}"))))).collect();
            built.into_iter().map(|b| b.join().unwrap()).collect()
        })
    })
}

/// Every one of them, with nothing left out.
fn every_design(k: usize) {
    let (way, share) = SHUT[k];
    let left: Vec<String> = std::thread::scope(|s| {
        let runs: Vec<_> = shipped().iter().map(|(name, t)| s.spawn(move || stands(name, t, way, share))).collect();
        runs.into_iter().filter_map(|r| r.join().unwrap()).collect()
    });
    assert!(left.is_empty(), "{left:#?}");
}

#[test]
fn a_slow_press_closes_from_above() {
    every_design(0);
}

#[test]
fn a_slow_press_closes_from_the_nose() {
    every_design(1);
}

#[test]
fn a_slow_press_closes_from_the_side() {
    every_design(2);
}

#[test]
fn the_control_solid_blocks_stop_it() {
    let (name, t) = shipped().iter().find(|c| c.0 == "kit_midsize").expect("the Kit's sedan");
    let mut t = t.clone();
    for part in ["engine", "lump_fuel"] {
        let own = t.desc.part(&format!("{name}_{part}")).unwrap_or_else(|| panic!("no {part}")).nodes.clone();
        for b in t.desc.beams.iter_mut().filter(|b| own.contains(&b.a) && own.contains(&b.b)) {
            b.strength = f32::INFINITY;
            b.jbeam.as_mut().expect("a link with no law of its own").deform = f32::INFINITY;
        }
    }
    let (way, share) = SHUT[0];
    println!("{}", stands(name, &t, way, share).expect("two solid blocks were pressed flat"));
}
