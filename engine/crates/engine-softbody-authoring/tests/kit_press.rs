//! Nothing in a car is a block that cannot give: a press closes on it slowly, down, along and across
//! (`engine_softbody::press`), and the force must stay within what the machines that do it have.
//!
//! * A mobile car crusher with 159 short tons (1.41 MN) closes on whole cars down to 24 inches (0.61 m), its
//!   maker's figures; a press of 210 tons (1.87 MN) cracks bare engines.
//! * A car baler pushes a whole car down its length and across with 163 t (1.60 MN) into a bale of 0.85 by 0.65 m.
//!
//! At every step's end no colliding node is past a plate and no surface passes through another.
//! The control is the stock sedan. Its engine and tank are held by links that never give, and
//! the press stops on them: 1,047 MN from above, 33 MN across, 5 MN along. When that is mended this test says so: judge the sedan with the others then.
use engine_softbody::crash_reference::Template;
use engine_softbody::explicit_beams::STEP;
use engine_softbody::press::{Press, Way};
use engine_softbody_authoring::crash_templates::template;

/// The way, and down to which gap (m) with at most which force (N).
const MACHINES: [(Way, &[(f32, f64)]); 3] = [(Way::Top, &[(0.61, 1.41e6), (0.47, 1.87e6)]), (Way::Nose, &[(0.85, 1.60e6)]), (Way::Side, &[(0.75, 1.60e6)])];
/// The plate's speed (m/s), and how far it goes between two readings of its force (m).
const SPEED: f32 = 2.0;
const LINE: f32 = 0.05;

/// Press `t` one way: what stopped the machine, or nothing.
fn stands(car: &str, t: &Template, way: Way, to: &[(f32, f64)]) -> Option<String> {
    let mut p = Press::new(t, way, SPEED).unwrap();
    let steps = (LINE / SPEED / STEP) as usize;
    let mut peak = (0.0, p.gap());
    while p.gap() - LINE > to[to.len() - 1].0 {
        p.run(steps);
        let (gap, most) = (p.gap(), to.iter().find(|x| p.gap() > x.0).unwrap().1);
        let (past, crossed) = (p.past(), p.world.mesh_crossings());
        if p.force > peak.0 {
            peak = (p.force, gap);
        }
        // (a number that is not one stops it too)
        if !(p.force <= most && past < 1.0e-3 && crossed == 0) {
            return Some(format!("{car} {way:?} at {gap:.2} m: {:.0} kN (at most {:.0}), {:.1} mm past a plate, {crossed} crossings", p.force * 1e-3, most * 1e-3, past * 1e3));
        }
    }
    println!("{car} {way:?} closes to {:.2} m: at most {:.0} kN, at {:.2} m; {:.0} kJ", p.gap(), peak.0 * 1e-3, peak.1, p.work * 1e-3);
    None
}

fn designs(loose: bool) -> impl Iterator<Item = &'static str> {
    use engine_vehiclegen::kit::wholes::{whole, SHIPPED};
    SHIPPED.iter().copied().filter(move |n| whole(n).unwrap().breakaway.is_some() == loose)
}

/// (a design whose parts come off has every body's own strength, `Breakaway::solids`)
#[test]
fn a_slow_press_closes_on_every_design_with_no_solid_block() {
    for name in designs(true) {
        let t = template(name).unwrap_or_else(|e| panic!("{name}: {e}"));
        let left: Vec<String> = std::thread::scope(|s| {
            let runs = MACHINES.map(|(way, to)| {
                let t = &t;
                s.spawn(move || stands(name, t, way, to))
            });
            runs.into_iter().filter_map(|r| r.join().unwrap()).collect()
        });
        assert!(left.is_empty(), "{name}: {left:#?}");
    }
}

#[test]
fn the_control_solid_blocks_stop_it() {
    for name in designs(false) {
        let t = template(name).unwrap_or_else(|e| panic!("{name}: {e}"));
        let (way, to) = MACHINES[0];
        println!("{}", stands(name, &t, way, to).unwrap_or_else(|| panic!("{name} can be pressed flat now: judge it as the others are")));
    }
}
