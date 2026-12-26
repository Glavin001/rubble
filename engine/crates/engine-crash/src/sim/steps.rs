//! A run goes on with a step of another length in the middle of a crash.

use super::*;
use crate::model::Section;

const DT: f64 = 1.0 / 16000.0;

/// A tube and a rail beside it, both folding between a wall and a block of 60 kg at 20 m/s.
fn crash() -> Sim {
    let mut m = Model::default();
    let steel = m.material(Material::mild());
    let (tube, rail, block, wall) = (
        m.part("tube"),
        m.part("rail"),
        m.part("block"),
        m.part("wall"),
    );
    let (side, long) = (0.08, 0.3);
    let ids = m.square_tube([0.0; 3], side, long, 3, 9, 1.2e-3, steel, tube);
    m.wave(&ids, [0.0; 3], side, 0.4e-3);
    let section = m.section(Section::boxed(0.05, 0.05, 1.5e-3));
    // It leans, so it bends too.
    let path: Vec<[f64; 3]> = (0..=4)
        .map(|i| i as f64 / 4.0)
        .map(|t| [0.13 + 0.03 * t, 0.0, long * t])
        .collect();
    let (stations, _) = m.member(&path, [0.0, 1.0, 0.0], section, steel, rail);
    let size = [0.4, 0.3, 0.1];
    let (hammer, _) = m.block([0.05, 0.0, long + 0.052], size, 60.0, 1e-3, block);
    m.bodies[hammer as usize].velocity = [0.0, 0.0, -20.0];
    let (still, _) = m.block([0.05, 0.0, -0.052], size, 60.0, 1e-3, wall);
    m.bodies[still as usize].fixed = true;
    m.bodies[stations[0] as usize].fixed = true;
    let mut s = Sim::new(&m);
    s.fit(DT);
    s
}

/// What everything holds, with what fitting it to a step of `dt` lets go of.
fn holds(s: &mut Sim, dt: f64) -> [f64; 2] {
    let was = s.ledger.plastic;
    let t = s.metal(dt);
    [t.elastic, s.ledger.plastic - was + t.plastic]
}

/// Whatever the metal holds when the step changes it goes on holding: only what it would have to
/// spring too far for goes, and that is booked to the last thousandth, longer or shorter.
#[test]
fn metal_holds_what_it_held() {
    for by in [1.0 + 1e-6, 2.0, 4.0, 8.0, 0.5] {
        let mut s = crash();
        while s.time < 6e-3 {
            s.step(DT);
        }
        let l = s.ledger;
        assert!(
            l.kinetic > 0.1 * l.start && l.plastic > 0.1 * l.start,
            "{l:?}"
        );
        let [held, _] = holds(&mut s, DT);
        let mut was = held;
        // And back again.
        for dt in [by * DT, DT] {
            let [now, gone] = holds(&mut s, dt);
            println!("a step {by} times as long: of {was:.2} J it holds {now:.2}, {gone:.2} gone");
            assert!((now + gone - was).abs() < 1e-3 * held);
            assert!(gone > -1e-3 * held && gone < 0.3 * held);
            was = now;
        }
    }
}

/// So a crash whose step changes every millisecond keeps its books. The pull that brought things
/// here is not the one they go on with, so each change is off by a share of what one step does.
#[test]
fn a_crash_may_change_its_step() {
    for all in [&[1.0][..], &[1.0, 0.5], &[1.0, 2.0], &[0.5, 0.25, 1.0, 0.7]] {
        let (mut s, mut gap) = (crash(), 0.0f64);
        while s.time < 20e-3 {
            s.step(DT * all[(s.time * 1e3) as usize % all.len()]);
            gap = gap.max(s.ledger.gap().abs() / s.ledger.start);
        }
        let l = s.ledger;
        let [gap, bent] = [gap, l.plastic / l.start].map(|e| 100.0 * e);
        println!("steps of {all:?}: off by {gap:.3} %, {bent:.1} % bent");
        assert!(gap < 0.9 && bent > 30.0);
        assert!(l.contact.abs() < 1e-6 * l.start);
    }
}
