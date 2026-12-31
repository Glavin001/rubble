//! A run goes on with a step of another length in the middle of a crash.

use super::*;
use crate::model::Section;
use crate::pace::Pace;

const DT: f64 = 1.0 / 16000.0;

/// A tube and a rail beside it, both folding between a wall and a block of 60 kg at 20 m/s. These
/// steps are long for triangles this small, which makes the steel springy enough to be drawn
/// further than it would be: it does not tear here.
fn crash() -> Sim {
    let mut m = Model::default();
    let steel = m.material(Material {
        necks: None,
        ..Material::mild()
    });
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
            // In half a step metal is up to four times as stiff, and then what yields holds a
            // quarter.
            let most = if dt < DT { 0.75 } else { 0.3 };
            assert!(gone > -1e-3 * held && gone < most * held);
            was = now;
        }
    }
}

/// So a crash whose step changes every millisecond keeps its books as well as one whose steps are
/// all alike.
#[test]
fn a_crash_may_change_its_step() {
    let off = |all: &[f64]| {
        let (mut s, mut gap, mut owed) = (crash(), 0.0f64, f64::MAX);
        while s.time < 20e-3 {
            s.step(DT * all[(s.time * 1e3) as usize % all.len()]);
            gap = gap.max(s.ledger.gap().abs() / s.ledger.start);
            // Contact may owe some for a moment, and gives it back.
            if s.time > 17e-3 {
                owed = owed.min(s.ledger.contact.abs());
            }
        }
        let bent = s.ledger.plastic / s.ledger.start;
        println!("steps of {all:?}: off by {gap:.4}, {bent:.2} bent, contact {owed:.1e} J");
        assert!(bent > 0.3 && owed < 1e-6 * s.ledger.start);
        assert!(gap < 2e-3);
    };
    let alike = [&[1.0][..], &[2.0], &[0.5]];
    let all = [&[1.0, 0.5][..], &[1.0, 2.0], &[0.5, 0.25, 1.0, 0.7]];
    alike.into_iter().chain(all).for_each(off);
}

/// And what a long step made softer is as stiff again after it.
#[test]
fn a_long_step_leaves_no_trace() {
    let [mut a, mut b] = [crash(), crash()];
    b.fit(8.0 * DT);
    b.fit(DT);
    while a.time < 3e-3 {
        [&mut a, &mut b].into_iter().for_each(|s| s.step(DT));
    }
    let off = a.x.iter().zip(&b.x).map(|(p, q)| p.distance(*q));
    let off = off.fold(0.0, f64::max);
    println!("{:.1} J bent, {off:.1e} m apart", a.ledger.plastic);
    assert!(a.ledger.plastic > 100.0 && off < 1e-5);
}

/// Steps are short while it crushes, long once that is over, and short again when it is struck
/// again.
#[test]
fn steps_go_by_what_happens() {
    let (mut s, mut pace) = (crash(), Pace::new(DT, 4.0 * DT));
    let mut run = |s: &mut Sim, time: f64| {
        let (mut least, mut most) = (f64::MAX, 0.0f64);
        let end = s.time + time;
        while s.time < end {
            let dt = pace.next(s);
            (least, most) = (least.min(dt), most.max(dt));
            s.step(dt);
        }
        println!(
            "{:3.0} ms: {:.0} J bent, {:.2} to {:.2} times",
            1e3 * s.time,
            s.ledger.plastic,
            least / DT,
            most / DT
        );
        [least, most].map(|dt| dt / DT)
    };
    // It folds for a tenth of a second, rattles for some more and is quiet then.
    assert_eq!(run(&mut s, 0.1), [1.0; 2]);
    let bent = s.ledger.plastic;
    while run(&mut s, 0.02) != [4.0; 2] {
        assert!(s.time < 1.0, "it is never quiet");
    }
    assert!(s.ledger.plastic < 1.05 * bent);
    // The block again, as fast as at first: it is back at the rail within 20 ms.
    let block = s
        .frames
        .all
        .iter()
        .position(|f| 1.0 / f.inv > 50.0 && f.inv > 0.0);
    let block = &mut s.frames.all[block.expect("the block")];
    block.v.z = -20.0;
    assert_eq!(run(&mut s, 0.02)[0], 1.0);
}
