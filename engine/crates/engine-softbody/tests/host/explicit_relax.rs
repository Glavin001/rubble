//! A yielded beam's unloading (`explicit_relax`, a measurement, off by default): only a beam
//! that has yielded is touched, once per unloading, before its force (so the step's force and
//! energy are the shortened stretch's), and what it gives back is (1 − r)² of what it held. A beam that never yielded is never touched, so elastic
//! structures (the bars of the known-solution tests, a parked car) are as before.

use engine_softbody::explicit_beams::{Beam, ExplicitKind, ExplicitType};
use engine_softbody::explicit_relax::Relax;

const K: f32 = 1.0e6;
const YIELD: f32 = 30_000.0;

fn beam() -> Beam {
    Beam::new(0, 1, ExplicitKind::Plain, ExplicitType::Deformable, K, 0.0, 0.5, YIELD, 90_000.0, 0.0)
}

fn rule(r: f32, alpha: f32) -> Relax {
    Relax::new(r, alpha)
}

#[test]
fn a_beam_that_never_yielded_is_never_touched() {
    let mut x = rule(0.9, 0.9);
    let mut b = beam();
    // loaded to 0.99 of its yield force and unloaded to nothing, in compression and in tension
    for e in [-0.0297f32, -0.02, -0.005, 0.0, 0.0297, 0.01, 0.0] {
        x.before(0, b.rest + e, &mut b);
        assert_eq!(b.rest, 0.5, "at stretch {e}");
    }
    assert_eq!(x.removed_j, 0.0);
}

#[test]
fn a_yielded_beam_gives_back_its_steel_s_share_once() {
    let (r, alpha) = (0.9f32, 0.9f32);
    let mut x = rule(r, alpha);
    let mut b = beam();
    let at_yield = -YIELD / K; // -30 mm of elastic stretch
    x.before(0, b.rest + at_yield, &mut b);
    // its force yields it in compression this step: its rest length moved (0.5 -> 0.47)
    b.rest = 0.47;
    // seen at the next step, still at 0.95 of its yield force: nothing
    x.before(0, b.rest + 0.95 * at_yield, &mut b);
    assert_eq!(b.rest, 0.47);
    // under 0.9 of it: r of the stretch becomes permanent set before the force, which is
    // then (1 - r) of what it would have been
    let e = 0.85 * at_yield;
    x.before(0, b.rest + e, &mut b);
    assert!((b.rest - (0.47 + r * e)).abs() < 1e-7, "rest {}", b.rest);
    let (before, after) = (0.5 * K * e * e, 0.5 * K * (e - r * e).powi(2));
    assert!((after / before - (1.0 - r).powi(2)).abs() < 1e-4, "kept {after} of {before} J");
    assert!((x.removed_j - f64::from(before - after)).abs() < 0.01 * f64::from(before));
    // once: it unloads the rest of the way, or loads again short of yield, untouched
    let rest = b.rest;
    for e2 in [0.1 * e, 0.0, 0.5 * at_yield] {
        x.before(0, rest + e2, &mut b);
        assert_eq!(b.rest, rest);
    }
}

#[test]
fn the_stored_energy_never_rises_however_fast_the_beam_unloads() {
    // The stretch the rule shortens is this step's own: whatever the length is when it
    // acts, the beam holds (1 - r)^2 of what it held at that length, never more. (Acting
    // after the force on a stretch one step old, a beam that had unloaded from 27 mm to
    // 1 mm in the step ended 23 mm past its new rest length.)
    for now in [0.027f32, 0.01, 0.001, 1e-5, -0.004] {
        let mut x = rule(0.9, 0.9);
        let mut b = beam();
        x.before(0, b.rest + YIELD / K, &mut b);
        b.rest = 0.53; // yielded in tension
        let len = b.rest + now;
        let held = 0.5 * K * now * now;
        x.before(0, len, &mut b);
        let holds = 0.5 * K * (len - b.rest).powi(2);
        assert!(holds <= held * 1.00001, "stretch {now}: {holds} J after, {held} J before");
    }
}

#[test]
fn it_shortens_the_stretch_in_tension_too_and_is_off_at_zero() {
    let mut x = rule(0.8, 0.5);
    let mut b = beam();
    x.before(0, b.rest + YIELD / K, &mut b);
    b.rest = 0.53; // yielded in tension
    let e = 0.4 * YIELD / K;
    x.before(0, b.rest + e, &mut b);
    assert!((b.rest - (0.53 + 0.8 * e)).abs() < 1e-7 && b.rest > 0.53, "rest {}", b.rest);
    // r = 0: off
    let mut off = rule(0.0, 0.9);
    let mut c = beam();
    off.before(0, c.rest - 0.03, &mut c);
    c.rest = 0.47;
    off.before(0, c.rest - 0.01, &mut c);
    assert_eq!((c.rest, off.removed_j), (0.47, 0.0));
}
