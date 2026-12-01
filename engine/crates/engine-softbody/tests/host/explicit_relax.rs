//! A yielded beam's unloading (`explicit_relax`, a measurement, off by default): only a beam
//! that has yielded is touched, once per unloading, the force only falls, and what it gives
//! back is (1 − r)² of what it held. A beam that never yielded is never touched, so elastic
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
        x.step(0, b.rest, e, &mut b);
        assert_eq!(b.rest, 0.5, "at stretch {e}");
    }
    assert_eq!(x.removed_j, 0.0);
}

#[test]
fn a_yielded_beam_gives_back_its_steel_s_share_once() {
    let (r, alpha) = (0.9f32, 0.9f32);
    let mut x = rule(r, alpha);
    let mut b = beam();
    // it yields in compression this step: its rest length moved (0.5 -> 0.47); the rule waits
    let old = b.rest;
    b.rest = 0.47;
    let at_yield = -YIELD / K; // -30 mm of elastic stretch
    x.step(0, old, at_yield, &mut b);
    assert_eq!(b.rest, 0.47);
    // still at 0.95 of its yield force: nothing
    x.step(0, b.rest, 0.95 * at_yield, &mut b);
    assert_eq!(b.rest, 0.47);
    // under 0.9 of it: r of the stretch becomes permanent set, the force falls to (1 - r) of it
    let e = 0.85 * at_yield;
    x.step(0, b.rest, e, &mut b);
    assert!((b.rest - (0.47 + r * e)).abs() < 1e-7, "rest {}", b.rest);
    let (before, after) = (0.5 * K * e * e, 0.5 * K * (e - r * e).powi(2));
    assert!((after / before - (1.0 - r).powi(2)).abs() < 1e-4, "kept {after} of {before} J");
    assert!((x.removed_j - f64::from(before - after)).abs() < 0.01 * f64::from(before));
    // once: it unloads the rest of the way, or loads again short of yield, untouched
    let rest = b.rest;
    for e2 in [0.1 * e, 0.0, 0.5 * at_yield] {
        x.step(0, b.rest, e2, &mut b);
        assert_eq!(b.rest, rest);
    }
}

#[test]
fn it_shortens_the_stretch_in_tension_too_and_is_off_at_zero() {
    let mut x = rule(0.8, 0.5);
    let mut b = beam();
    let old = b.rest;
    b.rest = 0.53; // yielded in tension
    x.step(0, old, YIELD / K, &mut b);
    let e = 0.4 * YIELD / K;
    x.step(0, b.rest, e, &mut b);
    assert!((b.rest - (0.53 + 0.8 * e)).abs() < 1e-7 && b.rest > 0.53, "rest {}", b.rest);
    // r = 0: off
    let mut off = rule(0.0, 0.9);
    let mut c = beam();
    let old = c.rest;
    c.rest = 0.47;
    off.step(0, old, -0.03, &mut c);
    off.step(0, c.rest, -0.01, &mut c);
    assert_eq!((c.rest, off.removed_j), (0.47, 0.0));
}
