//! What mounts lose, against what a textbook has a weight on a spring do.

use engine_crash::model::{Anchor, Body, Mount};
use engine_crash::{Model, Sim};
use std::f64::consts::{PI, TAU};

/// 100 kg on one mount that holds it `stiff` each way (N/m), moving at `v` (m/s) along x.
fn weight(stiff: f64, v: f64, more: Mount) -> Sim {
    let mut m = Model::default();
    let body = |fixed: bool| Body {
        at: [0.0; 3],
        mass: 100.0,
        inertia: [10.0, 10.0, 10.0, 0.0, 0.0, 0.0],
        fixed,
        ..Body::default()
    };
    m.bodies = vec![body(true), body(false)];
    m.bodies[1].velocity = [v, 0.0, 0.0];
    let ends = [Anchor::Body(0), Anchor::Body(1)];
    m.mounts.push(Mount {
        loss: more.loss,
        rubs: more.rubs,
        ..Mount::rubber(ends, [0.0; 3], stiff, Mount::FIRM, Mount::FIRM)
    });
    let mut s = Sim::new(&m);
    s.damping = 0.0;
    s
}

fn none() -> Mount {
    let ends = [Anchor::Body(0), Anchor::Body(1)];
    Mount::rubber(ends, [0.0; 3], 0.0, Mount::FIRM, Mount::FIRM)
}

/// When and how far out it turns round, for so long (s), and the worst gap in the books (J).
fn turns(s: &mut Sim, long: f64, dt: f64) -> (Vec<[f64; 2]>, f64) {
    let (mut out, mut was, mut gap) = (Vec::new(), [0.0; 2], 0f64);
    while s.time < long {
        s.step(dt);
        let x = s.frames.all[1].x.x;
        if (was[1] - was[0]) * (x - was[1]) < 0.0 {
            out.push([s.time, was[1].abs()]);
        }
        was = [was[1], x];
        gap = gap.max(s.ledger.gap().abs());
    }
    (out, gap)
}

/// What rubber takes from a swing is the same share of what its spring holds, whether that is slow or
/// fast: 2π · loss. (Its arms make it stiffer too, so a swing holds more than its spring does.)
#[test]
fn rubber_stills_slow_swings_and_fast_ones_alike() {
    let loss = 0.1;
    for hertz in [2.0, 5.0, 12.0] {
        let stiff = 100.0 * (TAU * hertz) * (TAU * hertz);
        let mut s = weight(stiff, 0.2, Mount { loss, ..none() });
        let start = s.ledger.start.max(0.5 * 100.0 * 0.2 * 0.2);
        let (out, gap) = turns(&mut s, 6.0 / hertz, 1.0 / 8000.0);
        // Two turns to a swing.
        let left = (out[10][1] / out[2][1]).powf(1.0 / 4.0);
        let faster = 4.0 / (out[10][0] - out[2][0]) / hertz;
        let share = -left.ln() / (PI * loss) * faster * faster;
        println!("{hertz} Hz, {faster:.3} times as fast: {left:.3} of each swing is left, {share:.2} of the loss asked for; gap {gap:.1e} J");
        assert!((share - 1.0).abs() < 0.15);
        assert!(gap < 2e-3 * start);
    }
}

/// Dry friction F takes 4F/k from every swing, however wide it is, until the spring pushes with less
/// than F; and there it stands still.
#[test]
fn a_strut_that_sticks_stands_still() {
    let (stiff, rubs) = (27e3, 110.0);
    let friction = Mount {
        rubs: [rubs, 0.0, 0.0, 0.0, 0.0, 0.0],
        ..none()
    };
    let mut s = weight(stiff, 0.8, friction);
    let start = 0.5 * 100.0 * 0.8 * 0.8;
    let (out, gap) = turns(&mut s, 0.8, 1.0 / 8000.0);
    let less: Vec<f64> = out.windows(2).map(|w| w[0][1] - w[1][1]).collect();
    let theory = 2.0 * rubs / stiff;
    println!(
        "turns at (s, m) {out:.4?}, {less:.4?} less each; theory {theory:.4}; gap {gap:.1e} J"
    );
    assert!(less.len() >= 2);
    for l in &less {
        assert!((l / theory - 1.0).abs() < 0.05);
    }
    assert!(gap < 2e-3 * start);
    // It lies where friction holds it, not where its spring is slack.
    while s.time < 6.0 {
        s.step(1.0 / 8000.0);
    }
    let x = s.frames.all[1].x.x;
    println!("lies at {x:.4} m");
    assert!(x.abs() <= 1.1 * rubs / stiff);
}
