//! The Kit's car, as the solver gets it.

use engine_crash::{crossing::standing, Sim};
use engine_crash_lab::{
    car::{kit, scale::weigh},
    crash::slab,
};
use glam::DVec3;

/// It weighs what the Kit says, balances where a front-engined car does, nothing in it passes
/// through anything, and it stands on its springs without falling or coming apart.
#[test]
fn the_car_stands() {
    let (mut m, made) = kit("kit_midsize", 0.2).unwrap();
    // Every panel is held where the Kit holds it, to about half a cell.
    assert!(made.off < 0.12, "{made:?}");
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
    (0..320).for_each(|_| s.step(1.0 / 16000.0));
    // What gravity did, for what it would have done to a thing nothing holds up.
    let l = s.ledger;
    let fallen = 0.5 * w.kg * (9.81 * s.time).powi(2);
    assert!(l.outside < 0.1 * fallen, "it falls: {l:?}, of {fallen}");
    assert!(l.gap().abs() < 1.0, "energy from nowhere: {l:?}");
    assert_eq!(s.joints.torn, [0, 0], "standing pulls it apart");
    let carried: f64 = s
        .mounts
        .iter()
        .filter(|h| h.what.slack[1] != 0.0)
        .map(|h| h.load()[1])
        .sum();
    let share = -carried / (w.kg * 9.81);
    assert!(
        (0.6..1.1).contains(&share),
        "the springs carry {share} of it"
    );
}
