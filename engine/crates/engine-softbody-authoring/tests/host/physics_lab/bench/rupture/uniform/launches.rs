//! The punch launches the benches above predict one strike at a time, as a whole: over the full
//! 180 steps contact creates no energy, however the sheet tears.
use super::*;

/// The largest work contact added in one step (J), the rigid blocks it used, the steps it left
/// unresolved and the punch members found through the live sheet.
fn launch(x: f32, y: f32, speed: f32, laws: bool) -> (f64, u64, u64, usize) {
    let stock = if y == 0. { puncture::panel() } else { sheet() };
    let mut audit = skin::Audit::with_area(&stock, 360_000.);
    let mut w = world(vec![stock, puncture::punch(x, y, speed)], Quat::IDENTITY);
    w.continuous.as_mut().unwrap().velocity_laws = laws;
    let (mut before, mut gain, mut crossed) = (0., 0f64, 0);
    for _ in 0..180 {
        w.step();
        let work = total_contact_work(&w);
        gain = gain.max(work - before);
        before = work;
        crossed += puncture::tool_crossings(&w, &audit.observe(&w.vehicles[0]));
    }
    let ccd = &w.continuous.as_ref().unwrap().total.ccd;
    (gain, ccd.rigid_projections, ccd.unresolved, crossed)
}

#[test]
fn launches_create_no_energy() {
    // (the lane, the punch's speed): a sheet that tears, the same sheet struck gently, and a plug
    // torn out whole. 1 kg of punch brings ½v². Rounding of that energy bounds the step.
    for (x, y, speed) in [(0.135, 0.026, 15.), (0.135, 0.026, 0.6), (0.00135, 0., 5.)] {
        let rounding = 8. * f64::from(f32::EPSILON) * 0.5 * f64::from(speed * speed);
        for side in [-1., 1.] {
            let (gain, blocks, unresolved, crossed) = launch(side * x, y, speed, true);
            eprintln!(
                "{speed} m/s at {}: {gain:.1e} J, bound {rounding:.1e} J",
                side * x
            );
            assert!(gain <= rounding, "contact made {gain} J in one step");
            assert_eq!((blocks, unresolved, crossed), (0, 0, 0));
        }
        // The contact this replaced: rigid blocks, and energy from nothing.
        let (gain, blocks, ..) = launch(x, y, speed, false);
        eprintln!("{speed} m/s, replaced contact: {gain:.1e} J, {blocks} rigid blocks");
        assert!(gain > rounding);
        assert_eq!(blocks > 0, speed > 1.);
    }
}
