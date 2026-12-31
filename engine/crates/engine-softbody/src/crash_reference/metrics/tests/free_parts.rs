//! `free_parts`: what is held by nothing any more, though a stop still stands against it.

use super::*;
use crate::desc::BeamKind;

#[test]
fn crash_metrics_a_part_against_a_stop_is_free() {
    // Two masses, a tie that breaks and a stop that cannot pull.
    let mut d = desc((0..3).map(|i| node(&format!("n{i}"), [0.0, 0.5, i as f32], 1.0 + i as f32)).collect(), &[(0, 1), (1, 2), (0, 2)]);
    d.beams[2].kind = BeamKind::Support;
    let (t, b) = scene(&[("car", &d, ZoneMap::default(), Vec3::ZERO, 0.0, Vec3::ZERO)], vec![]);
    let x0 = sample(&b, 0.0);
    let whole = run(&t, &b, &[x0.clone(), x0.clone()]);
    near(&whole, "car.free_parts", 0.0, 0.0);
    near(&whole, "car.free_mass", 0.0, 0.0);
    let mut x1 = x0.clone();
    x1.beams[0][1].broken = true;
    let m = run(&t, &b, &[x0, x1]);
    near(&m, "car.detached_parts", 0.0, 0.0);
    near(&m, "car.free_parts", 1.0, 0.0);
    near(&m, "car.free_mass", 3.0, 1e-6);
}

#[test]
fn crash_metrics_a_bolt_that_may_be_drawn_out_is_a_fastening() {
    // Both break once drawn out past a travel. The bolt has a force to break at too, a sheet's tie not.
    let d = desc((0..2).map(|i| node(&format!("n{i}"), [0.0, 0.5, i as f32], 1.0)).collect(), &[(0, 1)]);
    let (_, b) = scene(&[("car", &d, ZoneMap::default(), Vec3::ZERO, 0.0, Vec3::ZERO)], vec![]);
    let any = b.fleet[0].beams[0];
    let of = |strength: f32, group: i32| beams::is_fastening(&Beam { kind: ExplicitKind::JbeamPlain, long_bound: -1.0, strength, group, ..any });
    assert!(of(4500.0, 7));
    assert!(!of(f32::MAX, 7));
    assert!(!of(4500.0, 0));
}
