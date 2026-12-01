//! The anti-roll bar with a wheel off the ground (`explicit_bar`, `docs/deformable-vehicles.md` section 6): its force is
//! continuous through a landing and a lift-off, and it is the derivative of a stored energy.
//! The numbers are a converted car's (rulebook 12.ae mechanism 2): wheel rate 36.4 kN/m, bar
//! 18.2 kN/m, the axle's travel 63 mm apart when the hanging wheel lands.

use engine_softbody::explicit_bar::{energy, series};

const K: [f32; 2] = [36_400.0, 36_400.0];
const SMAX: [f32; 2] = [0.30, 0.30];
const KAR: f32 = 18_200.0;

/// A wheel's own spring load at length `l` (no damper, no bump stop).
fn spring(i: usize, l: f32) -> f32 {
    (K[i] * (SMAX[i] - l)).max(0.0)
}

/// The old rule: a bar only with both wheels on the ground.
fn old(on: [bool; 2], len: [f32; 2], load: [f32; 2]) -> [f32; 2] {
    if on[0] && on[1] {
        let d = len[0] - len[1];
        [(load[0] - KAR * d).max(0.0), (load[1] + KAR * d).max(0.0)]
    } else {
        load
    }
}

#[test]
fn both_on_the_ground_is_the_old_rule() {
    for (a, b) in [(0.20, 0.22), (0.25, 0.18), (0.21, 0.21)] {
        let (len, load) = ([a, b], [spring(0, a), spring(1, b)]);
        let (ln, ld) = series(K, SMAX, KAR, [true, true], len, load);
        assert_eq!(ln, len);
        assert_eq!(ld, old([true, true], len, load), "lengths {a} {b}");
    }
}

#[test]
fn a_landing_switches_nothing_on() {
    // wheel 0 pressed to 0.237 m, wheel 1 off the ground: it hangs where its spring and the
    // bar balance, (k s + k_ar l0) / (k + k_ar) = 0.279 m
    let l0 = 0.237f32;
    let (ln, ld) = series(K, SMAX, KAR, [true, false], [l0, SMAX[1]], [spring(0, l0), 0.0]);
    let hang = (K[1] * SMAX[1] + KAR * l0) / (K[1] + KAR);
    assert!((ln[1] - hang).abs() < 1e-6 && (hang - 0.279).abs() < 1e-3, "hangs at {}", ln[1]);
    assert_eq!(ld[1], 0.0);
    // the bar already loads wheel 0 (in series with the hanging wheel's spring)
    let bar = ld[0] - spring(0, l0);
    assert!((bar - KAR * (hang - l0)).abs() < 1e-2 && bar > 700.0, "bar {bar} N");
    // the ground reaches the hanging wheel: at the length it hangs at, the loads are the same
    for dl in [1e-4f32, 0.0, -1e-4] {
        let l1 = hang + dl;
        let (_, lg) = series(K, SMAX, KAR, [true, true], [l0, l1], [spring(0, l0), spring(1, l1)]);
        assert!((lg[0] - ld[0]).abs() < 3.0 && lg[1] < 6.0, "at {dl}: {lg:?} against {ld:?}");
    }
    // the old rule at the same landing: the bar's whole force at once on a wheel 63 mm apart
    let l1 = SMAX[1];
    let before = old([true, false], [l0, l1], [spring(0, l0), 0.0]);
    let after = old([true, true], [l0, l1], [spring(0, l0), spring(1, l1)]);
    let jump = after[0] - before[0];
    assert!((jump - KAR * 0.063).abs() < 1.0, "old jump {jump} N");
    let e_old = 0.5 * f64::from(KAR) * 0.063f64.powi(2);
    assert!((e_old - 36.1).abs() < 0.2, "old rule: {e_old} J appear at the landing");
}

/// The ray reaches to full droop (0.30 m); the hanging wheel is at 0.279 m. Ground between the
/// two is under the wheel, not at it: whatever load the damper would make of the closing speed
/// (6 kN here), the wheel still hangs and the bar's stretch does not jump.
#[test]
fn ground_below_a_hanging_wheel_is_not_a_landing() {
    let l0 = 0.237f32;
    let hang = (K[1] * SMAX[1] + KAR * l0) / (K[1] + KAR);
    let (air_len, air) = series(K, SMAX, KAR, [true, false], [l0, SMAX[1]], [spring(0, l0), 0.0]);
    for l1 in [0.299f32, 0.290, hang + 1e-4] {
        let (ln, ld) = series(K, SMAX, KAR, [true, true], [l0, l1], [spring(0, l0), spring(1, l1) + 6_000.0]);
        assert_eq!((ln, ld), (air_len, air), "ground at {l1} m under a wheel hanging at {hang} m");
        let e = energy(K, SMAX, KAR, [false, true], ln);
        assert!((e - energy(K, SMAX, KAR, [false, true], air_len)).abs() < 1e-9);
    }
    // at the length it hangs at, it lands: its load is the damper's, the bar's push unchanged
    let (ln, ld) = series(K, SMAX, KAR, [true, true], [l0, hang - 1e-4], [spring(0, l0), spring(1, hang - 1e-4) + 6_000.0]);
    assert!((ln[1] - hang).abs() < 2e-4 && (ld[1] - 6_000.0).abs() < 10.0 && (ld[0] - air[0]).abs() < 3.0, "{ln:?} {ld:?}");
}

#[test]
fn the_bar_lifts_a_lightly_loaded_wheel() {
    // wheel 1 barely on the ground, wheel 0 pressed: the old rule clamped wheel 1's load at
    // zero and still pushed wheel 0 with the whole k_ar * diff
    let (l0, l1) = (0.20f32, 0.295f32);
    let load = [spring(0, l0), spring(1, l1)];
    let (ln, ld) = series(K, SMAX, KAR, [true, true], [l0, l1], load);
    assert_eq!(ld[1], 0.0);
    assert!(ln[1] < l1, "wheel 1 lifts off the ground: {} against {l1}", ln[1]);
    let o = old([true, true], [l0, l1], load);
    assert!(ld[0] < o[0] - 400.0, "series {} N against the old rule's {} N", ld[0], o[0]);
    // and it is continuous where wheel 1's load reaches zero
    let edge = (K[1] * SMAX[1] + KAR * l0) / (K[1] + KAR);
    let a = series(K, SMAX, KAR, [true, true], [l0, edge - 1e-4], [spring(0, l0), spring(1, edge - 1e-4)]).1;
    let b = series(K, SMAX, KAR, [true, true], [l0, edge + 1e-4], [spring(0, l0), spring(1, edge + 1e-4)]).1;
    assert!((a[0] - b[0]).abs() < 6.0 && a[1] < 6.0 && b[1] == 0.0, "{a:?} {b:?}");
}

#[test]
fn the_force_is_the_energy_s_derivative() {
    // wheel 1 hangs; wheel 0's length swept: the bar's load on wheel 0 is -dE/dl0
    let e = |l0: f32| {
        let (ln, _) = series(K, SMAX, KAR, [true, false], [l0, SMAX[1]], [spring(0, l0), 0.0]);
        energy(K, SMAX, KAR, [false, true], ln)
    };
    for l0 in [0.15f32, 0.20, 0.26] {
        let (_, ld) = series(K, SMAX, KAR, [true, false], [l0, SMAX[1]], [spring(0, l0), 0.0]);
        let bar = f64::from(ld[0] - spring(0, l0));
        let d = (e(l0 + 1e-3) - e(l0 - 1e-3)) / 2e-3;
        assert!((bar + d).abs() < 0.01 * bar.abs().max(1.0), "at {l0}: bar {bar} N, -dE/dl {}", -d);
    }
    // neither on the ground, equal droop: nothing stored, no load
    let (ln, ld) = series(K, SMAX, KAR, [false, false], SMAX, [0.0, 0.0]);
    assert_eq!((ln, ld), (SMAX, [0.0, 0.0]));
    assert_eq!(energy(K, SMAX, KAR, [true, true], ln), 0.0);
}
