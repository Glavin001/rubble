//! The raycast wheels' anti-roll bar with a wheel off the ground (`docs/deformable-vehicles.md` section 6;
//! [`ExplicitBeams::series_bar`], off by default).
//!
//! The drive pass applied a bar only while both its wheels were on the ground
//! (`explicit_drive::drive_pass`). A real bar is a torsion spring between the two suspension
//! arms: it acts whether or not a wheel touches. Switched on at a landing with the axle's
//! travel already apart, its energy ½ k_ar Δl² appeared at once (a converted Camry: 63 mm,
//! 36 J in one step, 21.6 to 24.7 J of synchronised energy; rulebook 12.ae mechanism 2).
//!
//! A wheel off the ground carries no load, so it hangs where its own spring and the bar
//! balance: the two in series. With the other wheel at length `l_o`, the hanging wheel's
//! spring `k (l_max − l) = k_ar (l − l_o)` gives `l = (k l_max + k_ar l_o) / (k + k_ar)`,
//! and the bar pushes the other wheel with `k_ar (l − l_o)`. A wheel on the ground whose own
//! spring cannot hold the bar's pull (the ground is below where the wheel would hang) lifts
//! and hangs the same way; a load its damper alone takes below zero is clamped as before, the
//! wheel at the ground's length. So the bar's force is
//! continuous through a landing and a lift-off: the ground meets a hanging wheel at the length
//! it hangs at, where its load is zero (a ray that finds the ground below that length finds no
//! wheel: the suspension's reach is its full droop, the hanging wheel is shorter). The stored energy is
//! `½ k_ar (l_l − l_r)² + Σ ½ k (l_max − l)²` over the hanging wheels, a function of the
//! lengths alone. With both wheels on the ground and loaded, the arithmetic is the old rule's.

use crate::explicit_beams::ExplicitBeams;

/// [`ExplicitBeams::series_bar`]'s default: off (`RUBBLE_SERIES_BAR=1` turns it on for the
/// CPU tools).
pub fn series_default() -> bool {
    std::env::var("RUBBLE_SERIES_BAR").is_ok_and(|v| v == "1")
}

/// One bar between two wheels (index 0 and 1): spring rates `k`, full-droop lengths `smax`,
/// the bar's rate `kar`, whether each wheel's ray met the ground (`on`), and each wheel's
/// suspension length and load before the bar. Returns the lengths (a hanging wheel's is where
/// it hangs) and the loads with the bar.
pub fn series(k: [f32; 2], smax: [f32; 2], kar: f32, on: [bool; 2], len: [f32; 2], load: [f32; 2]) -> ([f32; 2], [f32; 2]) {
    let free = |me: usize, other: f32| (k[me] * smax[me] + kar * other) / (k[me] + kar);
    // neither on the ground: both hang, the bar between their two springs
    let both_free = || {
        let d = (smax[0] - smax[1]) / (1.0 + kar / k[0] + kar / k[1]);
        ([smax[0] - kar / k[0] * d, smax[1] + kar / k[1] * d], [0.0, 0.0])
    };
    let mut on = on;
    if on[0] && on[1] {
        // the ground meets a wheel only at or above the length the wheel hangs at (where its own
        // spring's load is the bar's pull): a ray that finds the ground below it finds no wheel
        // there, whatever load its damper would make of the closing speed
        let over = [len[0] - free(0, len[1]), len[1] - free(1, len[0])];
        if over[0] > 0.0 || over[1] > 0.0 {
            on[if over[0] > over[1] { 0 } else { 1 }] = false;
        } else {
            // both on the ground: the old rule. A load its damper takes below zero is clamped;
            // the wheel stays at the ground's length (it has no other: moving it to where it
            // would hang and back moved the bar's energy with it, 31 J in a step on a converted
            // hatchback)
            let diff = len[0] - len[1];
            return (len, [(load[0] - kar * diff).max(0.0), (load[1] + kar * diff).max(0.0)]);
        }
    }
    match on {
        [true, false] => {
            let e = free(1, len[0]);
            ([len[0], e], [(load[0] - kar * (len[0] - e)).max(0.0), 0.0])
        }
        [false, true] => {
            let e = free(0, len[1]);
            ([e, len[1]], [0.0, (load[1] + kar * (e - len[1])).max(0.0)])
        }
        _ => both_free(),
    }
}

/// Every anti-roll bar of `c` on the wheels' lengths and loads (`on`: the wheel's ray met the
/// ground). `series` off: the old rule, a bar only with both its wheels on the ground.
pub fn apply(series_bar: bool, c: &crate::explicit_drive::DriveConfig, on: &[bool; crate::explicit_drive::MAX_WHEELS], len: &mut [f32; crate::explicit_drive::MAX_WHEELS], load: &mut [f32; crate::explicit_drive::MAX_WHEELS]) {
    for &(l, r, kar) in &c.anti_roll {
        let (l, r) = (l as usize, r as usize);
        if series_bar {
            let (w, v) = (&c.wheels[l], &c.wheels[r]);
            let (ln, ld) = series([w.k, v.k], [w.susp_max, v.susp_max], kar, [on[l], on[r]], [len[l], len[r]], [load[l], load[r]]);
            (len[l], len[r], load[l], load[r]) = (ln[0], ln[1], ld[0], ld[1]);
        } else if on[l] && on[r] {
            let diff = len[l] - len[r];
            load[l] = (load[l] - kar * diff).max(0.0);
            load[r] = (load[r] + kar * diff).max(0.0);
        }
    }
}

/// The energy a bar and its hanging wheels' springs store (J): `on` as [`series`] returned
/// the loads (a wheel with no load hangs).
pub fn energy(k: [f32; 2], smax: [f32; 2], kar: f32, hangs: [bool; 2], len: [f32; 2]) -> f64 {
    let mut e = 0.5 * f64::from(kar) * f64::from(len[0] - len[1]).powi(2);
    for i in 0..2 {
        if hangs[i] {
            e += 0.5 * f64::from(k[i]) * f64::from(smax[i] - len[i]).powi(2);
        }
    }
    e
}

/// Refuse a GPU upload of a fleet with [`ExplicitBeams::series_bar`] on: the CPU reference
/// only, no kernel implements it yet.
pub fn assert_cpu_only(vehicles: &[ExplicitBeams]) {
    for (i, v) in vehicles.iter().enumerate() {
        assert!(!v.series_bar, "explicit vehicles: vehicle {i} has series_bar on (engine-softbody explicit_bar.rs): it runs on the CPU reference only, no GPU kernel implements it yet");
    }
}
