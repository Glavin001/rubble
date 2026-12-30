//! A holding cell's bending about the line its chords lie on (`FE_PLAN_COUPLE=1`, off by default).
//!
//! The collapse measure ([`super::strength::Measure::Collapse`]) gives the chords sharing a
//! holding cell its bending couple in one direction: their largest separation. When the chords
//! all lie on one line through the section (a sill's low and high nodes, one above the other:
//! nodes keep at least the least beam apart, [`super::draft::MIN_BEAM`], more than a sill is
//! wide), the cell has no couple about that line, and a sill pushed across the car by a pole
//! folds in plan at a small fraction of its section's plastic moment. Here such a cell's
//! plastic moment about the line, M_p, is carried as a couple by the nearest chord of its group
//! off the line (within [`REACH`], at least [`super::strength::TRUSS_MIN`] off it: the floor's
//! or body side's chord beside the sill) and the cell's own chords: M_p / h each way, h the off
//! chord's distance from the line, added to what the sharing already gave them.

use super::strength::{Piece, MP_DIRS, TRUSS_MIN};
use std::collections::BTreeMap;

/// Farthest the off-line chord may be from the cell's line (m): a sill's zone (sill, body side,
/// floor edge) is about this wide (estimate).
pub const REACH: f64 = 0.25;

/// Whether the rule is on (`FE_PLAN_COUPLE=1`).
pub fn enabled() -> bool {
    std::env::var("FE_PLAN_COUPLE").is_ok_and(|v| v == "1")
}

/// Add holding cell `p`'s couple about its chords' line ([`enabled`] only; `share` the chords
/// sharing it, `chords` every chord crossing the cut, `got` the yields being shared out).
pub fn couple(p: &Piece, share: &[&(usize, [f64; 2], f64)], chords: &[(usize, [f64; 2], f64)], got: &mut BTreeMap<usize, f64>) {
    if !(enabled() && p.cell && p.hold) || share.is_empty() {
        return;
    }
    // the chords' line: through the first and the farthest from it (one chord: vertical)
    let a = share[0].1;
    let far = share.iter().map(|c| c.1).max_by(|x, y| (x[0] - a[0]).hypot(x[1] - a[1]).total_cmp(&(y[0] - a[0]).hypot(y[1] - a[1]))).unwrap_or(a);
    let l = (far[0] - a[0]).hypot(far[1] - a[1]);
    let dir = if l >= TRUSS_MIN { [(far[0] - a[0]) / l, (far[1] - a[1]) / l] } else { [0.0, 1.0] };
    let off = |q: [f64; 2]| ((q[0] - a[0]) * dir[1] - (q[1] - a[1]) * dir[0]).abs();
    if share.iter().any(|c| off(c.1) >= TRUSS_MIN) {
        return; // the chords already span two directions
    }
    let mine: Vec<usize> = share.iter().map(|c| c.0).collect();
    let Some(c) = chords.iter().filter(|c| !mine.contains(&c.0) && (TRUSS_MIN..=REACH).contains(&off(c.1))).min_by(|x, y| off(x.1).total_cmp(&off(y.1)).then(x.0.cmp(&y.0))) else { return };
    // the moment about the line: the plastic moment whose chord separation is normal to it
    let th = (-dir[0]).atan2(dir[1]).rem_euclid(std::f64::consts::PI);
    let k = (th / (std::f64::consts::PI / MP_DIRS as f64)).round() as usize % MP_DIRS;
    let f = p.mp_nm[k] / off(c.1);
    *got.entry(c.0).or_insert(0.0) += f;
    for &m in &mine {
        *got.entry(m).or_insert(0.0) += f / mine.len() as f64;
    }
}
