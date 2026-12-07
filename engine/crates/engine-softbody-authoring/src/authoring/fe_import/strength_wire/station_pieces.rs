//! `FE_STATION_PIECES=1` (a measurement, off by default): each strength station's real cut by
//! part, closed cells and open strips apart, and the steel the window's part mask leaves out
//! (joined components, parts whose whole shape does not run along the car), on stderr, so two
//! cars' cuts compare part by part.

use super::super::cut::{CutIndex, CutOptions, Plane, DEFAULT_TOL};
use super::super::strength::{Measure, Piece};
use super::{measured, Window};
use std::collections::BTreeMap;

pub(super) fn print(index: &CutIndex, pl: &Plane, w: &Window, ps: &[Piece], z: f64, measure: Measure) {
    if std::env::var("FE_STATION_PIECES").is_err() {
        return;
    }
    let mut by: BTreeMap<(usize, bool), f64> = BTreeMap::new();
    for p in ps {
        *by.entry((p.part, p.cell)).or_insert(0.0) += p.force_n;
    }
    for ((part, cell), f) in by {
        eprintln!("station z {z:.2}: part {part} {} {:.1} kN", if cell { "cell" } else { "strips" }, f * 1e-3);
    }
    let open = CutOptions { half: w.half, tol: DEFAULT_TOL, connected: false, parts: None };
    let sec = index.cut(pl, &open);
    let mut out: BTreeMap<usize, f64> = BTreeMap::new();
    for p in measured(index, pl, &open, &sec, measure).iter().filter(|p| !w.mask[p.part]) {
        *out.entry(p.part).or_insert(0.0) += p.force_n;
    }
    for (part, f) in out {
        eprintln!("station z {z:.2}: part {part} outside the mask {:.1} kN", f * 1e-3);
    }
}
