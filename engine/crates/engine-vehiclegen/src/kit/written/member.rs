//! A member of a car's structure: a section along a path.

use crate::kit::asm::{Piece, Role, Swept};
use crate::kit::{prim, Material};
use crate::structure::Grade;
use glam::DVec3;

/// Rails and sills, pillars, and what is only pressed to shape.
pub const RAIL: Material = Material::Steel(Grade::Hsla);
pub const PILLAR: Material = Material::Steel(Grade::Dp600);
pub const MILD: Material = Material::Steel(Grade::Mild);

/// A section: so wide along the member's side, so deep square to that; or a tube.
#[derive(Clone, Copy)]
pub enum Cut {
    Box(f64, f64),
    Round(f64),
}

impl Cut {
    fn ring(self) -> Vec<[f64; 2]> {
        match self {
            Cut::Box(w, d) => prim::rect(w, d),
            Cut::Round(d) => (0..8)
                .map(|k| (f64::from(k) + 0.5) * std::f64::consts::FRAC_PI_4)
                .map(|a| [0.5 * d * a.cos(), 0.5 * d * a.sin()])
                .collect(),
        }
    }
}

/// A member through `path`, with a station at least every 8 cm.
pub fn member(name: &str, role: Role, path: &[DVec3], cut: Cut, side: DVec3, of: Material, gauge: f64) -> Piece {
    let mut all = vec![path[0]];
    for w in path.windows(2) {
        let n = (w[0].distance(w[1]) / 0.08).ceil().max(1.0) as usize;
        all.extend((1..=n).map(|k| w[0] + (w[1] - w[0]) * (k as f64 / n as f64)));
    }
    let st = prim::stations(&all, side, |_, _| cut.ring());
    let mesh = prim::sweep(&st, true).expect("a path has two points");
    let mut p = Piece::sheet(name, role, of, gauge, mesh);
    p.swept = Some(Swept { stations: st, closed: true, sheets: 1.0 });
    p
}
