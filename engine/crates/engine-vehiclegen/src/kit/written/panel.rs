//! A panel from the surface it is cut of: coarse for the solvers, fine to draw, and the pressing behind it.

use super::patch::{flip, hem, off, Hole, Patch};
use crate::kit::asm::{Piece, Role};
use crate::kit::shape::Tri;
use crate::kit::Material;
use crate::structure::Grade;
use glam::DVec3;

/// How fine a panel is for the solvers and as drawn (m).
pub const COARSE: f64 = 0.045;
pub const FINE: f64 = 0.0140;

pub const ALU: Material = Material::Metal { density: 2700.0, e_pa: 70e9, yield_pa: 130e6, flow_pa: 180e6 };
pub const PANEL: Material = Material::Steel(Grade::Bh);

/// An opening on the left, and the same on the right.
pub fn both(h: Hole) -> [Hole; 2] {
    [h, Hole { u: [-h.u[1], -h.u[0]], v: h.v }]
}

/// Coarse for the solvers, fine and with its edges turned in to draw.
pub fn piece(name: &str, role: Role, of: Material, gauge: f64, p: &Patch) -> Piece {
    let mut s = Piece::sheet(name, role, of, gauge, p.cut(COARSE));
    s.drawn = Some(hem(&p.cut(FINE), 0.009));
    s
}

/// A pressing behind another: as far in as `deep`, and back out to it along its edges.
pub fn liner(p: &Patch, deep: f64) -> Tri {
    let m = p.cut(COARSE);
    let ends = |m: &[f64]| (m[0], m[m.len() - 1]);
    let (u, v) = (ends(&p.u), ends(&p.v));
    // Its edges are those of the panel's outline, where it is hemmed.
    let rim: Vec<DVec3> = (0..=80)
        .flat_map(|k| {
            let t = f64::from(k) / 80.0;
            let (a, b) = (u.0 + (u.1 - u.0) * t, v.0 + (v.1 - v.0) * t);
            [(a, v.0), (a, v.1), (u.0, b), (u.1, b)]
        })
        .map(|(a, b)| (p.at)(a, b))
        .collect();
    let n = super::patch::normals(&m);
    let x = m.0.iter().zip(n).map(|(p, n)| {
        let far = rim.iter().map(|r| r.distance(*p)).fold(f64::MAX, f64::min);
        *p - n * (0.004 + (deep - 0.004) * (far / 0.05).min(1.0))
    });
    (x.collect(), m.1.clone())
}

/// A mesh and the same on the other side.
pub fn pair(m: &Tri) -> [Tri; 2] {
    [m.clone(), flip(m)]
}

/// The mesh a little under the surface it lies on.
pub fn under(m: &Tri, by: f64) -> Tri {
    off(m, -by)
}
