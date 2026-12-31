//! Infer an access door from an enclosed aperture high in a rear quarter panel.

use super::*;
use crate::kit::drawn_insert::{seen, CELL};

pub(super) fn flap(a: &Assembly) -> Option<Mesh> {
    let axle = a.axles.iter().min_by(|a, b| a.z.total_cmp(&b.z))?;
    for (side, s) in [("l", 1.0), ("r", -1.0)] {
        let Some(p) = a.piece(&format!("body_side_outer_{side}")) else {
            continue;
        };
        let (v, t) = surface(p);
        if t.is_empty() {
            continue;
        }
        // Project onto the side view. Each column is a vertical scan along the quarter panel.
        let panel = (
            v.iter().map(|p| V::new(p.z, p.y, p.x * s)).collect(),
            t.clone(),
        );
        let rows = seen(&panel, V::Z);
        // Keep the scan behind the rear door. Otherwise the fixed quarter window can
        // appear as a second aperture at the same height.
        let behind = a.piece(&format!("door_rear_outer_{side}"))
            .map_or(axle.z, |door| bounds(&surface(door).0).0.z);
        let mut rim = Vec::new();
        for row in &rows {
            let mut last: Option<V> = None;
            for &q in row.iter().flatten() {
                if let Some(b) = last {
                    if q.x < behind && (q.x - axle.z).abs() < 0.7
                        && b.y > axle.wheel_y + axle.tyre_r
                        && (0.110..0.290).contains(&(q.y - b.y))
                        && (q.z - b.z).abs() < 0.16
                    {
                        rim.extend([b, q]);
                    }
                }
                last = Some(q);
            }
        }
        let (lo, hi) = bounds(&rim);
        let d = hi - lo;
        if !(0.125..0.33).contains(&d.x)
            || !(0.11..0.29).contains(&d.y)
            || d.x > 0.5 * rim.len() as f64 * CELL + 0.01
        {
            continue;
        }
        // Fit a local plane to the lip. A thin rounded plate spanning the opening has a
        // shoulder and a back face so the reveal keeps its depth when the body deforms.
        let c = (lo + hi) * 0.5;
        let mut mat = glam::DMat3::ZERO;
        let mut rhs = V::ZERO;
        for p in &rim {
            let row = V::new(p.x - c.x, p.y - c.y, 1.0);
            mat += glam::DMat3::from_cols(row * row.x, row * row.y, row);
            rhs += row * p.z;
        }
        if mat.determinant().abs() < 1e-9 {
            continue;
        }
        let plane = mat.inverse() * rhs;
        let mut m = rbox(
            V::ZERO,
            V::new(0.028, 0.5 * d.y - 0.004, 0.5 * d.x),
            0.026,
            4,
            Mat::Paint,
        );
        for p in &mut m.v {
            p.x = plane.dot(V::new(p.z, p.y, 1.0)) + p.x * 0.12;
            p.y += c.y;
            p.z += c.x;
        }
        if s < 0.0 {
            m.mirror_x();
        }
        return Some(m);
    }
    None
}
