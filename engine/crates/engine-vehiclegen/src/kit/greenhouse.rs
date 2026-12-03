//! The greenhouse's parts. Every default is from the reference part table
//! (`docs/vehicle-part-table.md`, "Cabin" and "Sections").

use super::shape;
use super::{Ctx, Join, PartDef, PartOut, Sheet};
use crate::structure::Grade;
use glam::DVec3;

/// Spot-weld pitch along a seam (m).
const PITCH: f64 = 0.04;

/// A roof rail: the closed section under the roof panel's side edge, from the A-pillar's top
/// to the C-pillar's. It is the greenhouse's member along the car: the pillars' tops stand
/// in it, and without it the roof's side is the panel's edge alone. The references': from
/// 0.27 to 0.39 of the wheelbase behind the front axle to 0.84 to 0.96, 7.1 to 8.6 kg a
/// pair, 1.17 to 1.46 mm at 328 to 415 MPa. A design's was a piece 0.46 m long inboard of
/// the edge (4.2 kg).
pub struct RoofRail {
    pub wide: f64,
    pub deep: f64,
    pub gauge: f64,
    pub grade: Grade,
}

impl Default for RoofRail {
    fn default() -> Self {
        RoofRail { wide: 0.07, deep: 0.07, gauge: 1.4e-3, grade: Grade::Dp600 }
    }
}

impl PartDef for RoofRail {
    fn slot(&self) -> &'static str {
        "roof_rail"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let name = "roof_rail_l";
        let roof = ctx.sheet("roof_panel").ok_or("the design has no `roof_panel` to follow")?;
        // under the panel's left edge, slice by slice from its front to its rear
        let path: Vec<DVec3> = shape::spine(&roof.v, 0.15)
            .iter()
            .map(|(lo, hi)| {
                let edge_y = roof.v.iter().filter(|p| (p.z - lo.z).abs() <= 0.075 && p.x >= hi.x - 0.03).map(|p| p.y).fold(f64::MAX, f64::min);
                DVec3::new(hi.x - 0.5 * self.wide, edge_y.min(hi.y) - 0.5 * self.deep, lo.z)
            })
            .collect();
        if path.len() < 3 {
            return Err("the roof panel is shorter than two sections of its rail".into());
        }
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, shape::box_section(&path, DVec3::X, self.wide, self.deep))], replaces: vec![name.into()], ..PartOut::default() };
        let top: Vec<DVec3> = path.iter().map(|p| *p + DVec3::Y * 0.5 * self.deep).collect();
        out.joins.push(Join::seam(name, "roof_panel", &top, PITCH));
        let ring = |p: DVec3| [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)].map(|(a, b)| p + DVec3::X * a * self.wide + DVec3::Y * b * self.deep).to_vec();
        // each pillar where its top meets the rail
        for (pillar, at) in [("a_pillar_l", Some(path[0])), ("c_pillar_l", path.last().copied()), ("b_pillar_l", None)] {
            let Some((lo, hi)) = ctx.sheet(pillar).map(Sheet::bbox) else { continue };
            let z = 0.5 * (lo.z + hi.z);
            let at = at.or_else(|| path.iter().copied().min_by(|a, b| (a.z - z).abs().total_cmp(&(b.z - z).abs())));
            if let Some(p) = at {
                out.joins.push(Join::seam(name, pillar, &ring(p), PITCH));
            }
        }
        Ok(out.both_sides())
    }
}
