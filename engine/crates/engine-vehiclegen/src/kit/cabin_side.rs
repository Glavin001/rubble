//! The body side's outer panel. Every default is from the reference part table
//! (`docs/vehicle-part-table.md`, "Cabin" and "Fastening between parts").

use super::cabin::{line, part_of, HingePillar, Sill, PITCH};
use super::greenhouse::{roof_rail_path, APillar, BPillar, RoofRail};
use super::shape::{self, Tri};
use super::{Ctx, Join, PartDef, PartOut, Sheet};
use crate::structure::Grade;
use glam::DVec3;

/// An outer panel over a member: a face `face` wide (along `across`) standing `stand` off
/// the member's wall (along `out`) with a return at each edge back onto the wall, so member
/// and panel close a cell. `path` runs along the middle of the member's wall.
fn channel(path: &[DVec3], out: DVec3, across: DVec3, face: f64, stand: f64) -> Tri {
    const CORNER: [(f64, f64); 4] = [(-0.5, 0.0), (-0.5, 1.0), (0.5, 1.0), (0.5, 0.0)];
    let n = path.len() - 1;
    shape::patch(n, 3, |u, v| {
        let (a, b) = CORNER[(v * 3.0).round() as usize];
        path[(u * n as f64).round() as usize] + across * (a * face) + out * (b * stand)
    })
}

/// A line moved sideways.
fn moved(path: &[DVec3], by: DVec3) -> Vec<DVec3> {
    path.iter().map(|p| *p + by).collect()
}

/// The body side's outer panel: the one stamped sheet round the door openings and back over
/// the rear wheel to the tail. It is the outer wall of every member of the side ring: over
/// the sill's outer wall under the doors, over the hinge pillar ahead of the front door, up
/// the A-pillar, along the roof rail above the doors, down the B-pillar between them, and
/// the quarter. Each closed cell of the ring is its member and this panel, welded along the
/// member's two edges. The references': 28.3 to 34.1 kg a pair, 0.81 to 0.90 mm at 180 to
/// 275 MPa, from 0.07 to 0.12 of the wheelbase behind the front axle to the tail, from the
/// sill to the roof; welded to the sill (70 to 122 welds a side), the B-pillar (89 to 134),
/// the hinge pillar (40 to 92), the roof rail (56 to 73) and the A-pillar (36 to 50).
///
/// Where the design draws the body's skin (beside the screen, between the doors, the
/// quarter) the panel is that surface; under and ahead of the doors and above them, where a
/// design has no skin of the body, it is drawn over the member.
pub struct BodySideOuter {
    pub gauge: f64,
    pub grade: Grade,
    /// how far the panel stands off a member's wall where it is drawn over one (m)
    pub stand: f64,
    /// the members it skins
    pub sill: Sill,
    pub hinge: HingePillar,
    pub a: APillar,
    pub b: BPillar,
    pub rail: RoofRail,
}

impl Default for BodySideOuter {
    fn default() -> Self {
        BodySideOuter { gauge: 0.9e-3, grade: Grade::Mild, stand: 0.03, sill: Sill::default(), hinge: HingePillar::default(), a: APillar::default(), b: BPillar::default(), rail: RoofRail::default() }
    }
}

impl PartDef for BodySideOuter {
    fn slot(&self) -> &'static str {
        "body_side_outer"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let l = ctx.layout;
        let name = "body_side_outer_l";
        let need = |n: &str| ctx.sheet(n).ok_or_else(|| format!("the design has no `{n}`"));
        let (slo, shi) = need("sill_l")?.bbox();
        let x = l.half_width;
        // over the sill's outer wall
        let sill = line(DVec3::new(x, slo.y + 0.5 * self.sill.deep, shi.z), DVec3::new(x, slo.y + 0.5 * self.sill.deep, slo.z), 0.15);
        let mut mesh = channel(&sill, DVec3::X, DVec3::Y, self.sill.deep, self.stand);
        // over the hinge pillar's, from the sill's top to the belt
        let (foot, top) = self.hinge.ends(ctx)?;
        let hinge = line(DVec3::new(x, slo.y + self.sill.deep, foot.z), DVec3::new(x, top.y, top.z), 0.15);
        mesh = shape::join(mesh, channel(&hinge, DVec3::X, DVec3::Z, self.hinge.deep, self.stand));
        // along the roof rail's
        let rail = moved(&roof_rail_path(ctx, self.rail.wide, self.rail.deep)?, DVec3::X * 0.5 * self.rail.wide);
        mesh = shape::join(mesh, channel(&rail, DVec3::X, DVec3::Y, self.rail.deep, self.stand));
        // the design's skin beside the screen (not the cowl's top or the roof's front edge,
        // which its sheet runs on into) and between the doors
        let a_skin = part_of(need("a_pillar_l")?, |c| c.x > 0.6 * l.half_width);
        if a_skin.1.is_empty() {
            return Err("the design's A-pillar has no skin beside the screen".into());
        }
        let b_old = need("b_pillar_l")?;
        mesh = shape::join(shape::join(mesh, a_skin), (b_old.v.clone(), b_old.t.clone()));
        let quarter = need("quarter_l")?;
        let sheets = vec![Sheet::steel(name, self.grade, self.gauge, mesh), Sheet::steel("quarter_l", self.grade, self.gauge, (quarter.v.clone(), quarter.t.clone()))];
        let mut out = PartOut { sheets, replaces: vec!["quarter_l".into()], ..PartOut::default() };
        // welded to each member along its two edges
        let half = DVec3::Y * 0.5 * self.sill.deep;
        for edge in [half, -half] {
            out.joins.push(Join::seam(name, "sill_l", &moved(&sill, edge), PITCH));
        }
        let half = DVec3::Z * 0.5 * self.hinge.deep;
        for edge in [half, -half] {
            out.joins.push(Join::seam(name, "hinge_pillar_l", &moved(&hinge, edge), 0.75 * PITCH));
        }
        let half = DVec3::Y * 0.5 * self.rail.deep;
        for edge in [half, -half] {
            out.joins.push(Join::seam(name, "roof_rail_l", &moved(&rail, edge), PITCH));
        }
        out.joins.push(Join::seam(name, "roof_panel", &moved(&rail, half), 1.5 * PITCH));
        let (a0, a1) = self.a.ends(ctx)?;
        let half = DVec3::Z * 0.5 * self.a.deep;
        for edge in [half, -half] {
            out.joins.push(Join::seam(name, "a_pillar_l", &[a0 + edge, a1 + edge], PITCH));
        }
        let b = self.b.path(ctx)?;
        let half = DVec3::Z * 0.5 * self.b.deep;
        for edge in [half, -half] {
            out.joins.push(Join::seam(name, "b_pillar_l", &moved(&b, edge + DVec3::X * 0.5 * self.b.wide), 0.6 * PITCH));
        }
        // and to the quarter where the ring runs on into it, at the sill's rear end
        let end = sill[sill.len() - 1];
        out.joins.push(Join::seam(name, "quarter_l", &[end - DVec3::Y * 0.5 * self.sill.deep, end + DVec3::Y * 0.5 * self.sill.deep], PITCH));
        Ok(out.both_sides())
    }
}
