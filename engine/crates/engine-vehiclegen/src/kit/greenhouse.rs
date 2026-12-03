//! The greenhouse's parts. Every default is from the reference part table
//! (`docs/vehicle-part-table.md`, "Cabin" and "Sections").

use super::cabin::{line, ring, HingePillar, PITCH};
use super::shape;
use super::{Ctx, HardPoint, Join, PartDef, PartOut, Sheet};
use crate::structure::Grade;
use glam::DVec3;

/// The line of a roof rail `wide` by `deep` on the left, front to rear: under the roof
/// panel's side edge, slice by slice.
pub(super) fn roof_rail_path(ctx: &Ctx, wide: f64, deep: f64) -> Result<Vec<DVec3>, String> {
    let roof = ctx.sheet("roof_panel").ok_or("the design has no `roof_panel` to follow")?;
    let path: Vec<DVec3> = shape::spine(&roof.v, 0.15)
        .iter()
        .map(|(lo, hi)| {
            let edge_y = roof.v.iter().filter(|p| (p.z - lo.z).abs() <= 0.075 && p.x >= hi.x - 0.03).map(|p| p.y).fold(f64::MAX, f64::min);
            DVec3::new(hi.x - 0.5 * wide, edge_y.min(hi.y) - 0.5 * deep, lo.z)
        })
        .collect();
    if path.len() < 3 {
        return Err("the roof panel is shorter than two sections of its rail".into());
    }
    Ok(path)
}

/// A roof rail: the closed section under the roof panel's side edge, from the A-pillar's top
/// to the C-pillar's. It is the greenhouse's member along the car: the pillars' tops stand
/// in it, and without it the roof's side is the panel's edge alone. The references': from
/// 0.27 to 0.39 of the wheelbase behind the front axle to 0.84 to 0.96, 7.1 to 8.6 kg a
/// pair, 1.17 to 1.46 mm at 328 to 415 MPa. A design's was a piece 0.46 m long inboard of
/// the edge (4.2 kg).
#[derive(Clone)]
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
        let roof = "roof_panel";
        // under the panel's left edge, slice by slice from its front to its rear
        let path = roof_rail_path(ctx, self.wide, self.deep)?;
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, shape::box_section(&path, DVec3::X, self.wide, self.deep))], replaces: vec![name.into()], ..PartOut::default() };
        let top: Vec<DVec3> = path.iter().map(|p| *p + DVec3::Y * 0.5 * self.deep).collect();
        out.joins.push(Join::seam(name, roof, &top, PITCH));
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

/// An A-pillar: one closed section from the hinge pillar's top up the screen's side to the
/// roof rail's front end. With the hinge pillar, the roof rail, the B-pillar and the sill it
/// closes the front door's opening into a ring. The references': 4.7 to 8.6 kg a pair, 1.32
/// to 1.74 mm at 300 to 432 MPa, 0.04 to 0.06 m across the car (a level cut through the
/// leaning pillar reads 0.10 to 0.20 m along it), 2.7 to 9.9 cm² of steel, from 0.40 to 0.59
/// of the roof's height to 0.87 to 0.95. A design's was the body's skin beside the screen
/// with the cowl's top and the roof's front edge in one sheet.
pub struct APillar {
    /// the section across the car and square to it (m)
    pub wide: f64,
    pub deep: f64,
    pub gauge: f64,
    pub grade: Grade,
    /// the members it joins
    pub hinge: HingePillar,
    pub rail: RoofRail,
}

impl Default for APillar {
    fn default() -> Self {
        APillar { wide: 0.06, deep: 0.10, gauge: 1.32e-3, grade: Grade::Dp600, hinge: HingePillar::default(), rail: RoofRail::default() }
    }
}

impl APillar {
    /// Its foot (the hinge pillar's top) and its top (the roof rail's front end) on the left.
    pub(super) fn ends(&self, ctx: &Ctx) -> Result<(DVec3, DVec3), String> {
        Ok((self.hinge.ends(ctx)?.1, roof_rail_path(ctx, self.rail.wide, self.rail.deep)?[0]))
    }
}

impl PartDef for APillar {
    fn slot(&self) -> &'static str {
        "a_pillar"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let name = "a_pillar_l";
        let (foot, top) = self.ends(ctx)?;
        if top.y <= foot.y + 0.1 || top.z >= foot.z {
            return Err(format!("the roof rail's front end ({:.2} m up, {:.2} m along) is not above and behind the hinge pillar's top ({:.2}, {:.2})", top.y, top.z, foot.y, foot.z));
        }
        let path = line(foot, top, 0.3);
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, shape::box_section(&path, DVec3::X, self.wide, self.deep))], replaces: vec!["a_pillar_*".into()], ..PartOut::default() };
        out.joins.push(Join::seam(name, "hinge_pillar_l", &ring(foot, DVec3::X, DVec3::Z, self.hinge.wide, self.hinge.deep), PITCH));
        out.joins.push(Join::seam(name, "roof_rail_l", &ring(top, DVec3::X, DVec3::Y, self.rail.wide, self.rail.deep), PITCH));
        out.hard_points.push(HardPoint { name: "a_pillar_foot_l".into(), sheet: name.into(), pos: foot });
        out.hard_points.push(HardPoint { name: "a_pillar_top_l".into(), sheet: name.into(), pos: top });
        Ok(out.both_sides())
    }
}

/// A B-pillar: one closed section between the doors, from the sill (its foot laps the
/// sill's upper half) upright to the belt and leaning in from there to the roof rail. The
/// references': 11.7 to 17.9 kg a pair, 1.19 to 1.58 mm, a section 0.07 to 0.30 m across the
/// car and 0.13 to 0.18 m along it with 5.2 to 16.0 cm² of steel, from 0.13 to 0.17 of the
/// roof's height to 0.91 to 0.99. Their steel is 319 to 633 MPa by mass (sheets from 270 to
/// 800): the kit's nearest grade is dual phase at the low end; it has none between that and
/// press-hardened steel, which is past the range.
pub struct BPillar {
    /// the section across the car and along it (m)
    pub wide: f64,
    pub deep: f64,
    pub gauge: f64,
    pub grade: Grade,
    pub rail: RoofRail,
}

impl Default for BPillar {
    fn default() -> Self {
        BPillar { wide: 0.10, deep: 0.17, gauge: 1.58e-3, grade: Grade::Dp600, rail: RoofRail::default() }
    }
}

impl BPillar {
    /// Its line on the left: foot, the sill's top, the belt, the roof rail.
    pub(super) fn path(&self, ctx: &Ctx) -> Result<Vec<DVec3>, String> {
        let l = ctx.layout;
        let old = ctx.sheet("b_pillar_l").ok_or("the design has no `b_pillar_l` to follow")?;
        let (slo, _) = ctx.sheet("sill_l").ok_or("the design has no `sill_l` to stand on")?.bbox();
        // where the design's strip between the doors is, above the belt
        let (n, sum) = old.v.iter().filter(|p| p.y > l.y_belt).fold((0.0, 0.0), |a, p| (a.0 + 1.0, a.1 + p.z));
        if n == 0.0 {
            return Err("the design's B-pillar has nothing above the belt".into());
        }
        let z = sum / n;
        let rail = roof_rail_path(ctx, self.rail.wide, self.rail.deep)?;
        let top = rail.iter().copied().min_by(|a, b| (a.z - z).abs().total_cmp(&(b.z - z).abs())).ok_or("no roof rail")?;
        let x = l.half_width - 0.5 * self.wide;
        let at = |x: f64, y: f64| DVec3::new(x, y, z);
        Ok(vec![at(x, 0.5 * (slo.y + l.y_sill_top)), at(x, l.y_sill_top), at(x, 0.5 * (l.y_sill_top + l.y_belt)), at(x, l.y_belt), at(0.5 * (x + top.x), 0.5 * (l.y_belt + top.y)), at(top.x, top.y)])
    }
}

impl PartDef for BPillar {
    fn slot(&self) -> &'static str {
        "b_pillar"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let name = "b_pillar_l";
        let path = self.path(ctx)?;
        let (foot, top) = (path[0], path[path.len() - 1]);
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, shape::box_section(&path, DVec3::X, self.wide, self.deep))], replaces: vec!["b_pillar_*".into()], ..PartOut::default() };
        for p in [foot + DVec3::Y * 0.01, path[1] - DVec3::Y * 0.02] {
            out.joins.push(Join::seam(name, "sill_l", &ring(p, DVec3::X, DVec3::Z, self.wide, self.deep), PITCH));
        }
        out.joins.push(Join::seam(name, "roof_rail_l", &ring(top, DVec3::X, DVec3::Z, self.rail.wide, self.deep), PITCH));
        for (tag, pos) in [("foot", foot), ("belt", path[3]), ("top", top)] {
            out.hard_points.push(HardPoint { name: format!("b_pillar_{tag}_l"), sheet: name.into(), pos });
        }
        Ok(out.both_sides())
    }
}
