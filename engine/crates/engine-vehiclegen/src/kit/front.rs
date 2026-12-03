//! The front structure's parts. Every default is from the reference part table
//! (`docs/vehicle-part-table.md`, "Front structure" and "Sections"); the comments give the
//! range.

use super::shape::{self, Tri};
use super::{Ctx, HardPoint, Join, Material, PartDef, PartOut, Sheet};
use crate::structure::Grade;
use glam::DVec3;

/// Spot-weld pitch along a seam (m).
const PITCH: f64 = 0.04;

/// A front rail: a closed section from the crash box back past the strut tower, down the
/// kick-down to the toe board. The references' section: 0.05 to 0.08 m wide and 0.14 to
/// 0.17 m deep, 8.1 to 9.7 cm² of steel at 1.79 to 1.96 mm, 400 to 512 kN of section force
/// (steel area times flow stress). A design's rail of 0.07 by 0.11 m in 340 MPa steel held
/// 256 kN: half a reference's, with its top where it should be and its floor too high.
///
/// The rail keeps the design's line and its top face (the apron stands on it); the section
/// grows downward. It is two sheets, as the design's: the tip, and the root behind the
/// tower's front edge at the design's own heavier gauge with its extension and torque box.
pub struct FrontRail {
    /// the section across the car and deep (m)
    pub wide: f64,
    pub deep: f64,
    /// the tip's gauge (m) and grade: dual-phase steel, whose flow stress (490 MPa) is the
    /// references' (their rails' yield 346 to 365 MPa by mass, section force over area 490
    /// to 530 MPa)
    pub gauge: f64,
    pub grade: Grade,
}

impl Default for FrontRail {
    fn default() -> Self {
        FrontRail { wide: 0.07, deep: 0.16, gauge: 1.8e-3, grade: Grade::Dp600 }
    }
}

impl FrontRail {
    /// The section's centre line under a sheet's top face.
    fn line(&self, v: &[DVec3]) -> Vec<DVec3> {
        shape::spine(v, 0.1).iter().map(|(lo, hi)| DVec3::new(0.5 * (lo.x + hi.x), hi.y - 0.5 * self.deep, lo.z)).collect()
    }
    fn section(&self, path: &[DVec3]) -> Tri {
        shape::box_section(path, DVec3::X, self.wide, self.deep)
    }
}

impl PartDef for FrontRail {
    fn slot(&self) -> &'static str {
        "front_rail"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let old = ctx.sheet("front_rail_l").ok_or("the design has no `front_rail_l` to follow")?;
        let tip = self.line(&old.v);
        if tip.len() < 2 {
            return Err("the design's front rail is shorter than one section".into());
        }
        let mut out = PartOut { sheets: vec![Sheet::steel("front_rail_l", self.grade, self.gauge, self.section(&tip))], replaces: vec!["front_rail_l".into()], ..PartOut::default() };
        let ring = |p: DVec3| [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)].map(|(a, b)| p + DVec3::X * a * self.wide + DVec3::Y * b * self.deep).to_vec();
        if ctx.sheet("crash_box_l").is_some() {
            out.joins.push(Join::seam("front_rail_l", "crash_box_l", &ring(tip[0]), PITCH));
        }
        out.hard_points.push(HardPoint { name: "front_rail_tip_l".into(), sheet: "front_rail_l".into(), pos: tip[0] });
        // the root: the design's sheet with its rail piece (the one the tip runs into) at the
        // same section; its extension under the toe board and its torque box stay
        if let Some(root) = ctx.sheet("rail_root_l") {
            let end = *tip.last().unwrap();
            let mut pieces = shape::components(&(root.v.clone(), root.t.clone()));
            let rail = (0..pieces.len()).min_by(|&a, &b| {
                let d = |k: usize| pieces[k].0.iter().map(|p| p.distance(end)).fold(f64::MAX, f64::min);
                d(a).total_cmp(&d(b))
            });
            if let Some(k) = rail {
                let mut path = vec![end];
                path.extend(self.line(&pieces[k].0).into_iter().filter(|p| p.z < end.z - 0.05));
                if path.len() >= 2 {
                    pieces[k] = self.section(&path);
                }
            }
            let mesh = pieces.into_iter().reduce(shape::join).ok_or("the design's rail root has no sheet")?;
            let grade = match root.material {
                Material::Steel(g) => g,
                _ => Grade::Hsla,
            };
            out.sheets.push(Sheet::steel("rail_root_l", grade, root.gauge, mesh));
            out.replaces.push("rail_root_l".into());
            out.joins.push(Join::seam("front_rail_l", "rail_root_l", &ring(end), PITCH));
            out.hard_points.push(HardPoint { name: "front_rail_root_l".into(), sheet: "rail_root_l".into(), pos: end });
        }
        Ok(out.both_sides())
    }
}

/// An upper rail (the "shotgun"): a closed section under the hood's shut line from the hinge
/// pillar forward over the strut tower to the radiator support. It is the front's upper load
/// path: with the tower it carries a crash's force into the hinge pillar at the belt, above
/// the centre of mass, so the car does not pitch about a load path that is all low. The
/// references': 3.3 to 6.0 kg a pair, 1.14 to 1.50 mm at 262 to 370 MPa, a section 0.02 to
/// 0.11 m wide and 0.07 to 0.16 m deep with 1.7 to 5.6 cm² of steel.
///
/// Its ends and its seat on the tower are hard points: a section this light is the last a
/// reduction gives nodes to, and without nodes of its own its steel carries nothing along
/// the car (the body above rail height held 40 to 70 kN across a plane at the towers, a
/// reference 260 to 400 kN).
pub struct UpperRail {
    pub wide: f64,
    pub deep: f64,
    pub gauge: f64,
    pub grade: Grade,
}

impl Default for UpperRail {
    fn default() -> Self {
        UpperRail { wide: 0.05, deep: 0.09, gauge: 1.3e-3, grade: Grade::Hsla }
    }
}

impl PartDef for UpperRail {
    fn slot(&self) -> &'static str {
        "upper_rail"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let name = "upper_rail_l";
        let old = ctx.sheet(name).ok_or("the design has no `upper_rail_l` to follow")?;
        let path: Vec<DVec3> = shape::spine(&old.v, 0.1).iter().map(|(lo, hi)| 0.5 * (*lo + *hi)).collect();
        if path.len() < 3 {
            return Err("the design's upper rail is shorter than two sections".into());
        }
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, shape::box_section(&path, DVec3::X, self.wide, self.deep))], replaces: vec![name.into()], ..PartOut::default() };
        let ring = |p: DVec3| [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)].map(|(a, b)| p + DVec3::X * a * self.wide + DVec3::Y * b * self.deep).to_vec();
        let (front, rear) = (path[0], *path.last().unwrap());
        let mut hard = vec![("front", front), ("rear", rear)];
        if ctx.sheet("hinge_pillar_l").is_some() {
            out.joins.push(Join::seam(name, "hinge_pillar_l", &ring(rear), PITCH));
        }
        if let Some(tower) = ctx.sheet("strut_tower_l") {
            // along the tower's length, on the rail's inner lower corner
            let (lo, hi) = tower.bbox();
            let on: Vec<DVec3> = path.iter().filter(|p| p.z >= lo.z && p.z <= hi.z).map(|p| *p - DVec3::X * 0.5 * self.wide - DVec3::Y * 0.5 * self.deep).collect();
            if on.len() >= 2 {
                out.joins.push(Join::seam(name, "strut_tower_l", &on, PITCH));
            }
            if let Some(seat) = path.iter().min_by(|a, b| (a.z - 0.5 * (lo.z + hi.z)).abs().total_cmp(&(b.z - 0.5 * (lo.z + hi.z)).abs())) {
                hard.push(("tower", *seat));
            }
        }
        for (tag, pos) in hard {
            out.hard_points.push(HardPoint { name: format!("upper_rail_{tag}_l"), sheet: name.into(), pos });
        }
        Ok(out.both_sides())
    }
}
