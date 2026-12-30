//! The front structure's parts. Every default is from the reference part table
//! (`docs/vehicle-part-table.md`, "Front structure" and "Sections"); the comments give the
//! range.

pub mod cross;
pub mod root;
pub mod upper;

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
#[derive(Clone, Copy)]
pub struct FrontRail {
    /// the section across the car and deep (m)
    pub wide: f64,
    pub deep: f64,
    /// the tip's gauge (m) and grade: dual-phase steel, whose flow stress (490 MPa) is the
    /// references' (their rails' yield 346 to 365 MPa by mass, section force over area 490
    /// to 530 MPa)
    pub gauge: f64,
    pub grade: Grade,
    /// The rail runs to the bumper beam and its tip is its own crush zone: it takes the
    /// place of the design's crash box (the references' crash boxes are 0.1 to 4.0 kg, in 3
    /// cars of 4: the least is the end plates of a rail that has none).
    pub to_bumper: bool,
    /// Where the rail ends and its root begins, as a share of the wheelbase behind the front
    /// axle: the rail is one level section to there and its root is a part of its own
    /// ([`root::RailRoot`]). The references' rails end 0.06 to 0.24 behind the axle and
    /// their roots begin between 0.03 ahead of it and 0.05 behind (the root's sheet laps the
    /// rail's end; one sheet each here, parted inside that lap). `None`: the design's split
    /// at the tower's front edge, the root rebuilt here.
    pub root_from: Option<f64>,
}

impl Default for FrontRail {
    fn default() -> Self {
        FrontRail { wide: 0.07, deep: 0.16, gauge: 1.8e-3, grade: Grade::Dp600, to_bumper: false, root_from: None }
    }
}

impl FrontRail {
    /// The level rail's centre line from its tip to its root ([`FrontRail::root_from`]),
    /// front to rear: under the design's rail's top face, on its lane.
    pub fn level_line(&self, ctx: &Ctx) -> Option<Vec<DVec3>> {
        let (lo, hi) = ctx.sheet("front_rail_l")?.bbox();
        let tip = if self.to_bumper { ctx.sheet("crash_box_l").map_or(hi.z, |c| c.bbox().1.z) } else { hi.z };
        let end = ctx.layout.station(self.root_from?);
        let n = ((tip - end) / 0.1).ceil().max(1.0) as usize;
        Some((0..=n).map(|k| DVec3::new(0.5 * (lo.x + hi.x), hi.y - 0.5 * self.deep, tip + (end - tip) * k as f64 / n as f64)).collect())
    }
    /// The four corners of the section at `p`.
    pub fn ring(&self, p: DVec3) -> Vec<DVec3> {
        [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)].map(|(a, b)| p + DVec3::X * a * self.wide + DVec3::Y * b * self.deep).to_vec()
    }
    /// The rail as one level section, its root a part of its own.
    fn level(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let line = self.level_line(ctx).ok_or("the design has no `front_rail_l` to follow")?;
        let mut out = PartOut { sheets: vec![Sheet::steel("front_rail_l", self.grade, self.gauge, self.section(&line))], replaces: vec!["front_rail_l".into()], ..PartOut::default() };
        if ctx.sheet("crash_box_l").is_some() {
            if self.to_bumper {
                out.replaces.push("crash_box_l".into());
            } else {
                out.joins.push(Join::seam("front_rail_l", "crash_box_l", &self.ring(line[0]), PITCH));
            }
        }
        out.hard_points.push(HardPoint { name: "front_rail_tip_l".into(), sheet: "front_rail_l".into(), pos: line[0] });
        Ok(out.both_sides())
    }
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
        if self.root_from.is_some() {
            return self.level(ctx);
        }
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

/// The cowl: the box across the car under the screen's base, and its plenum, a tray running
/// forward from that box to the strut towers between the upper rails. With the towers it
/// is the front's upper cross tie: a tower's load reaches the hinge pillars through the
/// rail and across the car through the tray. The references' cowl reaches from the firewall
/// to the towers (its front edge within 0.03 of the wheelbase of the front axle); a design's
/// box 0.15 m deep at the firewall left 0.3 m between cowl and towers with the upper rails
/// alone. The references': 5.2 to 11.1 kg, 0.80 to 1.44 mm, 210 to 281 MPa.
///
/// The tray is open upward (the grille over it is plastic): a floor at the box's bottom and
/// a front wall on the towers' rear.
pub struct Cowl {
    pub gauge: f64,
    pub grade: Grade,
    /// the front wall's lap onto the tower (m)
    pub lap: f64,
    /// The firewall's upper part is the box's front wall ([`cross::Firewall`]): the box is
    /// written as the channel behind it (top, rear wall, floor).
    pub open_front: bool,
    /// The upper rails the tray runs out to, where they are not on the design's line
    /// ([`upper::Shotgun`]): the references' cowls reach 0.78 to 0.84 of the half width.
    pub upper: Option<upper::Shotgun>,
}

impl Default for Cowl {
    fn default() -> Self {
        Cowl { gauge: 0.9e-3, grade: Grade::Bh, lap: 0.02, open_front: false, upper: None }
    }
}

impl PartDef for Cowl {
    fn slot(&self) -> &'static str {
        "cowl"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let name = "cowl";
        let old = ctx.sheet(name).ok_or("the design has no `cowl` to build on")?;
        let tower = ctx.sheet("strut_tower_l").ok_or("the design has no `strut_tower_l` for the cowl to reach")?;
        let (lo, hi) = old.bbox();
        let (tlo, thi) = tower.bbox();
        // the kit's tower housing runs back past the design's cap
        let z1 = super::tower::StrutTower::default().span(ctx).map_or(tlo.z, |s| s.0) + self.lap;
        if z1 <= hi.z + 0.05 {
            return Err("the strut towers stand at the cowl: no plenum between them".into());
        }
        // between the upper rails' inner faces where they pass the towers' rear (the box's
        // own width where the design has no upper rail)
        let design = ctx.sheet("upper_rail_l").map_or(hi.x,|r| shape::spine(&r.v, 0.1).iter().filter(|(a, _)| a.z >= hi.z && a.z <= z1).map(|(a, _)| a.x).fold(hi.x, f64::min));
        let xi = self.upper.and_then(|u| u.inner(ctx)).unwrap_or(design);
        let p = |x: f64, y: f64, z: f64| DVec3::new(x, y, z);
        let cell = 0.08;
        let floor = shape::quad(p(-xi, lo.y, hi.z), p(xi, lo.y, hi.z), p(xi, lo.y, z1), p(-xi, lo.y, z1), cell);
        let wall = shape::quad(p(-xi, lo.y, z1), p(xi, lo.y, z1), p(xi, hi.y, z1), p(-xi, hi.y, z1), cell);
        let box_ = if self.open_front {
            let (x, face) = (hi.x, |a, b, c, d| shape::quad(a, b, c, d, cell));
            let top = face(p(-x, hi.y, lo.z), p(x, hi.y, lo.z), p(x, hi.y, hi.z), p(-x, hi.y, hi.z));
            let rear = face(p(-x, lo.y, lo.z), p(x, lo.y, lo.z), p(x, hi.y, lo.z), p(-x, hi.y, lo.z));
            shape::join(shape::join(top, rear), face(p(-x, lo.y, lo.z), p(x, lo.y, lo.z), p(x, lo.y, hi.z), p(-x, lo.y, hi.z)))
        } else {
            (old.v.clone(), old.t.clone())
        };
        let mesh = shape::join(shape::join(box_, floor), wall);
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, mesh)], replaces: vec![name.into()], ..PartOut::default() };
        // the front wall on each tower's rear, the tray's side edge along each upper rail
        for (s, sx) in [("l", 1.0), ("r", -1.0)] {
            let y = 0.5 * (lo.y + thi.y.min(hi.y));
            out.joins.push(Join::seam(name, format!("strut_tower_{s}"), &[p(sx * tlo.x, y, z1), p(sx * if self.upper.is_some() { xi } else { thi.x.min(xi) }, y, z1)], PITCH));
            if ctx.sheet("upper_rail_l").is_some() {
                out.joins.push(Join::seam(name, format!("upper_rail_{s}"), &[p(sx * xi, lo.y, hi.z), p(sx * xi, lo.y, z1)], PITCH));
            }
        }
        Ok(out)
    }
}
