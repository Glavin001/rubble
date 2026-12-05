//! The rear body's panels and the C-pillar's lower part: what stands on the rear rails, the
//! rear floor and the wheel houses. Every default is from the reference part table
//! (`docs/vehicle-part-table.md`, "Rear structure", "Extent" and "Sections") or the part
//! lists of `docs/vehicle-kit.md`; the comments give the range.

use super::rear::{c_pillar_foot, rear_arch};
use super::shape::{self, Tri};
use super::{Ctx, HardPoint, Join, PartDef, PartOut, Sheet};
use crate::structure::Grade;
use glam::DVec3;

/// Spot-weld pitch along a seam (m): the references' rear seams are welded every 24 to 55 mm.
const PITCH: f64 = 0.04;
/// A panel's cell (m).
const CELL: f64 = 0.08;

/// A flat panel square to the car's axes between two corners.
fn rect(a: DVec3, b: DVec3) -> Tri {
    if (a.y - b.y).abs() < 1e-9 {
        return shape::quad(a, DVec3::new(b.x, a.y, a.z), b, DVec3::new(a.x, a.y, b.z), CELL);
    }
    shape::quad(a, DVec3::new(b.x, a.y, b.z), b, DVec3::new(a.x, b.y, a.z), CELL)
}

/// The body side's widest steel inside a box of heights and stations (left side).
fn skin_x(ctx: &Ctx, y: (f64, f64), z: (f64, f64)) -> Result<f64, String> {
    let quarter = ctx.sheet("quarter_l").ok_or("the design has no `quarter_l` to meet")?;
    let x = quarter.v.iter().filter(|p| p.y >= y.0 && p.y <= y.1 && p.z >= z.0 && p.z <= z.1).map(|p| p.x).fold(f64::MIN, f64::max);
    if x.is_finite() && x > 0.0 { Ok(x) } else { Err(format!("no body side between {:.2} and {:.2} m up, z {:.2} to {:.2}", y.0, y.1, z.0, z.1)) }
}

/// The C-pillar's lower part: a closed section inside the body side from the wheel house's
/// crown over the axle up to the C-pillar's foot at the belt. The references' C-pillars
/// reach down to 0.39 to 0.54 of the roof's height, out to 0.83 to 0.98 of the half width,
/// and are welded to the wheel house (16 to 36 welds a side): the path from the roof's rear
/// corner into the rear suspension's tower. Section as the references' C-pillar: 0.03 to
/// 0.07 m across the car, 0.75 to 0.94 mm at 180 to 353 MPa.
///
/// It stands on a [`super::rear::RearWheelHouse`] (the same `clearance`); with that part's
/// `sill_leg` the rear door's opening is a ring without a lock pillar of its own.
pub struct CPillarLower {
    /// the section across the car and along it (m)
    pub wide: f64,
    pub deep: f64,
    pub gauge: f64,
    pub grade: Grade,
    /// the wheel house's arch past the tyre (m)
    pub clearance: f64,
}

impl Default for CPillarLower {
    fn default() -> Self {
        CPillarLower { wide: 0.05, deep: 0.20, gauge: 0.75e-3, grade: Grade::Bh, clearance: 0.07 }
    }
}

impl PartDef for CPillarLower {
    fn slot(&self) -> &'static str {
        "c_pillar"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let a = rear_arch(ctx, self.clearance)?;
        let base = DVec3::new(a.x_out - 0.5 * self.wide, a.c.y + a.r, a.c.z);
        let foot = c_pillar_foot(ctx, base)?;
        let top = DVec3::new(foot.x.min(base.x), foot.y, foot.z);
        if top.y <= base.y + 0.1 {
            return Err(format!("the C-pillar's foot ({:.2} m) is not above the wheel house's crown ({:.2} m)", top.y, base.y));
        }
        let path = [base, base.lerp(top, 0.5), top];
        let name = "c_pillar_lower_l";
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, shape::box_section(&path, DVec3::X, self.wide, self.deep))], ..PartOut::default() };
        let across = |p: DVec3| [p - DVec3::Z * 0.5 * self.deep, p + DVec3::Z * 0.5 * self.deep];
        out.joins.push(Join::seam(name, "rear_wheel_house_l", &across(base), PITCH));
        out.joins.push(Join::seam(name, "c_pillar_l", &across(top), PITCH));
        let outer: Vec<DVec3> = path.iter().map(|p| *p + DVec3::X * 0.5 * self.wide).collect();
        out.joins.push(Join::seam(name, "quarter_l", &outer, PITCH));
        out.hard_points.push(HardPoint { name: "c_pillar_lower_base_l".into(), sheet: name.into(), pos: base });
        out.hard_points.push(HardPoint { name: "c_pillar_lower_top_l".into(), sheet: name.into(), pos: top });
        Ok(out.both_sides())
    }
}

/// The parcel shelf of a car whose rear seat back folds: the deck under the rear glass from
/// the seat back's top to the trunk opening's front frame, and the frame of the opening
/// under its front edge (a lip across the car, a web at each side over the wheel house, a
/// leg down each side to the floor). It takes the place of a design's shelf and of its
/// closed bulkhead behind the seat (one reference car of four has a bulkhead; in three the
/// shelf with its supports is 7.25 to 12.9 kg at 0.78 to 1.07 mm, 195 to 254 MPa, from
/// station 0.90 to 0.98 to station 1.21 to 1.22, down to 0.34 to 0.47 of the roof's height,
/// out to 0.78 to 0.80 of the half width).
///
/// The deck ends where the design's rear glass does plus the frame under the lid's front
/// edge, so a design with a short deck has a short shelf.
pub struct ParcelShelf {
    pub gauge: f64,
    pub grade: Grade,
    /// the trunk opening's front frame behind the rear glass's base (m): the lid's hinges
    /// and its seal stand on it
    pub gutter: f64,
    /// how far the frame hangs under the deck's front edge: across the car, and at each
    /// side's web over the wheel house (m)
    pub lip: f64,
    pub web: f64,
    /// a leg's width (m)
    pub leg: f64,
}

impl Default for ParcelShelf {
    fn default() -> Self {
        ParcelShelf { gauge: 1.0e-3, grade: Grade::Bh, gutter: 0.12, lip: 0.15, web: 0.27, leg: 0.12 }
    }
}

impl PartDef for ParcelShelf {
    fn slot(&self) -> &'static str {
        "parcel_shelf"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let l = ctx.layout;
        let old = ctx.sheet("parcel_shelf").map(Sheet::bbox).ok_or("the design has no `parcel_shelf` to follow")?;
        let wall = ctx.sheet("rear_bulkhead").map(Sheet::bbox).ok_or("the design has no `rear_bulkhead`: the seat back's plane")?;
        let (y, z0, z1) = (old.0.y, old.1.z, old.0.z - self.gutter);
        // out to the C-pillars' feet, in to the wheel houses' inner walls
        let xs = c_pillar_foot(ctx, DVec3::new(l.half_width, y, l.axle_r))?.x - 0.03;
        let x_wh = l.x_rail_r + 0.05;
        let (floor, lean) = (wall.0.y, (wall.1.z - wall.0.z) / (wall.1.y - wall.0.y).max(1e-6));
        if xs <= x_wh || y - self.web <= floor {
            return Err(format!("no room for the shelf's frame: half width {xs:.2} m against the wheel house's wall {x_wh:.2}, deck {y:.2} m over the floor {floor:.2}"));
        }
        // the seat back's plane: a point at height `h` under the deck's front edge
        let at = |x: f64, h: f64| DVec3::new(x, h, z0 + (y - h) * lean);
        let strip = |x0: f64, x1: f64, h0: f64, h1: f64| shape::quad(at(x0, h0), at(x1, h0), at(x1, h1), at(x0, h1), CELL);
        let mut mesh = rect(DVec3::new(-xs, y, z0), DVec3::new(xs, y, z1));
        mesh = shape::join(mesh, strip(-xs, xs, y, y - self.lip));
        let name = "parcel_shelf";
        let mut out = PartOut { replaces: vec!["parcel_shelf".into(), "rear_bulkhead".into()], ..PartOut::default() };
        for (side, s) in [("l", 1.0), ("r", -1.0)] {
            let (xa, xb) = (s * (x_wh - self.leg), s * x_wh);
            mesh = shape::join(mesh, strip(xa, s * xs, y - self.lip, y - self.web));
            mesh = shape::join(mesh, strip(xa, xb, y - self.web, floor));
            out.joins.push(Join::seam(name, "rear_floor", &[at(xa, floor), at(xb, floor)], PITCH));
            out.joins.push(Join::seam(name, format!("c_pillar_{side}"), &[DVec3::new(s * xs, y, z0), DVec3::new(s * xs, y, z1)], PITCH));
            out.hard_points.push(HardPoint { name: format!("parcel_shelf_foot_{side}"), sheet: name.into(), pos: at(0.5 * (xa + xb), floor) });
            out.hard_points.push(HardPoint { name: format!("parcel_shelf_corner_{side}"), sheet: name.into(), pos: DVec3::new(s * xs, y, z0) });
        }
        out.sheets.push(Sheet::steel(name, self.grade, self.gauge, mesh));
        Ok(out)
    }
}

/// The rear panel: the body's back wall from the rails' ends up to the trunk opening's sill,
/// across the car inside the tail's skin, and a lamp housing above each corner up to the
/// deck with its wall forward along the body side. The references': 4.85 to 8.56 kg at 0.67
/// to 1.03 mm, 250 to 327 MPa, out to 0.84 to 0.89 of the half width, up to 0.66 to 0.78 of
/// the roof's height, forward to station 1.18 to 1.26 at its corners.
pub struct RearPanel {
    pub gauge: f64,
    pub grade: Grade,
    /// a lamp housing's depth along the body side (m)
    pub pocket: f64,
}

impl Default for RearPanel {
    fn default() -> Self {
        RearPanel { gauge: 0.8e-3, grade: Grade::Bh, pocket: 0.15 }
    }
}

impl PartDef for RearPanel {
    fn slot(&self) -> &'static str {
        "rear_panel"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let old = ctx.sheet("tail_panel").map(Sheet::bbox).ok_or("the design has no `tail_panel` to follow")?;
        let rail = ctx.sheet("rear_rail_l").ok_or("the design has no `rear_rail_l` to close")?;
        let floor = ctx.sheet("rear_floor").map(Sheet::bbox).ok_or("the design has no `rear_floor`")?;
        // the design's plane and the opening's sill; down over the rails' ends
        let (z, y_sill) = (old.1.z, old.1.y);
        let y_lo = rail.v.iter().filter(|p| p.z < z + 0.15).map(|p| p.y).fold(old.0.y, f64::min);
        // inside the tail's skin, and up to the deck at the corners
        let x_w = skin_x(ctx, (y_sill - 0.2, y_sill + 0.2), (z - 0.03, z + 0.03))? - 0.03;
        let quarter = ctx.sheet("quarter_l").ok_or("the design has no `quarter_l`")?;
        let y_deck = quarter.v.iter().filter(|p| p.z >= z && p.z <= z + self.pocket && p.x > old.1.x).map(|p| p.y).fold(f64::MIN, f64::max) - 0.03;
        let x_i = old.1.x;
        if x_w <= x_i || y_deck <= y_sill {
            return Err(format!("no room for a lamp housing: the skin {x_w:.2} m against the opening {x_i:.2}, the deck {y_deck:.2} m against the sill {y_sill:.2}"));
        }
        let name = "tail_panel";
        let mut mesh = rect(DVec3::new(-x_w, y_lo, z), DVec3::new(x_w, y_sill, z));
        let mut out = PartOut { replaces: vec![name.into()], ..PartOut::default() };
        for (side, s) in [("l", 1.0), ("r", -1.0)] {
            mesh = shape::join(mesh, rect(DVec3::new(s * x_i, y_sill, z), DVec3::new(s * x_w, y_deck, z)));
            mesh = shape::join(mesh, rect(DVec3::new(s * x_w, y_sill, z), DVec3::new(s * x_w, y_deck, z + self.pocket)));
            let x_r = s * ctx.layout.x_rail_r;
            out.joins.push(Join::seam(name, format!("rear_rail_{side}"), &[DVec3::new(x_r, y_lo, z), DVec3::new(x_r, y_lo + 0.08, z)], PITCH));
            out.joins.push(Join::seam(name, format!("quarter_{side}"), &[DVec3::new(s * x_w, y_deck, z), DVec3::new(s * x_w, y_deck, z + self.pocket)], PITCH));
            out.hard_points.push(HardPoint { name: format!("rear_panel_corner_{side}"), sheet: name.into(), pos: DVec3::new(s * x_w, y_sill, z) });
        }
        out.joins.push(Join::seam(name, "rear_floor", &[DVec3::new(-floor.1.x, floor.1.y, z), DVec3::new(floor.1.x, floor.1.y, z)], PITCH));
        out.sheets.push(Sheet::steel(name, self.grade, self.gauge, mesh));
        Ok(out)
    }
}

/// The trunk's side behind a rear wheel house: the floor's side panel from the rail out to
/// the trunk's side wall (which stands on the wheel house's middle, where its inner and
/// outer halves meet), from the arch's rear to the tail panel, and the quarter's inner
/// panel standing on its outer edge up to the shelf's level.
///
/// The floor's side is rear floor: the references' floors reach 0.78 to 0.84 of the half
/// width at 0.75 to 0.90 mm, 180 to 334 MPa. The quarter's inner is a part of one reference
/// car of four (1.7 kg a pair over 0.29 m² of surface, `docs/vehicle-kit.md`): 0.75 mm in the
/// body side's own grade.
///
/// It stands behind a [`super::rear::RearWheelHouse`] (the same `clearance`).
pub struct TrunkSide {
    pub floor_gauge: f64,
    pub floor_grade: Grade,
    pub inner_gauge: f64,
    pub inner_grade: Grade,
    /// how far the inner panel runs behind the arch (m)
    pub inner_reach: f64,
    /// the wheel house's arch past the tyre (m)
    pub clearance: f64,
}

impl Default for TrunkSide {
    fn default() -> Self {
        TrunkSide { floor_gauge: 0.8e-3, floor_grade: Grade::Bh, inner_gauge: 0.75e-3, inner_grade: Grade::Mild, inner_reach: 0.17, clearance: 0.07 }
    }
}

impl PartDef for TrunkSide {
    fn slot(&self) -> &'static str {
        "rear_floor"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let a = rear_arch(ctx, self.clearance)?;
        let floor = ctx.sheet("rear_floor").map(Sheet::bbox).ok_or("the design has no `rear_floor` to widen")?;
        let y_top = ctx.sheet("parcel_shelf").map(Sheet::bbox).ok_or("the design has no `parcel_shelf`: the trunk's height")?.0.y;
        let (x0, x1, y, z0, z1) = (floor.1.x, 0.5 * (a.x_in + a.x_out), floor.1.y, a.c.z - a.r, floor.0.z);
        if x1 <= x0 + 0.05 || z0 <= z1 + 0.1 {
            return Err(format!("no trunk side: the floor's edge {x0:.2} m against the wheel house's middle {x1:.2}, the arch's rear {z0:.2} against the tail {z1:.2}"));
        }
        let (side, inner) = ("rear_floor_side_l", "quarter_inner_l");
        let mut out = PartOut { sheets: vec![Sheet::steel(side, self.floor_grade, self.floor_gauge, rect(DVec3::new(x0, y, z0), DVec3::new(x1, y, z1)))], ..PartOut::default() };
        out.joins.push(Join::seam(side, "rear_rail_l", &[DVec3::new(x0, y, z0), DVec3::new(x0, y, z1)], PITCH));
        out.joins.push(Join::seam(side, "tail_panel", &[DVec3::new(x0, y, z1), DVec3::new(x1, y, z1)], PITCH));
        out.joins.push(Join::seam(side, "rear_wheel_house_l", &[DVec3::new(x0, y, z0), DVec3::new(x1, y, z0)], PITCH));
        // the inner panel: over the arch's rear slope from 45 degrees, then on the floor's side
        let (za, zb) = (a.c.z - a.r * std::f64::consts::FRAC_1_SQRT_2, z0 - self.inner_reach);
        let low = |z: f64| if z > z0 { a.c.y + (a.r * a.r - (z - a.c.z).powi(2)).max(0.0).sqrt() } else { y };
        let mesh = shape::patch(6, 6, |u, v| {
            let z = za + (zb - za) * u;
            DVec3::new(x1, low(z) + (y_top - low(z)) * v, z)
        });
        out.sheets.push(Sheet::steel(inner, self.inner_grade, self.inner_gauge, mesh));
        out.joins.push(Join::seam(inner, side, &[DVec3::new(x1, y, z0), DVec3::new(x1, y, zb)], PITCH));
        let on_arch: Vec<DVec3> = (0..=3).map(|k| za + (z0 - za) * k as f64 / 3.0).map(|z| DVec3::new(x1, low(z), z)).collect();
        out.joins.push(Join::seam(inner, "rear_wheel_house_l", &on_arch, PITCH));
        out.joins.push(Join::seam(inner, "parcel_shelf", &[DVec3::new(x1, y_top, za), DVec3::new(x1, y_top, zb)], PITCH));
        Ok(out.both_sides())
    }
}
