//! The rear structure's parts: the rear rails, the rear wheel houses, the cross member ahead
//! of the rear axle. Every default is from the reference part table
//! (`docs/vehicle-part-table.md`, "Rear structure"); the comments give the range.

use super::shape::{self, Tri};
use super::{Ctx, HardPoint, Join, PartDef, PartOut, Sheet};
use crate::structure::Grade;
use glam::DVec3;
use std::f64::consts::PI;

/// Spot-weld pitch along a seam (m): the references' rear seams are welded every 24 to 55 mm.
const PITCH: f64 = 0.04;

/// The centre line of a member's sheet, front to rear: the middle of its box in each
/// `step` of its length.
fn centre_line(s: &Sheet, step: f64) -> Vec<DVec3> {
    let (lo, hi) = s.bbox();
    let n = ((hi.z - lo.z) / step).ceil().max(1.0) as usize;
    let mut out = Vec::new();
    for k in 0..=n {
        let z = hi.z - (hi.z - lo.z) * k as f64 / n as f64;
        let near: Vec<&DVec3> = s.v.iter().filter(|p| (p.z - z).abs() <= 0.5 * step).collect();
        if near.is_empty() {
            continue;
        }
        let (a, b) = near.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(a, b), p| (a.min(**p), b.max(**p)));
        out.push(DVec3::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y), z));
    }
    out
}

/// A rear rail: a closed section from the sill's rear end, in under the rear seat, up over
/// the axle and back to the tail panel. The references': 14.6 to 24.0 kg a pair, 1.58 to
/// 1.79 mm at 345 to 431 MPa, 5.2 to 10.5 cm² of steel in its section, from station 0.69 to
/// 0.76 (where it meets the sill, at 0.76 to 0.80 of the half width) to 1.25 to 1.34.
pub struct RearRail {
    /// the section across the car and deep (m)
    pub wide: f64,
    pub deep: f64,
    pub gauge: f64,
    pub grade: Grade,
    /// where its front end meets the sill (station: 0 the front axle, 1 the rear)
    pub front_station: f64,
}

impl Default for RearRail {
    fn default() -> Self {
        RearRail { wide: 0.10, deep: 0.10, gauge: 1.7e-3, grade: Grade::Hsla, front_station: 0.72 }
    }
}

impl RearRail {
    /// The rail's line on the left: the design's own rail line (its kick-up over the axle),
    /// carried forward and outward to the sill.
    fn line(&self, ctx: &Ctx) -> Result<Vec<DVec3>, String> {
        let old = ctx.sheet("rear_rail_l").ok_or("the design has no `rear_rail_l` to follow")?;
        let line = centre_line(old, 0.12);
        let l = ctx.layout;
        let z0 = l.station(self.front_station);
        let mut path = Vec::new();
        if z0 > line[0].z + 0.05 {
            path.push(DVec3::new(l.x_sill_in - 0.5 * self.wide, line[0].y, z0));
        }
        path.extend(line);
        Ok(path)
    }
}

impl PartDef for RearRail {
    fn slot(&self) -> &'static str {
        "rear_rail"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let path = self.line(ctx)?;
        let sheet = Sheet::steel("rear_rail_l", self.grade, self.gauge, shape::box_section(&path, DVec3::X, self.wide, self.deep));
        let mut out = PartOut { sheets: vec![sheet], replaces: vec!["rear_rail_l".into()], ..PartOut::default() };
        // welded to the sill at its front end and to the rear floor along its top
        out.joins.push(Join::seam("rear_rail_l", "sill_l", &[path[0] - DVec3::Y * 0.5 * self.deep, path[0] + DVec3::Y * 0.5 * self.deep], PITCH));
        let top: Vec<DVec3> = path.iter().skip(1).map(|p| *p + DVec3::Y * 0.5 * self.deep).collect();
        out.joins.push(Join::seam("rear_rail_l", "rear_floor", &top, PITCH));
        out.hard_points.push(HardPoint { name: "rear_rail_front_l".into(), sheet: "rear_rail_l".into(), pos: path[0] });
        Ok(out.both_sides())
    }
}

/// A rear wheel house: the arch over the tyre from the rail out to the body side, its inner
/// wall down to the rail, and its upper panel from the arch's crown to the parcel shelf (the
/// path from the rear suspension's top into the shelf and the C-pillar). The references':
/// 11.5 to 23.6 kg a pair, 0.79 to 0.96 mm at 239 to 286 MPa, from 0.19 to 0.34 m above the
/// ground to 0.97 to 1.41 m, from 0.45 to 0.60 of the half width to 0.98 to 1.00.
pub struct RearWheelHouse {
    /// the arch's radius past the tyre's (m: jounce travel and clearance)
    pub clearance: f64,
    pub gauge: f64,
    pub grade: Grade,
    /// how far the upper panel reaches along the arch either side of its crown (radians)
    pub upper_reach: f64,
}

impl Default for RearWheelHouse {
    fn default() -> Self {
        RearWheelHouse { clearance: 0.07, gauge: 0.9e-3, grade: Grade::Bh, upper_reach: 0.65 }
    }
}

impl PartDef for RearWheelHouse {
    fn slot(&self) -> &'static str {
        "rear_wheel_house"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let l = ctx.layout;
        let (c, r) = (DVec3::new(0.0, l.wheel_y, l.axle_r), l.tyre_r + self.clearance);
        let x_in = l.x_rail_r + 0.05;
        // out to the body side's inner face at the axle
        let quarter = ctx.sheet("quarter_l").ok_or("the design has no `quarter_l` to meet")?;
        let x_out = quarter.v.iter().filter(|p| (p.z - c.z).abs() < r && p.y < c.y + r).map(|p| p.x).fold(0.0, f64::max) - 0.02;
        if x_out <= x_in + 0.1 {
            return Err(format!("the body side ({x_out:.2} m) is not outside the rail ({x_in:.2} m) at the rear axle"));
        }
        let y_top = ctx.sheet("parcel_shelf").map_or(l.y_belt, |s| s.bbox().0.y);
        let rim = |a: f64| DVec3::new(x_in, c.y + r * a.sin(), c.z + r * a.cos());
        let (a0, a1) = (0.5 * PI - self.upper_reach, 0.5 * PI + self.upper_reach);
        let upper: Tri = shape::patch(8, 4, |u, v| {
            let p = rim(a0 + (a1 - a0) * u);
            p.lerp(DVec3::new(x_in, y_top, p.z), v)
        });
        let mesh = shape::join(shape::wheel_arch(c, r, x_in, x_out, 0.0, PI, 0.05), upper);
        let name = "rear_wheel_house_l";
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, mesh)], ..PartOut::default() };
        let arc = |x: f64| (0..=16).map(|k| DVec3::new(x, c.y + r * (PI * k as f64 / 16.0).sin(), c.z + r * (PI * k as f64 / 16.0).cos())).collect::<Vec<_>>();
        out.joins.push(Join::seam(name, "quarter_l", &arc(x_out), PITCH));
        out.joins.push(Join::seam(name, "rear_rail_l", &[DVec3::new(x_in, c.y, c.z + r), DVec3::new(x_in, c.y, c.z - r)], PITCH));
        if ctx.sheet("parcel_shelf").is_some() {
            out.joins.push(Join::seam(name, "parcel_shelf", &[DVec3::new(x_in, y_top, rim(a0).z), DVec3::new(x_in, y_top, rim(a1).z)], PITCH));
        }
        out.hard_points.push(HardPoint { name: "rear_wheel_house_crown_l".into(), sheet: name.into(), pos: DVec3::new(x_in, c.y + r, c.z) });
        Ok(out.both_sides())
    }
}

/// The cross member ahead of the rear axle: a hat section on the rear floor from rail to
/// rail. The references' (three of four): 1.55 to 7.65 kg, 1.30 to 1.64 mm at 238 to
/// 360 MPa, at station 0.86 to 0.98, a section 0.03 to 0.07 m deep and 0.10 to 0.14 m along
/// the car.
pub struct RearCrossMember {
    pub station: f64,
    /// the hat's crown along the car, its depth and its flanges (m)
    pub wide: f64,
    pub deep: f64,
    pub flange: f64,
    pub gauge: f64,
    pub grade: Grade,
}

impl Default for RearCrossMember {
    fn default() -> Self {
        RearCrossMember { station: 0.93, wide: 0.10, deep: 0.05, flange: 0.02, gauge: 1.5e-3, grade: Grade::Hsla }
    }
}

impl PartDef for RearCrossMember {
    fn slot(&self) -> &'static str {
        "rear_cross_member"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let l = ctx.layout;
        let z = l.station(self.station);
        let rail = ctx.sheet("rear_rail_l").ok_or("the design has no `rear_rail_l` to span to")?;
        // on the rails' top where it crosses them
        let y = rail.v.iter().filter(|p| (p.z - z).abs() < 0.08).map(|p| p.y).fold(f64::MIN, f64::max);
        if !y.is_finite() {
            return Err(format!("no rear rail at station {} to stand on", self.station));
        }
        let ends = [DVec3::new(l.x_rail_r, y, z), DVec3::new(-l.x_rail_r, y, z)];
        let path: Vec<DVec3> = (0..=10).map(|k| ends[0].lerp(ends[1], k as f64 / 10.0)).collect();
        let name = "rear_cross_member";
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, shape::hat_section(&path, DVec3::Z, self.wide, self.deep, self.flange))], ..PartOut::default() };
        for (side, e) in [("l", ends[0]), ("r", ends[1])] {
            let across = [e - DVec3::Z * (0.5 * self.wide + self.flange), e + DVec3::Z * (0.5 * self.wide + self.flange)];
            out.joins.push(Join::seam(name, format!("rear_rail_{side}"), &across, PITCH));
            out.hard_points.push(HardPoint { name: format!("rear_cross_member_end_{side}"), sheet: name.into(), pos: e });
        }
        out.joins.push(Join::seam(name, "rear_floor", &[ends[0] + DVec3::Z * 0.5 * (self.wide + self.flange), ends[1] + DVec3::Z * 0.5 * (self.wide + self.flange)], 2.0 * PITCH));
        Ok(out)
    }
}
