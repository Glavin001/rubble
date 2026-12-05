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
    shape::spine(&s.v, step).iter().map(|(lo, hi)| DVec3::new(0.5 * (lo.x + hi.x), 0.5 * (lo.y + hi.y), lo.z)).collect()
}

/// A rear wheel arch: the cylinder over the tyre about the axle's line, from the wheel
/// house's inner wall out to the body side's inner face.
pub(super) struct Arch {
    pub c: DVec3,
    pub r: f64,
    pub x_in: f64,
    pub x_out: f64,
}

/// The rear arch of a layout, `clearance` past the tyre's radius (jounce travel).
pub(super) fn rear_arch(ctx: &Ctx, clearance: f64) -> Result<Arch, String> {
    let l = ctx.layout;
    let (c, r) = (DVec3::new(0.0, l.wheel_y, l.axle_r), l.tyre_r + clearance);
    let x_in = l.x_rail_r + 0.05;
    // out to the body side's inner face at the axle
    let quarter = ctx.sheet("quarter_l").ok_or("the design has no `quarter_l` to meet")?;
    let x_out = quarter.v.iter().filter(|p| (p.z - c.z).abs() < r && p.y < c.y + r).map(|p| p.x).fold(0.0, f64::max) - 0.02;
    if x_out <= x_in + 0.1 {
        return Err(format!("the body side ({x_out:.2} m) is not outside the rail ({x_in:.2} m) at the rear axle"));
    }
    Ok(Arch { c, r, x_in, x_out })
}

/// The C-pillar's foot on the left: its lowest steel nearest `near`.
pub(super) fn c_pillar_foot(ctx: &Ctx, near: DVec3) -> Result<DVec3, String> {
    let upper = ctx.sheet("c_pillar_l").ok_or("the design has no `c_pillar_l`")?;
    let low = upper.bbox().0.y + 0.04;
    upper.v.iter().filter(|p| p.y <= low && p.x > 0.0).min_by(|a, b| a.distance(near).total_cmp(&b.distance(near))).copied().ok_or_else(|| "the C-pillar has no foot".into())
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
    /// the section's depth behind the tyre (m): a rail's extension to the tail panel is
    /// shallower than the rail over the axle (the references' sections are 0.05 to 0.12 m
    /// deep). Its top stays under the floor. The rail's own depth: one section all along.
    pub tail_deep: f64,
}

impl Default for RearRail {
    fn default() -> Self {
        RearRail { wide: 0.10, deep: 0.10, gauge: 1.7e-3, grade: Grade::Hsla, front_station: 0.72, tail_deep: 0.10 }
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
        let mut mesh = shape::box_section(&path, DVec3::X, self.wide, self.deep);
        if self.tail_deep < self.deep {
            // behind the tyre each ring's two lower corners come up
            let z_tail = ctx.layout.axle_r - ctx.layout.tyre_r;
            for (ring, p) in mesh.0.chunks_mut(4).zip(&path) {
                if p.z < z_tail {
                    ring.iter_mut().filter(|v| v.y < p.y).for_each(|v| v.y += self.deep - self.tail_deep);
                }
            }
        }
        let sheet = Sheet::steel("rear_rail_l", self.grade, self.gauge, mesh);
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
    /// Its outer's front leg: the panel inside the body side from the arch's front down and
    /// forward onto the sill's rear end (the references' wheel houses start at station 0.76
    /// to 0.80 and reach down to 0.13 to 0.20 of the roof's height, and are welded to the
    /// sill: 2 to 17 welds a side). With it the rear door's opening is closed below the
    /// arch by the wheel house, as the references' is.
    pub sill_leg: bool,
}

impl Default for RearWheelHouse {
    fn default() -> Self {
        RearWheelHouse { clearance: 0.07, gauge: 0.9e-3, grade: Grade::Bh, upper_reach: 0.65, sill_leg: false }
    }
}

/// How far a wheel house's front leg laps onto the sill's rear end (m): a weld flange's row.
const LEG_LAP: f64 = 0.10;

/// A wheel house's front leg: its panel, its seam on the sill and its upper edge on the body
/// side.
fn sill_leg(ctx: &Ctx, a: &Arch) -> Result<(Tri, Vec<DVec3>, Vec<DVec3>), String> {
    let sill = ctx.sheet("sill_l").map(Sheet::bbox).ok_or("the design has no `sill_l` for the wheel house's leg")?;
    let z_f = ctx.layout.z_cabin_rear + LEG_LAP;
    if z_f <= a.c.z + a.r {
        return Err("the sill ends behind the rear arch's front: no room for the wheel house's leg".into());
    }
    // from the sill's underside up to where the arch has turned 60 degrees from its foot
    let (y0, y1) = (sill.0.y, a.c.y + a.r * (PI / 3.0).sin());
    let front = |y: f64| a.c.z + if y > a.c.y { (a.r * a.r - (y - a.c.y).powi(2)).sqrt() } else { a.r };
    let x_f = a.x_out.min(sill.1.x);
    let at = |u: f64, v: f64| {
        let y = y0 + (y1 - y0) * v;
        DVec3::new(a.x_out + (x_f - a.x_out) * u, y, front(y) + (z_f - front(y)) * u)
    };
    let on_sill = vec![at(0.0, 0.0), at(1.0, 0.0), DVec3::new(x_f, sill.1.y, z_f)];
    let top = (0..=4).map(|k| at(k as f64 / 4.0, 1.0)).collect();
    Ok((shape::patch(4, 10, at), on_sill, top))
}

impl PartDef for RearWheelHouse {
    fn slot(&self) -> &'static str {
        "rear_wheel_house"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let l = ctx.layout;
        let arch = rear_arch(ctx, self.clearance)?;
        let (c, r, x_in, x_out) = (arch.c, arch.r, arch.x_in, arch.x_out);
        let y_top = ctx.sheet("parcel_shelf").map_or(l.y_belt, |s| s.bbox().0.y);
        let rim = |a: f64| DVec3::new(x_in, c.y + r * a.sin(), c.z + r * a.cos());
        let (a0, a1) = (0.5 * PI - self.upper_reach, 0.5 * PI + self.upper_reach);
        let upper: Tri = shape::patch(8, 4, |u, v| {
            let p = rim(a0 + (a1 - a0) * u);
            p.lerp(DVec3::new(x_in, y_top, p.z), v)
        });
        let mut mesh = shape::join(shape::wheel_arch(c, r, x_in, x_out, 0.0, PI, 0.05), upper);
        let name = "rear_wheel_house_l";
        let mut leg_seams = Vec::new();
        if self.sill_leg {
            let (leg, on_sill, top) = sill_leg(ctx, &arch)?;
            mesh = shape::join(mesh, leg);
            leg_seams = vec![Join::seam(name, "sill_l", &on_sill, PITCH), Join::seam(name, "quarter_l", &top, PITCH)];
        }
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, mesh)], joins: leg_seams, ..PartOut::default() };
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
    /// how far each end runs past its rail's centre line (m): half a rail's width ends it on
    /// the rail's outer face (the references' reach 0.59 to 0.63 of the half width)
    pub reach: f64,
}

impl Default for RearCrossMember {
    fn default() -> Self {
        RearCrossMember { station: 0.93, wide: 0.10, deep: 0.05, flange: 0.02, gauge: 1.5e-3, grade: Grade::Hsla, reach: 0.0 }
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
        let ends = [DVec3::new(l.x_rail_r + self.reach, y, z), DVec3::new(-l.x_rail_r - self.reach, y, z)];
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

/// The lock pillar: the C-pillar carried down from the belt, round the front of the rear
/// wheel arch, to the sill's rear end. The rear door latches on it, and it closes the rear
/// door's opening into a ring (sill, B-pillar, roof rail, C-pillar, lock pillar). The
/// references' C-pillars reach down to 0.39 to 0.54 of the roof's height and are welded to
/// the wheel house (16 to 36 welds a side); a design whose C-pillar ends at the belt leaves
/// the roof's rear corner on the quarter's skin. Section from the references' C-pillar: 0.03
/// to 0.07 m across the car, 2.8 to 5.2 cm² of steel at 0.75 to 0.94 mm, 180 to 353 MPa.
///
/// Its joint with the C-pillar at the belt is a hard point: the corner of two rings.
pub struct LockPillar {
    /// the section across the car and along it (m)
    pub wide: f64,
    pub deep: f64,
    pub gauge: f64,
    pub grade: Grade,
}

impl Default for LockPillar {
    fn default() -> Self {
        LockPillar { wide: 0.05, deep: 0.20, gauge: 0.9e-3, grade: Grade::Bh }
    }
}

impl PartDef for LockPillar {
    fn slot(&self) -> &'static str {
        "lock_pillar"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let l = ctx.layout;
        let upper = ctx.sheet("c_pillar_l").ok_or("the design has no `c_pillar_l` to carry down")?;
        // inside the body side, behind the rear door's shut line and ahead of the arch
        let x = l.half_width - 0.5 * self.wide - 0.03;
        let z = l.z_cabin_rear - 0.5 * self.deep;
        let belt = DVec3::new(x, l.y_belt, z - 0.08);
        // the C-pillar's foot: its lowest steel nearest the belt point
        let low = upper.bbox().0.y + 0.04;
        let foot = upper.v.iter().filter(|p| p.y <= low && p.x > 0.0).min_by(|a, b| a.distance(belt).total_cmp(&b.distance(belt))).copied().ok_or("the C-pillar has no foot")?;
        let top = DVec3::new(x.min(foot.x), foot.y, foot.z);
        if top.y <= l.y_sill_top + 0.2 {
            return Err(format!("the C-pillar's foot ({:.2} m) is not above the sill ({:.2} m)", top.y, l.y_sill_top));
        }
        let base = DVec3::new(x, l.y_sill_top - 0.02, z);
        let mut path = vec![base, DVec3::new(x, 0.5 * (base.y + belt.y), z - 0.04)];
        if belt.y < top.y - 0.05 {
            path.push(belt);
        }
        path.push(top);
        let name = "lock_pillar_l";
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, shape::box_section(&path, DVec3::X, self.wide, self.deep))], ..PartOut::default() };
        let across = |p: DVec3| [p - DVec3::Z * 0.5 * self.deep, p + DVec3::Z * 0.5 * self.deep];
        out.joins.push(Join::seam(name, "sill_l", &across(base), PITCH));
        out.joins.push(Join::seam(name, "c_pillar_l", &across(top), PITCH));
        let outer: Vec<DVec3> = path.iter().map(|p| *p + DVec3::X * 0.5 * self.wide).collect();
        if ctx.sheet("quarter_l").is_some() {
            out.joins.push(Join::seam(name, "quarter_l", &outer, PITCH));
        }
        out.hard_points.push(HardPoint { name: "lock_pillar_belt_l".into(), sheet: name.into(), pos: path[path.len() - 2] });
        out.hard_points.push(HardPoint { name: "lock_pillar_top_l".into(), sheet: name.into(), pos: top });
        Ok(out.both_sides())
    }
}
