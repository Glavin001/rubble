//! The front rail's root: the kick-down, the member under the floor and the torque boxes
//! (`docs/vehicle-part-table.md`, "Front structure": `rail_root_torque_box`).

use super::super::shape::{self, Tri};
use super::super::{Ctx, HardPoint, Join, PartDef, PartOut, Sheet};
use super::{FrontRail, PITCH};
use crate::structure::Grade;
use glam::DVec3;

/// A front rail's root: from the level rail's end down under the toe board (the kick-down),
/// on under the floor pan as a closed member, and across the car at the toe board's foot as
/// two torque boxes, one out to the sill's front end and one in to the tunnel's side. It is
/// what carries the rail's load into the floor and the sills: the references' roots end
/// 0.37 to 0.46 of the wheelbase behind the front axle, reach in to 0.10 to 0.34 of the half
/// width and out to 0.77 to 0.81, at 1.72 to 2.10 mm by area in steel of 354 to 508 MPa
/// (13.0 to 19.9 kg a pair; a section 0.06 to 0.42 m wide and 0.08 to 0.23 m deep at its
/// middle).
///
/// One closed section: it leaves the rail at the rail's own size and widens and flattens
/// down the kick-down to its size under the floor (a box cannot be deep there: the ground
/// is below it and the pan above).
pub struct RailRoot {
    /// the rail it is the root of (its end is this part's start)
    pub rail: FrontRail,
    /// the member under the floor: across the car and deep (m)
    pub wide: f64,
    pub deep: f64,
    /// where it ends, as a share of the wheelbase behind the front axle
    pub to: f64,
    /// a torque box's side (m): a square tube
    pub box_side: f64,
    pub gauge: f64,
    /// dual-phase steel for its flow stress, as the rail's
    pub grade: Grade,
}

impl Default for RailRoot {
    fn default() -> Self {
        RailRoot { rail: FrontRail { root_from: Some(0.10), ..FrontRail::default() }, wide: 0.16, deep: 0.085, to: 0.42, box_side: 0.09, gauge: 1.8e-3, grade: Grade::Dp600 }
    }
}

/// A closed rectangular section along `path` (a line in the plane along the car), its size
/// (across, deep) given at each point: [`shape::box_section`] with a taper.
fn tapered(path: &[DVec3], size: &[(f64, f64)]) -> Tri {
    let mut v = Vec::new();
    for (i, (p, (wide, deep))) in path.iter().zip(size).enumerate() {
        let t = (path[(i + 1).min(path.len() - 1)] - path[i.saturating_sub(1)]).normalize_or_zero();
        let w = t.cross(DVec3::X);
        for (a, b) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
            v.push(*p + DVec3::X * (a * wide) + w * (b * deep));
        }
    }
    let mut t = Vec::new();
    for r in 0..path.len() - 1 {
        for j in 0..4 {
            let (a, b) = ((r * 4 + j) as u32, (r * 4 + (j + 1) % 4) as u32);
            t.push([a, b, a + 4]);
            t.push([b, b + 4, a + 4]);
        }
    }
    (v, t)
}

impl RailRoot {
    /// The centre line with the section's size at each point, front to rear, and the index
    /// of the kick-down's foot.
    fn line(&self, ctx: &Ctx) -> Result<(Vec<DVec3>, Vec<(f64, f64)>, usize), String> {
        let start = *self.rail.level_line(ctx).ok_or("the rail has no root of its own (`root_from`)")?.last().unwrap();
        let toe = ctx.sheet("firewall").ok_or("the design has no `firewall` to pass under")?.bbox().0;
        let foot = DVec3::new(start.x, ctx.layout.y_floor - 0.5 * self.deep, toe.z);
        let end = DVec3::new(start.x, foot.y, ctx.layout.station(self.to));
        if !(start.z > foot.z + 0.1 && foot.z > end.z + 0.1) {
            return Err("the rail's end, the toe board's foot and the root's end are not in that order along the car".into());
        }
        let n = ((start - foot).length() / 0.1).ceil() as usize;
        let m = ((foot - end).length() / 0.1).ceil() as usize;
        let mut path: Vec<DVec3> = (0..=n).map(|k| start.lerp(foot, k as f64 / n as f64)).collect();
        let mut size: Vec<(f64, f64)> = (0..=n).map(|k| k as f64 / n as f64).map(|s| (self.rail.wide + (self.wide - self.rail.wide) * s, self.rail.deep + (self.deep - self.rail.deep) * s)).collect();
        path.extend((1..=m).map(|k| foot.lerp(end, k as f64 / m as f64)));
        size.extend((1..=m).map(|_| (self.wide, self.deep)));
        Ok((path, size, n))
    }
}

impl PartDef for RailRoot {
    fn slot(&self) -> &'static str {
        "rail_root_torque_box"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let name = "rail_root_l";
        let (path, size, foot) = self.line(ctx)?;
        let (start, end) = (path[0], *path.last().unwrap());
        let mut mesh = tapered(&path, &size);
        let mut out = PartOut { replaces: vec![name.into()], ..PartOut::default() };
        let seam = |to: &str, line: &[DVec3]| Join::seam(name, to, line, PITCH);
        // the torque boxes: under the toe board's foot, their tops at the floor's height, from
        // the root's walls out to the sill's inner wall and in to the tunnel's side (ahead of
        // the sill's front end a box would stand in the wheel's space)
        let half = 0.5 * self.box_side;
        if let Some(sill) = ctx.sheet("sill_l").map(Sheet::bbox) {
            let z = path[foot].z + half;
            if z + half > sill.1.z {
                return Err("the toe board's foot is ahead of the sill's front end: no place for a torque box".into());
            }
            let k = path.windows(2).position(|w| w[0].z >= z && z >= w[1].z).ok_or("the kick-down does not pass the torque box")?;
            let s = (path[k].z - z) / (path[k].z - path[k + 1].z).max(1e-9);
            let wide = size[k].0 + (size[k + 1].0 - size[k].0) * s;
            let at = DVec3::new(path[k].x, ctx.layout.y_floor - half, z);
            let across = |x0: f64, x1: f64| shape::box_section(&[DVec3::new(x0, at.y, z), DVec3::new(x1, at.y, z)], DVec3::Z, self.box_side, self.box_side);
            let (x0, x1) = (at.x + 0.5 * wide, sill.0.x);
            mesh = shape::join(mesh, across(x0, x1));
            let rear = |x0: f64, x1: f64| [DVec3::new(x0, at.y + half, z - half), DVec3::new(x1, at.y + half, z - half)];
            out.joins.push(seam("sill_l", &[DVec3::new(x1, at.y - half, z), DVec3::new(x1, at.y + half, z)]));
            out.joins.push(seam("firewall", &rear(x0, x1)));
            // in to the tunnel's side
            if let Some(tunnel) = ctx.sheet("tunnel").map(Sheet::bbox) {
                let (x0, x1) = (at.x - 0.5 * wide, tunnel.1.x);
                if x0 > x1 + 0.05 {
                    mesh = shape::join(mesh, across(x1, x0));
                    out.joins.push(seam("firewall", &rear(x1, x0)));
                    out.joins.push(seam("tunnel", &[DVec3::new(x1, at.y - half, z), DVec3::new(x1, at.y + half, z)]));
                }
            }
        }
        out.sheets.push(Sheet::steel(name, self.grade, self.gauge, mesh));
        out.joins.push(seam("front_rail_l", &self.rail.ring(start)));
        // under the toe board's foot, and along the floor (on the pan, and through it on the
        // floor's own member where the design has one above)
        let top = |p: DVec3| p + DVec3::Y * 0.5 * self.deep;
        out.joins.push(seam("firewall", &[top(path[foot]) - DVec3::X * 0.5 * self.wide, top(path[foot]) + DVec3::X * 0.5 * self.wide]));
        for (to, edge) in [("floor_pan", -0.5), ("floor_longitudinal_l", 0.5)] {
            if let Some((lo, hi)) = ctx.sheet(to).map(Sheet::bbox) {
                let (a, b) = (path[foot].z.min(hi.z), end.z.max(lo.z));
                if a > b {
                    out.joins.push(seam(to, &[DVec3::new(start.x + edge * self.wide, top(end).y, a), DVec3::new(start.x + edge * self.wide, top(end).y, b)]));
                }
            }
        }
        for (tag, pos) in [("start", start), ("foot", path[foot]), ("end", end)] {
            out.hard_points.push(HardPoint { name: format!("rail_root_{tag}_l"), sheet: name.into(), pos });
        }
        Ok(out.both_sides())
    }
}
