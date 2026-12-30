//! The cabin's lower side ring: the sill and the hinge pillar. Every default is from the
//! reference part table (`docs/vehicle-part-table.md`, "Cabin", "Extent" and "Sections").

use super::shape::{self, Tri};
use super::{Ctx, HardPoint, Join, PartDef, PartOut, Sheet};
use crate::structure::Grade;
use glam::DVec3;

/// Spot-weld pitch along a seam (m): the references' cabin seams are welded every 21 to 58 mm.
pub(super) const PITCH: f64 = 0.04;

/// The corners of a box section at `p` (`wide` along `u`, `deep` along `w`), closed: a weld
/// ring round a member's end.
pub(super) fn ring(p: DVec3, u: DVec3, w: DVec3, wide: f64, deep: f64) -> Vec<DVec3> {
    [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5), (-0.5, -0.5)].map(|(a, b)| p + u * (a * wide) + w * (b * deep)).to_vec()
}

/// Points from `a` to `b`, no further apart than `step`.
pub(super) fn line(a: DVec3, b: DVec3, step: f64) -> Vec<DVec3> {
    let n = ((b - a).length() / step).ceil().max(1.0) as usize;
    (0..=n).map(|k| a.lerp(b, k as f64 / n as f64)).collect()
}

/// The triangles of a sheet whose middle `keep` accepts, as a mesh of their own.
pub(super) fn part_of(s: &Sheet, keep: impl Fn(DVec3) -> bool) -> Tri {
    let mut map = vec![u32::MAX; s.v.len()];
    let (mut v, mut t) = (Vec::new(), Vec::new());
    for tri in &s.t {
        let mid = tri.iter().map(|&i| s.v[i as usize]).sum::<DVec3>() / 3.0;
        if keep(mid) {
            t.push(tri.map(|i| {
                if map[i as usize] == u32::MAX {
                    map[i as usize] = v.len() as u32;
                    v.push(s.v[i as usize]);
                }
                map[i as usize]
            }));
        }
    }
    (v, t)
}

/// A sill: one closed section under the doors from the hinge pillar's foot to the rear wheel
/// arch, from the floor's edge out to the body side. The pillars stand on it and the floor,
/// the seat cross members and the heel kick end on its inner wall. The references': 12.1 to
/// 29.0 kg a pair, 1.31 to 1.46 mm at 337 to 432 MPa, across the car from 0.64 to 0.73 of the
/// half width to 0.88 to 0.94, a section 0.13 to 0.16 m tall with 3.3 to 10.8 cm² of steel.
/// A design's was a box with a second cell beside it (three walls up the middle).
pub struct Sill {
    /// the section's height (m); its width is the layout's, floor edge to body side
    pub deep: f64,
    pub gauge: f64,
    pub grade: Grade,
}

impl Default for Sill {
    fn default() -> Self {
        Sill { deep: 0.155, gauge: 1.4e-3, grade: Grade::Dp600 }
    }
}

impl PartDef for Sill {
    fn slot(&self) -> &'static str {
        "sill"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let l = ctx.layout;
        let name = "sill_l";
        let (lo, hi) = ctx.sheet(name).ok_or("the design has no `sill_l` to follow")?.bbox();
        let wide = l.half_width - l.x_sill_in;
        let (x, y) = (0.5 * (l.half_width + l.x_sill_in), lo.y + 0.5 * self.deep);
        let path = line(DVec3::new(x, y, hi.z), DVec3::new(x, y, lo.z), 0.15);
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, shape::box_section(&path, DVec3::X, wide, self.deep))], replaces: vec![name.into()], ..PartOut::default() };
        // the floor's edge on its inner wall
        let y_floor = l.y_floor.clamp(lo.y, lo.y + self.deep);
        out.joins.push(Join::seam(name, "floor_pan", &[DVec3::new(l.x_sill_in, y_floor, hi.z), DVec3::new(l.x_sill_in, y_floor, lo.z)], PITCH));
        out.hard_points.push(HardPoint { name: "sill_front_l".into(), sheet: name.into(), pos: path[0] });
        out.hard_points.push(HardPoint { name: "sill_rear_l".into(), sheet: name.into(), pos: path[path.len() - 1] });
        let mut out = out.both_sides();
        // each seat cross member's end on the inner wall
        for s in ctx.base.iter().filter(|s| s.name.starts_with("seat_crossmember")) {
            let (clo, chi) = s.bbox();
            let left = clo.x + chi.x > 0.0;
            if (if left { chi.x } else { -clo.x }) < l.x_sill_in - 0.03 {
                continue;
            }
            let x = if left { l.x_sill_in } else { -l.x_sill_in };
            let end = [DVec3::new(x, clo.y, clo.z), DVec3::new(x, chi.y, clo.z), DVec3::new(x, chi.y, chi.z), DVec3::new(x, clo.y, chi.z)];
            out.joins.push(Join::seam(if left { "sill_l" } else { "sill_r" }, s.name.clone(), &end, PITCH));
        }
        Ok(out)
    }
}

/// A hinge pillar: one closed section standing on the sill's front end from its bottom to
/// the belt, where the A-pillar starts beside the screen's lower corner. Its rear face is
/// the front door's front line; forward of it the section is the cowl's side, which runs on
/// toward the wheel house: the upper rail lands in its inner wall and the firewall's edge is
/// welded to it. The references': 5.4 to 14.5 kg a pair, 1.06 to 1.57 mm at 309 to 431 MPa,
/// a section 0.08 to 0.11 m across the car and 0.16 to 0.22 m along it with 4.3 to 12.9 cm²
/// of steel, from 0.12 to 0.21 of the roof's height to 0.62 to 0.75, its front 0.01 to 0.12
/// of the wheelbase behind the front axle. A design's was 0.09 m along the car.
#[derive(Clone)]
pub struct HingePillar {
    /// the section across the car and along it (m)
    pub wide: f64,
    pub deep: f64,
    pub gauge: f64,
    pub grade: Grade,
}

impl Default for HingePillar {
    fn default() -> Self {
        HingePillar { wide: 0.10, deep: 0.20, gauge: 1.06e-3, grade: Grade::Dp600 }
    }
}

impl HingePillar {
    /// The centre of its foot and of its top on the left.
    pub(super) fn ends(&self, ctx: &Ctx) -> Result<(DVec3, DVec3), String> {
        let l = ctx.layout;
        let (lo, _) = ctx.sheet("hinge_pillar_l").ok_or("the design has no `hinge_pillar_l` to follow")?.bbox();
        let y0 = ctx.sheet("sill_l").ok_or("the design has no `sill_l` to stand on")?.bbox().0.y;
        // up to the screen's lower corner (the belt where the design has no screen frame)
        let y1 = ctx.sheet("glass_windshield_frame").map_or(l.y_belt, |s| s.bbox().0.y.max(l.y_belt));
        let (x, z) = (l.half_width - 0.5 * self.wide, lo.z + 0.5 * self.deep);
        Ok((DVec3::new(x, y0, z), DVec3::new(x, y1, z)))
    }
}

impl PartDef for HingePillar {
    fn slot(&self) -> &'static str {
        "hinge_pillar"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let name = "hinge_pillar_l";
        let (foot, top) = self.ends(ctx)?;
        if top.y <= foot.y + 0.3 {
            return Err(format!("the belt ({:.2} m) is not above the sill ({:.2} m)", top.y, foot.y));
        }
        let path = line(foot, top, 0.15);
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, shape::box_section(&path, DVec3::X, self.wide, self.deep))], replaces: vec![name.into()], ..PartOut::default() };
        // round its foot in the sill's front end, low and high
        for dy in [0.03, 0.12] {
            out.joins.push(Join::seam(name, "sill_l", &ring(foot + DVec3::Y * dy, DVec3::X, DVec3::Z, self.wide, self.deep), PITCH));
        }
        let x_in = foot.x - 0.5 * self.wide;
        let along = |z: f64| z.clamp(foot.z - 0.5 * self.deep, foot.z + 0.5 * self.deep);
        // the firewall's edge up its inner wall
        if let Some((flo, fhi)) = ctx.sheet("firewall").map(Sheet::bbox) {
            let z = along(ctx.layout.z_firewall);
            out.joins.push(Join::seam(name, "firewall", &[DVec3::new(x_in, flo.y.max(foot.y), z), DVec3::new(x_in, fhi.y.min(top.y), z)], PITCH));
        }
        // the upper rail's rear end in its inner wall
        if let Some((ulo, uhi)) = ctx.sheet("upper_rail_l").map(Sheet::bbox) {
            let (z, y0, y1) = (along(ulo.z), ulo.y.max(foot.y), uhi.y.min(top.y));
            if y1 > y0 {
                out.joins.push(Join::seam(name, "upper_rail_l", &[DVec3::new(x_in, y0, z), DVec3::new(x_in, y1, z), DVec3::new(x_in, y1, along(ulo.z + 0.08)), DVec3::new(x_in, y0, along(ulo.z + 0.08))], PITCH));
                out.hard_points.push(HardPoint { name: "hinge_pillar_rail_l".into(), sheet: name.into(), pos: DVec3::new(foot.x, 0.5 * (y0 + y1), foot.z) });
            }
        }
        out.hard_points.push(HardPoint { name: "hinge_pillar_foot_l".into(), sheet: name.into(), pos: foot });
        out.hard_points.push(HardPoint { name: "hinge_pillar_top_l".into(), sheet: name.into(), pos: top });
        Ok(out.both_sides())
    }
}
