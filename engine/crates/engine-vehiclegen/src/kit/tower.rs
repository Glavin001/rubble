//! The strut tower and the wheel house's inner panel: the front's load path at the towers'
//! line. Every default is from the reference part table (`docs/vehicle-part-table.md`,
//! "Front structure").

use super::shape;
use super::{Ctx, HardPoint, Join, PartDef, PartOut, Sheet};
use crate::structure::Grade;
use glam::DVec3;

/// Spot-weld pitch along a seam (m).
const PITCH: f64 = 0.04;

/// The front wheel house's inner panel (the apron): the sheet standing on the front rail
/// from the radiator support back to the cowl, with the strut tower on it. Along the car it
/// is the steel between the rail and the upper rail; a design's stopped 0.16 m short of the
/// cowl, so nothing but the rails crossed the plane behind the towers (the body there held
/// 70 to 90 kN above rail height, a reference 260 to 400 kN, most of it on this line).
/// The references': 1.06 to 1.18 mm at 250 to 344 MPa.
pub struct WheelHouseInner {
    pub gauge: f64,
    pub grade: Grade,
    /// Where the level front rail under it ends ([`super::front::FrontRail::root_from`], a
    /// share of the wheelbase behind the front axle): it is welded to the rail to there, and
    /// behind that it stands over the kick-down, clear of the rail's root. `None`: the
    /// design's rail and root, each along its own length.
    pub rail_ends: Option<f64>,
}

impl Default for WheelHouseInner {
    fn default() -> Self {
        WheelHouseInner { gauge: 1.1e-3, grade: Grade::Hsla, rail_ends: None }
    }
}

impl PartDef for WheelHouseInner {
    fn slot(&self) -> &'static str {
        "front_wheel_house"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let name = "inner_apron_l";
        let (lo, hi) = ctx.sheet(name).ok_or("the design has no `inner_apron_l` to follow")?.bbox();
        // back to the cowl's front face (the design's own rear end where there is no cowl)
        let z0 = ctx.sheet("cowl").map_or(lo.z, |c| c.bbox().1.z.min(lo.z));
        let x = 0.5 * (lo.x + hi.x);
        let p = |y: f64, z: f64| DVec3::new(x, y, z);
        let mesh = shape::quad(p(lo.y, z0), p(lo.y, hi.z), p(hi.y, hi.z), p(hi.y, z0), 0.08);
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, mesh)], replaces: vec![name.into()], ..PartOut::default() };
        if let Some(s) = self.rail_ends {
            let a = ctx.layout.station(s).max(z0);
            if hi.z > a {
                out.joins.push(Join::seam(name, "front_rail_l", &[p(lo.y, a), p(lo.y, hi.z)], PITCH));
            }
        }
        for rail in ["front_rail_l", "rail_root_l"].into_iter().filter(|_| self.rail_ends.is_none()) {
            if let Some((rlo, rhi)) = ctx.sheet(rail).map(Sheet::bbox) {
                let (a, b) = (rlo.z.max(z0), rhi.z.min(hi.z));
                if b > a {
                    out.joins.push(Join::seam(name, rail, &[p(lo.y, a), p(lo.y, b)], PITCH));
                }
            }
        }
        if ctx.sheet("cowl").is_some() {
            out.joins.push(Join::seam(name, "cowl", &[p(lo.y, z0), p(hi.y, z0)], PITCH));
        }
        Ok(out.both_sides())
    }
}

/// A strut tower: the housing the suspension strut bolts into, a closed section along the
/// car on the wheel house's inner panel under the upper rail. The references' housings run
/// from 0.04 to 0.14 of the wheelbase ahead of the front axle to 0.07 to 0.12 behind it
/// (0.3 to 0.7 m), at 1.53 to 1.71 mm by area (a housing near 1.1 mm under a top plate near
/// 2.9 mm), 4.9 to 7.7 kg a pair, 249 to 302 MPa. Across a plane at the towers a reference
/// has as much steel as a design with a 0.2 m cap and flat sheet beside it, but as this
/// closed housing: flat sheet buckles and counts for a tenth of it.
///
/// Its ends are hard points: the housing is where the inner panel, the cowl's tray and the
/// upper rail meet, and a section's steel carries along the car only between nodes on it.
pub struct StrutTower {
    /// how far it runs ahead of and behind the front axle (shares of the wheelbase)
    pub ahead: f64,
    pub behind: f64,
    /// the housing's depth under its cap (m)
    pub deep: f64,
    pub gauge: f64,
    pub grade: Grade,
    /// The upper rail its outer wall stands under, where that is not at the design's cap's
    /// edge ([`super::front::upper::Shotgun`]): the housing spans from the wheel house's
    /// inner panel out to the rail's inner flange (the references' housings reach from 0.48
    /// to 0.53 of the half width out to 0.79 to 0.91).
    pub upper: Option<super::front::upper::Shotgun>,
}

impl Default for StrutTower {
    fn default() -> Self {
        // (the references' yield by mass: bake-hardening steel's 240 MPa is the nearest grade)
        StrutTower { ahead: 0.05, behind: 0.09, deep: 0.22, gauge: 1.6e-3, grade: Grade::Bh, upper: None }
    }
}

impl StrutTower {
    /// Where the housing ends along the car (rear, front), on the design's cap.
    pub fn span(&self, ctx: &Ctx) -> Option<(f64, f64)> {
        let (lo, hi) = ctx.sheet("strut_tower_l")?.bbox();
        let (l, wb) = (ctx.layout, ctx.layout.wheelbase());
        Some(((l.axle_f - self.behind * wb).min(lo.z), (l.axle_f + self.ahead * wb).max(hi.z)))
    }
}

impl PartDef for StrutTower {
    fn slot(&self) -> &'static str {
        "strut_tower"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let name = "strut_tower_l";
        let (lo, mut hi) = ctx.sheet(name).ok_or("the design has no `strut_tower_l` to follow")?.bbox();
        if let Some(x) = self.upper.and_then(|u| u.inner(ctx)) {
            hi.x = x.max(hi.x);
        }
        let (z0, z1) = self.span(ctx).ok_or("no strut tower")?;
        let (wide, x, y) = (hi.x - lo.x, 0.5 * (lo.x + hi.x), hi.y - 0.5 * self.deep);
        let n = ((z1 - z0) / 0.1).ceil().max(2.0) as usize;
        let path: Vec<DVec3> = (0..=n).map(|k| DVec3::new(x, y, z1 + (z0 - z1) * k as f64 / n as f64)).collect();
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, shape::box_section(&path, DVec3::X, wide, self.deep))], replaces: vec![name.into()], ..PartOut::default() };
        let p = |x: f64, y: f64, z: f64| DVec3::new(x, y, z);
        if ctx.sheet("inner_apron_l").is_some() {
            out.joins.push(Join::seam(name, "inner_apron_l", &[p(lo.x, hi.y - self.deep, z0), p(lo.x, hi.y - self.deep, z1)], PITCH));
        }
        if ctx.sheet("upper_rail_l").is_some() {
            out.joins.push(Join::seam(name, "upper_rail_l", &[p(hi.x, hi.y, z0), p(hi.x, hi.y, z1)], PITCH));
        }
        for (tag, z) in [("front", z1), ("rear", z0)] {
            out.hard_points.push(HardPoint { name: format!("strut_tower_{tag}_l"), sheet: name.into(), pos: p(lo.x, hi.y, z) });
        }
        Ok(out.both_sides())
    }
}
