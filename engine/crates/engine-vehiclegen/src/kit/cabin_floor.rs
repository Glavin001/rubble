//! The cabin's floor: the pan, the tunnel's reinforcement, the heel kick, the members under
//! the pan. Every default is from the reference part table (`docs/vehicle-part-table.md`,
//! "Cabin", "Extent" and "Sections").

use super::cabin::{line, part_of, PITCH};
use super::shape;
use super::{Ctx, HardPoint, Join, PartDef, PartOut, Sheet};
use crate::structure::Grade;
use glam::DVec3;

/// Where the cabin's floor ends at the rear: the heel kick's front face (the cabin's rear
/// end where a design has no heel kick).
fn floor_rear(ctx: &Ctx) -> f64 {
    ctx.sheet("heel_kick").map_or(ctx.layout.z_cabin_rear, |s| s.bbox().1.z)
}

/// A panel swept along the car from `z0` to `z1`: `profile` is its line across the car
/// (x, y), kept point for point.
fn swept(profile: &[(f64, f64)], z0: f64, z1: f64) -> shape::Tri {
    let (n, nz) = (profile.len() - 1, ((z0 - z1).abs() / 0.15).ceil().max(1.0) as usize);
    shape::patch(nz, n, |u, v| {
        let (x, y) = profile[(v * n as f64).round() as usize];
        DVec3::new(x, y, z0 + (z1 - z0) * u)
    })
}

/// Points across the car from `a` to `b` (x, y), no further apart than 0.15 m, `a` left out.
fn across(a: (f64, f64), b: (f64, f64)) -> Vec<(f64, f64)> {
    let n = (((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt() / 0.15).ceil().max(1.0) as usize;
    (1..=n).map(|k| (a.0 + (b.0 - a.0) * k as f64 / n as f64, a.1 + (b.1 - a.1) * k as f64 / n as f64)).collect()
}

/// The floor pan: one pressed sheet from sill to sill, from the firewall's foot to the heel
/// kick, with the tunnel's hump pressed in it. The references': 7.2 to 14.0 kg, 0.65 to
/// 1.14 mm at 250 to 340 MPa, out to 0.73 to 0.77 of the half width, up to 0.21 to 0.24 of
/// the roof's height (the hump). A design's sheet was every face of the body's shell nearest
/// the floor: the body's skin under the doors and up the cowl's side with it.
pub struct FloorPan {
    pub gauge: f64,
    pub grade: Grade,
}

impl Default for FloorPan {
    fn default() -> Self {
        FloorPan { gauge: 0.75e-3, grade: Grade::Bh }
    }
}

impl PartDef for FloorPan {
    fn slot(&self) -> &'static str {
        "floor_pan"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let l = ctx.layout;
        let name = "floor_pan";
        let (olo, ohi) = ctx.sheet(name).ok_or("the design has no `floor_pan` to follow")?.bbox();
        let (xs, yf) = (l.x_sill_in, l.y_floor);
        // the hump: the design's tunnel (a flat pan where it has none)
        let hump = ctx.sheet("tunnel").map(Sheet::bbox).map(|(_, hi)| (hi.x, hi.y));
        let mut profile = vec![(xs, yf)];
        match hump {
            Some((hx, hy)) if hx < xs && hy > yf => {
                for (a, b) in [((xs, yf), (hx, yf)), ((hx, yf), (hx, hy)), ((hx, hy), (-hx, hy)), ((-hx, hy), (-hx, yf)), ((-hx, yf), (-xs, yf))] {
                    profile.extend(across(a, b));
                }
            }
            _ => profile.extend(across((xs, yf), (-xs, yf))),
        }
        let (z0, z1) = (ohi.z, floor_rear(ctx).max(olo.z));
        if z0 <= z1 + 0.3 {
            return Err(format!("the floor's front ({z0:.2} m) is not ahead of its rear ({z1:.2} m)"));
        }
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, swept(&profile, z0, z1))], replaces: vec![name.into()], ..PartOut::default() };
        // its front edge on the firewall's foot, either side of the hump
        if ctx.sheet("firewall").is_some() {
            let hx = hump.map_or(0.0, |h| h.0);
            for s in [1.0, -1.0] {
                out.joins.push(Join::seam(name, "firewall", &[DVec3::new(s * xs, yf, z0), DVec3::new(s * hx, yf, z0)], PITCH));
            }
        }
        // each seat cross member's two flanges on it
        for s in ctx.base.iter().filter(|s| s.name.starts_with("seat_crossmember")) {
            let (lo, hi) = s.bbox();
            for z in [lo.z, hi.z] {
                out.joins.push(Join::seam(name, s.name.clone(), &[DVec3::new(lo.x, yf, z), DVec3::new(hi.x, yf, z)], PITCH));
            }
        }
        Ok(out)
    }
}

/// The tunnel: the reinforcement over the floor's hump, from the firewall to the heel kick.
/// It laps the hump's top and its walls' upper part; the hump itself is the floor pan's
/// sheet. The references' (three of four): 7.3 to 16.1 kg, 1.08 to 1.35 mm at 306 to
/// 405 MPa, a section 0.23 to 0.47 m across the car and 0.06 to 0.17 m deep with 4.8 to
/// 15.8 cm² of steel. A design's was the whole hump as a member of 1.0 mm.
pub struct Tunnel {
    /// how far it laps down the hump's walls (m)
    pub lap: f64,
    pub gauge: f64,
    pub grade: Grade,
}

impl Default for Tunnel {
    fn default() -> Self {
        Tunnel { lap: 0.08, gauge: 1.35e-3, grade: Grade::Hsla }
    }
}

impl PartDef for Tunnel {
    fn slot(&self) -> &'static str {
        "tunnel"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let name = "tunnel";
        let (lo, hi) = ctx.sheet(name).ok_or("the design has no `tunnel` to follow")?.bbox();
        // on the hump's outside (the sheets' own thickness and the weld flange's fit apart)
        let (x, y, lap) = (hi.x + 0.005, hi.y + 0.005, self.lap.min(hi.y - lo.y));
        let mut profile = vec![(x, y - lap), (x, y)];
        profile.extend(across((x, y), (-x, y)));
        profile.push((-x, y - lap));
        let (z0, z1) = (hi.z, floor_rear(ctx).max(lo.z));
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, swept(&profile, z0, z1))], replaces: vec![name.into(), "tunnel_saddle_*".into()], ..PartOut::default() };
        // welded to the hump along both its edges
        for s in [1.0, -1.0] {
            out.joins.push(Join::seam(name, "floor_pan", &[DVec3::new(s * x, y - lap, z0), DVec3::new(s * x, y - lap, z1)], PITCH));
        }
        let end = |z: f64| [DVec3::new(x, y - lap, z), DVec3::new(x, y, z), DVec3::new(-x, y, z), DVec3::new(-x, y - lap, z)];
        if ctx.sheet("firewall").is_some() {
            out.joins.push(Join::seam(name, "firewall", &end(z0), PITCH));
        }
        if ctx.sheet("heel_kick").is_some() {
            out.joins.push(Join::seam(name, "heel_kick", &end(z1), PITCH));
        }
        out.hard_points.push(HardPoint { name: "tunnel_front".into(), sheet: name.into(), pos: DVec3::new(0.0, y, z0) });
        out.hard_points.push(HardPoint { name: "tunnel_rear".into(), sheet: name.into(), pos: DVec3::new(0.0, y, z1) });
        Ok(out)
    }
}

/// The heel kick: the step under the rear seat's front edge, from sill to sill: a riser up
/// from the floor pan's rear edge and a shelf back onto the rear floor. The floor pan, the
/// tunnel and the members under the pan end on it. The references': 2.4 to 13.0 kg, 1.15 to
/// 1.38 mm at 270 to 443 MPa, a section 0.08 to 0.17 m along the car and 0.06 to 0.14 m tall
/// with 2.1 to 5.6 cm² of steel. A design's was a closed box of the tunnel's height.
pub struct HeelKick {
    /// the riser's height (m); the shelf's length is the design's heel kick's
    pub rise: f64,
    pub gauge: f64,
    pub grade: Grade,
}

impl Default for HeelKick {
    fn default() -> Self {
        HeelKick { rise: 0.14, gauge: 1.15e-3, grade: Grade::Dp600 }
    }
}

impl PartDef for HeelKick {
    fn slot(&self) -> &'static str {
        "heel_kick"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let l = ctx.layout;
        let name = "heel_kick";
        let (lo, hi) = ctx.sheet(name).ok_or("the design has no `heel_kick` to follow")?.bbox();
        let (xs, y0, y1) = (l.x_sill_in, l.y_floor, l.y_floor + self.rise);
        let step = [(y0, hi.z), (y1, hi.z), (y1, lo.z)];
        let nx = (2.0 * xs / 0.15).ceil() as usize;
        let mesh = shape::patch(nx, 2, |u, v| {
            let (y, z) = step[(v * 2.0).round() as usize];
            DVec3::new(xs - 2.0 * xs * u, y, z)
        });
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, mesh)], replaces: vec![name.into()], ..PartOut::default() };
        let edge = |y: f64, z: f64| [DVec3::new(xs, y, z), DVec3::new(-xs, y, z)];
        out.joins.push(Join::seam(name, "floor_pan", &edge(y0, hi.z), PITCH));
        if ctx.sheet("rear_floor").is_some() {
            out.joins.push(Join::seam(name, "rear_floor", &edge(y1, lo.z), PITCH));
        }
        for (side, s) in [("l", 1.0), ("r", -1.0)] {
            out.joins.push(Join::seam(name, format!("sill_{side}"), &step.map(|(y, z)| DVec3::new(s * xs, y, z)), PITCH));
            out.hard_points.push(HardPoint { name: format!("heel_kick_end_{side}"), sheet: name.into(), pos: DVec3::new(s * xs, y1, hi.z) });
        }
        Ok(out)
    }
}

/// The members along the car under the floor. Ahead of the front seat's cross member the
/// front rail's root runs on under the pan (the design's own member, kept: the references'
/// roots end 0.37 to 0.46 of the wheelbase behind the front axle); behind it a light hat
/// section under the pan carries on to the heel kick. The references' members along the
/// floor: a section 0.07 to 0.11 m across the car and 0.03 to 0.18 m deep with 2.0 to
/// 4.7 cm² of steel, 1.39 to 1.66 mm at 316 to 524 MPa. A design's was the root's own
/// section the floor's whole length.
pub struct FloorLongitudinal {
    /// the hat's crown, its depth and its flanges (m)
    pub wide: f64,
    pub deep: f64,
    pub flange: f64,
    pub gauge: f64,
    pub grade: Grade,
}

impl Default for FloorLongitudinal {
    fn default() -> Self {
        FloorLongitudinal { wide: 0.045, deep: 0.034, flange: 0.0135, gauge: 1.6e-3, grade: Grade::Dp600 }
    }
}

impl PartDef for FloorLongitudinal {
    fn slot(&self) -> &'static str {
        "floor_cross_member"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let (name, root) = ("floor_longitudinal_l", "rail_root_floor_l");
        let old = ctx.sheet(name).ok_or("the design has no `floor_longitudinal_l` to follow")?;
        let (lo, hi) = old.bbox();
        // the front seat's cross member: where the root ends
        let cut = ctx.base.iter().filter(|s| s.name.starts_with("seat_crossmember")).map(|s| 0.5 * (s.bbox().0.z + s.bbox().1.z)).fold(f64::MIN, f64::max);
        if !(cut > lo.z + 0.2 && cut < hi.z - 0.2) {
            return Err("no seat cross member along the floor's member to end the rail's root on".into());
        }
        let ahead = part_of(old, |c| c.z >= cut);
        let (x, yf, z1) = (0.5 * (lo.x + hi.x), ctx.layout.y_floor, floor_rear(ctx).max(lo.z));
        let path = line(DVec3::new(x, yf, cut), DVec3::new(x, yf, z1), 0.15);
        let sheets = vec![Sheet { name: root.into(), v: ahead.0, t: ahead.1, rides: 0.0, ..old.clone() }, Sheet::steel(name, self.grade, self.gauge, shape::hat_section(&path, DVec3::X, self.wide, self.deep, self.flange))];
        let mut out = PartOut { sheets, replaces: vec![name.into()], ..PartOut::default() };
        let half = DVec3::X * (0.5 * self.wide + self.flange);
        out.joins.push(Join::seam(root, "floor_pan", &[DVec3::new(x, yf, hi.z), DVec3::new(x, yf, cut)], PITCH));
        out.joins.push(Join::seam(name, "floor_pan", &path, PITCH));
        out.joins.push(Join::seam(name, root, &[path[0] - half, path[0] + half], 0.5 * PITCH));
        if ctx.sheet("rail_root_l").is_some() {
            out.joins.push(Join::seam(root, "rail_root_l", &[DVec3::new(lo.x, lo.y, hi.z), DVec3::new(hi.x, lo.y, hi.z), DVec3::new(hi.x, hi.y, hi.z), DVec3::new(lo.x, hi.y, hi.z)], 0.5 * PITCH));
        }
        if ctx.sheet("heel_kick").is_some() {
            out.joins.push(Join::seam(name, "heel_kick", &[path[path.len() - 1] - half, path[path.len() - 1] + half], 0.5 * PITCH));
        }
        out.hard_points.push(HardPoint { name: "floor_longitudinal_front_l".into(), sheet: name.into(), pos: path[0] });
        Ok(out.both_sides())
    }
}
