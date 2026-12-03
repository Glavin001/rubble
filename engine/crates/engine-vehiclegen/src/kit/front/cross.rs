//! The front structure's parts across the car: the radiator support and the firewall
//! (`docs/vehicle-part-table.md`, "Front structure").

use super::super::shape;
use super::super::{Ctx, Join, PartDef, PartOut, Sheet};
use super::{FrontRail, PITCH};
use crate::structure::Grade;
use glam::DVec3;

/// The radiator support: a frame across the car at the front rails' tips. Its lower cross
/// member is the heavy one: a flat box hung under the rails on a short drop each side,
/// reaching forward under the bumper beam, at the front subframe's height (the references'
/// lowest point 0.21 to 0.24 m above the ground, 0.12 to 0.16 of the roof height; a
/// design's lower member sat just under its rails at 0.34 m). Above the rails an upright
/// each side carries the tie bar under the hood's front edge. The frame is as wide as the
/// rails stand (the references' 0.53 to 0.65 of the half width; a design's tie bar ran on
/// to 0.70 to meet upper rails that the references' do not send there).
///
/// The references': 2.4 to 7.7 kg, 0.99 to 1.64 mm at 248 to 300 MPa, from 0.17 to 0.22 of
/// the wheelbase ahead of the axle to 0.23 to 0.31; a member's section 0.07 to 0.33 m along
/// the car and 0.02 to 0.13 m high.
pub struct RadiatorSupport {
    /// the rails it hangs on (their depth under the design's top face)
    pub rail: FrontRail,
    /// the lower cross member's underside above the ground (m)
    pub low: f64,
    /// the lower cross member's section: along the car and high (m)
    pub lower_long: f64,
    pub lower_deep: f64,
    pub gauge: f64,
    pub grade: Grade,
}

impl Default for RadiatorSupport {
    fn default() -> Self {
        RadiatorSupport { rail: FrontRail::default(), low: 0.22, lower_long: 0.15, lower_deep: 0.05, gauge: 1.3e-3, grade: Grade::Hsla }
    }
}

impl PartDef for RadiatorSupport {
    fn slot(&self) -> &'static str {
        "radiator_support"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let get = |n: &str| ctx.sheet(n).ok_or_else(|| format!("the design has no `{n}`"));
        let (upright, tie, rail) = (get("rad_support_upright_l")?, get("rad_support_upper")?.bbox(), get("front_rail_l")?.bbox());
        let (ulo, uhi) = upright.bbox();
        let steel = |name: &str, mesh| Sheet::steel(name, self.grade, self.gauge, mesh);
        let p = |x: f64, y: f64, z: f64| DVec3::new(x, y, z);
        // each side: the design's upright on the rail's top, and the drop under the rail
        let mut side = PartOut { sheets: vec![steel("rad_support_upright_l", (upright.v.clone(), upright.t.clone()))], ..PartOut::default() };
        let x = 0.5 * (rail.0.x + rail.1.x);
        let (y_rail, y_low) = (rail.1.y - self.rail.deep, self.low + self.lower_deep);
        let z = ulo.z + 0.5 * (uhi.z - ulo.z);
        let foot = [p(ulo.x, ulo.y, z), p(uhi.x, ulo.y, z)];
        side.joins.push(Join::seam("rad_support_upright_l", "front_rail_l", &foot, 0.5 * PITCH));
        side.joins.push(Join::seam("rad_support_upright_l", "rad_support_upper", &[p(ulo.x, uhi.y, z), p(uhi.x, uhi.y, z)], 0.5 * PITCH));
        let across = [p(x - 0.5 * self.rail.wide, y_low, z), p(x + 0.5 * self.rail.wide, y_low, z)];
        if y_rail > y_low + 0.02 {
            let drop = "rad_support_drop_l";
            side.sheets.push(steel(drop, shape::box_section(&[p(x, y_low, z), p(x, y_rail, z)], DVec3::X, self.rail.wide, uhi.z - ulo.z)));
            side.joins.push(Join::seam(drop, "front_rail_l", &across.map(|q| p(q.x, y_rail, q.z)), 0.5 * PITCH));
            side.joins.push(Join::seam(drop, "rad_support_lower", &across, 0.5 * PITCH));
        } else if y_rail >= y_low {
            side.joins.push(Join::seam("rad_support_lower", "front_rail_l", &across, 0.5 * PITCH));
        } else {
            return Err(format!("the lower cross member's top ({y_low:.2} m) is above the rails' underside ({y_rail:.2} m)"));
        }
        let mut out = side.both_sides();
        // the tie bar between the uprights at the design's section and height; the lower cross
        // member between the rails' outer walls, its rear face at the uprights' and forward
        let bar = |x: f64, y: f64, z: f64, long: f64, deep: f64| shape::box_section(&[p(-x, y, z), p(0.0, y, z), p(x, y, z)], DVec3::Z, long, deep);
        out.sheets.push(steel("rad_support_upper", bar(uhi.x, 0.5 * (tie.0.y + tie.1.y), 0.5 * (tie.0.z + tie.1.z), tie.1.z - tie.0.z, tie.1.y - tie.0.y)));
        out.sheets.push(steel("rad_support_lower", bar(rail.1.x, self.low + 0.5 * self.lower_deep, ulo.z + 0.5 * self.lower_long, self.lower_long, self.lower_deep)));
        out.replaces.push("rad_support_*".into());
        Ok(out)
    }
}

/// The firewall (the dash panel) with its upper part: the design's panel from the floor's
/// front edge up the toe board and the wall, and on up the front of the cowl's box to the
/// box's top. A dash panel's upper edge is the cowl's front wall (the references' firewalls
/// end 0.55 to 0.62 of the roof height up, at their cowls' tops; a design's stopped under
/// the box, 0.54 up, and the box had a front wall of its own). With [`super::Cowl::open_front`]
/// the cowl is the channel behind it. The references': 6.6 to 17.4 kg, 0.83 to 1.23 mm at
/// 231 to 301 MPa.
pub struct Firewall {
    pub gauge: f64,
    pub grade: Grade,
}

impl Default for Firewall {
    fn default() -> Self {
        Firewall { gauge: 1.0e-3, grade: Grade::Bh }
    }
}

impl PartDef for Firewall {
    fn slot(&self) -> &'static str {
        "firewall"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let name = "firewall";
        let old = ctx.sheet(name).ok_or("the design has no `firewall` to build on")?;
        let (lo, hi) = old.bbox();
        let cowl = ctx.sheet("cowl").ok_or("the design has no `cowl` for the firewall to end at")?.bbox();
        if cowl.1.y < hi.y + 0.02 || (cowl.1.z - hi.z).abs() > 0.02 {
            return Err("the cowl's box does not stand on the firewall's top edge".into());
        }
        let p = |x: f64, y: f64| DVec3::new(x, y, hi.z);
        let upper = shape::quad(p(lo.x, hi.y), p(hi.x, hi.y), p(hi.x, cowl.1.y), p(lo.x, cowl.1.y), 0.08);
        let mesh = shape::join((old.v.clone(), old.t.clone()), upper);
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, mesh)], replaces: vec![name.into()], ..PartOut::default() };
        for y in [hi.y, cowl.1.y] {
            out.joins.push(Join::seam(name, "cowl", &[p(lo.x, y), p(hi.x, y)], PITCH));
        }
        Ok(out)
    }
}
