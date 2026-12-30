//! The upper rail as the references have it: outboard, over the wheel, swept down to the
//! front rail (`docs/vehicle-part-table.md`, "Front structure": `upper_rail`).

use super::super::shape;
use super::super::{Ctx, HardPoint, Join, PartDef, PartOut, Sheet};
use super::PITCH;
use crate::structure::Grade;
use glam::DVec3;

/// An upper rail swept down to the front rail (a "shotgun"): the hinge pillar's forward
/// continuation at the belt. It leaves the pillar on the pillar's own centre line across the
/// car, runs forward over the wheel along the strut tower's outer edge under the hood's
/// line, and ahead of the tower turns down and inward to stand on the front rail. All four
/// references' upper rails are so: their outer faces 0.88 to 0.91 of the half width out
/// (the hinge pillars' line), their lowest point 0.30 to 0.44 of the roof height up (the
/// front rail's top), their front ends 0.13 to 0.22 of the wheelbase ahead of the axle.
/// A design's upper rail ran inboard of that line to the radiator support's tie bar, 0.47 of
/// the roof height up at its lowest.
///
/// It is a channel, not a box: a crown and two walls with a flange each, open downward,
/// closed by what it stands on (the tower's top, the wheel house). The references': 3.3 to
/// 6.0 kg a pair, 1.14 to 1.50 mm at 262 to 370 MPa, 0.02 to 0.11 m wide and 0.07 to 0.16 m
/// deep, 0.13 to 0.45 m of wall with 1.7 to 5.6 cm² of steel.
#[derive(Clone, Copy)]
pub struct Shotgun {
    /// the crown across the car, the walls' depth, a flange's width (m)
    pub wide: f64,
    pub deep: f64,
    pub flange: f64,
    /// where it turns down and where it lands on the front rail, as shares of the wheelbase
    /// ahead of the front axle
    pub turn: f64,
    pub land: f64,
    pub gauge: f64,
    pub grade: Grade,
}

impl Default for Shotgun {
    fn default() -> Self {
        Shotgun { wide: 0.07, deep: 0.07, flange: 0.012, turn: 0.12, land: 0.15, gauge: 1.3e-3, grade: Grade::Hsla }
    }
}

impl Shotgun {
    /// Its centre line across the car: the hinge pillar's.
    fn x(ctx: &Ctx) -> Option<f64> {
        ctx.sheet("hinge_pillar_l").map(Sheet::bbox).map(|(lo, hi)| 0.5 * (lo.x + hi.x))
    }
    /// Its inner flange's edge (m from the car's centre line): where the tower's top and the
    /// cowl's tray meet it.
    pub fn inner(&self, ctx: &Ctx) -> Option<f64> {
        Some(Self::x(ctx)? - 0.5 * self.wide - self.flange)
    }
    /// The line its flanges lie on, rear to front: level part, then down to the rail. The
    /// second value is the index of the turn.
    fn line(&self, ctx: &Ctx) -> Result<(Vec<DVec3>, usize), String> {
        let old = ctx.sheet("upper_rail_l").ok_or("the design has no `upper_rail_l` (the hood line's height is read from it)")?;
        let x = Self::x(ctx).ok_or("the design has no `hinge_pillar_l` to leave")?;
        let rail = ctx.sheet("front_rail_l").ok_or("the design has no `front_rail_l` to land on")?.bbox();
        let l = ctx.layout;
        let (z_turn, z_land) = (l.axle_f + self.turn * l.wheelbase(), l.axle_f + self.land * l.wheelbase());
        // the design's rail's top face (the hood's line less its gap), front to rear
        let top: Vec<(f64, f64)> = shape::spine(&old.v, 0.1).iter().map(|(lo, hi)| (lo.z, hi.y)).collect();
        let (z_rear, z_front) = (top.last().map_or(0.0, |p| p.0), top.first().map_or(0.0, |p| p.0));
        if top.len() < 3 || !(z_rear < z_turn && z_turn <= z_front && z_turn < z_land && z_land < rail.1.z) {
            return Err("the turn and the landing are not ahead of the hinge pillar and behind the front rail's tip".into());
        }
        let height = |z: f64| {
            let k = top.windows(2).position(|w| w[0].0 >= z && z >= w[1].0).unwrap_or(0);
            let s = (top[k].0 - z) / (top[k].0 - top[k + 1].0).max(1e-9);
            top[k].1 + (top[k + 1].1 - top[k].1) * s - self.deep
        };
        let mut path: Vec<DVec3> = top.iter().rev().filter(|p| p.0 < z_turn - 0.03).map(|p| DVec3::new(x, height(p.0), p.0)).collect();
        let turn = DVec3::new(x, height(z_turn), z_turn);
        path.push(turn);
        let at = path.len() - 1;
        // down to the front rail's top, on its outer wall
        let foot = DVec3::new(rail.1.x, rail.1.y, z_land);
        let n = ((foot - turn).length() / 0.1).ceil().max(2.0) as usize;
        path.extend((1..=n).map(|k| turn.lerp(foot, k as f64 / n as f64)));
        Ok((path, at))
    }
}

impl PartDef for Shotgun {
    fn slot(&self) -> &'static str {
        "upper_rail"
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let name = "upper_rail_l";
        let (path, turn) = self.line(ctx)?;
        let (rear, foot) = (path[0], *path.last().unwrap());
        let mut out = PartOut { sheets: vec![Sheet::steel(name, self.grade, self.gauge, shape::hat_section(&path, DVec3::X, self.wide, self.deep, self.flange))], replaces: vec![name.into()], ..PartOut::default() };
        let across = |p: DVec3| [p - DVec3::X * 0.5 * self.wide, p + DVec3::X * 0.5 * self.wide];
        let mut hard = vec![("rear", rear), ("turn", path[turn]), ("foot", foot)];
        if ctx.sheet("hinge_pillar_l").is_some() {
            let up = DVec3::Y * self.deep;
            let [a, b] = across(rear);
            out.joins.push(Join::seam(name, "hinge_pillar_l", &[a, a + up, b + up, b], PITCH));
        }
        if let Some((z0, z1)) = super::super::tower::StrutTower::default().span(ctx) {
            // its inner flange on the tower's top, along the tower
            let on: Vec<DVec3> = path[..=turn].iter().filter(|p| p.z >= z0 && p.z <= z1).map(|p| *p - DVec3::X * 0.5 * (self.wide + self.flange)).collect();
            if on.len() >= 2 {
                out.joins.push(Join::seam(name, "strut_tower_l", &on, PITCH));
            }
            if let Some(seat) = path[..=turn].iter().min_by(|a, b| (a.z - 0.5 * (z0 + z1)).abs().total_cmp(&(b.z - 0.5 * (z0 + z1)).abs())) {
                hard.push(("tower", *seat));
            }
        }
        out.joins.push(Join::seam(name, "front_rail_l", &across(foot), 0.5 * PITCH));
        for (tag, pos) in hard {
            out.hard_points.push(HardPoint { name: format!("upper_rail_{tag}_l"), sheet: name.into(), pos });
        }
        Ok(out.both_sides())
    }
}
