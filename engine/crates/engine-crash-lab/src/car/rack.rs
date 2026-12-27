//! The steering as what it is: a rack across the car on the front subframe, and a column that hangs
//! on the dash.
//!
//! The Kit gives both as one solid, 1.4 m across and 14 cm thick, bolted to the subframe and to the
//! dash. That is thicker than the real one because the older solver takes no block under 14 cm, and as
//! long because the rods to the wheels are in it. In a crash it filled the gap between the engine and
//! the firewall, and held the dash off the subframe like a strut. Solved finely, the car then stopped at a
//! wall at 56 km/h with 72 g, where real ones have 40 to 47.
//!
//! The numbers are those of [a rack that is sold for a
//! car](https://www.nws-rackbar.com/steering-rack-rebuild-kits/steering-rack-bar/steering-rack-bar-for-vw.html):
//! a bar 24 mm thick and 625 mm long with a 39 mm piston on it, in a housing with walls of about 3 mm.
//! Not drawn: the rods from its ends to the wheels, which [`super::mounts`] holds straight, and the
//! column, whose shaft has joints and slides together. What it weighs rides where it is bolted.

use super::parts::{Load, Parts};
use super::tube::Tube;
use engine_vehiclegen::structure::Grade;
use glam::DVec3;

const NAME: &str = "lump_steering";
const LONG: f64 = 0.625;
/// The bar bends at about 1.4 kN m and its housing of cast aluminium at 0.8. So does this tube, at 1.9.
const TUBE: Tube = Tube {
    high: 0.045,
    wide: 0.045,
    gauge: 3e-3,
    grade: Grade::Bh,
};
/// What of its mass the rack is: 10.2 kg, and the column with its wheel and bracket 8.7, in the car that
/// the Kit was measured from (`docs/handoff/vehicle-kit.md`).
const RACK: f64 = 10.2 / (10.2 + 8.7);

/// Puts the rack in the block's place, and the column's weight on the dash.
pub fn open(of: &mut Parts) {
    let Some(k) = of.parts.iter().position(|p| p.name == NAME) else {
        return;
    };
    // Its brackets on the subframe are named after it.
    let dash = |p: usize| p != k && !of.parts[p].name.starts_with(NAME);
    let mut on: Vec<(usize, DVec3)> = Vec::new();
    of.joins.retain(|j| {
        let [a, b] = j.parts;
        let other = if a == k { b } else { a };
        let hangs = j.parts.contains(&k) && dash(other);
        if hangs {
            on.extend(j.points.iter().map(|&p| (other, p)));
        }
        !hangs
    });
    let block = &mut of.parts[k];
    let x = || block.mesh.x.iter();
    let lo = x().fold(DVec3::MAX, |a, &b| a.min(b));
    let hi = x().fold(DVec3::MIN, |a, &b| a.max(b));
    let (middle, half) = (0.5 * (lo + hi), DVec3::X * 0.5 * LONG);
    let share = if on.is_empty() { 1.0 } else { RACK };
    let mut rack = TUBE.along(NAME, &[middle - half, middle + half], share * block.mass);
    (rack.even, rack.at) = (block.even, std::mem::take(&mut block.at));
    let rest = block.mass - rack.mass;
    *block = rack;
    if !on.is_empty() {
        of.loads.push(Load {
            at: on.iter().map(|o| o.1).sum::<DVec3>() / on.len() as f64,
            mass: rest,
            on,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::super::net::Mesh;
    use super::super::parts::{Join, Part, Shape};
    use super::*;
    use engine_vehiclegen::kit::{asm::Role, join::JoinKind, prim, Material};

    fn part(name: &str, half: DVec3, mass: f64) -> Part {
        let (x, t) = prim::cuboid(-half, half);
        Part {
            role: Role::Block,
            name: name.into(),
            shape: Shape::Block,
            material: Material::Steel(Grade::Mild),
            gauge: 1e-3,
            held: 1e-3,
            thin: None,
            deep: None,
            mesh: Mesh { x, t },
            mass,
            even: 0.0,
            at: Vec::new(),
        }
    }

    /// The solid becomes a rack as big as real ones, still bolted to its bracket and to nothing on
    /// the dash, and the dash carries the rest of its weight.
    #[test]
    fn the_column_hangs_on_the_dash_and_the_rack_on_the_subframe() {
        let parts = [
            ("dash_beam", 5.0),
            (NAME, 18.9),
            ("lump_steering_mount0", 0.1),
        ];
        let parts = parts.map(|(n, kg)| part(n, DVec3::new(0.7, 0.07, 0.07), kg));
        let bolt = |other: usize, p: DVec3| Join {
            parts: [1, other],
            kind: JoinKind::Bolt,
            points: vec![p],
            one: false,
        };
        let (up, down) = (DVec3::new(0.3, 0.8, -0.5), DVec3::new(0.2, 0.0, 0.0));
        let mut of = Parts {
            parts: parts.into(),
            joins: vec![bolt(0, up), bolt(2, down)],
            loads: Vec::new(),
            axles: Vec::new(),
        };
        open(&mut of);
        let x = &of.parts[1].mesh.x;
        let far = x.iter().fold(DVec3::ZERO, |m, p| m.max(p.abs()));
        let size = DVec3::new(0.5 * LONG, 0.5 * TUBE.high, 0.5 * TUBE.wide);
        assert!(far.distance(size) < 1e-9, "{far}");
        assert_eq!(of.joins.len(), 1);
        assert_eq!(of.joins[0].parts, [1, 2]);
        let load = &of.loads[0];
        assert_eq!((load.at, &load.on[..]), (up, &[(0, up)][..]));
        assert!((of.parts[1].mass - 10.2).abs() < 1e-9 && (load.mass - 8.7).abs() < 1e-9);
    }
}
