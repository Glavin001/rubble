//! A front subframe as what it is: a frame of welded tubes, not a solid.
//!
//! The Kit gives it as one block with its weight, its middle and its bolts. Struck by the wall as
//! a solid it pushed with 300 to 470 kN, where the load cells behind a real car's had 45 to 70,
//! and tore itself off its bolts, so that nothing pushed on it from behind later on.
//!
//! What the Kit does say fits the usual kind, which goes all round below the engine: its bolts, the
//! engine's brackets and the steering's lie on four straight lines. So it is a tube bent round
//! three sides, from one rear bolt to the other, and one across behind. How far ahead its nose is
//! follows from where the middle of its weight is. Steel cradles of cars this size weigh 15 to
//! 35 kg and are pressed from 1.8 to 3.1 mm of high-strength low-alloy steel (American Iron and
//! Steel Institute, Great Designs in Steel 2019); the tubes here come to about 14, and the arms,
//! brackets and bushes on them are the rest.

use super::net::Mesh;
use super::parts::{Join, Part, Parts, Shape};
use super::rod::{Rod, Run};
use engine_vehiclegen::kit::{
    asm::{Role, Swept},
    join::JoinKind,
    prim, Material,
};
use engine_vehiclegen::structure::Grade;
use glam::DVec3;

const NAME: &str = "lump_subframe_front";
/// Its tubes, across and up, and their walls (m).
const WIDE: f64 = 0.07;
const HIGH: f64 = 0.06;
const GAUGE: f64 = 2.3e-3;

/// Puts the frame in the block's place.
pub fn open(of: &mut Parts) {
    let Some(k) = of.parts.iter().position(|p| p.name == NAME) else {
        return;
    };
    let bolts = of.joins.iter().filter(|j| j.parts.contains(&k));
    let bolts = bolts.filter(|j| j.kind == JoinKind::Bolt);
    let bolts: Vec<DVec3> = bolts.flat_map(|j| j.points.iter().copied()).collect();
    let block = &of.parts[k];
    let x = || block.mesh.x.iter();
    let lo = x().fold(DVec3::MAX, |a, &b| a.min(b));
    let hi = x().fold(DVec3::MIN, |a, &b| a.max(b));
    let Some(path) = path(&bolts, 0.5 * (lo + hi), hi.z - 0.5 * WIDE) else {
        return;
    };
    let kg = block.mass;
    let across = [path[0], path[3]];
    // It ends at the inner walls of the other.
    let way = (across[1] - across[0]).normalize() * 0.5 * WIDE;
    let across = [across[0] + way, across[1] - way];
    let long = |p: &[DVec3]| p.windows(2).map(|w| w[0].distance(w[1])).sum::<f64>();
    let share = kg / (long(&path) + long(&across));
    let mut nose = tube(NAME, &path, share * long(&path));
    let old = &mut of.parts[k];
    (nose.even, nose.at) = (old.even, std::mem::take(&mut old.at));
    *old = nose;
    let tail = tube(&format!("{NAME}_tail"), &across, share * long(&across));
    of.parts.push(tail);
    of.joins.push(Join {
        parts: [k, of.parts.len() - 1],
        kind: JoinKind::Weld,
        points: across.to_vec(),
        one: false,
    });
}

/// From the one rear bolt round its nose to the other, with the middle of its weight and of the
/// tube across behind where it is to be, and its nose no further ahead than `most`.
fn path(bolts: &[DVec3], middle: DVec3, most: f64) -> Option<[DVec3; 4]> {
    let at = |side: f64, end: f64| {
        let is = |p: &&DVec3| p.x * side > 0.0 && (p.z - middle.z) * end > 0.0;
        bolts.iter().find(is).copied()
    };
    let [a, b, c, d] = [
        at(1.0, -1.0)?,
        at(1.0, 1.0)?,
        at(-1.0, 1.0)?,
        at(-1.0, -1.0)?,
    ];
    let round = |z: f64| [a, DVec3 { z, ..b }, DVec3 { z, ..c }, d];
    let mean = |z: f64| {
        let p = round(z);
        let side = |k: usize| (p[k], p[(k + 1) % 4]);
        let all = (0..4)
            .map(side)
            .map(|(a, b)| (a.distance(b), 0.5 * (a.z + b.z)));
        let (long, sum) = all.fold((0.0, 0.0), |s, (l, z)| (s.0 + l, s.1 + l * z));
        sum / long
    };
    let (mut near, mut far) = (0.5 * (b.z + c.z), most);
    for _ in 0..40 {
        let z = 0.5 * (near + far);
        if mean(z) < middle.z {
            near = z;
        } else {
            far = z;
        }
    }
    Some(round(near))
}

fn tube(name: &str, path: &[DVec3], mass: f64) -> Part {
    let run = Run {
        to: 0.0,
        gauge: GAUGE,
        sheets: 1.0,
    };
    let stations = prim::stations(path, DVec3::Y, |_, _| prim::rect(HIGH, WIDE));
    let mesh = prim::sweep(&stations, true).expect("a path has stations");
    let swept = Swept {
        stations,
        closed: true,
        sheets: 1.0,
    };
    let mut rod = Rod::new(&swept, run);
    rod.bends = path.iter().map(|&p| rod.nearest(p)).collect();
    Part {
        role: Role::Block,
        name: name.into(),
        shape: Shape::Rod(rod),
        material: Material::Steel(Grade::Hsla),
        gauge: GAUGE,
        held: GAUGE,
        mesh: Mesh {
            x: mesh.0,
            t: mesh.1,
        },
        mass,
        even: 0.0,
        at: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The nose goes where the weight's middle asks for it, and no further than there is room.
    #[test]
    fn its_middle_is_where_it_was() {
        let bolts = [(0.3, -0.4), (0.5, 0.4), (-0.5, 0.4), (-0.3, -0.4)];
        let bolts = bolts.map(|(x, z)| DVec3::new(x, 0.2, z));
        let middle = |p: &[DVec3; 4]| {
            let side = |k: usize| (p[k], p[(k + 1) % 4]);
            let one = |(a, b): (DVec3, DVec3)| (a.distance(b), 0.5 * (a.z + b.z) * a.distance(b));
            let all = (0..4).map(side).map(one);
            let (l, z) = all.fold((0.0, 0.0), |s, o| (s.0 + o.0, s.1 + o.1));
            z / l
        };
        let p = path(&bolts, DVec3::Z * 0.1, 0.8).unwrap();
        assert!((middle(&p) - 0.1).abs() < 1e-6 && p[1].z > 0.4 && p[1].z == p[2].z);
        assert_eq!((p[0], p[3]), (bolts[0], bolts[3]));
        let p = path(&bolts, DVec3::Z * 0.1, 0.45).unwrap();
        assert!((p[1].z - 0.45).abs() < 1e-6);
        assert!(path(&bolts[..3], DVec3::ZERO, 0.8).is_none());
    }
}
