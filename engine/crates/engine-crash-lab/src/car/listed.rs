//! A car from a list of parts in a file, for one that the Kit does not have: what each part is
//! made of and how thick, a sheet's triangles or a member's path and outline, what holds it to
//! which others, and where. Like the Kit's cars it is then cut to cells, so the solver takes both
//! in the same way.
//!
//! Metres and kilograms, x to its left, y up from the road, z ahead of the front axle: the lab
//! seats people and places what strikes a car by those.

use super::net::{Mesh, Seek};
use super::parts::{Join, Load, Part, Parts, Shape};
use super::rod::{Rod, Run};
use engine_vehiclegen::kit::asm::{Axle, Role, Swept};
use engine_vehiclegen::kit::{join::JoinKind, prim, Material};
use glam::DVec3;
use serde::Deserialize;
use std::collections::BTreeMap;

/// Steel's and aluminium's own numbers: density (kg/m³) and stiffness (Pa).
const STEEL: [f64; 2] = [7850.0, 210e9];
const ALUMINIUM: [f64; 2] = [2700.0, 70e9];

/// How close what holds two parts at a place has to be to both (m): a weld or glue, which hold
/// sheets that touch, and a bolt, hinge or latch, which may have a small bracket or an arm. What
/// bridges more is a part itself, with a weight and a strength.
const REACH: [f64; 2] = [0.08, 0.25];

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Made {
    /// By the stress it yields at (Pa).
    Steel(f64),
    Aluminium(f64),
    Glass,
    Plastic,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum On {
    Body,
    Closure,
    Bolted,
}

/// What it is to the solver.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Is {
    /// A sheet that folds.
    Sheet(Triangles),
    /// Something with a weight that does not bend: a box from one corner to the other.
    Block([[f64; 3]; 2]),
    /// Sheet metal too small to fold.
    Bracket(Triangles),
    Member(Path),
}

#[derive(Debug, Deserialize)]
struct Triangles {
    x: Vec<[f64; 3]>,
    t: Vec<[u32; 3]>,
}

/// A section all along a path: its outline (m) about the path, first toward `side` as far as the
/// path allows and then square to that.
#[derive(Debug, Deserialize)]
struct Path {
    path: Vec<[f64; 3]>,
    side: [f64; 3],
    outline: Vec<[f64; 2]>,
    closed: bool,
}

#[derive(Debug, Deserialize)]
struct One {
    name: String,
    on: On,
    made: Made,
    /// How thick its sheet is (m).
    #[serde(default)]
    gauge: f64,
    is: Is,
    /// All that it weighs (kg). What its sheet weighs less is spread on it. Left out, it weighs
    /// what its sheet does.
    mass: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum How {
    Weld,
    Hinge,
    Latch,
    Bolt,
    Bond,
}

#[derive(Debug, Deserialize)]
struct Held {
    parts: [String; 2],
    how: How,
    at: Vec<[f64; 3]>,
}

/// Something that is only weight, and which parts carry it, at which places.
#[derive(Debug, Deserialize)]
struct Ride {
    at: [f64; 3],
    mass: f64,
    on: Vec<(String, [f64; 3])>,
}

#[derive(Debug, Deserialize)]
struct Wheels {
    z: f64,
    /// Between the middles of its tyres, their size over all and across (m).
    track: f64,
    radius: f64,
    wide: f64,
    /// One wheel, and one hub with its brake (kg).
    wheel: f64,
    hub: f64,
}

#[derive(Debug, Deserialize)]
struct List {
    parts: Vec<One>,
    joins: Vec<Held>,
    #[serde(default)]
    rides: Vec<Ride>,
    /// The front one first.
    axles: Vec<Wheels>,
}

fn metal([density, e_pa]: [f64; 2], yield_pa: f64) -> Material {
    Material::Metal {
        density,
        e_pa,
        yield_pa,
        flow_pa: yield_pa,
    }
}

fn block([a, b]: [[f64; 3]; 2]) -> Mesh {
    let (a, b) = (DVec3::from(a), DVec3::from(b));
    let corner =
        |k: usize| DVec3::from([0, 1, 2].map(|c| if k >> c & 1 == 0 { a[c] } else { b[c] }));
    let sides = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ];
    let two = |s: [u32; 4]| [[s[0], s[1], s[2]], [s[0], s[2], s[3]]];
    Mesh {
        x: (0..8).map(corner).collect(),
        t: sides.into_iter().flat_map(two).collect(),
    }
}

impl One {
    fn part(self) -> Result<Part, String> {
        let material = match self.made {
            Made::Steel(y) => metal(STEEL, y),
            Made::Aluminium(y) => metal(ALUMINIUM, y),
            Made::Glass => Material::Glass,
            Made::Plastic => Material::Plastic,
        };
        let mesh = |t: Triangles| Mesh {
            x: t.x.into_iter().map(DVec3::from).collect(),
            t: t.t,
        };
        let (shape, mesh) = match self.is {
            Is::Sheet(t) => (Shape::Sheet, mesh(t)),
            Is::Bracket(t) => (Shape::Stub, mesh(t)),
            Is::Block(ends) => (Shape::Block, block(ends)),
            Is::Member(p) => {
                let path: Vec<DVec3> = p.path.into_iter().map(DVec3::from).collect();
                let stations = prim::stations(&path, p.side.into(), |_, _| p.outline.clone());
                let swept = prim::sweep(&stations, p.closed);
                let (x, t) = swept.map_err(|e| format!("{}: {e}", self.name))?;
                let run = Run {
                    to: 0.0,
                    gauge: self.gauge,
                    sheets: 1.0,
                };
                let swept = Swept {
                    stations,
                    closed: p.closed,
                    sheets: 1.0,
                };
                let mut rod = Rod::new(&swept, run);
                rod.bends = path.iter().map(|&p| rod.nearest(p)).collect();
                (Shape::Rod(rod), Mesh { x, t })
            }
        };
        let own = mesh.area() * self.gauge * material.density();
        let is_block = matches!(shape, Shape::Block);
        let mass = self.mass.unwrap_or(own);
        if !(mass > 0.0 && (is_block || self.gauge > 0.0 && mesh.area() > 0.0)) {
            return Err(format!("{} has no metal or no weight", self.name));
        }
        Ok(Part {
            name: self.name,
            role: match self.on {
                _ if is_block => Role::Block,
                On::Body => Role::Body,
                On::Closure => Role::Closure,
                On::Bolted => Role::Bolted,
            },
            shape,
            material,
            gauge: self.gauge,
            held: self.gauge,
            thin: None,
            deep: None,
            mesh,
            mass: if is_block { mass } else { own },
            even: if is_block { 0.0 } else { mass - own },
            at: Vec::new(),
        })
    }
}

/// Reads the list. A name that it does not have, or has twice, is an error, and so is a joint in
/// the air beside its parts, or a front axle that is not where `z` counts from.
pub fn parts(json: &[u8]) -> Result<Parts, String> {
    let list: List = serde_json::from_slice(json).map_err(|e| e.to_string())?;
    let parts = list.parts.into_iter().map(One::part);
    let parts: Vec<Part> = parts.collect::<Result<_, _>>()?;
    let mut of = BTreeMap::new();
    for (k, p) in parts.iter().enumerate() {
        if of.insert(p.name.clone(), k).is_some() {
            return Err(format!("there are two of {}", p.name));
        }
    }
    let find = |n: &str| of.get(n).copied().ok_or_else(|| format!("no part is {n}"));
    let near: Vec<Seek> = parts.iter().map(|p| Seek::new(&p.mesh)).collect();
    let mut joins = Vec::new();
    for j in &list.joins {
        let two = [find(&j.parts[0])?, find(&j.parts[1])?];
        let touch = matches!(j.how, How::Weld | How::Bond);
        let reach = REACH[usize::from(!touch)];
        for (k, &p) in two.iter().flat_map(|&k| j.at.iter().map(move |p| (k, p))) {
            let far = near[k].near(p.into()).1;
            if far > reach {
                let [a, b] = &j.parts;
                let (name, cm) = (&parts[k].name, 100.0 * far);
                return Err(format!(
                    "{a} and {b} are joined at {p:?}, {cm:.0} cm from {name}"
                ));
            }
        }
        joins.push(Join {
            parts: two,
            kind: match j.how {
                How::Weld => JoinKind::Weld,
                How::Hinge => JoinKind::Hinge,
                How::Latch => JoinKind::Latch,
                How::Bolt => JoinKind::Bolt,
                How::Bond => JoinKind::Bond,
            },
            points: j.at.iter().map(|&p| p.into()).collect(),
            one: false,
        });
    }
    let mut loads = Vec::new();
    for r in &list.rides {
        let on = r.on.iter().map(|(n, p)| Ok((find(n)?, DVec3::from(*p))));
        loads.push(Load {
            at: r.at.into(),
            mass: r.mass,
            on: on.collect::<Result<_, String>>()?,
        });
    }
    let axles = list.axles.iter().map(|w| Axle {
        z: w.z,
        track: w.track,
        wheel_y: w.radius,
        tyre_r: w.radius,
        tyre_w: w.wide,
        wheel_kg: w.wheel,
        hub_kg: w.hub,
    });
    let axles: Vec<Axle> = axles.collect();
    if axles.len() != 2 {
        return Err("a car has two axles".into());
    }
    if axles[0].z.abs() > 1e-3 || axles[1].z >= 0.0 {
        let z = [axles[0].z, axles[1].z];
        return Err(format!(
            "its axles are at {z:?}: count from the front one, z ahead"
        ));
    }
    Ok(Parts {
        parts,
        joins,
        loads,
        axles,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWO: &str = r#"{"parts": [
        {"name": "tube", "on": "body", "made": {"steel": 350e6}, "gauge": 0.002, "is": {"member":
            {"path": [[0,0,0],[0,0,1]], "side": [0,1,0], "outline": [[0.02,-0.02],[0.02,0.02],[-0.02,0.02],[-0.02,-0.02]], "closed": true}}},
        {"name": "lump_battery", "on": "bolted", "made": "plastic", "mass": 9.0, "is": {"block": [[0,0,0],[0.2,0.2,0.3]]}},
        {"name": "sheet", "on": "body", "made": {"aluminium": 1e8}, "gauge": 0.001, "mass": 3.0, "is": {"sheet":
            {"x": [[0,0,0],[1,0,0],[1,0,1],[0,0,1]], "t": [[0,1,2],[0,2,3]]}}}],
        "joins": [{"parts": ["tube", "WHICH"], "how": "bolt", "at": [[0,0.02,0.5]]}],
        "axles": [{"z":0.0,"track":1.5,"radius":0.3,"wide":0.2,"wheel":19,"hub":17},{"z":-2.0,"track":1.5,"radius":0.3,"wide":0.2,"wheel":19,"hub":17}]}"#;

    /// Each part weighs what its metal does, or what it is said to with the rest spread on it, and
    /// a joint to something that is not there is no car.
    #[test]
    fn a_list_becomes_parts() {
        let p = parts(TWO.replace("WHICH", "lump_battery").as_bytes()).unwrap();
        assert!((p.parts[0].mass - 0.16 * 0.002 * 7850.0).abs() < 1e-9);
        assert_eq!((p.parts[1].mass, p.parts[1].even), (9.0, 0.0));
        assert!((p.parts[2].mass - 2.7).abs() < 1e-9 && (p.parts[2].even - 0.3).abs() < 1e-9);
        assert_eq!(p.joins[0].parts, [0, 1]);
        let none = parts(TWO.as_bytes()).err().unwrap();
        assert_eq!(none, "no part is WHICH");
    }

    /// A weld across the air, and a car counted from its middle, are said to be so.
    #[test]
    fn what_cannot_be_is_refused() {
        let list = TWO.replace("WHICH", "lump_battery");
        let weld = list.replace("bolt\"", "weld\"");
        let far = weld.replace("[[0,0.02,0.5]]", "[[0,0.12,0.5]]");
        let said = parts(far.as_bytes()).err().unwrap();
        assert!(said.ends_with("10 cm from tube"), "{said}");
        let said = parts(list.replace(r#""z":0.0"#, r#""z":1.0"#).as_bytes());
        assert!(said.err().unwrap().contains("count from the front one"));
    }
}
