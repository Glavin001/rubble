//! A tube that the Kit does not have as one.

use super::net::Mesh;
use super::parts::{Part, Shape};
use super::rod::{Rod, Run};
use engine_vehiclegen::kit::{
    asm::{Role, Swept},
    prim, Material,
};
use engine_vehiclegen::structure::Grade;
use glam::DVec3;

pub struct Tube {
    /// Up and across, and its wall (m).
    pub high: f64,
    pub wide: f64,
    pub gauge: f64,
    pub grade: Grade,
}

impl Tube {
    /// The part it makes along a path, with a mass of its own (kg).
    pub fn along(&self, name: &str, path: &[DVec3], mass: f64) -> Part {
        let run = Run {
            to: 0.0,
            gauge: self.gauge,
            sheets: 1.0,
        };
        let ring = |_, _| prim::rect(self.high, self.wide);
        let stations = prim::stations(path, DVec3::Y, ring);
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
            material: Material::Steel(self.grade),
            gauge: self.gauge,
            held: self.gauge,
            thin: None,
            deep: None,
            mesh: Mesh {
                x: mesh.0,
                t: mesh.1,
            },
            mass,
            even: 0.0,
            at: Vec::new(),
        }
    }
}
