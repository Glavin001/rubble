//! Puts a model on the scales: its mass, balance and resistance to turning.

use engine_crash::model::{Model, SKIN};
use glam::{DMat3, DVec3};

#[derive(Clone, Copy, Debug, Default)]
pub struct Weight {
    pub kg: f64,
    /// Its centre of mass.
    pub at: DVec3,
    /// About that, for turning about x, y and z (kg m²).
    pub inertia: DVec3,
}

pub fn weigh(m: &Model) -> Weight {
    let at = |i: u32| DVec3::from(m.points[i as usize]);
    // Small masses, and what bodies have of their own besides.
    let mut all: Vec<(DVec3, f64, DVec3)> = Vec::new();
    all.extend(m.lumps.iter().map(|&(i, kg)| (at(i), kg, DVec3::ZERO)));
    for t in m.tris.iter().filter(|t| t.material != SKIN) {
        let [a, b, c] = t.v.map(at);
        let area = 0.5 * (b - a).cross(c - a).length();
        let kg = area * t.thick * m.materials[t.material as usize].density / 3.0;
        all.extend([a + b, b + c, c + a].map(|p| (0.5 * p, kg, DVec3::ZERO)));
    }
    for l in &m.members {
        let [a, b] = l.at.map(DVec3::from);
        let walls = &m.sections[l.section as usize].walls;
        let area = |w: &engine_crash::model::Wall| {
            (w.from[0] - w.to[0]).hypot(w.from[1] - w.to[1]) * w.thick
        };
        let area: f64 = walls.iter().map(area).sum();
        let kg = area * a.distance(b) * m.materials[l.material as usize].density;
        // Two masses at the places that give a rod its own inertia.
        let (mid, half) = (0.5 * (a + b), 0.5 * (b - a) / 3f64.sqrt());
        all.extend([mid - half, mid + half].map(|p| (p, 0.5 * kg, DVec3::ZERO)));
    }
    for b in &m.bodies {
        let i = DVec3::new(b.inertia[0], b.inertia[1], b.inertia[2]);
        all.push((b.at.into(), b.mass, i));
    }
    let kg: f64 = all.iter().map(|a| a.1).sum();
    let mid = all.iter().map(|a| a.0 * a.1).sum::<DVec3>() / kg;
    let about = |&(p, kg, own): &(DVec3, f64, DVec3)| {
        let d = p - mid;
        let s = DMat3::from_diagonal(DVec3::splat(d.length_squared()));
        own + kg * (DVec3::new(s.x_axis.x, s.y_axis.y, s.z_axis.z) - d * d)
    };
    Weight {
        kg,
        at: mid,
        inertia: all.iter().map(about).sum(),
    }
}
