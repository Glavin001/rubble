//! Square tubes struck across by a post, as a sill or a pillar is from the side: held by their
//! ends, or lying against a block that is narrower than they are.

use crate::press::Metal;
use crate::shapes;
use engine_crash::{Material, Model, Sim};
use glam::DVec3;

/// Radius of the post (m): half of FMVSS 214's ten inches.
const POST: f64 = 0.127;

#[derive(Clone, Debug)]
pub struct Squash {
    pub steel: Material,
    pub side: f64,
    pub thick: f64,
    pub length: f64,
    pub metal: Metal,
    /// How wide the block behind it is (m), or none and it is held by its ends.
    pub block: Option<f64>,
    pub speed: f64,
    /// How far the post goes in (m).
    pub stroke: f64,
    /// Steps a second. A mesh that shows its folds takes the longest that carries the metal's
    /// true stiffness.
    pub rate: f64,
}

pub struct Squashed {
    /// Mean force over each centimetre (N).
    pub force: Vec<f64>,
    /// The post's work (J), and as shares of it what bent metal and what the books miss.
    pub work: f64,
    pub bent: f64,
    pub gap: f64,
}

impl Squash {
    /// 405/560 MPa steel, as sills are, without rate effects.
    pub fn new(side: f64, thick: f64, metal: Metal, block: bool) -> Self {
        let mut steel = Material::steel("tube", 405e6, 560e6);
        steel.flow.rate = 0.0;
        Squash {
            steel,
            side,
            thick,
            length: if block { 0.6 } else { 1.2 },
            metal,
            block: block.then_some(2.0 / 3.0 * side),
            speed: 5.0,
            stroke: if block { 0.8 * side } else { 0.15 },
            rate: 16e3,
        }
    }
    pub fn press(&self) -> Squashed {
        let (c, t, len) = (self.side, self.thick, self.length);
        let mut m = Model::default();
        let mat = m.material(self.steel.clone());
        let part = m.part("tube");
        let held = self.block.is_none();
        if let Metal::Sheet { cells: n, resolved } = self.metal {
            m.resolved = resolved;
            let nz = (len / c * n as f64).round() as usize;
            let ids = m.square_tube([0.0; 3], c, len, n, nz, t, mat, part);
            m.wave(&ids, [0.0; 3], c, 0.3 * t);
            if held {
                let ends = ids[..4 * n].iter().chain(&ids[4 * n * nz..]);
                m.fixed.extend(ends);
            }
        } else {
            let ends = self.metal.member(&mut m, [c, t, len], mat, part);
            let ends = ends.expect("a member").0;
            for b in ends.into_iter().flatten().filter(|_| held) {
                m.bodies[b as usize].fixed = true;
            }
        }
        let gap = 1.5 * t + 5e-4;
        let at = DVec3::new(0.5 * c + gap + POST, -0.5, 0.5 * len);
        shapes::post(&mut m, "post", at, POST, &[1.0]);
        m.bodies.last_mut().expect("a post").velocity = [-self.speed, 0.0, 0.0];
        if let Some(wide) = self.block {
            let at = [-0.5 * c - gap - 0.05, 0.0, 0.5 * len];
            shapes::slab(&mut m, "block", at, [0.1, 0.3, wide]);
        }
        let mut s = Sim::new(&m);
        let dt = if m.resolved {
            0.9 * s.stable_step()
        } else {
            1.0 / self.rate
        };
        let (mut force, mut work, mut since) = (Vec::new(), 0.0, 0.0);
        while s.time * self.speed < self.stroke {
            s.step(dt);
            if s.time * self.speed >= 0.01 * (force.len() + 1) as f64 {
                let done = s.ledger.outside;
                force.push((done - work) / (self.speed * (s.time - since)));
                (work, since) = (done, s.time);
            }
        }
        let l = s.ledger;
        Squashed {
            force,
            work: l.outside,
            bent: l.plastic / l.outside,
            gap: l.gap() / l.outside,
        }
    }
}
