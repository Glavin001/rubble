//! Square tubes in a press, as in the published crushing tests, and pairs of them pushed into
//! each other off-centre.

use crate::record::Recording;
use engine_crash::{Material, Model, Sim};

#[derive(Clone, Debug)]
pub struct Press {
    pub steel: Material,
    pub side: f64,
    pub thick: f64,
    /// Of each tube.
    pub length: f64,
    /// Cells to a side.
    pub cells: usize,
    /// Two tubes clamped by their far ends, a little off-centre, instead of one between plates.
    pub pair: bool,
    /// How far the walls start out of flat, in gauges: a third is well within a real tube's
    /// tolerance.
    pub waves: f64,
    pub speed: f64,
    /// Leave folds to the mesh ([`Model::resolved`]).
    pub resolved: bool,
}

pub struct Crushed {
    /// Mean and greatest force (N), over 60 % of the length: before the folds are packed.
    pub mean: f64,
    pub peak: f64,
    /// Shares of the press's work: bent metal, and what the books miss.
    pub bent: f64,
    pub gap: f64,
    pub tris: usize,
    pub film: Recording,
}

impl Press {
    /// A 50 × 1.5 mm steel tube of 300/400 MPa, without rate effects.
    pub fn small(cells: usize) -> Self {
        let mut steel = Material::steel("tube", 300e6, 400e6);
        steel.flow.rate = 0.0;
        Press {
            steel,
            side: 0.05,
            thick: 1.5e-3,
            length: 0.15,
            cells,
            pair: false,
            waves: 0.3,
            speed: 10.0,
            resolved: false,
        }
    }
    /// Abramowicz and Jones's mean force (N); tests lie within about 15 % of it.
    pub fn theory(&self) -> f64 {
        13.06 * self.steel.folding() * self.thick.powf(5.0 / 3.0) * self.side.cbrt()
    }
    /// Crush it, in steps of `step` times the longest that carries the metal's true stiffness.
    pub fn crush(&self, step: f64) -> Crushed {
        let (c, t, len, n) = (self.side, self.thick, self.length, self.cells);
        let mut m = Model::default();
        let mat = m.material(self.steel.clone());
        let (part, other) = (m.part("tube"), m.part("press"));
        let nz = (len / c * n as f64).round() as usize;
        let tube = |m: &mut Model, o: [f64; 3], part| {
            let ids = m.square_tube(o, c, len, n, nz, t, mat, part);
            m.wave(&ids, o, c, self.waves * t);
            ids
        };
        let ids = tube(&mut m, [0.0; 3], part);
        let mut driven = Vec::new();
        if self.pair {
            let far = tube(&mut m, [0.043 * c, 0.07 * c, len + 1.2 * t], other);
            driven.push((ids[..4 * n].to_vec(), 0.0));
            driven.push((far[4 * n * nz..].to_vec(), -self.speed));
        } else {
            let w = 3.0 * c;
            for (z, to) in [(-1.2 * t, 0.0), (len + 1.2 * t, -self.speed)] {
                let o = [-0.5 * w, -0.5 * w, z];
                let ids = m.sheet(o, [w, 0.0, 0.0], [0.0, w, 0.0], 2, 2, t, mat, other);
                driven.push((ids, to));
            }
        }
        for (ids, to) in driven {
            m.set_velocity(ids.iter().copied(), [0.0, 0.0, to]);
            m.fixed.extend(ids);
        }
        m.resolved = self.resolved;
        let mut s = Sim::new(&m);
        let dt = step * s.stable_step();
        let title = format!("{:.0} × {:.2} mm tube", c * 1e3, t * 1e3);
        let mut film = Recording::new(&title, "", &m);
        let stroke = 0.6 * len * if self.pair { 2.0 } else { 1.0 };
        let (mut next, mut peak, mut force, mut was) = (0.0, 0.0f64, 0.0, 0.0);
        while s.time * self.speed < stroke {
            if s.time >= next {
                film.frame(&s);
                next += stroke / self.speed / 100.0;
            }
            s.step(dt);
            // Force over the last 0.1 ms.
            let now = (s.ledger.outside - was) / (self.speed * dt);
            force += (now - force) * (dt / 1e-4).min(1.0);
            was = s.ledger.outside;
            peak = peak.max(force);
        }
        let l = s.ledger;
        Crushed {
            mean: l.outside / stroke,
            peak,
            bent: l.plastic / l.outside,
            gap: l.gap() / l.outside,
            tris: m.tris.len(),
            film,
        }
    }
}
