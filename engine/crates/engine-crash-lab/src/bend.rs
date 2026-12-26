//! Square tubes bent, or twisted, between two flywheels that turn against each other: pure
//! moment, with the ends free to draw in, so a hinge forms where the metal wants it.

use crate::press::Metal;
use crate::record::Recording;
use engine_crash::model::{Body, Spot, Tie, Weld};
use engine_crash::{Material, Model, Sim};

#[derive(Clone, Debug)]
pub struct Bend {
    pub steel: Material,
    pub side: f64,
    pub thick: f64,
    pub length: f64,
    pub metal: Metal,
    /// Turned about its own length instead.
    pub twist: bool,
    /// How far the ends turn against each other (degrees), and in how long (s).
    pub angle: f64,
    pub time: f64,
}

pub struct Bent {
    /// Energy taken (J) at each degree.
    pub work: Vec<f64>,
    pub peak: f64,
    pub gap: f64,
    pub film: Recording,
}

impl Bent {
    /// Mean moment between two angles (N m).
    pub fn mean(&self, from: usize, to: usize) -> f64 {
        (self.work[to] - self.work[from]) / ((to - from) as f64).to_radians()
    }
}

impl Bend {
    /// A 50 × 1.5 mm steel tube of 300/400 MPa, without rate effects.
    pub fn small(metal: Metal) -> Self {
        let mut steel = Material::steel("tube", 300e6, 400e6);
        steel.flow.rate = 0.0;
        Bend {
            steel,
            side: 0.05,
            thick: 1.5e-3,
            length: 0.2,
            metal,
            twist: false,
            angle: 50.0,
            time: 0.02,
        }
    }
    /// The moment with the whole section at yield and flat (N m).
    pub fn plastic(&self) -> f64 {
        1.5 * self.side * self.side * self.thick * self.steel.flow.at(0.0).0 as f64
    }
    /// Steps as [`crate::press::Press::crush`]'s.
    pub fn bend(&self, step: impl Fn(f64) -> f64) -> Bent {
        let (c, t, len) = (self.side, self.thick, self.length);
        let mut m = Model::default();
        let mat = m.material(self.steel.clone());
        let part = m.part("tube");
        let ends = match self.metal {
            Metal::Sheet { cells: n, resolved } => {
                m.resolved = resolved;
                let nz = (len / c * n as f64).round() as usize;
                let o = [0.0; 3];
                let ids = m.square_tube(o, c, len, n, nz, t, mat, part);
                m.wave(&ids, o, c, 0.3 * t);
                [0.0, len].map(|z| {
                    m.bodies.push(Body {
                        at: [0.0, 0.0, z],
                        ..Default::default()
                    });
                    let body = m.bodies.len() as u32 - 1;
                    let ring = if z == 0.0 {
                        &ids[..4 * n]
                    } else {
                        &ids[4 * n * nz..]
                    };
                    m.ties
                        .extend(ring.iter().map(|&point| Tie::new(point, body)));
                    body
                })
            }
            _ => {
                let ends = self.metal.member(&mut m, [c, t, len], mat, part);
                // Halves end at one plate.
                ends.expect("a member").0.map(|end| {
                    if let [a, b] = end[..] {
                        let spot = Spot {
                            at: m.bodies[a as usize].at,
                            normal: [0.0, 0.0, 1.0],
                            pull: 1e12,
                            shear: 1e12,
                            open: [1.0; 2],
                            rate: 0.0,
                        };
                        m.welds.push(Weld {
                            bodies: [a, b],
                            spots: vec![spot],
                        });
                    }
                    end[0]
                })
            }
        };
        let turn = 0.5 * self.angle.to_radians() / self.time;
        let axis = if self.twist { 2 } else { 1 };
        // Heavy enough to lose a hundredth of their energy to the tube.
        let heavy = 100.0 * self.plastic() * self.angle.to_radians() / (turn * turn);
        for (k, b) in ends.into_iter().enumerate() {
            let b = &mut m.bodies[b as usize];
            b.mass = 0.2;
            b.inertia = [heavy, heavy, heavy, 0.0, 0.0, 0.0];
            b.spin[axis] = [1.0, -1.0][k] * turn;
            // A breath sideways: nothing real bends quite evenly, and a hinge has to form somewhere.
            b.velocity = [[1.0, -1.0][k] * 0.2, 0.0, 0.0];
        }
        let mut s = Sim::new(&m);
        let ends = ends.map(|b| s.frames.parts[b as usize].frame as usize);
        let dt = step(s.stable_step());
        let title = format!("{:.0} × {:.2} mm tube, bent", c * 1e3, t * 1e3);
        let mut film = Recording::new(&title, "", &m);
        let (mut work, mut peak, mut moment, mut was) = (vec![0.0], 0.0f64, 0.0, 0.0);
        let mut next = 0.0;
        while work.len() <= self.angle as usize {
            if s.time >= next {
                film.frame(&s);
                next += self.time / 100.0;
            }
            s.step(dt);
            let l = s.ledger;
            let taken =
                l.elastic + l.plastic + l.damping + l.friction + l.dented + l.pressed + l.contact;
            let [a, b] = ends.map(|b| s.frames.all[b].spin[axis]);
            // Moment over the last 0.2 ms.
            moment += ((taken - was) / ((a - b) * dt) - moment) * (dt / 2e-4).min(1.0);
            was = taken;
            peak = peak.max(moment);
            let [a, b] = ends.map(|b| {
                let q = s.frames.all[b].turn;
                2.0 * [q.x, q.y, q.z][axis].asin()
            });
            if (a - b).to_degrees() >= work.len() as f64 {
                work.push(taken);
            }
        }
        Bent {
            gap: s.ledger.gap() / was,
            work,
            peak,
            film,
        }
    }
}
