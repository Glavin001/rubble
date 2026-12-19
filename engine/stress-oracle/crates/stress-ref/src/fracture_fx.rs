//! Read-only fracture cues for CPU recordings. A chip and a dust puff mark
//! a newly failed joint whose material is in contact that step. These are
//! visual tracers with no physical mass. Use one substep per frame so the
//! solver event and contact mask share a clock. No inference from camera motion.
//! The launch and drift laws follow stress-rubble/src/fx.rs. Its renderer
//! uses a different trigger, based on changes in object velocity.

use crate::{math::Vec3, rng, solver::SolverEvent, world::World};
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct Particle {
    pub chip: bool,
    pub structure: usize,
    pub bond: usize,
    pub chunk: usize,
    pub born: u64,
    pub position: [f64; 3],
    pub velocity: [f64; 3],
    pub life_s: f64,
}

impl Particle {
    fn advance(&mut self, dt: f64, floor: Option<f64>) {
        let mut v = Vec3::from_array(self.velocity);
        if self.chip {
            v.z -= 9.81 * dt;
        } else {
            v = v * (-1.6 * dt).exp() + Vec3::Z * (0.25 * dt);
        }
        let mut p = Vec3::from_array(self.position) + v * dt;
        if let Some(z) = floor.filter(|&h| self.chip && p.z < h + 0.03) {
            p.z = z + 0.03;
            v = Vec3::new(v.x * 0.55, v.y * 0.55, v.z.abs() * 0.25);
        }
        self.position = p.to_array();
        self.velocity = v.to_array();
        self.life_s -= dt;
    }
}

/// Own this alongside an intact World. Supply a fresh LearnedFrameBins
/// before each step_frame. The reader takes only a shared borrow.
pub struct FractureFx {
    frame: u64,
    events: usize,
    substeps: u64,
    time: f64,
    live: Vec<Particle>,
}

impl FractureFx {
    pub fn new(w: &World) -> Self {
        Self {
            frame: w.frame,
            events: w.solver.events.len(),
            substeps: w.solver.substeps,
            time: w.solver.time,
            live: vec![],
        }
    }
    /// Return all currently live particles. Disabling clears them and
    /// consumes events so a later re-enable cannot replay an old hit.
    pub fn observe(&mut self, w: &World, enabled: bool) -> Result<&[Particle], &'static str> {
        let bins = w.learned_bins.as_ref().ok_or("missing contact bins")?;
        let s = &w.solver;
        if w.frame != self.frame + 1
            || s.substeps != self.substeps + 1
            || bins.t0 != self.time
            || bins.frame_dt != w.scene.sim.frame_dt
            || s.events.len() < self.events
        {
            return Err("expected contiguous single-substep frames with fresh contact bins");
        }
        if !enabled {
            self.live.clear();
        } else {
            for particle in &mut self.live {
                particle.advance(
                    s.time - self.time,
                    w.scene.ground.as_ref().map(|g| g.height),
                );
            }
            self.live.retain(|p| p.life_s > 0.);
            for event in &s.events[self.events..] {
                let &SolverEvent::Broken {
                    structure,
                    bond,
                    position,
                    normal,
                    mode: Some(_),
                    dissipated,
                    ..
                } = event
                else {
                    continue;
                };
                let g = &s.bonds[structure][bond].geometry;
                if !dissipated.is_finite()
                    || dissipated <= 0.
                    || !s.chunks[structure][g.a].active
                    || !s.chunks[structure][g.b].active
                {
                    continue;
                }
                // Use the faster contacted endpoint when both touch. Get
                // launch velocity at the fracture patch, including spin.
                let point = Vec3::from_array(position);
                let Some((chunk, v)) = [g.a, g.b]
                    .into_iter()
                    .filter(|&i| bins.contacted[structure][i])
                    .map(|i| (i, s.point_velocity(structure, i, point)))
                    .max_by(|a, b| a.1.norm2().total_cmp(&b.1.norm2()))
                else {
                    continue;
                };
                let speed = (s.point_velocity(structure, g.a, point)
                    - s.point_velocity(structure, g.b, point))
                .norm();
                let n = Vec3::from_array(normal);
                let tangent = n.any_perpendicular();
                for chip in [true, false] {
                    let keys = [w.frame, structure as u64, bond as u64, chip as u64];
                    let angle = std::f64::consts::TAU * rng::uniform(0, &keys);
                    let dir = tangent * angle.cos() + n.cross(tangent) * angle.sin();
                    let u = if chip {
                        v * 0.6 + dir * (1. + 0.25 * speed) + Vec3::Z * 1.5
                    } else {
                        v * 0.35 + dir * (0.4 + 0.08 * speed) + Vec3::Z * 0.4
                    };
                    self.live.push(Particle {
                        chip,
                        structure,
                        bond,
                        chunk,
                        born: w.frame,
                        position,
                        velocity: u.to_array(),
                        life_s: 1.5 + 1.5 * rng::uniform(1, &keys),
                    });
                }
            }
        }
        self.frame = w.frame;
        self.events = s.events.len();
        self.time = s.time;
        self.substeps = s.substeps;
        Ok(&self.live)
    }
}
