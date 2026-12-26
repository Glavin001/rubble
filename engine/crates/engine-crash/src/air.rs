//! Air on pieces that hang on nothing.
//!
//! A bracket of 0.2 kg that spins flat on the ground at 1,400 turns a minute would go on for five
//! seconds by its friction alone. Its tips move at 30 m/s, and air takes half of that in half a
//! second. On everything heavier it is nothing beside a crash.
//!
//! Each triangle of its skin is a plate: pushed along its normal with ½ρ·C·A·|v|·vₙ. Square on to
//! the wind that is what holds a flat plate, C = 1.17. Of a skin that closes both the side that
//! meets the wind and the one behind it are there, and each has half.

use crate::frame::{Frames, FREE};
use crate::model::{Model, SKIN};
use crate::sheet::Tally;
use glam::DVec3;
use std::collections::BTreeMap;

/// The force of the wind on a plate square on to it, over ½ρv² and its area.
const PLATE: f64 = 1.17;

/// A triangle of a skin: its corners, and how much of a plate it is.
#[derive(Clone, Copy, Debug)]
struct Side {
    v: [u32; 3],
    share: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Air {
    /// By the model's bodies.
    skins: Vec<Vec<Side>>,
    /// The frames it is reckoned for, each with one of its bodies.
    loose: Vec<(u32, u32)>,
}

impl Air {
    pub fn new(m: &Model, frames: &Frames) -> Self {
        let mut skins = vec![Vec::new(); m.bodies.len()];
        for t in m.tris.iter().filter(|t| t.material == SKIN) {
            let by = frames.by[t.v[0] as usize];
            if by != FREE {
                skins[by as usize].push(Side { v: t.v, share: 1.0 });
            }
        }
        for skin in &mut skins {
            let mut edges = BTreeMap::new();
            for [a, b, c] in skin.iter().map(|s: &Side| s.v) {
                for (a, b) in [(a, b), (b, c), (c, a)] {
                    *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                }
            }
            if edges.values().all(|&n| n > 1) {
                skin.iter_mut().for_each(|s| s.share = 0.5);
            }
        }
        Air {
            skins,
            loose: Vec::new(),
        }
    }

    /// Look again at what hangs on nothing.
    pub fn sort(&mut self, frames: &Frames) {
        let all = (0..).zip(&frames.all);
        let all = all.filter(|(_, f)| f.loose && !f.bodies.is_empty());
        self.loose = all.map(|(k, f)| (k, f.bodies[0])).collect();
    }

    /// Push on them, in air of `dense` (kg/m³), for the step's `dt`.
    pub fn push(&self, frames: &mut Frames, dense: f64, dt: f64) -> Tally {
        let mut tally = Tally::default();
        for &(f, body) in &self.loose {
            let f = &frames.all[f as usize];
            let (mut force, mut torque) = (DVec3::ZERO, DVec3::ZERO);
            for s in f.bodies.iter().flat_map(|&b| &self.skins[b as usize]) {
                let [a, b, c] = s.v.map(|i| frames.arm[i as usize]);
                let area = (b - a).cross(c - a) * 0.5;
                let size = area.length().max(1e-12);
                let push = area * (-0.5 * dense * PLATE * s.share / size / 3.0);
                // Three places on it, for its outer end may go much faster than its middle.
                for at in [a, b, c].map(|p| p * 0.5 + (a + b + c) / 6.0) {
                    let v = f.v + f.spin.cross(at);
                    let push = push * (area.dot(v) * v.length());
                    force += push;
                    torque += at.cross(push);
                }
            }
            // The step's mean speed is this one and a half step of its push.
            let more = force * f.inv * dt * 0.5;
            let turn = f.answer(torque) * dt * 0.5;
            tally.damped -= (force.dot(f.v + more) + torque.dot(f.spin + turn)) * dt;
            frames.push(body, force, torque);
        }
        tally
    }
}

#[cfg(test)]
mod tests {
    use crate::{Material, Model, Sim};
    use glam::DVec3;

    /// A thin plate falls flat as fast as its weight is what the air holds it with, and what the
    /// air took is all of its fall but its motion.
    #[test]
    fn a_plate_falls_no_faster() {
        let mut m = Model::default();
        let (steel, part) = (m.material(Material::mild()), m.part("plate"));
        let (b, _) = m.block([0.0; 3], [0.3, 0.3, 2e-3], 0.2, 1e-3, part);
        m.bodies[b as usize].metal = Some(steel);
        let mut s = Sim::new(&m);
        (s.gravity, s.air) = (DVec3::new(0.0, 0.0, -10.0), 1.2);
        while s.time < 4.0 {
            s.step(1e-3);
        }
        let v = -s.frames.all[0].v.z;
        let should = (0.2 * 10.0 / (0.5 * 1.2 * super::PLATE * 0.09f64)).sqrt();
        let l = s.ledger;
        println!("falls at {v:.3} m/s, should {should:.3}; {l:?}");
        assert!((v / should - 1.0).abs() < 1e-3);
        assert!(l.gap().abs() < 1e-3 * l.outside, "{}", l.gap());
        assert!(l.damping > 0.8 * l.outside);
    }

    /// A flat bar loses its spin as 1/(1 + t/T), by ρCh·l⁴ω²/64 on its length l and height h. Not
    /// for long: that is its middle axis, and after 40 ms it turns over.
    #[test]
    fn a_bracket_stops_spinning() {
        let mut m = Model::default();
        let part = m.part("bracket");
        let (long, high, kg, spin) = (0.4f64, 0.06, 0.2, 150.0);
        let (b, _) = m.block([0.0; 3], [long, 2e-3, high], kg, 1e-3, part);
        m.bodies[b as usize].spin = [0.0, 0.0, spin];
        let mut s = Sim::new(&m);
        s.air = 1.2;
        while s.time < 0.02 {
            s.step(1e-3);
        }
        let l = s.ledger;
        let left = s.frames.all[0].spin.z;
        let slows = 1.2 * super::PLATE * high * long.powi(4) * spin / 64.0;
        let should = spin / (1.0 + s.time * slows / (kg * long * long / 12.0));
        println!("{left:.1} rad/s left, should {should:.1}; {l:?}");
        // In its two triangles a side the outer ends count for a sixth too little.
        let lost = (spin - left) / (spin - should);
        assert!((0.82..1.0).contains(&lost), "{lost}");
        assert!(l.gap().abs() < 2e-3 * l.start);
    }
}
