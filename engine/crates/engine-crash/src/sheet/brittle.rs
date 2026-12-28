//! What a triangle does when it is brittle: see [`crate::pane`].

use super::{flow, Block, DEPTHS, WEIGHT, ZETA};
use crate::material::Material;
use crate::simd::L;

impl Block {
    /// The hardest that lane `i` is pulled anywhere at its surfaces (Pa). Until it breaks the
    /// stress is straight through the thickness.
    pub fn tension(&self, i: usize) -> f64 {
        let at = |d: usize| self.depth[d].last.map(|s| s.0[i] as f64);
        let (low, high) = (at(0), at(DEPTHS - 1));
        let out = 0.5 / ZETA[DEPTHS - 1] as f64;
        let side = |out: f64| {
            let s: [f64; 3] =
                std::array::from_fn(|c| 0.5 * (low[c] + high[c]) + out * (high[c] - low[c]));
            0.5 * (s[0] + s[1]) + (0.5 * (s[0] - s[1])).hypot(s[2])
        };
        side(out).max(side(-out))
    }

    /// The stress (Pa) at which the layer in lane `i` gives, if that is what holds it.
    pub(super) fn film(&self, materials: &[Material], i: usize) -> Option<f32> {
        let breaks = materials[self.material[i] as usize].breaks;
        let cracked = self.cracked >> i & 1 == 1;
        breaks
            .filter(|_| cracked)
            .map(|b| b.film as f32 / (2.0 * self.half.0[i]))
    }
    /// Lane `i` cracks: from now on it is as strong as the layer in it.
    pub fn crack(&mut self, materials: &[Material], i: usize) {
        self.cracked |= 1 << i;
        let film = self.film(materials, i).expect("it is brittle");
        for d in &mut self.depth {
            (d.yield_pa.0[i], d.slope.0[i]) = (film, 0.0);
        }
    }

    /// Lane `i` will fall to dice when it has pushed once more. A push goes on for half a step
    /// after the moment it is reckoned for, and by then this one is not there: half of it.
    pub fn give_up(&mut self, i: usize) {
        self.push.0[i] = 0.5 * self.vol.0[i];
    }
    /// It holds nothing any more. Returns what it held (J).
    pub fn shatter(&mut self, i: usize) -> f64 {
        let (c, nu) = (self.c.0[i] as f64, self.nu.0[i] as f64);
        let holds = |s: [f64; 3]| {
            let one = s[0] * s[0] + s[1] * s[1] - 2.0 * nu * s[0] * s[1];
            (0.5 * one / (1.0 - nu * nu) + s[2] * s[2] / (1.0 - nu)) / c
        };
        let all = self.depth.iter().map(|d| d.last.map(|s| s.0[i] as f64));
        let (mut mean, mut held) = ([0.0; 3], 0.0);
        for (s, w) in all.zip(WEIGHT) {
            held += holds(s) * w as f64;
            (0..3).for_each(|c| mean[c] += s[c] * w as f64);
        }
        // Its mean strain is `soft` times what the depths have.
        let stretched = holds(mean);
        held += stretched * (self.soft.0[i] as f64 - 1.0);
        let mut lanes = [0.0; L];
        lanes[i] = (held * self.vol.0[i] as f64) as f32;
        flow::sever(self, 1 << i, &lanes)
    }

    /// The triangle across edge `c` of lane `i` is gone, and with it the crease, which was folded
    /// by `fold`: from now on the edge is a free one, at `free`. What the lane holds stays.
    pub fn let_go(&mut self, i: usize, c: usize, fold: f32, free: u32) {
        self.edge[c][i] = free;
        let q = self.q.map(|q| q.0[i]);
        let bend = fold * self.h[c].0[i];
        // As in `curl`, of that edge alone.
        let s = [[1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]][c].map(|s: f32| s * bend);
        let a = [
            s[0] * q[0] + s[2] * q[2],
            s[0] * q[1] + s[2] * q[3],
            s[2] * q[0] + s[1] * q[2],
            s[2] * q[1] + s[1] * q[3],
        ];
        let k = [
            q[0] * a[0] + q[2] * a[2],
            q[1] * a[1] + q[3] * a[3],
            2.0 * (q[0] * a[1] + q[2] * a[3]),
        ];
        for (d, zeta) in self.depth.iter_mut().zip(ZETA) {
            for (ep, k) in d.ep.iter_mut().zip(k) {
                ep.0[i] -= self.half.0[i] * zeta * k;
            }
        }
    }
}
