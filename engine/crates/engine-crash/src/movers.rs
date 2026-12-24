//! Pushing things about: free points by themselves, carried ones by their frame.

use crate::frame::{Frames, Mass, FREE};
use glam::DVec3;

/// Momentum and angular momentum given to up to four points or their frames, all of it summing
/// to a pure twist.
#[derive(Clone, Copy, Debug, Default)]
pub struct Couple([(u32, DVec3, DVec3); 4]);

impl Couple {
    /// The work it did, given every free point's velocity before and after.
    pub fn work(&self, was: &[DVec3], v: &[DVec3], frames: &Frames) -> f64 {
        let each = |&(i, j, l): &(u32, DVec3, DVec3)| match frames.on[i as usize] {
            FREE => 0.5 * j.dot(was[i as usize] + v[i as usize]),
            f => {
                let f = &frames.all[f as usize];
                0.5 * (j.dot(f.was.0 + f.v) + l.dot(f.was.1 + f.spin))
            }
        };
        self.0.iter().map(each).sum()
    }
}

/// Everything that moves, and how it answers a push at points: free ones by themselves, carried
/// ones by their frame.
pub struct Movers<'a> {
    pub v: &'a mut [DVec3],
    pub inv: &'a [f64],
    pub frames: &'a mut Frames,
}

impl Movers<'_> {
    #[inline]
    fn velocity(&self, i: usize) -> DVec3 {
        match self.frames.on[i] {
            FREE => self.v[i],
            f => {
                let (dv, dw) = self.frames.all[f as usize].late;
                self.v[i] + dv + dw.cross(self.frames.arm[i])
            }
        }
    }
    /// How fast A's nearest point leaves B's: Σ wᵢ vᵢ.
    #[inline]
    pub fn relative(&self, at: &[u32; 4], w: &[f64; 4]) -> DVec3 {
        (0..4).fold(DVec3::ZERO, |a, c| a + self.velocity(at[c] as usize) * w[c])
    }
    /// The part of that across `n`.
    #[inline]
    pub fn across(&self, at: &[u32; 4], w: &[f64; 4], n: DVec3) -> DVec3 {
        let u = self.relative(at, w);
        u - n * u.dot(n)
    }
    /// Push A by the impulse `j` and B by −`j` at their nearest points.
    #[inline]
    pub fn give(&mut self, at: &[u32; 4], w: &[f64; 4], j: DVec3, log: &mut [DVec3]) {
        for c in 0..4 {
            let i = at[c] as usize;
            let j = j * w[c];
            log[i] += j;
            match self.frames.on[i] {
                FREE => self.v[i] += j * self.inv[i],
                f => {
                    let r = self.frames.arm[i];
                    self.frames.shove(f, j, r.cross(j));
                }
            }
        }
    }
    /// How far a unit push along `n` at point `i` alone moves it: 1/kg.
    pub fn give_way(&self, i: u32, n: DVec3) -> f64 {
        match self.frames.on[i as usize] {
            FREE => self.inv[i as usize],
            f => {
                let f = &self.frames.all[f as usize];
                let a = self.frames.arm[i as usize].cross(n);
                f.inv + a.dot(f.answer(a))
            }
        }
    }
    /// What a pair weighs along `n` (kg); 0 if nothing can move it.
    pub fn weigh(&self, at: &[u32; 4], w: &[f64; 4], n: DVec3) -> f64 {
        let on = at.map(|i| self.frames.on[i as usize]);
        let mut s = 0.0;
        for c in 0..4 {
            let f = on[c];
            if f == FREE {
                s += w[c] * w[c] * self.inv[at[c] as usize];
            } else if !on[..c].contains(&f) {
                // All its points at once.
                let (mut line, mut turn) = (0.0, DVec3::ZERO);
                for d in (c..4).filter(|&d| on[d] == f) {
                    line += w[d];
                    turn += self.frames.arm[at[d] as usize] * w[d];
                }
                let (f, a) = (&self.frames.all[f as usize], turn.cross(n));
                s += line * line * f.inv + a.dot(f.answer(a));
            }
        }
        if s > 0.0 {
            1.0 / s
        } else {
            0.0
        }
    }
    /// A push between points that are not in line with it, or across a gap, also turns what it
    /// pushes: `lost` of angular momentum appears from nowhere. Take it back by turning
    /// everything the pair's points belong to as one. Nothing to do where one side cannot move:
    /// the ground takes it.
    pub fn untwist(&mut self, at: &[u32; 4], x: &[DVec3], lost: DVec3) -> Option<Couple> {
        let own = at.map(|i| self.frames.owner(i));
        let mut parts = [None; 4];
        for c in 0..4 {
            if own[..c].contains(&own[c]) {
                continue;
            }
            let part = match self.frames.on[at[c] as usize] {
                FREE => Mass::point(1.0 / self.inv[at[c] as usize], x[at[c] as usize]),
                f => {
                    let f = &self.frames.all[f as usize];
                    Mass {
                        kg: 1.0 / f.inv,
                        at: f.x,
                        inertia: f.stand(),
                    }
                }
            };
            if !part.kg.is_finite() {
                return None;
            }
            parts[c] = Some(part);
        }
        let all = Mass::sum(&parts.iter().flatten().copied().collect::<Vec<_>>());
        let spin = all.inertia.inverse() * -lost;
        if !spin.is_finite() {
            return None;
        }
        let mut couple = Couple::default();
        for c in 0..4 {
            let Some(p) = parts[c] else { continue };
            let (j, l) = (spin.cross(p.at - all.at) * p.kg, p.inertia * spin);
            couple.0[c] = (at[c], j, l);
            match self.frames.on[at[c] as usize] {
                FREE => self.v[at[c] as usize] += j / p.kg,
                f => self.frames.shove(f, j, l),
            }
        }
        Some(couple)
    }
    /// Pass the frames' changes on to all their points.
    pub fn spread(&mut self) {
        let fs = &mut *self.frames;
        for k in fs.dirty.drain(..) {
            let f = &mut fs.all[k as usize];
            let (dv, dw) = std::mem::take(&mut f.late);
            f.v += dv;
            f.spin += dw;
            for &i in &f.points {
                self.v[i as usize] += dv + dw.cross(fs.arm[i as usize]);
            }
        }
    }
}
