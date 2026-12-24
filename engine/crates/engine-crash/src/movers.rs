//! Pushing things about: free points by themselves, carried ones by their frame.

use crate::frame::{Frames, FREE};
use glam::DVec3;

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
    /// How fast A's nearest point leaves B's along the straight ways they go in the step ahead:
    /// Σ wᵢ vᵢ.
    #[inline]
    pub fn relative(&self, at: &[u32; 4], w: &[f64; 4]) -> DVec3 {
        (0..4).fold(DVec3::ZERO, |a, c| a + self.velocity(at[c] as usize) * w[c])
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
    /// Pass the frames' changes on to all their points.
    pub fn spread(&mut self) {
        let fs = &mut *self.frames;
        for k in fs.dirty.drain(..) {
            let f = &mut fs.all[k as usize];
            let (dv, dw) = std::mem::take(&mut f.late);
            f.v += dv;
            f.spin += dw;
            f.pushed();
            for &i in &f.points {
                self.v[i as usize] += dv + dw.cross(fs.arm[i as usize]);
            }
        }
    }
}
