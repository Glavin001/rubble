//! How far each patch has gone, and how much its points have moved about besides.
//!
//! Two patches cannot have come nearer to each other since some moment than their middles have,
//! and the points of each against its own middle.

use glam::DVec3;

/// The most the sums here can be off by rounding (m), while nothing has gone further than [`FAR`].
pub const ROUND: f32 = 2e-5;
/// How far anything may go before all is measured from anew (m).
const FAR: f64 = 16.0;

/// How each patch has moved (m): the way of its middle, and how far its points can have gone
/// besides. One more stands still.
#[derive(Clone, Debug, Default)]
pub struct Ways {
    far: Vec<(DVec3, f64)>,
    /// So far, in the step ahead, and by the end of that.
    pub gone: Vec<[f32; 4]>,
    pub goes: Vec<[f32; 4]>,
    pub next: Vec<[f32; 4]>,
}

impl Ways {
    pub fn new(n: usize) -> Self {
        let none = || vec![[0.0; 4]; n + 1];
        Ways {
            far: vec![Default::default(); n],
            gone: none(),
            goes: none(),
            next: none(),
        }
    }

    /// There are `n` now.
    pub fn grow(&mut self, n: usize) {
        self.far.resize(n, Default::default());
        for all in [&mut self.gone, &mut self.goes, &mut self.next] {
            all.resize(n + 1, [0.0; 4]);
        }
    }

    /// The step ahead is over. Says which of the first `n` patches have gone so far that all about
    /// them must be measured anew.
    pub fn went(&mut self, n: usize, far: &mut Vec<u32>) {
        far.clear();
        let all = self.far[..n].iter_mut().zip(&mut self.gone).zip(&self.goes);
        for (p, ((so_far, gone), goes)) in all.enumerate() {
            let [x, y, z, about] = goes.map(f64::from);
            so_far.0 += DVec3::new(x, y, z);
            so_far.1 += about;
            if so_far.1 + so_far.0.abs().max_element() > FAR {
                *so_far = Default::default();
                far.push(p as u32);
            }
            let [x, y, z] = so_far.0.as_vec3().to_array();
            *gone = [x, y, z, so_far.1 as f32];
        }
    }

    /// The most two can close in the step ahead (m).
    #[inline]
    pub fn ahead(&self, (a, b): (u32, u32)) -> f32 {
        let (p, q) = (&self.goes[a as usize], &self.goes[b as usize]);
        length([p[0] - q[0], p[1] - q[1], p[2] - q[2]]) + p[3] + q[3] + ROUND
    }
}

pub fn length(d: [f32; 3]) -> f32 {
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}
