//! How each patch lies and goes now, all in one place: what looks at two patches needs nothing
//! else of them but what they are made of.

use super::hull::{bounds, Box3, Ids};
use crate::simd::{Wide, F8, L, V3};
use crate::wide;
use glam::DVec3;

/// Beyond this many metres distances are measured one by one, in 64 bits.
const LARGE: f32 = 1.8;

#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub struct Lie {
    /// Its points, as they lie from the first of them, and how they go in the step ahead (m).
    pub x: [F8; 3],
    pub go: [F8; 3],
    pub from: DVec3,
    /// The box round them, from there too.
    pub around: Box3,
    /// The most of any of its numbers here.
    pub size: f32,
    pub large: bool,
}

impl Default for Lie {
    fn default() -> Self {
        Lie {
            x: [F8::ZERO; 3],
            go: [F8::ZERO; 3],
            from: DVec3::ZERO,
            around: Default::default(),
            size: 0.0,
            large: false,
        }
    }
}

impl Lie {
    /// The box round it in the world.
    pub fn bounds(&self) -> (DVec3, DVec3) {
        let at = |v: [f32; 3]| self.from + DVec3::from(v.map(f64::from));
        (at(self.around.0), at(self.around.1))
    }
    /// From its own first point to another's.
    #[inline(always)]
    pub fn to(&self, other: &Lie) -> [f32; 3] {
        (other.from - self.from).as_vec3().to_array()
    }
}

wide!(
    /// The points of these patches are at `x` now.
    fn lay = lay_all(ids: &[Ids], x: &[DVec3], to: &mut [Lie])
);

#[inline(always)]
fn lay_all<W: Wide>(ids: &[Ids], x: &[DVec3], to: &mut [Lie]) {
    for (ids, to) in ids.iter().zip(to) {
        to.from = x[ids[0] as usize];
        let p: V3<W> = W::vectors(x, ids, to.from);
        p.store(&mut to.x);
        to.around = bounds(&p);
        let far = |c: usize| to.around.1[c].max(-to.around.0[c]);
        to.size = far(0).max(far(1)).max(far(2));
        // Two edges side by side can reach as far as both together.
        to.large = (0..3).any(|c| to.around.1[c] - to.around.0[c] > LARGE);
    }
}

/// Points may go this much otherwise than it says here (m): what changes less is not looked at
/// again. It is a small part of any gap that is kept.
const HAIR: f32 = 1e-6;

/// In a step of `dt` a patch's points go by `v`. Returns the way of its middle, and the furthest
/// that any goes besides; none if `known` and they go as they did but for a [`HAIR`].
#[inline(always)]
pub fn go<W: Wide>(ids: &Ids, v: &[DVec3], dt: f32, known: bool, to: &mut Lie) -> Option<[f32; 4]> {
    let all: V3<W> = W::vectors(v, ids, DVec3::ZERO).scale(W::all(dt));
    if known {
        let d = all - V3::load(&to.go);
        if W::bits(W::all(HAIR * HAIR).gt(d.dot(d))) == 0xff {
            return None;
        }
    }
    all.store(&mut to.go);
    let mean = [all.x.sum(), all.y.sum(), all.z.sum()].map(|s| s / L as f32);
    let d = all - V3::all(mean);
    // A little more, for rounding.
    let top = (-(-d.dot(d)).least()).sqrt() * (1.0 + 1e-5);
    Some([mean[0], mean[1], mean[2], top + HAIR])
}
