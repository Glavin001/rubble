//! Eight close pairs of two patches: measured together, and asked together whether they can meet.

use super::clear::unclear;
use super::gap::{edge, face, SLOP};
use super::lie::Lie;
use super::patch::Patch;
use super::press::Name;
use super::see::{Found, Shape};
use super::shape::{near, Kind};
use crate::simd::{Wide, F8, L, V3};
use glam::DVec3;

/// Eight pairs of one shape, of the same two patches.
#[derive(Clone, Copy, Debug)]
pub struct Cell {
    /// The places of their points in their patches.
    at: [[u8; L]; 4],
    /// The gap at which the two sheets' faces touch: half of each gauge (m).
    pub touch: F8,
    /// The gap when last measured (m), and how much further than touching the nearest was at
    /// least.
    pub gap: F8,
    pub near: f32,
    pub shape: Shape,
    /// Lanes in use; the rest repeat the first with an endless gap.
    pub n: u8,
    /// The move after which it was last measured.
    pub seen: u32,
}

/// Two patches and how they lie.
pub type Two<'a> = [(&'a Patch, &'a Lie); 2];

impl Cell {
    pub const EMPTY: Cell = Cell {
        at: [[0; L]; 4],
        touch: F8::ZERO,
        gap: F8::all(f32::MAX),
        near: f32::MAX,
        shape: Shape::Edges,
        n: 0,
        seen: 0,
    };

    /// Up to eight pairs of one shape, the nearest first.
    pub fn new(f: &[Found]) -> Self {
        let mut c = Cell {
            near: f[0].over,
            shape: f[0].shape,
            n: f.len() as u8,
            ..Cell::EMPTY
        };
        for l in 0..L {
            let one = f.get(l).unwrap_or(&f[0]);
            (0..4).for_each(|i| c.at[i][l] = one.at[i]);
            c.touch.0[l] = one.touch;
            c.gap.0[l] = f.get(l).map_or(f32::MAX, |f| f.gap);
        }
        c
    }

    /// Which patch each of the four points is of.
    #[inline(always)]
    fn of(&self) -> [usize; 4] {
        match self.shape {
            Shape::Corner => [0, 1, 1, 1],
            Shape::Turned => [1, 0, 0, 0],
            Shape::Edges => [0, 0, 1, 1],
        }
    }
    fn ids(&self, l: usize, two: &Two) -> [u32; 4] {
        let of = self.of();
        std::array::from_fn(|c| two[of[c]].0.ids[self.at[c][l] as usize])
    }
    /// The points and kind of a pair, always written the same way.
    pub fn name(&self, l: usize, two: &Two) -> Name {
        let [a, b, c, d] = self.ids(l, two);
        if self.shape == Shape::Edges && [a, b] > [c, d] {
            return ([c, d, a, b], Kind::Edge);
        }
        ([a, b, c, d], self.shape.kind())
    }

    /// Where their points are and how they go, from the first patch's first point.
    #[inline(always)]
    fn points<W: Wide>(&self, two: &Two, go: bool) -> [V3<W>; 4] {
        let [(_, a), (_, b)] = two;
        let all = if go {
            [V3::load(&a.go), V3::load(&b.go)]
        } else {
            [V3::load(&a.x), V3::load(&b.x) + V3::all(a.to(b))]
        };
        let of = self.of();
        let mut p = [V3::all([0.0; 3]); 4];
        for c in 0..4 {
            p[c] = W::turn((all[of[c]], W::zero()), &self.at[c]).0;
        }
        p
    }

    #[inline(always)]
    pub fn measure<W: Wide>(&mut self, two: &Two, x: &[DVec3]) {
        if two[0].1.large || two[1].1.large {
            return self.measure_exactly(two, x);
        }
        let [a, b, c, d] = self.points::<W>(two, false);
        let d2 = match self.shape {
            Shape::Edges => edge(b - a, d - c, a - c),
            _ => face(a - b, c - b, d - b),
        };
        // Lanes left over are endlessly far.
        let gap = W::pick(W::load(&USED[self.n as usize]), d2.sqrt(), W::all(f32::MAX));
        gap.store(&mut self.gap);
        self.near = (gap - W::load(&self.touch)).least() - SLOP;
    }
    fn measure_exactly(&mut self, two: &Two, x: &[DVec3]) {
        self.near = f32::MAX;
        for l in 0..self.n as usize {
            let at = self.ids(l, two).map(|i| x[i as usize]);
            self.gap.0[l] = near(self.shape.kind(), &at).gap as f32;
            self.near = self.near.min(self.gap.0[l] - self.touch.0[l] - SLOP);
        }
    }

    /// Which lanes may come closer than `floor` of touching in the step ahead, in which they
    /// close by no more than `ahead`.
    #[inline(always)]
    pub fn unclear<W: Wide>(&self, two: &Two, ahead: f32, floor: f32) -> u32 {
        let keep = W::load(&self.touch) * floor;
        let near = !W::bits(W::load(&self.gap).gt(keep + W::all(ahead))) & ((1 << self.n) - 1);
        if near == 0 {
            return 0;
        }
        // What was rounded off where they are and how they go.
        let [(_, a), (_, b)] = two;
        let off = a.to(b).into_iter().fold(0.0, |m: f32, v| m.max(v.abs()));
        let keep = keep + W::all(3e-7 * (a.size + b.size + off));
        let (x, go) = (self.points::<W>(two, false), self.points::<W>(two, true));
        near & unclear(self.shape.kind(), x, go, keep)
    }
}

/// Masks of the first so many lanes.
static USED: [F8; L + 1] = {
    let mut m = [F8([0.0; L]); L + 1];
    let mut n = 0;
    while n <= L {
        let mut i = 0;
        while i < n {
            m[n].0[i] = f32::from_bits(!0);
            i += 1;
        }
        n += 1;
    }
    m
};
