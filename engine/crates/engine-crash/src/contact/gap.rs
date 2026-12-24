//! Distances of many pairs at once, to within [`SLOP`]: enough to tell which can be ignored.

use super::shape::{near, Kind};
use crate::simd::{Grid, Wide, F8, L, V3};
use crate::wide;
use glam::DVec3;

/// The most a distance here can be off the true one (m): 32-bit rounding, worst for edges
/// nearly in line.
pub const SLOP: f32 = 2e-5;

/// Eight pairs of one kind, of the same two patches.
#[derive(Clone, Copy, Debug)]
pub struct Cell {
    pub v: [[u32; L]; 4],
    /// The gap at which the two sheets' faces touch: half of each gauge (m).
    pub touch: F8,
    /// The gap when last measured (m), and how much further than touching the nearest was at
    /// least.
    pub gap: F8,
    pub near: f32,
    pub kind: Kind,
    /// Lanes in use; the rest repeat the first with an endless gap.
    pub n: u8,
    /// The move after which it was last measured.
    pub seen: u32,
}

impl Cell {
    pub const EMPTY: Cell = Cell {
        v: [[0; L]; 4],
        touch: F8::ZERO,
        gap: F8::all(f32::MAX),
        near: f32::MAX,
        kind: Kind::Face,
        n: 0,
        seen: 0,
    };

    /// Measure exactly: for shapes too large for whole numbers.
    pub fn measure(&mut self, x: &[DVec3]) {
        self.near = f32::MAX;
        for l in 0..self.n as usize {
            let at = self.v.map(|v| x[v[l] as usize]);
            self.gap.0[l] = near(self.kind, &at).gap as f32;
            self.near = self.near.min(self.gap.0[l] - self.touch.0[l] - SLOP);
        }
    }
}

wide!(
    /// The gaps of `who` among `cells`, and how much further than touching the nearest of each is.
    fn measure = measure_all(who: &[u32], cells: &[Cell], x: &[Grid], to: &mut Vec<(F8, f32)>)
);

#[inline(always)]
fn measure_all<W: Wide>(who: &[u32], cells: &[Cell], x: &[Grid], to: &mut Vec<(F8, f32)>) {
    for &k in who {
        let c = &cells[k as usize];
        let d2 = match c.kind {
            Kind::Face => {
                let p = W::between(x, &c.v[1], &c.v[0]);
                let q = W::between(x, &c.v[1], &c.v[2]);
                let r = W::between(x, &c.v[1], &c.v[3]);
                face(p, q, r)
            }
            Kind::Edge => {
                let p = W::between(x, &c.v[0], &c.v[1]);
                let q = W::between(x, &c.v[2], &c.v[3]);
                edge(p, q, W::between(x, &c.v[2], &c.v[0]))
            }
        };
        // Lanes left over are endlessly far.
        let used = W::load(&USED[c.n as usize]);
        let gap = W::pick(used, d2.sqrt(), W::all(f32::MAX));
        let mut all = F8::ZERO;
        gap.store(&mut all);
        to.push((all, (gap - W::load(&c.touch)).least() - SLOP));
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

#[inline(always)]
fn unit<W: Wide>(t: W) -> W {
    t.max(W::zero()).min(W::all(1.0))
}

/// Squared distance from the tip of `p` to the segment 0–e.
#[inline(always)]
fn to_segment<W: Wide>(p: V3<W>, e: V3<W>) -> W {
    let d = p - e.scale(unit(p.dot(e) / e.dot(e).max(W::all(1e-20))));
    d.dot(d)
}

/// Squared distance from `p` to the triangle 0, b, c.
#[inline(always)]
pub fn face<W: Wide>(p: V3<W>, b: V3<W>, c: V3<W>) -> W {
    let n = b.cross(c);
    let nn = n.dot(n).max(W::all(1e-24));
    let (wc, wb) = (b.cross(p).dot(n), p.cross(c).dot(n));
    let out = wc.min(wb).min(nn - wb - wc);
    let h = p.dot(n);
    let border = to_segment(p, b)
        .min(to_segment(p, c))
        .min(to_segment(p - b, c - b));
    W::pick(out.gt(W::zero()), h * h / nn, border)
}

/// Squared distance between the edges along `d1` and `d2`, the first starting at `r` from the
/// second.
#[inline(always)]
pub fn edge<W: Wide>(d1: V3<W>, d2: V3<W>, r: V3<W>) -> W {
    let far = r + d1;
    // Nearest at an end of one of them, or inside both.
    let ends = to_segment(r, d2)
        .min(to_segment(far, d2))
        .min(to_segment(-r, d1))
        .min(to_segment(d2 - r, d1));
    let (a, e, b, c, f) = (d1.dot(d1), d2.dot(d2), d1.dot(d2), d1.dot(r), d2.dot(r));
    let den = a * e - b * b;
    let flat = W::all(1e-6).gt(den / (a * e).max(W::all(1e-24)));
    let s = unit(W::pick(
        flat,
        W::zero(),
        (b * f - c * e) / den.max(W::all(1e-24)),
    ));
    let t = unit((b * s + f) / e.max(W::all(1e-20)));
    let d = r + d1.scale(s) - d2.scale(t);
    ends.min(d.dot(d))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::to_grid;

    /// Against the exact distances, in clouds and in nearly flat, nearly parallel ones.
    #[test]
    fn gaps_agree_with_the_exact_ones() {
        let mut s = 11u64;
        let mut r = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 * 0.4 - 0.2
        };
        for flat in [1.0, 1e-2, 1e-4] {
            let x: Vec<DVec3> = (0..416)
                .map(|_| {
                    DVec3::new(r(), flat * r(), r() * if r() > 0.0 { 1.0 } else { flat }) + 1e4
                })
                .collect();
            let grid: Vec<Grid> = x.iter().map(|&p| to_grid(p)).collect();
            for kind in [Kind::Face, Kind::Edge] {
                let cell = |k: u32| Cell {
                    v: std::array::from_fn(|c| {
                        std::array::from_fn(|l| 32 * k + 4 * l as u32 + c as u32)
                    }),
                    kind,
                    n: 8,
                    ..Cell::EMPTY
                };
                let mut cells: Vec<Cell> = (0..13).map(cell).collect();
                let mut all = Vec::new();
                measure(&(0..13).collect::<Vec<_>>(), &cells, &grid, &mut all);
                for (c, (gap, near)) in cells.iter_mut().zip(all) {
                    (c.gap, c.near) = (gap, near);
                }
                for c in &cells {
                    let mut exact = *c;
                    exact.measure(&x);
                    for i in 0..8 {
                        let (got, want) = (c.gap.0[i], exact.gap.0[i]);
                        assert!(
                            (got - want).abs() < 0.5 * SLOP,
                            "{kind:?} {flat}: {got} {want}"
                        );
                    }
                }
            }
        }
    }
}
