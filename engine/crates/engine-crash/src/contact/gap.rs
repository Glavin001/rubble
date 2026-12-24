//! Distances of many pairs at once, to within [`SLOP`]: enough to tell which can be ignored.

use super::shape::{near, Kind};
use crate::simd::{Grid, Plain, Wide, F8, L, V3};
use crate::wide;
use glam::DVec3;

/// The most a distance here can be over the true one (m): 32-bit rounding, worst for edges
/// nearly in line.
pub const SLOP: f64 = 2e-5;

/// Eight pairs of one kind.
#[derive(Clone, Debug)]
pub struct Cell {
    pub kind: Kind,
    pub v: [[u32; L]; 4],
    /// The gap at which the two sheets' faces touch: half of each gauge (m).
    pub touch: F8,
    /// The gap when last measured (m); how much further than touching the nearest was, how far
    /// the two patches could have closed since they were listed by then, and which move it was.
    pub gap: F8,
    near: f32,
    run: f32,
    pub seen: u32,
    /// Lanes in use; the rest repeat the first with an endless gap.
    pub n: u8,
}

/// Where the points are: as whole numbers, or, for shapes too large for those, exactly.
#[derive(Clone, Copy)]
pub enum At<'a> {
    Grid(&'a [Grid]),
    Exact(&'a [DVec3]),
}

/// How far the patches of some cells have moved.
#[derive(Clone, Copy, Debug)]
pub struct Run {
    /// How far they can have closed since listed (m).
    pub run: f32,
    /// Only pairs this close to touching matter (m).
    pub within: f32,
    /// The move this is.
    pub seen: u32,
}

/// Measure the gaps of the cells that could hold a pair that matters. Returns how much further
/// than touching the nearest pair is, or less.
pub fn measure(cells: &mut [Cell], at: At, run: Run) -> f32 {
    let x = match at {
        At::Grid(x) => return measure_grid(cells, x, run),
        At::Exact(x) => x,
    };
    let mut nearest = f32::MAX;
    for c in cells {
        let left = c.left(run);
        if left <= run.within && c.seen != run.seen {
            for l in 0..c.n as usize {
                c.gap.0[l] = near(c.kind, &c.v.map(|v| x[v[l] as usize])).gap as f32;
            }
            c.took::<Plain>(run);
        }
        nearest = nearest.min(c.left(run));
    }
    nearest
}

impl Cell {
    /// How much further than touching its nearest is at least.
    #[inline(always)]
    fn left(&self, now: Run) -> f32 {
        self.near - (now.run - self.run)
    }
    /// Its gaps are measured.
    #[inline(always)]
    fn took<W: Wide>(&mut self, now: Run) {
        let over = W::load(&self.gap) - W::load(&self.touch);
        self.near = over.least();
        (self.run, self.seen) = (now.run, now.seen);
    }
}

wide!(
    fn measure_grid = measure_all(cells: &mut [Cell], x: &[Grid], run: Run) -> f32
);

#[inline(always)]
fn measure_all<W: Wide>(cells: &mut [Cell], x: &[Grid], run: Run) -> f32 {
    let mut nearest = f32::MAX;
    for c in cells {
        let left = c.left(run);
        if left <= run.within && c.seen != run.seen {
            let d2 = match c.kind {
                Kind::Face => face::<W>(&c.v, x),
                Kind::Edge => edge::<W>(&c.v, x),
            };
            // Lanes left over are endlessly far.
            let used = W::load(&USED[c.n as usize]);
            W::pick(used, d2.sqrt(), W::all(f32::MAX)).store(&mut c.gap);
            c.took::<W>(run);
        }
        nearest = nearest.min(c.left(run));
    }
    nearest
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

#[inline(always)]
fn face<W: Wide>(v: &[[u32; L]; 4], x: &[Grid]) -> W {
    let p = W::between(x, &v[1], &v[0]);
    let (b, c) = (W::between(x, &v[1], &v[2]), W::between(x, &v[1], &v[3]));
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

#[inline(always)]
fn edge<W: Wide>(v: &[[u32; L]; 4], x: &[Grid]) -> W {
    let (d1, d2) = (W::between(x, &v[0], &v[1]), W::between(x, &v[2], &v[3]));
    let r = W::between(x, &v[2], &v[0]);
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

/// Gather pairs into cells, measuring as they fill, and keep those closer than touching by
/// `reach`.
pub struct Sieve<'a> {
    x: At<'a>,
    reach: f32,
    seen: u32,
    cell: Cell,
    kept: Cell,
    out: Vec<Cell>,
    /// How much further than touching the nearest is.
    nearest: f32,
}

impl<'a> Sieve<'a> {
    pub fn new(kind: Kind, x: At<'a>, reach: f32, seen: u32, out: Vec<Cell>) -> Self {
        let cell = Cell {
            kind,
            v: [[0; L]; 4],
            touch: F8::ZERO,
            gap: F8::ZERO,
            near: f32::MIN,
            run: 0.0,
            seen: !seen,
            n: 0,
        };
        Sieve {
            x,
            reach,
            seen,
            kept: cell.clone(),
            cell,
            out,
            nearest: f32::MAX,
        }
    }
    /// A pair, and the gap at which it touches.
    #[inline(always)]
    pub fn add(&mut self, v: [u32; 4], touch: f32) {
        let k = self.cell.n as usize;
        (0..4).for_each(|c| self.cell.v[c][k] = v[c]);
        self.cell.touch.0[k] = touch;
        self.cell.n += 1;
        if k == L - 1 {
            self.sift();
        }
    }
    fn sift(&mut self) {
        let n = self.cell.n as usize;
        if n == 0 {
            return;
        }
        for c in 0..4 {
            let first = self.cell.v[c][0];
            self.cell.v[c][n..].fill(first);
        }
        let run = Run {
            run: 0.0,
            within: f32::MAX,
            seen: self.seen,
        };
        let near = measure(std::slice::from_mut(&mut self.cell), self.x, run);
        self.nearest = self.nearest.min(near);
        (self.cell.n, self.cell.near, self.cell.seen) = (0, f32::MIN, !self.seen);
        if near > self.reach {
            return;
        }
        for i in 0..n {
            let over = self.cell.gap.0[i] - self.cell.touch.0[i];
            if over > self.reach {
                continue;
            }
            let k = self.kept.n as usize;
            if k == 0 {
                (0..4).for_each(|c| self.kept.v[c] = [self.cell.v[c][i]; L]);
                (self.kept.touch, self.kept.gap) = (F8::ZERO, F8::all(f32::MAX));
                (self.kept.near, self.kept.seen) = (f32::MAX, self.seen);
            }
            (0..4).for_each(|c| self.kept.v[c][k] = self.cell.v[c][i]);
            self.kept.touch.0[k] = self.cell.touch.0[i];
            self.kept.gap.0[k] = self.cell.gap.0[i];
            self.kept.near = self.kept.near.min(over);
            self.kept.n += 1;
            if self.kept.n as usize == L {
                self.out.push(self.kept.clone());
                self.kept.n = 0;
            }
        }
    }
    /// The cells, and how much further than touching the nearest pair of all was.
    pub fn done(mut self) -> (Vec<Cell>, f32) {
        self.sift();
        if self.kept.n > 0 {
            self.out.push(self.kept.clone());
        }
        (self.out, self.nearest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contact::shape::near;
    use crate::simd::to_grid;
    use glam::DVec3;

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
            let x: Vec<DVec3> = (0..400)
                .map(|_| {
                    DVec3::new(r(), flat * r(), r() * if r() > 0.0 { 1.0 } else { flat }) + 1e4
                })
                .collect();
            let grid: Vec<Grid> = x.iter().map(|&p| to_grid(p)).collect();
            for kind in [Kind::Face, Kind::Edge] {
                let mut sieve = Sieve::new(kind, At::Grid(&grid), 10.0, 1, Vec::new());
                (0..x.len() as u32 / 4)
                    .for_each(|k| sieve.add([4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 3], 0.0));
                let (cells, _) = sieve.done();
                assert_eq!(cells.iter().map(|c| c.n as usize).sum::<usize>(), 100);
                for c in &cells {
                    for i in 0..c.n as usize {
                        let at: [DVec3; 4] = std::array::from_fn(|k| x[c.v[k][i] as usize]);
                        let (got, want) = (c.gap.0[i] as f64, near(kind, &at).gap);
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
