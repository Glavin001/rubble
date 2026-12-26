//! Distances of many pairs at once, to within [`SLOP`]: enough to tell which can be ignored.

use crate::simd::{Wide, V3};

/// The most a distance here can be off the true one (m): 32-bit rounding, worst for edges
/// nearly in line.
pub const SLOP: f32 = 2e-5;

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
    use super::super::shape::{near, Kind};
    use super::*;
    use crate::simd::{Plain, L};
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
            let x: Vec<DVec3> = (0..416)
                .map(|_| {
                    DVec3::new(r(), flat * r(), r() * if r() > 0.0 { 1.0 } else { flat }) + 1e4
                })
                .collect();
            for (k, x) in x.chunks(4 * L).enumerate() {
                // As patches do it: each thing from a point of its own, and that from the other's.
                let ids = |c: usize| std::array::from_fn(|l| (4 * l + c) as u32);
                let (a, b) = (x[0], x[2]);
                let off = V3::all((b - a).as_vec3().to_array());
                let at = |c: usize, near: bool| -> V3<Plain> {
                    match near {
                        true => Plain::vectors(x, &ids(c), a),
                        false => Plain::vectors(x, &ids(c), b) + off,
                    }
                };
                for kind in [Kind::Face, Kind::Edge] {
                    let p = [0, 1, 2, 3].map(|c| at(c, c == 0 || kind == Kind::Edge && c == 1));
                    let got = match kind {
                        Kind::Face => face(p[0] - p[1], p[2] - p[1], p[3] - p[1]),
                        Kind::Edge => edge(p[1] - p[0], p[3] - p[2], p[0] - p[2]),
                    };
                    for (l, got) in got.sqrt().lanes().into_iter().enumerate() {
                        let want = near(kind, &[0, 1, 2, 3].map(|c| x[4 * l + c])).gap as f32;
                        assert!(
                            (got - want).abs() < 0.5 * SLOP,
                            "{kind:?} {flat} {k}: {got} {want}"
                        );
                    }
                }
            }
        }
    }
}
