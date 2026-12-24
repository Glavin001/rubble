//! A patch as its eight points: how they move, and how far apart two patches are at least,
//! without looking at their triangles.

use crate::simd::{Wide, L, V3};
use crate::wide;
use glam::DVec3;

/// Tries at a plane between two patches.
const TURNS: usize = 6;

/// A patch's points; the lanes left over repeat them.
pub type Ids = [u32; L];

pub fn ids(points: &[u32]) -> Ids {
    assert!(points.len() <= L);
    std::array::from_fn(|i| points[i % points.len()])
}

wide!(
    /// How each of the patches `who` moves: the mean of its points' velocities, and the fastest
    /// that any goes against that (m/s).
    fn stir = stir_all(who: &[u32], ids: &[Ids], v: &[[f32; 4]], to: &mut [[f32; 4]])
);

#[inline(always)]
fn stir_all<W: Wide>(who: &[u32], ids: &[Ids], v: &[[f32; 4]], to: &mut [[f32; 4]]) {
    for &p in who {
        let (all, _): (V3<W>, W) = W::rows(v, &ids[p as usize]);
        let mean = [all.x.sum(), all.y.sum(), all.z.sum()].map(|s| s / L as f32);
        let d = all - V3::all(mean);
        let top = (-(-d.dot(d)).least()).sqrt();
        // A little more, for rounding.
        to[p as usize] = [mean[0], mean[1], mean[2], top * (1.0 + 1e-5)];
    }
}

wide!(
    /// The room between two planes that part the patches `a` and `b`, `a` further along `way`
    /// than `b`; less than none if there are no such planes. From the boxes round them if that
    /// is `enough`, else by turning `way` a few times towards the widest there is.
    fn apart = apart_all(a: &Ids, b: &Ids, x: &[DVec3], way: &mut [f32; 3], enough: f32) -> f32
);

/// The box round some points.
#[inline(always)]
pub fn bounds<W: Wide>(p: &V3<W>) -> ([f32; 3], [f32; 3]) {
    (
        [p.x.least(), p.y.least(), p.z.least()],
        [-(-p.x).least(), -(-p.y).least(), -(-p.z).least()],
    )
}

#[inline(always)]
fn apart_all<W: Wide>(a: &Ids, b: &Ids, x: &[DVec3], way: &mut [f32; 3], enough: f32) -> f32 {
    let from = x[a[0] as usize];
    let (p, q): (V3<W>, V3<W>) = (W::vectors(x, a, from), W::vectors(x, b, from));
    let ((alo, ahi), (blo, bhi)) = (bounds(&p), bounds(&q));
    // Between two boxes the widest lies along the line from corner to corner.
    let line = [0, 1, 2].map(|c| (alo[c] - bhi[c]).max(0.0) - (blo[c] - ahi[c]).max(0.0));
    let boxes = dot(line, line).sqrt();
    if boxes > enough {
        *way = unit(line);
        return boxes;
    }
    // Between their middles at first.
    let mut n = *way;
    if n == [0.0; 3] {
        n = [0, 1, 2].map(|c| alo[c] + ahi[c] - blo[c] - bhi[c]);
        n = unit(n);
    }
    // Nears the nearest there is.
    let mut near = edge(&p, &q, n);
    let mut most = f32::MIN;
    for turn in 0..TURNS {
        let e = if turn == 0 { near } else { edge(&p, &q, n) };
        let room = dot(e, n);
        if room > most {
            (most, *way) = (room, n);
        }
        let line = [0, 1, 2].map(|c| e[c] - near[c]);
        let along = (-dot(near, line) / dot(line, line).max(1e-30)).clamp(0.0, 1.0);
        near = [0, 1, 2].map(|c| near[c] + line[c] * along);
        if turn > 0 && room > 0.8 * dot(near, near).sqrt() {
            break;
        }
        n = unit(near);
    }
    if boxes > most {
        (most, *way) = (boxes, unit(line));
    }
    most
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn unit(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt();
    if l > 0.0 {
        a.map(|v| v / l)
    } else {
        a
    }
}

/// The furthest point of `p` against `n`.
#[inline(always)]
fn last<W: Wide>(p: &V3<W>, n: [f32; 3]) -> [f32; 3] {
    let far = p.dot(V3::all(n));
    let over = W::bits(far.gt(W::all(far.least())));
    let k = (!over).trailing_zeros() as usize % L;
    [p.x.lanes()[k], p.y.lanes()[k], p.z.lanes()[k]]
}

/// The point of all `p`'s less all `q`'s furthest against `n`.
#[inline(always)]
fn edge<W: Wide>(p: &V3<W>, q: &V3<W>, n: [f32; 3]) -> [f32; 3] {
    let (a, b) = (last(p, n), last(q, [-n[0], -n[1], -n[2]]));
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Never more than the points really are apart, and near it for two that are well apart.
    #[test]
    fn room_is_never_overstated() {
        let mut s = 5u64;
        let mut r = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let mut close = 0;
        for k in 0..500 {
            let off = DVec3::new(0.2, 0.3, 0.1) * (k % 7) as f64;
            let x: Vec<DVec3> = (0..16)
                .map(|i| {
                    let p = DVec3::new(r(), r(), 0.1 * r()) * 0.4 + 100.0;
                    p + if i < 8 { DVec3::ZERO } else { off }
                })
                .collect();
            let (a, b) = (
                std::array::from_fn(|i| i as u32),
                std::array::from_fn(|i| 8 + i as u32),
            );
            let mut way = [0.0; 3];
            let got = apart(&a, &b, &x, &mut way, f32::MAX);
            let near = |p: &DVec3| {
                x[8..]
                    .iter()
                    .map(|q| p.distance(*q))
                    .fold(f64::MAX, f64::min)
            };
            let want = x[..8].iter().map(near).fold(f64::MAX, f64::min);
            assert!((got as f64) < want + 1e-6, "{got} {want}");
            let along = |p: &DVec3| p.dot(DVec3::from(way.map(f64::from)));
            let low = x[..8].iter().map(along).fold(f64::MAX, f64::min);
            let high = x[8..].iter().map(along).fold(f64::MIN, f64::max);
            assert!(low - high > got as f64 - 1e-5, "{} {got}", low - high);
            close += (got as f64 > 0.5 * want) as usize;
        }
        assert!(close > 200, "{close}");
    }
}
