//! Which pairs planes keep apart all through a step, eight at a time.
//!
//! Between two things that do not touch there is a plane across the line between their nearest
//! points. Heights over it change evenly, so until the first corner reaches it neither passes;
//! by then another plane lies between them, across the line that is the shortest then. If a few
//! planes one after another last to the end of the step, the pair is clear. That holds whatever
//! the planes are, so what this calls clear is, to the rounding of 32-bit numbers; what it does
//! not may be too.

use super::shape::Kind;
use crate::simd::{Wide, V3};

/// Rounding of a height, as a share of how long things are.
const ROUND: f32 = 1e-6;
/// Planes tried one after another.
const PLANES: usize = 8;

/// Which of eight pairs may come closer than `keep` in a step that takes their points from `x` by
/// `go`.
#[inline(always)]
pub fn unclear<W: Wide>(kind: Kind, x: [V3<W>; 4], go: [V3<W>; 4], keep: W) -> u32 {
    // All from a point of the second thing, the first's points before those of the second.
    let (o, [a, b, c]) = match kind {
        Kind::Face => (1, [0, 2, 3]),
        Kind::Edge => (2, [0, 1, 3]),
    };
    let (mut p, mut q, mut r) = (x[a] - x[o], x[b] - x[o], x[c] - x[o]);
    let (vp, vq, vr) = (go[a] - go[o], go[b] - go[o], go[c] - go[o]);
    let size = p.dot(p).max(q.dot(q)).max(r.dot(r)).sqrt()
        + vp.dot(vp).max(vq.dot(vq)).max(vr.dot(vr)).sqrt();
    let keep = keep + size * ROUND;
    let (none, whole) = (W::zero(), W::all(1.0));
    // The time that is left, and the lanes whose pairs are not seen through it.
    let (mut left, mut open) = (whole, 0xff);
    for _ in 0..PLANES {
        let n = match kind {
            Kind::Face => off_face(p, q, r),
            Kind::Edge => off_edge(p, q - p, r),
        };
        let n = n.scale(whole / n.dot(n).sqrt());
        // Heights over the plane through that point, and how they change.
        let (hp, hq, hr) = (n.dot(p) - keep, n.dot(q), n.dot(r));
        let (wp, wq, wr) = (n.dot(vp), n.dot(vq), n.dot(vr));
        let lasts = match kind {
            Kind::Face => until(hp, wp)
                .min(until(hp - hq, wp - wq))
                .min(until(hp - hr, wp - wr)),
            Kind::Edge => until(hp, wp)
                .min(until(hq - keep, wq))
                .min(until(hp - hr, wp - wr))
                .min(until(hq - keep - hr, wq - wr)),
        };
        open &= !W::bits(lasts.gt(left));
        if open == 0 {
            break;
        }
        let go = W::pick(lasts.gt(none), lasts, none).min(left) * 0.95;
        left = left - go;
        p = p + vp.scale(go);
        q = q + vq.scale(go);
        r = r + vr.scale(go);
    }
    open
}

/// How long a height lasts that changes at this speed: for ever if it grows; no time if it is
/// none now.
#[inline(always)]
fn until<W: Wide>(h: W, w: W) -> W {
    let lasts = W::pick(W::zero().gt(w), -h / w, W::all(f32::MAX));
    W::pick(h.gt(W::zero()), lasts, W::zero())
}

#[inline(always)]
fn unit<W: Wide>(t: W) -> W {
    t.max(W::zero()).min(W::all(1.0))
}

/// From the nearest point of the edge 0–e to `p`.
#[inline(always)]
fn off_side<W: Wide>(p: V3<W>, e: V3<W>) -> V3<W> {
    p - e.scale(unit(p.dot(e) / e.dot(e).max(W::all(1e-20))))
}

/// From the nearest point of the triangle 0, b, c to `p`.
#[inline(always)]
fn off_face<W: Wide>(p: V3<W>, b: V3<W>, c: V3<W>) -> V3<W> {
    let n = b.cross(c);
    let (wc, wb) = (b.cross(p).dot(n), p.cross(c).dot(n));
    let out = wc.min(wb).min(n.dot(n) - wb - wc);
    let (d, e, f) = (off_side(p, b), off_side(p, c), off_side(p - b, c - b));
    let near = V3::pick(d.dot(d).gt(e.dot(e)), e, d);
    let near = V3::pick(near.dot(near).gt(f.dot(f)), f, near);
    // Over its inside, whichever way it faces.
    let up = V3::pick(p.dot(n).gt(W::zero()), n, -n);
    V3::pick(out.gt(W::zero()), up, near)
}

/// From the nearest point of the edge 0–e to that of the edge along `d` from `r`.
#[inline(always)]
fn off_edge<W: Wide>(r: V3<W>, d: V3<W>, e: V3<W>) -> V3<W> {
    let (a, l, b, c, f) = (d.dot(d), e.dot(e), d.dot(e), d.dot(r), e.dot(r));
    let den = a * l - b * b;
    let s = unit((b * f - c * l) / den.max(W::all(1e-24)));
    let t = unit((b * s + f) / l.max(W::all(1e-20)));
    // Where that one had to stop short, the nearest to its end.
    let s = unit((b * t - c) / a.max(W::all(1e-20)));
    r + d.scale(s) - e.scale(t)
}

#[cfg(test)]
mod tests {
    use super::super::shape::{meet, near};
    use super::*;
    use crate::simd::{Plain, F8, L};
    use glam::DVec3;

    /// Nothing that meets is called clear, and most that is far enough is.
    #[test]
    fn what_meets_is_never_clear() {
        let mut s = 17u64;
        let mut r = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        for (flat, fast) in [(1.0, 0.4), (1e-2, 0.1), (1e-4, 1e-2), (1e-2, 1e-3)] {
            for kind in [Kind::Face, Kind::Edge] {
                let n = 4000;
                let mut one = |s: f64| DVec3::new(r(), s * r(), r());
                let x: Vec<DVec3> = (0..4 * n).map(|_| one(flat) + 1e3).collect();
                let v: Vec<DVec3> = x.iter().map(|_| one(1.0) * fast).collect();
                let ids = |k: usize| std::array::from_fn::<u32, 4, _>(|c| (4 * k + c) as u32);
                let gap = |k: usize| near(kind, &ids(k).map(|i| x[i as usize])).gap;
                let floor: Vec<f64> = (0..n).map(|k| gap(k).min(1e-4) * 0.9).collect();
                let mut left = Vec::new();
                for k in (0..n).step_by(L) {
                    let lanes = |c: usize| std::array::from_fn(|l| (4 * (k + l) + c) as u32);
                    let from = x[4 * k];
                    let at = [0, 1, 2, 3].map(|c| Plain::vectors(&x, &lanes(c), from));
                    let go = [0, 1, 2, 3].map(|c| Plain::vectors(&v, &lanes(c), DVec3::ZERO));
                    let keep = F8(std::array::from_fn(|l| floor[k + l] as f32));
                    let open = unclear(kind, at, go, Plain::load(&keep) + 3e-7 * 3.0);
                    left.extend((0..L).filter(|l| open >> l & 1 == 1).map(|l| k + l));
                }
                let (mut meets, mut late) = (0, left.iter().peekable());
                for k in 0..n {
                    let at = |t: f64| ids(k).map(|i| x[i as usize] + v[i as usize] * t);
                    let go = ids(k).map(|i| v[i as usize]);
                    meets += meet(kind, &at(0.0), &go, floor[k]).is_some() as usize;
                    if late.next_if_eq(&&k).is_some() {
                        continue;
                    }
                    for t in 0..=100 {
                        let gap = near(kind, &at(t as f64 / 100.0)).gap;
                        assert!(gap > floor[k], "{kind:?} {flat} {fast}: {gap} {}", floor[k]);
                    }
                }
                assert!(
                    left.len() < 2 * meets + n / 50,
                    "{kind:?} {flat} {fast}: {} asked, {meets} meet",
                    left.len()
                );
            }
        }
    }
}
