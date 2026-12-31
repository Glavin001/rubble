//! Distances between a point and a triangle and between two edges, and when two moving ones
//! would meet.

use glam::DVec3;

/// Which two things a pair is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    /// Point 0 against the triangle 1, 2, 3.
    Face,
    /// Edge 0–1 against edge 2–3.
    Edge,
}

/// The closest approach of a pair: A's nearest point minus B's is Σ wᵢ xᵢ.
#[derive(Clone, Copy, Debug)]
pub struct Near {
    pub w: [f64; 4],
    pub gap: f64,
    /// From B to A.
    pub n: DVec3,
    /// Both nearest points lie inside their triangle or edge, not on a border.
    pub inside: bool,
}

/// The nearest points of a pair at positions `x`.
pub fn near(kind: Kind, x: &[DVec3; 4]) -> Near {
    let (w, inside) = match kind {
        Kind::Face => on_triangle(x[0], x[1], x[2], x[3]),
        Kind::Edge => on_edges(x[0], x[1], x[2], x[3]),
    };
    let d = x[0] * w[0] + x[1] * w[1] + x[2] * w[2] + x[3] * w[3];
    let gap = d.length();
    Near {
        w,
        gap,
        n: if gap > 0.0 { d / gap } else { DVec3::ZERO },
        inside,
    }
}

/// The nearest point of triangle abc to p (Ericson's regions).
fn on_triangle(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> ([f64; 4], bool) {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return ([1.0, -1.0, 0.0, 0.0], false);
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return ([1.0, 0.0, -1.0, 0.0], false);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return ([1.0, v - 1.0, -v, 0.0], false);
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return ([1.0, 0.0, 0.0, -1.0], false);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return ([1.0, w - 1.0, 0.0, -w], false);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return ([1.0, 0.0, w - 1.0, -w], false);
    }
    let s = 1.0 / (va + vb + vc);
    let (v, w) = (vb * s, vc * s);
    ([1.0, v + w - 1.0, -v, -w], true)
}

/// The nearest points of edges p₀p₁ and q₀q₁.
fn on_edges(p0: DVec3, p1: DVec3, q0: DVec3, q1: DVec3) -> ([f64; 4], bool) {
    let (d1, d2, r) = (p1 - p0, q1 - q0, p0 - q0);
    let (a, e, f, c, b) = (
        d1.length_squared(),
        d2.length_squared(),
        d2.dot(r),
        d1.dot(r),
        d1.dot(d2),
    );
    let den = a * e - b * b;
    let mut inside = true;
    let mut clip = |v: f64| {
        inside &= v > 0.0 && v < 1.0;
        v.clamp(0.0, 1.0)
    };
    // Nearly parallel edges have a whole stretch of nearest points: take its middle.
    let s = if den > 1e-12 * a * e {
        clip((b * f - c * e) / den)
    } else {
        let (u, v) = ((-c / a).clamp(0.0, 1.0), ((b - c) / a).clamp(0.0, 1.0));
        clip(0.5 * (u + v))
    };
    let t = (b * s + f) / e;
    let t1 = clip(t);
    let s = if t1 != t {
        ((b * t1 - c) / a).clamp(0.0, 1.0)
    } else {
        s
    };
    ([1.0 - s, s, t1 - 1.0, -t1], inside)
}

/// How far the pair's plane of separation stays open: moving by `p`, the smallest height of
/// A's corners over B's along `n` at the end. Heights change evenly, so positive at both ends
/// is positive throughout, and the pair cannot cross.
pub fn clearance(kind: Kind, x: &[DVec3; 4], p: &[DVec3; 4], n: DVec3) -> f64 {
    let h: [f64; 4] = std::array::from_fn(|i| n.dot(x[i] - x[0] + p[i]));
    let (a, b) = match kind {
        Kind::Face => (h[0], h[1].max(h[2]).max(h[3])),
        Kind::Edge => (h[0].min(h[1]), h[2].max(h[3])),
    };
    a - b
}

/// The first time in [0, 1] at which the pair, each corner moving evenly by `p`, comes closer
/// than `floor` (less than its gap now), with where it is then.
///
/// Never late: each step is one that a plane between the two is seen to keep them apart for. Most
/// often that plane may turn, from across their nearest points at the step's start to across those
/// at its end. One that stands still soon cuts through things that slide or turn, and it took
/// hundreds of steps to get past.
pub fn meet(kind: Kind, x: &[DVec3; 4], p: &[DVec3; 4], floor: f64) -> Option<(f64, Near)> {
    let mean = (p[0] + p[1] + p[2] + p[3]) * 0.25;
    let q = p.map(|p| p - mean);
    let l = q.map(|q| q.length());
    let (fastest, split) = match kind {
        Kind::Face => (l[0] + l[1].max(l[2]).max(l[3]), 1),
        Kind::Edge => (l[0].max(l[1]) + l[2].max(l[3]), 2),
    };
    let mut at = near(kind, x);
    let close = 0.1 * (at.gap - floor);
    if at.gap - floor >= fastest {
        return None;
    }
    // Where they are now, and how far to try to go at once.
    let (mut t, mut now, mut far) = (0.0, *x, 1.0f64);
    for _ in 0..200 {
        // Heights over a plane that stands still change evenly.
        let mut plane = f64::MAX;
        for a in 0..split {
            for b in split..4 {
                let sinks = at.n.dot(q[b] - q[a]);
                if sinks > 0.0 {
                    plane = plane.min((at.n.dot(now[a] - now[b]) - floor) / sinks);
                }
            }
        }
        if t + plane > 1.0 {
            return None;
        }
        let sure = (0.95 * plane).max(0.9 * (at.gap - floor) / fastest);
        let mut go = far.min(1.0 - t);
        let (then, next) = loop {
            go = go.max(sure);
            let then: [DVec3; 4] = std::array::from_fn(|i| x[i] + q[i] * (t + go));
            let next = near(kind, &then);
            if go == sure || next.gap > floor && apart(split, &now, &then, [at.n, next.n], floor) {
                break (then, next);
            }
            go *= 0.3;
        };
        t += go;
        if t >= 1.0 {
            return None;
        }
        if next.gap - floor <= close {
            return Some((t, next));
        }
        // As fast as they came closer they will go on to.
        let left = 0.95 * (next.gap - floor) * go / (at.gap - next.gap);
        far = if left > 0.0 { left } else { 4.0 * go };
        (now, at) = (then, next);
    }
    Some((t, at))
}

/// Whether a plane that turns evenly from across n₀ to across n₁, while the corners go evenly from
/// `now` to `then`, keeps the first `split` of them at least `floor` from the others all the way.
fn apart(split: usize, now: &[DVec3; 4], then: &[DVec3; 4], n: [DVec3; 2], floor: f64) -> bool {
    let turn = n[1] - n[0];
    for a in 0..split {
        for b in split..4 {
            // The height of one over the other is c₀ + c₁ s + c₂ s², s from 0 to 1; between two
            // directions the turning one is shorter than 1, which makes it less than it is.
            let (r, v) = (now[a] - now[b], (then[a] - now[a]) - (then[b] - now[b]));
            let (c0, c1, c2) = (n[0].dot(r), turn.dot(r) + n[0].dot(v), turn.dot(v));
            let mut least = c0.min(c0 + c1 + c2);
            if c2 > 0.0 && c1 < 0.0 && c1 > -2.0 * c2 {
                least = least.min(c0 - c1 * c1 / (4.0 * c2));
            }
            if least < floor {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small repeatable random stream.
    fn rolls(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        }
    }
    fn four(r: &mut impl FnMut() -> f64) -> [DVec3; 4] {
        std::array::from_fn(|_| DVec3::new(r(), r(), r()))
    }

    #[test]
    fn nearest_points_beat_a_fine_search() {
        let mut r = rolls(3);
        for _ in 0..300 {
            let x = four(&mut r);
            for kind in [Kind::Face, Kind::Edge] {
                let got = near(kind, &x).gap;
                let mut best = f64::MAX;
                for i in 0..=60 {
                    for j in 0..=60 {
                        let (a, b) = (i as f64 / 60.0, j as f64 / 60.0);
                        let d = match kind {
                            Kind::Face if a + b <= 1.0 => {
                                x[0] - x[1] * (1.0 - a - b) - x[2] * a - x[3] * b
                            }
                            Kind::Face => continue,
                            Kind::Edge => x[0].lerp(x[1], a) - x[2].lerp(x[3], b),
                        };
                        best = best.min(d.length());
                    }
                }
                assert!(
                    got <= best + 1e-12 && got > best - 0.06,
                    "{kind:?} {got} {best}"
                );
            }
        }
    }

    /// Whatever moves, at the time given nothing has been closer than the floor.
    #[test]
    fn meeting_times_are_never_late() {
        let mut r = rolls(7);
        let mut met = 0;
        for _ in 0..3000 {
            let (x, p) = (four(&mut r), four(&mut r).map(|p| p * 1.5));
            for kind in [Kind::Face, Kind::Edge] {
                let floor = 0.2 * near(kind, &x).gap;
                let hit = meet(kind, &x, &p, floor);
                met += hit.is_some() as usize;
                let until = hit.map_or(1.0, |h| h.0);
                for k in 0..=200 {
                    let t = until * k as f64 / 200.0;
                    let gap = near(kind, &std::array::from_fn(|i| x[i] + p[i] * t)).gap;
                    assert!(
                        gap >= floor,
                        "{kind:?} at {t} of {until}: {gap} under {floor}"
                    );
                }
            }
        }
        assert!(met > 300, "{met}");
    }
}
