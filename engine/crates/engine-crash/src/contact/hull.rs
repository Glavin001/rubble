//! A patch as so many points: how they move, how their shape changes, and how far apart two
//! patches are at least, without looking at their triangles.

use crate::simd::{Wide, F8, L, V3};
use crate::wide;
use glam::DVec3;

/// The most points a patch has, in eights.
const EIGHTS: usize = 2;
/// Tries at a plane between two patches.
const TURNS: usize = 6;

/// A patch's points; the lanes left over repeat them.
pub type Ids = [[u32; L]; EIGHTS];

pub fn ids(points: &[u32]) -> Ids {
    assert!(points.len() <= EIGHTS * L);
    let one = |k: usize, i: usize| points[(k * L + i) % points.len()];
    std::array::from_fn(|k| std::array::from_fn(|i| one(k, i)))
}

/// How some points move: the mean velocity, and the fastest that any goes against that (m/s).
#[derive(Clone, Copy, Debug, Default)]
pub struct Stir {
    pub mean: DVec3,
    pub stir: f64,
}

wide!(
    /// How each of the patches `who` moves.
    fn stir = stir_all(who: &[u32], ids: &[Ids], v: &[DVec3], to: &mut [Stir])
);

#[inline(always)]
fn stir_all<W: Wide>(who: &[u32], ids: &[Ids], v: &[DVec3], to: &mut [Stir]) {
    for &p in who {
        let ids = &ids[p as usize];
        let from = v[ids[0][0] as usize];
        let all = [W::vectors(v, &ids[0], from), W::vectors(v, &ids[1], from)];
        let mean = middle(&all);
        let top = furthest(&all, &[V3::all(mean.to_array()); EIGHTS]);
        to[p as usize] = Stir {
            mean: from + mean.as_dvec3(),
            // For rounding.
            stir: top as f64 * (1.0 + 1e-5),
        };
    }
}

#[inline(always)]
fn middle<W: Wide>(all: &[V3<W>; EIGHTS]) -> glam::Vec3 {
    let sum = all[0] + all[1];
    glam::vec3(sum.x.sum(), sum.y.sum(), sum.z.sum()) / (EIGHTS * L) as f32
}

/// How far the furthest is from where it should be.
#[inline(always)]
fn furthest<W: Wide>(all: &[V3<W>; EIGHTS], from: &[V3<W>; EIGHTS]) -> f32 {
    let (d, e) = (all[0] - from[0], all[1] - from[1]);
    let top = d.dot(d).max(e.dot(e));
    (-(-top).least()).sqrt()
}

/// A patch's points about their middle (m), and the box round them.
#[derive(Clone, Copy, Debug)]
pub struct Cloud {
    at: [[F8; 3]; EIGHTS],
    lo: [f32; 3],
    hi: [f32; 3],
}

impl Default for Cloud {
    fn default() -> Self {
        Cloud {
            at: [[F8::all(f32::MAX); 3]; EIGHTS],
            lo: [f32::MAX; 3],
            hi: [f32::MIN; 3],
        }
    }
}

impl Cloud {
    /// Never taken.
    pub fn is_none(&self) -> bool {
        self.lo[0] == f32::MAX
    }
}

wide!(
    /// The cloud of a patch's points at `x`; returns their middle, and how far any has moved
    /// about it since the cloud was `was`.
    fn shape = shape_all(ids: &Ids, x: &[DVec3], was: &Cloud, now: &mut Cloud) -> (DVec3, f64)
);

#[inline(always)]
fn shape_all<W: Wide>(ids: &Ids, x: &[DVec3], was: &Cloud, now: &mut Cloud) -> (DVec3, f64) {
    let from = x[ids[0][0] as usize];
    let all: [V3<W>; EIGHTS] = [W::vectors(x, &ids[0], from), W::vectors(x, &ids[1], from)];
    let mid = middle(&all);
    let off = V3::all(mid.to_array());
    let all = [all[0] - off, all[1] - off];
    let moved = furthest(&all, &[V3::load(&was.at[0]), V3::load(&was.at[1])]);
    let [p, q] = all;
    p.store(&mut now.at[0]);
    q.store(&mut now.at[1]);
    let (lo, hi) = (
        [p.x.min(q.x), p.y.min(q.y), p.z.min(q.z)],
        [p.x.max(q.x), p.y.max(q.y), p.z.max(q.z)],
    );
    for c in 0..3 {
        now.lo[c] = lo[c].least();
        now.hi[c] = -(-hi[c]).least();
    }
    (from + mid.as_dvec3(), moved as f64)
}

/// How far apart `a` and `b` are at least, their middles `d` apart: by the boxes round them if
/// that is `enough`, else by the room between two planes across `way`, turned a few times
/// towards the widest there is.
pub fn apart(a: &Cloud, b: &Cloud, d: [f32; 3], way: &mut [f32; 3], enough: f32) -> f32 {
    let room = |c: usize| (a.lo[c] + d[c] - b.hi[c]).max(b.lo[c] - a.hi[c] - d[c]);
    let boxes = (0..3).map(|c| room(c).max(0.0).powi(2)).sum::<f32>().sqrt();
    if boxes > enough {
        return boxes;
    }
    planes(a, b, d, way).max(boxes)
}

wide!(
    fn planes = planes_all(a: &Cloud, b: &Cloud, d: [f32; 3], way: &mut [f32; 3]) -> f32
);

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

/// The furthest point of `a` against `n`.
#[inline(always)]
fn last<W: Wide>(a: &Cloud, n: [f32; 3]) -> [f32; 3] {
    let way = V3::<W>::all(n);
    let (u, v) = (V3::load(&a.at[0]).dot(way), V3::load(&a.at[1]).dot(way));
    let least = W::all(u.min(v).least());
    let over = W::bits(u.gt(least)) | W::bits(v.gt(least)) << L;
    let k = (!over).trailing_zeros() as usize % (EIGHTS * L);
    let [x, y, z] = &a.at[k / L];
    [x.0[k % L], y.0[k % L], z.0[k % L]]
}

/// The point of all `a`'s less all `b`'s furthest against `n`.
#[inline(always)]
fn edge<W: Wide>(a: &Cloud, b: &Cloud, d: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let (p, q) = (last::<W>(a, n), last::<W>(b, [-n[0], -n[1], -n[2]]));
    [p[0] - q[0] + d[0], p[1] - q[1] + d[1], p[2] - q[2] + d[2]]
}

#[inline(always)]
fn planes_all<W: Wide>(a: &Cloud, b: &Cloud, d: [f32; 3], way: &mut [f32; 3]) -> f32 {
    let mut n = if *way == [0.0; 3] { unit(d) } else { *way };
    // Nears the nearest there is.
    let mut near = edge::<W>(a, b, d, n);
    let mut most = f32::MIN;
    for turn in 0..TURNS {
        let e = if turn == 0 {
            near
        } else {
            edge::<W>(a, b, d, n)
        };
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
    most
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
        let ids = ids(&(0..10).collect::<Vec<_>>());
        let mut close = 0;
        for k in 0..500 {
            let off = DVec3::new(0.2, 0.3, 0.1) * (k % 7) as f64;
            let mut some = |o: DVec3| -> Vec<DVec3> {
                (0..10)
                    .map(|_| DVec3::new(r(), r(), 0.1 * r()) * 0.4 + o)
                    .collect()
            };
            let (p, q) = (some(DVec3::ZERO), some(off));
            let cloud = |x: &[DVec3]| {
                let mut c = Cloud::default();
                let (mid, _) = shape(&ids, x, &Cloud::default(), &mut c);
                (c, mid)
            };
            let ((a, m), (b, n)) = (cloud(&p), cloud(&q));
            let mut way = [0.0; 3];
            let got = apart(&a, &b, (m - n).as_vec3().to_array(), &mut way, f32::MAX);
            let near = |p: &DVec3| q.iter().map(|q| p.distance(*q)).fold(f64::MAX, f64::min);
            let want = p.iter().map(near).fold(f64::MAX, f64::min);
            assert!((got as f64) < want + 1e-6, "{got} {want}");
            close += (got as f64 > 0.5 * want) as usize;
        }
        assert!(close > 200, "{close}");
    }
}
