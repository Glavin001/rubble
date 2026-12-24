//! The mesh cut into patches of up to eight points, and the close pairs of two of them.

use super::gap::{edge, face, SLOP};
use super::hull::{bounds, ids, Ids};
use super::press::Name;
use super::shape::Kind;
use crate::frame::FREE;
use crate::model::Tri;
use crate::simd::{Wide, F8, L, V3};
use crate::wide;
use glam::DVec3;
use std::collections::BTreeMap;

/// The most triangles in a patch, so that all its edges fit in [`EDGES`].
const SIZE: usize = 11;
/// Rows of eight for a patch's edges and its triangles.
const EDGES: usize = 3;
const FACES: usize = 2;
/// A patch with triangles as large as a wall's is measured no better than to this (m).
const COARSE: f32 = 1e-4;

/// A patch, all in three cache lines. Its edges, triangles and corners are given by the places
/// of their points among its own.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub struct Patch {
    /// Its points; the lanes left over repeat them. And half the sheet's gauge at each (m).
    ids: Ids,
    half: F8,
    /// The edges and corners it answers for, each of which belongs to one patch, and its
    /// triangles, and how many there are of each.
    edges: [[[u8; L]; 2]; EDGES],
    faces: [[[u8; L]; 3]; FACES],
    corners: [u8; L],
    n: [u8; 3],
    /// Too large for distances in whole numbers.
    pub large: bool,
    /// The frame that carries all of it, or [`FREE`].
    frame: u32,
    /// Half the thickest of its sheet (m).
    thick: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Patches {
    pub all: Vec<Patch>,
    /// Their points once more, for what needs nothing else.
    pub ids: Vec<Ids>,
    /// The frame that carries each point: what one frame carries cannot meet itself.
    on: Vec<u32>,
    /// Half the sheet's gauge at each point, and the most of any (m).
    half: Vec<f32>,
    pub thickest: f64,
}

/// A pair closer than was asked: by how much its gap is over touching, its gap, and the gap at
/// which it touches (m).
#[derive(Clone, Copy, Debug)]
pub struct Found {
    pub over: f32,
    pub gap: f32,
    pub touch: f32,
    pub name: Name,
}

impl Patches {
    pub fn new(tris: &[Tri], on: &[u32]) -> Self {
        let points = on.len();
        let mut half = vec![(0.0, 0.0); points];
        for t in tris {
            for &i in &t.v {
                half[i as usize].0 += 0.5 * t.thick;
                half[i as usize].1 += 1.0;
            }
        }
        let half: Vec<f32> = half
            .iter()
            .map(|&(s, n)| if n > 0.0 { (s / n) as f32 } else { 0.0 })
            .collect();
        let thickest = half.iter().fold(0.0, |a: f32, &b| a.max(b)) as f64;
        let mut s = Patches {
            on: vec![FREE; points],
            half,
            thickest,
            ..Default::default()
        };
        let mut point_taken = vec![false; points];
        let mut edge_taken = std::collections::BTreeSet::new();
        for (group, points) in clusters(tris) {
            let place = |i: u32| points.iter().position(|&p| p == i).unwrap() as u8;
            let (mut faces, mut edges, mut corners) = (Vec::new(), Vec::new(), Vec::new());
            for t in group.iter().map(|&t| tris[t].v) {
                faces.push(t.map(place));
                for c in 0..3 {
                    let (a, b) = (t[c], t[(c + 1) % 3]);
                    if !std::mem::replace(&mut point_taken[a as usize], true) {
                        corners.push([place(a)]);
                    }
                    let e = [a.min(b), a.max(b)];
                    if edge_taken.insert(e) {
                        edges.push(e.map(place));
                    }
                }
            }
            let ids = ids(&points);
            let half = ids.map(|i| s.half[i as usize]);
            s.ids.push(ids);
            s.all.push(Patch {
                ids,
                half: F8(half),
                n: [edges.len(), faces.len(), corners.len()].map(|n| n as u8),
                edges: rows(&edges),
                faces: rows(&faces),
                corners: rows::<1, 1>(&corners)[0][0],
                large: false,
                frame: FREE,
                thick: half.into_iter().fold(0.0, f32::max),
            });
        }
        s.parted(on);
        s
    }

    /// Whether one frame carries all of both.
    pub fn as_one(&self, a: u32, b: u32) -> bool {
        let f = self.all[a as usize].frame;
        f != FREE && f == self.all[b as usize].frame
    }
    pub fn large(&self, a: u32, b: u32) -> bool {
        self.all[a as usize].large || self.all[b as usize].large
    }

    pub fn half(&self, of: &[u32]) -> f64 {
        let all = of.iter().map(|&i| self.half[i as usize] as f64);
        all.sum::<f64>() / of.len() as f64
    }

    /// The furthest apart that a pair of these two patches can touch.
    pub fn touch(&self, a: u32, b: u32) -> f64 {
        (self.all[a as usize].thick + self.all[b as usize].thick) as f64
    }

    /// The box round a patch.
    pub fn bounds(&self, p: u32, x: &[DVec3]) -> (DVec3, DVec3) {
        let all = self.ids[p as usize].iter().map(|&i| x[i as usize]);
        all.fold((DVec3::MAX, DVec3::MIN), |(lo, hi), x| {
            (lo.min(x), hi.max(x))
        })
    }

    /// Points are carried by these frames now; returns the patches for which that is news.
    pub fn parted(&mut self, on: &[u32]) -> Vec<u32> {
        let mut news = Vec::new();
        for (k, p) in self.all.iter_mut().enumerate() {
            if p.ids.iter().any(|&i| self.on[i as usize] != on[i as usize]) {
                news.push(k as u32);
            }
            let f = on[p.ids[0] as usize];
            let one = p.ids.iter().all(|&i| on[i as usize] == f);
            p.frame = if one { f } else { FREE };
        }
        self.on.copy_from_slice(on);
        news
    }

    /// Find the pairs of two patches closer than touching by `margin`. Returns how much further
    /// than touching the nearest of all is at least, or `wide` if that is less.
    pub fn close(
        &self,
        (a, b): (u32, u32),
        margin: f32,
        wide: f32,
        x: &[DVec3],
        found: &mut Vec<Found>,
    ) -> f32 {
        let (p, q) = (&self.all[a as usize], &self.all[b as usize]);
        let off = if self.large(a, b) { COARSE } else { SLOP };
        // From a point of the smaller one, so that the distances of near things are small.
        let from = x[if p.large { q.ids[0] } else { p.ids[0] } as usize];
        found.clear();
        let look = Look {
            from,
            margin: margin + off,
            wide,
            same: a == b,
            reach: wide + self.touch(a, b) as f32,
        };
        let near = close([p, q], look, &self.on, x, found);
        found.iter_mut().for_each(|f| f.over -= off);
        near - off
    }
}

/// How to look for pairs.
#[derive(Clone, Copy)]
pub struct Look {
    from: DVec3,
    margin: f32,
    wide: f32,
    same: bool,
    /// How far a thing may be from the other patch's box to matter.
    reach: f32,
}

wide!(
    fn close = close_all(
        who: [&Patch; 2],
        k: Look,
        on: &[u32],
        x: &[DVec3],
        found: &mut Vec<Found>,
    ) -> f32
);

#[inline(always)]
fn close_all<W: Wide>(
    who: [&Patch; 2],
    k: Look,
    on: &[u32],
    x: &[DVec3],
    found: &mut Vec<Found>,
) -> f32 {
    let [one, two] = who;
    let p: (V3<W>, W) = (W::vectors(x, &one.ids, k.from), W::load(&one.half));
    let q: (V3<W>, W) = (W::vectors(x, &two.ids, k.from), W::load(&two.half));
    let (pbox, qbox) = (bounds(&p.0), bounds(&q.0));
    let mut nearest = k.wide;
    let carried = |v: &[u32; 4]| {
        let f = on[v[0] as usize];
        f != FREE && v.iter().all(|&i| on[i as usize] == f)
    };
    // The edges of two, each with half its gauge.
    for (i, e) in one.edges[..(one.n[0] as usize).div_ceil(L)]
        .iter()
        .enumerate()
    {
        let ((a, h), (b, g)) = (W::turn(p, &e[0]), W::turn(p, &e[1]));
        let mine = within([a, b], &qbox, k.reach) & lanes(one.n[0], i);
        if mine == 0 {
            continue;
        }
        let (d, half) = (b - a, (h + g) / W::all(2.0));
        // Of one patch, each pair once.
        let rows = if k.same {
            i + 1
        } else {
            (two.n[0] as usize).div_ceil(L)
        };
        for (j, f) in two.edges[..rows].iter().enumerate() {
            let ((c, h), (g, r)) = (W::turn(q, &f[0]), W::turn(q, &f[1]));
            let mut theirs = within([c, g], &pbox, k.reach) & lanes(two.n[0], j);
            let (c, g) = (Lanes::of(c), Lanes::of(g));
            let their = ((h + r) / W::all(2.0)).lanes();
            while theirs != 0 {
                let l = theirs.trailing_zeros() as usize;
                theirs &= theirs - 1;
                let start = c.at::<W>(l);
                let gap = edge(d, g.at::<W>(l) - start, a - start).sqrt();
                let touch = half + W::all(their[l]);
                let mut own = mine;
                if k.same && i == j {
                    own &= !0 << (l + 1);
                }
                let t = f.map(|v| two.ids[v[l] as usize]);
                nearest = keep(gap, touch, own, nearest, k, found, |m| {
                    let s = e.map(|v| one.ids[v[m] as usize]);
                    // Each pair is always written the same way.
                    let ([a, b], [c, d]) = (s.min(t), s.max(t));
                    let v = [a, b, c, d];
                    let apart = a != c && a != d && b != c && b != d;
                    (apart && !carried(&v)).then_some((v, Kind::Edge))
                });
            }
        }
    }
    // The corners of each against the triangles of the other.
    let ways = [(one, p, pbox, two, q, qbox), (two, q, qbox, one, p, pbox)];
    for &(one, p, pbox, two, q, qbox) in &ways[..if k.same { 1 } else { 2 }] {
        let (at, thick) = W::turn(p, &one.corners);
        let near = within([at], &qbox, k.reach) & lanes(one.n[2], 0);
        if near == 0 {
            continue;
        }
        let (at, thick) = (Lanes::of(at), thick.lanes());
        for (i, t) in two.faces[..(two.n[1] as usize).div_ceil(L)]
            .iter()
            .enumerate()
        {
            let ((a, r), (b, s), (c, u)) =
                (W::turn(q, &t[0]), W::turn(q, &t[1]), W::turn(q, &t[2]));
            let mine = within([a, b, c], &pbox, k.reach) & lanes(two.n[1], i);
            if mine == 0 {
                continue;
            }
            let (d, g, half) = (b - a, c - a, (r + s + u) / W::all(3.0));
            let mut theirs = near;
            while theirs != 0 {
                let l = theirs.trailing_zeros() as usize;
                theirs &= theirs - 1;
                let gap = face(at.at::<W>(l) - a, d, g).sqrt();
                let touch = half + W::all(thick[l]);
                let i = one.ids[one.corners[l] as usize];
                nearest = keep(gap, touch, mine, nearest, k, found, |m| {
                    let [a, b, c] = t.map(|v| two.ids[v[m] as usize]);
                    let v = [i, a, b, c];
                    (!v[1..].contains(&i) && !carried(&v)).then_some((v, Kind::Face))
                });
            }
        }
    }
    nearest
}

/// Keep those of the lanes `own` that are closer than asked, if they have a name: they share no
/// point and no one frame carries both. Returns how near the nearest is now.
#[inline(always)]
fn keep<W: Wide>(
    gap: W,
    touch: W,
    own: u32,
    mut nearest: f32,
    k: Look,
    found: &mut Vec<Found>,
    name: impl Fn(usize) -> Option<Name>,
) -> f32 {
    let over = gap - touch;
    let mut hits = W::bits(W::all(nearest.max(k.margin)).gt(over)) & own;
    if hits == 0 {
        return nearest;
    }
    let (over, gap, touch) = (over.lanes(), gap.lanes(), touch.lanes());
    while hits != 0 {
        let m = hits.trailing_zeros() as usize;
        hits &= hits - 1;
        let Some(name) = name(m) else { continue };
        nearest = nearest.min(over[m]);
        if over[m] < k.margin {
            found.push(Found {
                over: over[m],
                gap: gap[m],
                touch: touch[m],
                name,
            });
        }
    }
    nearest
}

/// The lanes in use of row `i` of `n` things.
#[inline(always)]
fn lanes(n: u8, i: usize) -> u32 {
    (1 << (n as usize - i * L).min(L)) - 1
}

/// Eight vectors to take one at a time from.
struct Lanes([[f32; L]; 3]);
impl Lanes {
    #[inline(always)]
    fn of<W: Wide>(v: V3<W>) -> Self {
        Lanes([v.x.lanes(), v.y.lanes(), v.z.lanes()])
    }
    #[inline(always)]
    fn at<W: Wide>(&self, l: usize) -> V3<W> {
        V3::all([self.0[0][l], self.0[1][l], self.0[2][l]])
    }
}

/// Which of eight things with these corners are within `reach` of a box.
#[inline(always)]
fn within<W: Wide, const N: usize>(
    c: [V3<W>; N],
    (lo, hi): &([f32; 3], [f32; 3]),
    reach: f32,
) -> u32 {
    let (mut least, mut most) = (c[0], c[0]);
    for v in &c[1..] {
        least = V3 {
            x: least.x.min(v.x),
            y: least.y.min(v.y),
            z: least.z.min(v.z),
        };
        most = V3 {
            x: most.x.max(v.x),
            y: most.y.max(v.y),
            z: most.z.max(v.z),
        };
    }
    let out = |a: W, b: W, c: usize| (a - W::all(hi[c])).max(W::all(lo[c]) - b);
    let far = out(least.x, most.x, 0)
        .max(out(least.y, most.y, 1))
        .max(out(least.z, most.z, 2));
    W::bits(W::all(reach).gt(far))
}

/// Things of `N` corners in rows of eight.
fn rows<const N: usize, const R: usize>(all: &[[u8; N]]) -> [[[u8; L]; N]; R] {
    assert!(all.len() <= R * L);
    let one = |r: usize, c: usize, l: usize| all.get(r * L + l).map_or(0, |v| v[c]);
    std::array::from_fn(|r| std::array::from_fn(|c| std::array::from_fn(|l| one(r, c, l))))
}

/// Groups of triangles joined edge to edge, and the points of each: up to [`SIZE`] and [`L`].
fn clusters(tris: &[Tri]) -> Vec<(Vec<usize>, Vec<u32>)> {
    let mut on: BTreeMap<[u32; 2], Vec<usize>> = BTreeMap::new();
    let edges = |k: usize| {
        let v = tris[k].v;
        [[v[0], v[1]], [v[1], v[2]], [v[2], v[0]]].map(|[a, b]| [a.min(b), a.max(b)])
    };
    (0..tris.len()).for_each(|k| {
        edges(k)
            .into_iter()
            .for_each(|e| on.entry(e).or_default().push(k))
    });
    let mut taken = vec![false; tris.len()];
    let mut out = Vec::new();
    for k in 0..tris.len() {
        if std::mem::replace(&mut taken[k], true) {
            continue;
        }
        let (mut group, mut points) = (vec![k], tris[k].v.to_vec());
        // Next is always whichever neighbour brings the fewest points, so patches stay round.
        while group.len() < SIZE {
            let new = |t: &usize| tris[*t].v.iter().filter(|i| !points.contains(i)).count();
            let near = group.iter().flat_map(|&t| edges(t)).flat_map(|e| &on[&e]);
            let next = near.filter(|&&t| !taken[t]).min_by_key(|t| new(t));
            let Some(&t) = next.filter(|t| points.len() + new(t) <= L) else {
                break;
            };
            taken[t] = true;
            group.push(t);
            for i in tris[t].v {
                if !points.contains(&i) {
                    points.push(i);
                }
            }
        }
        out.push((group, points));
    }
    out
}
