//! The mesh cut into patches of up to eight points.

use super::hull::{ids, Ids};
use crate::frame::FREE;
use crate::model::{Model, Tri};
use crate::simd::{F8, L};
use std::collections::BTreeMap;

/// The most triangles in a patch, so that all its edges fit in [`EDGES`].
const SIZE: usize = 11;
/// Rows of eight for a patch's edges and its triangles.
pub const EDGES: usize = 3;
const FACES: usize = 2;

/// A patch, all in a few cache lines. Its edges, triangles and corners are given by the places
/// of their points among its own.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub struct Patch {
    /// Its points; the lanes left over repeat them. And half the sheet's gauge at each (m).
    pub ids: Ids,
    pub half: F8,
    /// The edges and corners it answers for, each of which belongs to one patch, and its
    /// triangles, and how many there are of each.
    pub edges: [[[u8; L]; 2]; EDGES],
    pub faces: [[[u8; L]; 3]; FACES],
    pub corners: [u8; L],
    pub n: [u8; 3],
    /// The frame that carries each point, and the one that carries all, or [`FREE`]: what one
    /// frame carries cannot meet itself.
    pub on: [u32; L],
    pub frame: u32,
    /// Half the thickest of its sheet (m).
    pub thick: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Patches {
    pub all: Vec<Patch>,
    /// Their points once more, for what needs nothing else.
    pub ids: Vec<Ids>,
    /// Half the sheet's gauge at each point, and the most of any (m).
    half: Vec<f32>,
    pub thickest: f64,
}

impl Patches {
    pub fn new(m: &Model, on: &[u32]) -> Self {
        let tris = &m.tris[..];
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
            half,
            thickest,
            ..Default::default()
        };
        let mut point_taken = vec![false; points];
        let mut edge_taken = std::collections::BTreeSet::new();
        for (group, points) in clusters(tris, &m.points) {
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
                on: [FREE; L],
                frame: FREE,
                thick: half.into_iter().fold(0.0, f32::max),
            });
        }
        s.parted(on);
        s
    }

    pub fn half(&self, of: &[u32]) -> f64 {
        let all = of.iter().map(|&i| self.half[i as usize] as f64);
        all.sum::<f64>() / of.len() as f64
    }

    /// Points are carried by these frames now; returns the patches for which that is news.
    pub fn parted(&mut self, on: &[u32]) -> Vec<u32> {
        let mut news = Vec::new();
        for (k, p) in self.all.iter_mut().enumerate() {
            let now = p.ids.map(|i| on[i as usize]);
            if p.on != now {
                news.push(k as u32);
            }
            p.on = now;
            p.frame = if now == [now[0]; L] { now[0] } else { FREE };
        }
        news
    }
}

/// The lanes in use of row `i` of `n` things.
#[inline(always)]
pub fn lanes(n: u8, i: usize) -> u32 {
    (1 << (n as usize - i * L).min(L)) - 1
}

/// Things of `N` corners in rows of eight.
fn rows<const N: usize, const R: usize>(all: &[[u8; N]]) -> [[[u8; L]; N]; R] {
    assert!(all.len() <= R * L);
    let one = |r: usize, c: usize, l: usize| all.get(r * L + l).map_or(0, |v| v[c]);
    std::array::from_fn(|r| std::array::from_fn(|c| std::array::from_fn(|l| one(r, c, l))))
}

/// Groups of triangles joined edge to edge, and the points of each: up to [`SIZE`] and [`L`].
///
/// Each grows round its first triangle, and the next starts beside the last ones, in the corner
/// with the fewest ways on, so few triangles are left over by themselves. Few and round patches
/// have few neighbours.
fn clusters(tris: &[Tri], x: &[[f64; 3]]) -> Vec<(Vec<usize>, Vec<u32>)> {
    let edges = |k: usize| {
        let v = tris[k].v;
        [[v[0], v[1]], [v[1], v[2]], [v[2], v[0]]].map(|[a, b]| [a.min(b), a.max(b)])
    };
    let mut on: BTreeMap<[u32; 2], Vec<usize>> = BTreeMap::new();
    for k in 0..tris.len() {
        let mut add = |e| on.entry(e).or_default().push(k);
        edges(k).into_iter().for_each(&mut add);
    }
    let beside: Vec<Vec<usize>> = (0..tris.len())
        .map(|k| {
            let all = edges(k).into_iter().flat_map(|e| &on[&e]);
            all.copied().filter(|&t| t != k).collect()
        })
        .collect();
    // How wide some points are: the sides of the box round them.
    let wide = |points: &[u32], more: &[u32]| {
        let side = |c: usize| {
            let all = points.iter().chain(more).map(|&i| x[i as usize][c]);
            let (lo, hi) = all.fold((f64::MAX, f64::MIN), |(l, h), v| (l.min(v), h.max(v)));
            hi - lo
        };
        side(0) + side(1) + side(2)
    };
    let mut taken = vec![false; tris.len()];
    let free = |t: usize, taken: &[bool]| beside[t].iter().filter(|&&u| !taken[u]).count();
    let (mut out, mut front, mut first) = (Vec::new(), Vec::<usize>::new(), 0);
    loop {
        front.retain(|&t| !taken[t]);
        while first < tris.len() && taken[first] {
            first += 1;
        }
        let next = front.iter().copied().min_by_key(|&t| (free(t, &taken), t));
        let Some(k) = next.or((first < tris.len()).then_some(first)) else {
            break;
        };
        taken[k] = true;
        let (mut group, mut points) = (vec![k], tris[k].v.to_vec());
        while group.len() < SIZE {
            let new = |t: usize| tris[t].v.iter().filter(|i| !points.contains(i)).count();
            let near = group.iter().flat_map(|&t| &beside[t]).copied();
            let next = near.filter(|&t| !taken[t]).min_by(|&s, &t| {
                let key = |t: usize| (new(t), free(t, &taken));
                let width = |t: usize| wide(&points, &tris[t].v);
                key(s)
                    .cmp(&key(t))
                    .then_with(|| width(s).total_cmp(&width(t)))
            });
            let Some(t) = next.filter(|&t| points.len() + new(t) <= L) else {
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
        let on = group.iter().flat_map(|&t| &beside[t]).copied();
        front.extend(on.filter(|&t| !taken[t]));
        out.push((group, points));
    }
    out
}
