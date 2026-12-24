//! The mesh cut into patches of about eight triangles, and the close pairs of two of them.

use super::gap::{measure, At, Cell, Run, Sieve};
use super::hull::{ids, Ids};
use super::shape::Kind;
use crate::frame::FREE;
use crate::model::Tri;
use crate::simd::Grid;
use glam::DVec3;
use std::collections::BTreeMap;

/// Triangles in a patch.
const SIZE: usize = 8;

#[derive(Clone, Debug, Default)]
pub struct Patch {
    pub tris: Vec<[u32; 3]>,
    /// Every point its triangles use.
    pub points: Vec<u32>,
    /// The points and edges it answers for: each belongs to one patch.
    own_points: Vec<u32>,
    own_edges: Vec<[u32; 2]>,
    /// The frame that carries all of it, or [`FREE`].
    frame: u32,
    /// Half the thickest of its sheet (m).
    thick: f64,
    /// Too large for distances in whole numbers.
    pub large: bool,
}

/// The points, edges and triangles of a patch that are near another's box, each with the frame
/// that carries all of it, or [`FREE`], and half its gauge.
struct Few<const N: usize> {
    n: usize,
    each: [([u32; N], u32, f32); 3 * SIZE],
}

#[derive(Clone, Debug, Default)]
pub struct Patches {
    pub all: Vec<Patch>,
    pub ids: Vec<Ids>,
    /// The frame that carries each point: what one frame carries cannot meet itself.
    on: Vec<u32>,
    /// Half the sheet's gauge at each point, and the most of any (m).
    half: Vec<f32>,
    pub thickest: f64,
}

/// The box round some points.
fn bound(ids: &[u32], x: &[DVec3]) -> (DVec3, DVec3) {
    ids.iter().fold((DVec3::MAX, DVec3::MIN), |(lo, hi), &i| {
        (lo.min(x[i as usize]), hi.max(x[i as usize]))
    })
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
        for group in clusters(tris) {
            let mut p = Patch {
                tris: group.iter().map(|&t| tris[t].v).collect(),
                frame: FREE,
                ..Default::default()
            };
            for t in &p.tris {
                for c in 0..3 {
                    let (a, b) = (t[c], t[(c + 1) % 3]);
                    if !p.points.contains(&a) {
                        p.points.push(a);
                    }
                    if !std::mem::replace(&mut point_taken[a as usize], true) {
                        p.own_points.push(a);
                    }
                    let e = [a.min(b), a.max(b)];
                    if edge_taken.insert(e) {
                        p.own_edges.push(e);
                    }
                }
            }
            let half = p.points.iter().map(|&i| s.half[i as usize] as f64);
            p.thick = half.fold(0.0, f64::max);
            s.ids.push(ids(&p.points));
            s.all.push(p);
        }
        s.parted(on);
        s
    }

    /// Whether one frame carries all of both.
    pub fn as_one(&self, a: u32, b: u32) -> bool {
        let f = self.all[a as usize].frame;
        f != FREE && f == self.all[b as usize].frame
    }

    pub fn half(&self, of: &[u32]) -> f64 {
        let all = of.iter().map(|&i| self.half[i as usize] as f64);
        all.sum::<f64>() / of.len() as f64
    }

    /// The furthest apart that a pair of these two patches can touch.
    pub fn touch(&self, a: u32, b: u32) -> f64 {
        self.all[a as usize].thick + self.all[b as usize].thick
    }

    pub fn bounds(&self, p: u32, x: &[DVec3]) -> (DVec3, DVec3) {
        bound(&self.all[p as usize].points, x)
    }

    /// Points are carried by these frames now; returns the patches for which that is news.
    pub fn parted(&mut self, on: &[u32]) -> Vec<u32> {
        let mut news = Vec::new();
        for (k, p) in self.all.iter_mut().enumerate() {
            if p.points
                .iter()
                .any(|&i| self.on[i as usize] != on[i as usize])
            {
                news.push(k as u32);
            }
            let f = on[p.points[0] as usize];
            let one = p.points.iter().all(|&i| on[i as usize] == f);
            p.frame = if one { f } else { FREE };
        }
        self.on.copy_from_slice(on);
        news
    }

    /// Measure what could matter among the pairs of two patches.
    pub fn measure(
        &self,
        who: (u32, u32),
        cells: &mut [Cell],
        x: &[DVec3],
        grid: &[Grid],
        run: Run,
    ) -> f64 {
        measure(cells, self.at(who, x, grid), run) as f64
    }

    /// How to measure two patches.
    fn at<'a>(&self, (a, b): (u32, u32), x: &'a [DVec3], grid: &'a [Grid]) -> At<'a> {
        if self.all[a as usize].large || self.all[b as usize].large {
            At::Exact(x)
        } else {
            At::Grid(grid)
        }
    }

    /// Those of `from` within `reach` of a box.
    #[inline]
    fn few<const N: usize>(
        &self,
        from: impl Iterator<Item = [u32; N]>,
        near: &(DVec3, DVec3),
        reach: f64,
        x: &[DVec3],
    ) -> Few<N> {
        let mut few = Few {
            n: 0,
            each: [([0; N], FREE, 0.0); 3 * SIZE],
        };
        for ids in from {
            let (lo, hi) = bound(&ids, x);
            if (lo - near.1).max(near.0 - hi).max_element() < reach {
                let f = self.on[ids[0] as usize];
                let one = ids.iter().all(|&i| self.on[i as usize] == f);
                let half = ids.iter().map(|&i| self.half[i as usize]).sum::<f32>() / N as f32;
                few.each[few.n] = (ids, if one { f } else { FREE }, half);
                few.n += 1;
            }
        }
        few
    }

    /// List the pairs of two patches closer than touching by `margin`. Returns how much further
    /// than touching the nearest pair of all is, or less.
    pub fn list(
        &self,
        (a, b): (u32, u32),
        margin: f64,
        cells: &mut Vec<Cell>,
        x: &[DVec3],
        grid: &[Grid],
        seen: u32,
    ) -> f64 {
        cells.clear();
        let (p, q) = (&self.all[a as usize], &self.all[b as usize]);
        let same = a == b;
        // Only what is near the other patch's box can be near the patch.
        let (bp, bq) = (bound(&p.points, x), bound(&q.points, x));
        let apart = (bp.0 - bq.1).max(bq.0 - bp.1).max(DVec3::ZERO).length();
        let touch = self.touch(a, b);
        if apart - touch > margin {
            return apart - touch;
        }
        let wide = WIDE.max(2.0 * margin);
        let reach = wide + touch;
        let one = |f: u32, g: u32| f != FREE && f == g;
        let at = self.at((a, b), x, grid);
        let done = std::mem::take(cells);
        let mut faces = Sieve::new(Kind::Face, at, margin as f32, seen, done);
        for (p, q, bp, bq) in [(p, q, &bp, &bq), (q, p, &bq, &bp)]
            .into_iter()
            .take(if same { 1 } else { 2 })
        {
            let points = self.few(p.own_points.iter().map(|&i| [i]), bq, reach, x);
            let tris = self.few(q.tris.iter().copied(), bp, reach, x);
            for &(t, f, h) in &tris.each[..tris.n] {
                for &([i], g, k) in &points.each[..points.n] {
                    if !t.contains(&i) && !one(f, g) {
                        faces.add([i, t[0], t[1], t[2]], h + k);
                    }
                }
            }
        }
        let (done, near) = faces.done();
        let mut edges = Sieve::new(Kind::Edge, at, margin as f32, seen, done);
        let ours = self.few(p.own_edges.iter().copied(), &bq, reach, x);
        let theirs = self.few(q.own_edges.iter().copied(), &bp, reach, x);
        for (i, &(e, f, h)) in ours.each[..ours.n].iter().enumerate() {
            for &(o, g, k) in &theirs.each[if same { i + 1 } else { 0 }..theirs.n] {
                if !e.contains(&o[0]) && !e.contains(&o[1]) && !one(f, g) {
                    edges.add([e[0], e[1], o[0], o[1]], h + k);
                }
            }
        }
        let (done, nearer) = edges.done();
        *cells = done;
        wide.min(near.min(nearer) as f64)
    }
}

/// How much further than its margin a list looks, for how long nothing can touch.
const WIDE: f64 = 0.06;

/// Groups of up to [`SIZE`] triangles joined edge to edge.
fn clusters(tris: &[Tri]) -> Vec<Vec<usize>> {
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
        let mut group = vec![k];
        let mut at = 0;
        while at < group.len() && group.len() < SIZE {
            for &n in edges(group[at]).iter().flat_map(|e| &on[e]) {
                if group.len() < SIZE && !std::mem::replace(&mut taken[n], true) {
                    group.push(n);
                }
            }
            at += 1;
        }
        out.push(group);
    }
    out
}
