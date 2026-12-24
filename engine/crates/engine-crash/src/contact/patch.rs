//! Which pairs could touch, kept up to date only as fast as the metal moves.
//!
//! The mesh is cut into patches of about eight triangles. Two patches near each other hold a
//! list of their close pairs, complete out to a margin. Each step adds up the most any point
//! of either can have moved relative to the other; the list is good until that reaches the
//! margin. So a car flying at 200 km/h costs nothing, and a crushed corner is looked at as
//! often as it needs.

use super::shape::{near, Kind};
use crate::model::Tri;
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
    /// The most any of its points has moved against its mean motion, added up (m), and will
    /// in the step ahead.
    stir: f64,
    ahead: f64,
    /// Mean velocity this step, and box.
    mean: DVec3,
    lo: DVec3,
    hi: DVec3,
}

/// A pair near enough to watch.
#[derive(Clone, Copy, Debug)]
pub struct Pair {
    pub kind: Kind,
    pub v: [u32; 4],
    /// The gap at which the two sheets' faces touch: half of each gauge (m).
    pub touch: f64,
    /// The spring between them: slack from this gap (m), its stiffness (N/m, 0 when idle), and
    /// the energy it has taken and not yet given back (J).
    pub slack: f64,
    pub k: f64,
    pub bank: f64,
}

/// Where a pair was last seen: which watch and which of its pairs, and the watch's patches,
/// which find it again if the lists have changed.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub at: (u32, u32),
    pub who: (u32, u32),
    pub kind: Kind,
}

/// Two patches near each other.
#[derive(Clone, Debug)]
pub struct Watch {
    pub a: u32,
    pub b: u32,
    pub pairs: Vec<Pair>,
    /// The pairs left out are further apart than touching by at least this.
    margin: f64,
    stir: [f64; 2],
    drift: DVec3,
}

#[derive(Clone, Debug, Default)]
pub struct Patches {
    pub patches: Vec<Patch>,
    pub watches: Vec<Watch>,
    /// Half the sheet's gauge at each point (m).
    pub half: Vec<f64>,
    /// How much further the patches may move before the list of watches is stale.
    left: f64,
    thickest: f64,
    /// Lists made, for the benchmark.
    pub renewed: u64,
}

/// Patches closer than this are watched (m).
const REACH: f64 = 0.06;

impl Patches {
    pub fn new(tris: &[Tri], x: &[DVec3]) -> Self {
        let mut half = vec![(0.0, 0.0); x.len()];
        for t in tris {
            for &i in &t.v {
                half[i as usize].0 += 0.5 * t.thick;
                half[i as usize].1 += 1.0;
            }
        }
        let half: Vec<f64> = half
            .iter()
            .map(|&(s, n)| if n > 0.0 { s / n } else { 0.0 })
            .collect();
        let thickest = half.iter().fold(0.0, |a: f64, &b| a.max(b));
        let mut s = Patches {
            half,
            thickest,
            left: -1.0,
            ..Default::default()
        };
        let mut point_taken = vec![false; x.len()];
        let mut edge_taken = std::collections::BTreeSet::new();
        for group in clusters(tris) {
            let mut p = Patch {
                tris: group.iter().map(|&t| tris[t].v).collect(),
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
            s.patches.push(p);
        }
        s
    }

    /// Bring every list up to date for points at `x` about to move by `v`·`dt`; true if any
    /// list changed. Call again after velocities change.
    pub fn renew(&mut self, x: &[DVec3], v: &[DVec3], dt: f64) -> bool {
        let fastest = self.motion(v, dt);
        let mut changed = false;
        if self.left < fastest {
            self.pair_up(x);
            self.left = REACH;
            changed = true;
        }
        for k in 0..self.watches.len() {
            let w = &self.watches[k];
            let (a, b) = (&self.patches[w.a as usize], &self.patches[w.b as usize]);
            let (ahead, step) = (a.ahead + b.ahead, (a.mean - b.mean) * dt);
            let moved =
                (a.stir - w.stir[0]) + (b.stir - w.stir[1]) + ahead + (w.drift + step).length();
            if moved > w.margin {
                let once = ahead + step.length();
                self.look(
                    k,
                    x,
                    (6.0 * once)
                        .clamp(2.0 * self.thickest, 0.03)
                        .max(1.5 * once),
                );
                changed = true;
            }
        }
        changed
    }

    /// Each patch's motion over the step ahead; returns the most two points anywhere can close.
    fn motion(&mut self, v: &[DVec3], dt: f64) -> f64 {
        for p in &mut self.patches {
            p.mean = p.points.iter().fold(DVec3::ZERO, |a, &i| a + v[i as usize])
                / p.points.len() as f64;
            p.ahead = p
                .points
                .iter()
                .map(|&i| (v[i as usize] - p.mean).length_squared())
                .fold(0.0, f64::max)
                .sqrt()
                * dt;
        }
        let all = self.patches.iter().fold(DVec3::ZERO, |a, p| a + p.mean)
            / self.patches.len().max(1) as f64;
        2.0 * self
            .patches
            .iter()
            .map(|p| (p.mean - all).length() * dt + p.ahead)
            .fold(0.0, f64::max)
    }

    /// The pair last seen at a place, wherever it is now.
    pub fn find(&mut self, Place { at, who, kind }: Place, v: [u32; 4]) -> Option<&mut Pair> {
        let same = |p: &Pair| p.v == v && p.kind == kind;
        let mut w = at.0 as usize;
        if !self.watches.get(w).is_some_and(|w| (w.a, w.b) == who) {
            w = self
                .watches
                .binary_search_by_key(&who, |w| (w.a, w.b))
                .ok()?;
        }
        let pairs = &mut self.watches[w].pairs;
        let k = at.1 as usize;
        let k = if pairs.get(k).is_some_and(same) {
            k
        } else {
            pairs.iter().position(same)?
        };
        Some(&mut pairs[k])
    }

    /// The points have moved by `v`·`dt`.
    pub fn moved(&mut self, v: &[DVec3], dt: f64) {
        self.left -= self.motion(v, dt);
        for p in &mut self.patches {
            p.stir += p.ahead;
        }
        for w in &mut self.watches {
            w.drift += (self.patches[w.a as usize].mean - self.patches[w.b as usize].mean) * dt;
        }
    }

    /// Which patches are within reach of each other, keeping what is known of those that were.
    fn pair_up(&mut self, x: &[DVec3]) {
        // Reach for the motion until the next look, and 3 cm for the lists' own margins.
        let grow = DVec3::splat(0.5 * (REACH + 0.03) + self.thickest);
        for p in &mut self.patches {
            (p.lo, p.hi) = p
                .points
                .iter()
                .fold((DVec3::MAX, DVec3::MIN), |(lo, hi), &i| {
                    (lo.min(x[i as usize]), hi.max(x[i as usize]))
                });
            p.lo -= grow;
            p.hi += grow;
        }
        let mut old: BTreeMap<(u32, u32), Watch> = std::mem::take(&mut self.watches)
            .into_iter()
            .map(|w| ((w.a, w.b), w))
            .collect();
        let mut order: Vec<u32> = (0..self.patches.len() as u32).collect();
        let ps = &self.patches;
        order.sort_by(|&a, &b| ps[a as usize].lo.x.total_cmp(&ps[b as usize].lo.x));
        for (k, &a) in order.iter().enumerate() {
            let p = &ps[a as usize];
            for &b in &order[k..] {
                let q = &ps[b as usize];
                if q.lo.x > p.hi.x {
                    break;
                }
                if p.lo.y > q.hi.y || q.lo.y > p.hi.y || p.lo.z > q.hi.z || q.lo.z > p.hi.z {
                    continue;
                }
                let (a, b) = (a.min(b), a.max(b));
                let new = || Watch {
                    a,
                    b,
                    pairs: Vec::new(),
                    margin: -1.0,
                    stir: [0.0; 2],
                    drift: DVec3::ZERO,
                };
                self.watches.push(old.remove(&(a, b)).unwrap_or_else(new));
            }
        }
        self.watches.sort_by_key(|w| (w.a, w.b));
    }

    /// List the pairs of watch `k` closer than touching by `margin`.
    fn look(&mut self, k: usize, x: &[DVec3], margin: f64) {
        self.renewed += 1;
        let was = std::mem::take(&mut self.watches[k].pairs);
        let (a, b) = (self.watches[k].a as usize, self.watches[k].b as usize);
        let (p, q) = (&self.patches[a], &self.patches[b]);
        let mut pairs = Vec::new();
        let half = &self.half;
        let mut try_pair = |kind: Kind, v: [u32; 4]| {
            let at = v.map(|i| x[i as usize]);
            let h = v.map(|i| half[i as usize]);
            let touch = match kind {
                Kind::Face => h[0] + (h[1] + h[2] + h[3]) / 3.0,
                Kind::Edge => 0.5 * (h[0] + h[1] + h[2] + h[3]),
            };
            let reach = touch + margin;
            let (la, ha, lb, hb) = match kind {
                Kind::Face => (
                    at[0],
                    at[0],
                    at[1].min(at[2]).min(at[3]),
                    at[1].max(at[2]).max(at[3]),
                ),
                Kind::Edge => (
                    at[0].min(at[1]),
                    at[0].max(at[1]),
                    at[2].min(at[3]),
                    at[2].max(at[3]),
                ),
            };
            if (la - hb).max(lb - ha).max_element() > reach {
                return;
            }
            let n = near(kind, &at);
            if n.gap < reach {
                let old = was.iter().find(|o| o.v == v && o.kind == kind);
                pairs.push(old.copied().unwrap_or(Pair {
                    kind,
                    v,
                    touch,
                    slack: touch,
                    k: 0.0,
                    bank: 0.0,
                }));
            }
        };
        let mut faces = |p: &Patch, q: &Patch| {
            for &i in &p.own_points {
                for t in q.tris.iter().filter(|t| !t.contains(&i)) {
                    try_pair(Kind::Face, [i, t[0], t[1], t[2]]);
                }
            }
        };
        faces(p, q);
        if a != b {
            faces(q, p);
        }
        for (i, e) in p.own_edges.iter().enumerate() {
            for f in &q.own_edges[if a == b { i + 1 } else { 0 }..] {
                if !e.contains(&f[0]) && !e.contains(&f[1]) {
                    try_pair(Kind::Edge, [e[0], e[1], f[0], f[1]]);
                }
            }
        }
        let stir = [p.stir, q.stir];
        let w = &mut self.watches[k];
        (w.pairs, w.margin, w.stir, w.drift) = (pairs, margin, stir, DVec3::ZERO);
    }
}

/// Groups of up to [`SIZE`] triangles joined edge to edge.
fn clusters(tris: &[Tri]) -> Vec<Vec<usize>> {
    let mut on: BTreeMap<[u32; 2], Vec<usize>> = BTreeMap::new();
    for (k, t) in tris.iter().enumerate() {
        for c in 0..3 {
            let (a, b) = (t.v[c], t.v[(c + 1) % 3]);
            on.entry([a.min(b), a.max(b)]).or_default().push(k);
        }
    }
    let next = |k: usize| {
        let v = tris[k].v;
        (0..3)
            .flat_map(move |c| [[v[c].min(v[(c + 1) % 3]), v[c].max(v[(c + 1) % 3])]])
            .flat_map(|e| on[&e].iter().copied())
    };
    let mut taken = vec![false; tris.len()];
    let mut out = Vec::new();
    for k in 0..tris.len() {
        if std::mem::replace(&mut taken[k], true) {
            continue;
        }
        let mut group = vec![k];
        let mut at = 0;
        while at < group.len() && group.len() < SIZE {
            for n in next(group[at]) {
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
