//! Which pairs could touch, looked at only as often as the metal moves.
//!
//! The mesh is cut into patches of about eight triangles. Two patches near each other keep a
//! list of their close pairs, complete out to a margin, and how close the closest is. Each
//! step adds up the most any point of either can have moved relative to the other. Until that
//! could close the closest gap, the two are not looked at; until it uses up the margin, the
//! list is complete. So a car flying at 200 km/h costs nothing, and a crushed corner is looked
//! at as often as it needs.

use super::gap::{measure, At, Cell, Sieve, SLOP};
use super::shape::Kind;
use crate::frame::FREE;
use crate::model::Tri;
use crate::simd::{Grid, L, SPAN};
use glam::DVec3;
use std::collections::BTreeMap;

/// Triangles in a patch.
const SIZE: usize = 8;
/// Patches closer than this are watched (m).
const REACH: f64 = 0.08;
/// The most a list's margin need be (m).
const MARGIN: f64 = 0.03;
/// Steps a new list should last at the present speed.
const LAST: f64 = 24.0;

#[derive(Clone, Debug, Default)]
struct Patch {
    tris: Vec<[u32; 3]>,
    /// Every point its triangles use.
    points: Vec<u32>,
    /// The points and edges it answers for: each belongs to one patch.
    own_points: Vec<u32>,
    own_edges: Vec<[u32; 2]>,
    lo: DVec3,
    hi: DVec3,
    /// Too large for distances in whole numbers.
    large: bool,
}

/// How a patch has moved, and will in the step ahead.
#[derive(Clone, Copy, Debug, Default)]
struct Motion {
    /// The way its points' mean velocity has carried it.
    path: DVec3,
    mean: DVec3,
    /// The most any of its points has moved against that, added up (m), and the speed of it.
    stir: f64,
    ahead: f64,
}

/// Where two patches stood when something about them was last checked.
#[derive(Clone, Copy, Debug, Default)]
struct Mark {
    stir: f64,
    apart: DVec3,
}

/// The spring of a pair within its thickness.
#[derive(Clone, Copy, Debug)]
pub struct Spring {
    pub kind: Kind,
    pub v: [u32; 4],
    /// The gap at which the two sheets' faces touch (m).
    pub touch: f64,
    /// Slack from this gap (m); stiffness (N/m), 0 while idle; the energy it has taken and not
    /// yet given back (J).
    pub slack: f64,
    pub k: f64,
    pub bank: f64,
}

impl Spring {
    pub fn new(kind: Kind, v: [u32; 4], touch: f64, slack: f64) -> Self {
        Spring {
            kind,
            v,
            touch,
            slack,
            k: 0.0,
            bank: 0.0,
        }
    }
}

/// Two patches near each other.
#[derive(Clone, Debug)]
pub struct Watch {
    pub a: u32,
    pub b: u32,
    pub cells: Vec<Cell>,
    pub springs: Vec<Spring>,
    /// The most any pair of the two can close in the step ahead (m).
    pub closing: f64,
    /// Pairs not in the list were further than touching by this when it was made.
    margin: f64,
    listed: Mark,
    /// No pair can touch until the two have moved this much since measured.
    quiet: f64,
    measured: Mark,
    /// The number of moves when its gaps were measured.
    fresh: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Patches {
    patches: Vec<Patch>,
    motion: Vec<Motion>,
    pub watches: Vec<Watch>,
    /// The watches that have a pair which could touch in the step ahead.
    pub live: Vec<u32>,
    /// The frame that carries each point: what one frame carries cannot meet itself.
    on: Vec<u32>,
    /// Half the sheet's gauge at each point (m).
    half: Vec<f32>,
    /// How much further the patches may move before the list of watches is stale.
    left: f64,
    thickest: f64,
    moves: u64,
    /// Lists made and measured so far.
    pub listed: u64,
    pub measured: u64,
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
            on: on.to_vec(),
            half,
            thickest,
            left: -1.0,
            ..Default::default()
        };
        let mut point_taken = vec![false; points];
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
        s.motion = vec![Motion::default(); s.patches.len()];
        s
    }

    /// The watch of two patches, last seen at `hint`.
    pub fn watch(&mut self, who: (u32, u32), hint: u32) -> Option<&mut Watch> {
        let hit = self
            .watches
            .get(hint as usize)
            .is_some_and(|w| (w.a, w.b) == who);
        let at = if hit {
            hint as usize
        } else {
            self.watches
                .binary_search_by_key(&who, |w| (w.a, w.b))
                .ok()?
        };
        Some(&mut self.watches[at])
    }

    /// Find what could touch while points at `x` (and `grid`) move by `v`·`dt`: afterwards
    /// every pair closer than touching plus its watch's `closing` is in a `live` watch, with
    /// its gap measured. Call again after velocities change; it only does what that needs.
    pub fn renew(&mut self, x: &[DVec3], grid: &[Grid], v: &[DVec3], dt: f64) {
        let fastest = self.look_ahead(v, dt);
        if self.left < fastest {
            self.pair_up(x);
            self.left = REACH;
        }
        self.live.clear();
        for k in 0..self.watches.len() {
            let w = &mut self.watches[k];
            let (a, b) = (&self.motion[w.a as usize], &self.motion[w.b as usize]);
            let ahead = a.ahead + b.ahead;
            let (stir, apart) = (a.stir + b.stir, a.path - b.path);
            let step = (a.mean - b.mean) * dt;
            let since = |m: &Mark| stir - m.stir + ahead + (apart - m.apart + step).length();
            w.closing = ahead + step.length() + SLOP;
            if since(&w.measured) + SLOP < w.quiet {
                continue;
            }
            let now = Mark { stir, apart };
            if since(&w.listed) > w.margin {
                w.margin = (LAST * w.closing)
                    .clamp(2.0 * self.thickest, MARGIN)
                    .max(1.5 * w.closing);
                self.list(k, x, grid);
                self.watches[k].listed = now;
                self.listed += 1;
            } else if w.fresh != self.moves {
                let at = at(&self.patches, (w.a, w.b), x, grid);
                measure(&mut w.cells, at);
                self.measured += 1;
            }
            let w = &mut self.watches[k];
            w.fresh = self.moves;
            w.measured = now;
            let nearest = w
                .cells
                .iter()
                .map(|c| (0..L).fold(f32::MAX, |a, i| a.min(c.gap.0[i] - c.touch.0[i])))
                .fold(f32::MAX, f32::min);
            // The list itself runs out too.
            w.quiet = (nearest as f64)
                .min(w.margin - (stir - w.listed.stir + (apart - w.listed.apart).length()));
            if nearest as f64 <= w.closing || !w.springs.is_empty() {
                self.live.push(k as u32);
                // Look again next step, whatever happens.
                w.quiet = -1.0;
            }
        }
    }

    /// Each patch's motion over the step ahead; returns the most two points anywhere can close.
    fn look_ahead(&mut self, v: &[DVec3], dt: f64) -> f64 {
        let mut all = DVec3::ZERO;
        for (p, m) in self.patches.iter().zip(&mut self.motion) {
            let mut sum = DVec3::ZERO;
            p.points.iter().for_each(|&i| sum += v[i as usize]);
            m.mean = sum / p.points.len() as f64;
            let mut top: f64 = 0.0;
            p.points
                .iter()
                .for_each(|&i| top = top.max((v[i as usize] - m.mean).length_squared()));
            m.ahead = top.sqrt() * dt;
            all += m.mean;
        }
        all /= self.motion.len().max(1) as f64;
        2.0 * self
            .motion
            .iter()
            .map(|m| (m.mean - all).length() * dt + m.ahead)
            .fold(0.0, f64::max)
    }

    /// The points have moved by `v`·`dt`.
    pub fn moved(&mut self, v: &[DVec3], dt: f64) {
        self.left -= self.look_ahead(v, dt);
        for m in &mut self.motion {
            m.stir += m.ahead;
            m.path += m.mean * dt;
        }
        // Nothing measured before is where the points are now.
        self.moves += 1;
    }

    /// Some points are carried by another frame now, or by none: what was one thing may be two, so
    /// lists that left out its own pairs are stale.
    pub fn parted(&mut self, on: &[u32]) {
        let moved = |p: &Patch| {
            p.points
                .iter()
                .any(|&i| self.on[i as usize] != on[i as usize])
        };
        let moved: Vec<bool> = self.patches.iter().map(moved).collect();
        for w in &mut self.watches {
            if moved[w.a as usize] || moved[w.b as usize] {
                (w.margin, w.quiet) = (-1.0, -1.0);
            }
        }
        self.on.copy_from_slice(on);
    }

    /// Which patches are within reach of each other, keeping what is known of those that were.
    fn pair_up(&mut self, x: &[DVec3]) {
        let grow = DVec3::splat(0.5 * REACH + self.thickest);
        for p in &mut self.patches {
            (p.lo, p.hi) = p
                .points
                .iter()
                .fold((DVec3::MAX, DVec3::MIN), |(lo, hi), &i| {
                    (lo.min(x[i as usize]), hi.max(x[i as usize]))
                });
            // Two edges side by side can reach as far as both together.
            p.large = (p.hi - p.lo).max_element() > 0.45 * SPAN;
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
                self.watches
                    .push(old.remove(&(a, b)).unwrap_or_else(|| Watch {
                        a,
                        b,
                        cells: Vec::new(),
                        springs: Vec::new(),
                        closing: 0.0,
                        margin: -1.0,
                        listed: Mark::default(),
                        quiet: -1.0,
                        measured: Mark::default(),
                        fresh: u64::MAX,
                    }));
            }
        }
        // A spring that still holds energy gives it back however far its patches are.
        self.watches
            .extend(old.into_values().filter(|w| !w.springs.is_empty()));
        self.watches.sort_by_key(|w| (w.a, w.b));
    }

    /// List the pairs of watch `k` closer than touching by its margin.
    fn list(&mut self, k: usize, x: &[DVec3], grid: &[Grid]) {
        let w = &mut self.watches[k];
        let (p, q) = (&self.patches[w.a as usize], &self.patches[w.b as usize]);
        let same = w.a == w.b;
        let at = at(&self.patches, (w.a, w.b), x, grid);
        let reach = w.margin + 2.0 * self.thickest;
        let bound = |ids: &[u32]| {
            ids.iter().fold((DVec3::MAX, DVec3::MIN), |(lo, hi), &i| {
                (lo.min(x[i as usize]), hi.max(x[i as usize]))
            })
        };
        // Only what is near the other patch's box can be near the patch.
        let (bp, bq) = (bound(&p.points), bound(&q.points));
        let by = |ids: &[u32], b: &(DVec3, DVec3)| {
            let (lo, hi) = bound(ids);
            (lo - b.1).max(b.0 - hi).max_element() < reach
        };
        let one = |a: u32, b: &[u32]| {
            let f = self.on[a as usize];
            f != FREE && b.iter().all(|&i| self.on[i as usize] == f)
        };
        let mut cells = std::mem::take(&mut w.cells);
        cells.clear();
        let mut faces = Sieve::new(Kind::Face, at, &self.half, w.margin as f32, cells);
        for (p, q, bp, bq) in [(p, q, &bp, &bq), (q, p, &bq, &bp)]
            .into_iter()
            .take(if same { 1 } else { 2 })
        {
            for t in q.tris.iter().filter(|t| by(&t[..], bp)) {
                for &i in p
                    .own_points
                    .iter()
                    .filter(|&&i| !t.contains(&i) && by(&[i], bq) && !one(i, t))
                {
                    faces.add([i, t[0], t[1], t[2]]);
                }
            }
        }
        let mut edges = Sieve::new(Kind::Edge, at, &self.half, w.margin as f32, faces.done());
        for (i, e) in p
            .own_edges
            .iter()
            .enumerate()
            .filter(|(_, e)| by(&e[..], &bq))
        {
            for f in q.own_edges[if same { i + 1 } else { 0 }..]
                .iter()
                .filter(|f| by(&f[..], &bp))
            {
                if !e.contains(&f[0]) && !e.contains(&f[1]) && !one(e[0], &[e[1], f[0], f[1]]) {
                    edges.add([e[0], e[1], f[0], f[1]]);
                }
            }
        }
        w.cells = edges.done();
    }
}

/// How to measure two patches.
fn at<'a>(patches: &[Patch], (a, b): (u32, u32), x: &'a [DVec3], grid: &'a [Grid]) -> At<'a> {
    if patches[a as usize].large || patches[b as usize].large {
        At::Exact(x)
    } else {
        At::Grid(grid)
    }
}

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
