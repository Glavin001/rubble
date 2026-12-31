//! The folds that a drawing has to show where the solver's metal is only shorter.
//!
//! A cell longer than a fold shortens inside itself at the work of the folds it cannot show
//! (`engine_crash::fold`). Paint laid flat on such a cell shrinks with it, which no sheet of steel
//! does, and a crushed hood then looks like a pillow. So over a finished recording a finer sheet is
//! laid on each panel's cells, one way: the solver never sees it, and nothing here moves metal.
//!
//! - **It keeps its length.** It may be drawn out as far as its cell was, but never shortened. What the
//!   cell lost has to go into folds.
//! - **It bends as its metal does**: at the stiffness of its gauge until the bend passes what
//!   the metal springs back from, and from there on for good. So steel creases, and the plastic of a
//!   bumper cover, which can bend many times as far before it yields, bows and comes back.
//! - **It lies on its cell** as if on springs. Folds of the half-length h and the slope θ cost 2 M θ/h of
//!   bending (M the moment that the sheet yields at) and k h² θ²/24 of springs for each metre, so h³ = 24 M/(k θ).
//!   k is that which makes h the solver's own H once they are packed, and shallow ones are longer.
//!
//! No number is fitted to a picture. It ends where the least of that energy is, near where it was a
//! moment before, found by going over its points in turn.

use engine_crash::{fold, material::Material};
use glam::{DMat3, DVec3};
use std::collections::BTreeMap;

/// How many pieces each side of a cell is cut into.
pub const FINE: usize = 12;
/// How far apart the frame inside a panel holds it (m): how wide a wall its folds are those of.
const HELD: f64 = 0.3;
/// How steep folds are once they are packed (rad): the solver's take a cell down to 0.27 of its length.
const PACKED: f64 = 1.3;
/// How far from its cell a fold may stand (m).
const FAR: f64 = 0.03;
/// A panel as built is out of flat by about this (m), which tells a buckle which way to go.
const ROUGH: f64 = 2e-4;
/// A cell that is a bow as long as itself is this much shorter: the paint, which is rounded, shows that already.
/// (So it is with one of 0.25 m that is bent round half a metre.)
const BOW: f64 = 0.01;
/// What is drawn this far off a cell or closer has all of its folds, and twice as far none (m).
pub const NEAR: f64 = 0.04;
/// A fold of less than this is not worth telling (m).
const SEEN: f64 = 4e-4;
/// Between two moments of a recording the metal is moved in steps in which no cell's side changes by
/// more than this share, and at most so many.
const STEP: (f64, usize) = (0.02, 12);
const ROUNDS: usize = 24;
/// How much shorter it may stay.
const SLACK: f64 = 0.004;
/// How many times as high folds may become at once, every so many rounds of the first two thirds.
const GROW: (f64, usize) = (2.5, 4);
/// A cell whose sides have all kept their length but for this share, and which has turned from its neighbours
/// by less than this (cosine), has no folds, nor one that meets no other cell.
const CALM: (f64, f64) = (0.012, 0.9976);
/// How far (rad) metal has to be bent for good along a line for the paint to crack there, and to come off all along it.
/// A crease is as tight as those of a crushed box (`rolled`), which stretches its face by a tenth: more than baked
/// paint takes. A shallow one is not yet. Assumed, from pictures of wrecks.
const CRACKS: [f64; 2] = [0.6, 1.0];
/// What is softer than this (Pa) is a plastic, whose paint is mixed to give as far as it does.
const GIVES: f64 = 20e9;
/// It is laid again on a cell once that has changed by such a share of this since it was last.
const AGAIN: f64 = 0.3;

const SIDES: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];

/// A triangle of the solver's metal, by its points as they are once all has torn.
#[derive(Clone, Copy)]
pub struct Cell<'a> {
    pub v: [u32; 3],
    pub thick: f64,
    pub metal: &'a Material,
}

/// The folds of a recording.
#[derive(Debug, Default, PartialEq)]
pub struct Folds {
    /// Which cells have any.
    pub cells: Vec<u32>,
    /// The points of each of those: row by row from its first corner, `(FINE + 1)(FINE + 2)/2` of them.
    pub ids: Vec<u32>,
    pub points: usize,
    /// How far each point is from its place on the flat cell, at every moment (m).
    pub shift: Vec<Vec<DVec3>>,
    /// How much of the paint at each has come off, at every moment: 255 is all.
    pub worn: Vec<Vec<u8>>,
}

/// Where the point `i`, `j` of a cell's grid is among its points.
fn at(i: usize, j: usize) -> usize {
    i * (2 * FINE + 3 - i) / 2 + j
}
fn grid() -> impl Iterator<Item = (usize, usize)> {
    (0..=FINE).flat_map(|i| (0..=FINE - i).map(move |j| (i, j)))
}

/// Two small triangles that meet at an edge. Their turn is `by` times their points, which is a way as
/// long as the angle (Bergou and others 2006).
struct Bend {
    /// The far corner of each, then the edge.
    v: [u32; 4],
    by: [f64; 4],
    stiff: f64,
    /// How far it can turn and still come back.
    springs: f64,
    rest: f64,
    /// As it was built.
    built: f64,
    /// How much of the sheet at the edge is in the bend for each radian of it.
    rolled: f64,
}

struct Edge {
    cell: u32,
    v: [u32; 2],
    long: f64,
    stiff: f64,
}

/// What is at each point: those of the point i are `is[from[i]..from[i + 1]]`.
#[derive(Default)]
struct Round {
    from: Vec<u32>,
    is: Vec<u32>,
}
impl Round {
    fn new(points: usize, all: impl Iterator<Item = (u32, u32)> + Clone) -> Self {
        let mut from = vec![0; points + 1];
        all.clone().for_each(|(i, _)| from[i as usize + 1] += 1);
        (0..points).for_each(|i| from[i + 1] += from[i]);
        let mut next = from.clone();
        let mut is = vec![0; from[points] as usize];
        for (i, k) in all {
            is[next[i as usize] as usize] = k;
            next[i as usize] += 1;
        }
        Round { from, is }
    }
    fn at(&self, i: usize) -> &[u32] {
        &self.is[self.from[i] as usize..self.from[i + 1] as usize]
    }
}

/// Where the points of a sheet would be on flat cells, and how each cell lies.
type Lie = (Vec<DVec3>, Vec<DMat3>);

/// The finer sheet of some cells that hang together.
struct Sheet {
    cells: Vec<u32>,
    ids: Vec<u32>,
    /// Each point's cell (one of `cells`), and its place there.
    home: Vec<(u32, [f64; 3])>,
    edges: Vec<Edge>,
    bends: Vec<Bend>,
    /// The edges and the bends at each point.
    round: [Round; 2],
    /// What holds each point to its cell (N/m).
    bed: Vec<f64>,
    /// The cells next to each, by the side they share.
    beside: Vec<[u32; 2]>,
    /// How long the sides of each cell were, and how each pair of neighbours stood, when it was last laid there.
    laid: (Vec<[f64; 3]>, Vec<f64>),
    /// Points that are one until a moment (s).
    welds: Vec<(Vec<u32>, f64)>,
    x: Vec<DVec3>,
    /// How much of the paint at each point has come off.
    bare: Vec<f64>,
}

/// What two triangles' points are to be taken by to give their turn: the far corners `a` and `b`, the edge `u`, `v`.
fn turn([a, b, u, v]: [DVec3; 4]) -> [f64; 4] {
    let e = v - u;
    let along = |p: DVec3| (p - u).dot(e) / e.length_squared();
    let (s, t) = (along(a), along(b));
    let high = |p: DVec3, s: f64| 1.0 / p.distance(u + e * s).max(1e-4);
    let (h, k) = (high(a, s), high(b, t));
    [-h, -k, (1.0 - s) * h + (1.0 - t) * k, s * h + t * k]
}

/// How far out of flat a panel is at a place, from -1 to 1 and always the same: waves every which way,
/// each `half` of itself long as folds are.
fn waves(p: DVec3, half: f64) -> f64 {
    const WAYS: usize = 12;
    let one = |k: usize| {
        // Evenly over a ball, each the golden angle on from the one before.
        let y = 1.0 - (2 * k + 1) as f64 / WAYS as f64;
        let (s, c) = (2.399963 * k as f64).sin_cos();
        let way = DVec3::new(c * (1.0 - y * y).sqrt(), y, s * (1.0 - y * y).sqrt());
        (std::f64::consts::PI / half * way.dot(p) + 1.7 * (k * k) as f64).sin()
    };
    (0..WAYS).map(one).sum::<f64>() / WAYS as f64
}

fn frame([a, b, c]: [DVec3; 3]) -> DMat3 {
    let x = (b - a).normalize_or(DVec3::X);
    let z = x.cross(c - a).normalize_or(DVec3::Z);
    DMat3::from_cols(x, z.cross(x), z)
}

impl Sheet {
    /// `root` tells which point of the model one was, and `parted` when two that were one parted.
    fn new(all: &[Cell], cells: &[u32], x: &[DVec3], torn: &Torn) -> Sheet {
        let n = FINE as f64;
        let mut known = BTreeMap::<[u32; 5], u32>::new();
        let mut s = Sheet {
            cells: cells.to_vec(),
            ids: Vec::new(),
            home: Vec::new(),
            edges: Vec::new(),
            bends: Vec::new(),
            round: Default::default(),
            bed: Vec::new(),
            welds: Vec::new(),
            beside: Vec::new(),
            laid: Default::default(),
            x: Vec::new(),
            bare: Vec::new(),
        };
        let mut one = BTreeMap::<[u32; 5], Vec<(u32, [u32; 5])>>::new();
        let mut sides = BTreeMap::<[u32; 2], Vec<(u32, u32)>>::new();
        let mut meet = BTreeMap::<[u32; 2], Vec<u32>>::new();
        for (k, &c) in cells.iter().enumerate() {
            let cell = all[c as usize];
            let corner = cell.v.map(|i| x[i as usize]);
            let area = 0.5
                * (corner[1] - corner[0])
                    .cross(corner[2] - corner[0])
                    .length();
            let first = s.ids.len();
            for (i, j) in grid() {
                let w = [FINE - i - j, i, j];
                let key = name(cell.v, w, c);
                let id = *known.entry(key).or_insert_with(|| {
                    let w = w.map(|w| w as f64 / n);
                    s.home.push((k as u32, w));
                    s.bed.push(0.0);
                    s.x.push((0..3).map(|k| corner[k] * w[k]).sum());
                    let id = s.home.len() as u32 - 1;
                    let v = cell.v.map(|i| torn.root(i));
                    one.entry(name(v, w.map(|w| (w * n).round() as usize), c))
                        .or_default()
                        .push((id, key));
                    id
                });
                s.ids.push(id);
            }
            let own = s.ids[first..].to_vec();
            for (a, b) in SIDES {
                let v = cell.v.map(|i| torn.root(i));
                let by = meet.entry([v[a].min(v[b]), v[a].max(v[b])]).or_default();
                by.push(k as u32);
            }
            let small = (0..FINE).flat_map(|i| {
                (0..FINE - i).flat_map(move |j| {
                    let up =
                        (i + j + 2 <= FINE).then(|| [at(i + 1, j + 1), at(i, j + 1), at(i + 1, j)]);
                    [Some([at(i, j), at(i + 1, j), at(i, j + 1)]), up]
                })
            });
            let bed = bed(&cell) * area / (n * n);
            for t in small.flatten() {
                let v = t.map(|p| own[p]);
                for a in 0..3 {
                    s.bed[v[a] as usize] += bed / 3.0;
                    let (p, q) = (v[a], v[(a + 1) % 3]);
                    let side = sides.entry([p.min(q), p.max(q)]).or_default();
                    side.push((v[(a + 2) % 3], k as u32));
                }
            }
        }
        for (&[u, v], by) in &sides {
            let (p, q) = (s.x[u as usize], s.x[v as usize]);
            let long = p.distance(q);
            let long = long * (1.0 - BOW);
            s.edges.push(Edge {
                cell: by[0].1,
                v: [u, v],
                long,
                stiff: press(&all[cells[by[0].1 as usize] as usize]) * 0.5,
            });
            let &[(a, k), (b, l)] = &by[..] else { continue };
            let wings = [a, b, u, v];
            let at = wings.map(|i| s.x[i as usize]);
            let area = |a: DVec3| 0.5 * (p - a).cross(q - a).length();
            let both = area(at[0]) + area(at[1]);
            let [c, d] = [k, l].map(|k| all[cells[k as usize] as usize]);
            let long = p.distance(q);
            let wide = both / (3.0 * long);
            let limit = |c: &Cell| {
                let yields = c.metal.flow.at(0.0).0 as f64;
                3.0 * yields / (c.metal.e * c.thick) * wide
            };
            let by = turn(at);
            let way: DVec3 = (0..4).map(|k| at[k] * by[k]).sum();
            let (stiff, built) = (0.5 * (plate(&c) + plate(&d)), way.dot(up(at)));
            s.edges.last_mut().unwrap().stiff = press(&c) * both / (p.distance_squared(q));
            s.bends.push(Bend {
                v: wings,
                by,
                stiff: stiff * long / wide,
                springs: limit(&c).min(limit(&d)),
                rest: built,
                built,
                rolled: 0.5 * (rolled(&c) + rolled(&d)) * long / both,
            });
        }
        s.bare = vec![0.0; s.x.len()];
        let edges = s.edges.iter().zip(0..);
        let bends = s.bends.iter().zip(0..);
        s.round = [
            Round::new(s.x.len(), edges.flat_map(|(e, k)| e.v.map(|i| (i, k)))),
            Round::new(s.x.len(), bends.flat_map(|(b, k)| b.v.map(|i| (i, k)))),
        ];
        for same in one.into_values().filter(|s| s.len() > 1) {
            let until = |a: &[u32; 5], b: &[u32; 5]| {
                let ends = (0..3).filter(|&k| a[k] != u32::MAX && b[k] != u32::MAX);
                ends.map(|k| torn.parted(a[k], b[k]))
                    .fold(f64::MAX, f64::min)
            };
            let when = same.iter().skip(1).map(|b| until(&same[0].1, &b.1));
            let when = when.fold(f64::MAX, f64::min);
            s.welds.push((same.iter().map(|p| p.0).collect(), when));
        }
        for by in meet.values() {
            s.beside
                .extend(by.iter().zip(&by[1..]).map(|(a, b)| [*a, *b]));
        }
        s
    }

    /// The sides of its cells, and how neighbours stand to each other.
    fn shape(&self, all: &[Cell], x: &[DVec3], lie: &Lie) -> (Vec<[f64; 3]>, Vec<f64>) {
        let long = |&c: &u32| {
            let v = all[c as usize].v.map(|i| x[i as usize]);
            SIDES.map(|(a, b)| v[a].distance(v[b]))
        };
        let turn = |&[a, b]: &[u32; 2]| {
            let [a, b] = [a, b].map(|k| lie.1[k as usize].z_axis);
            a.dot(b).clamp(-1.0, 1.0).acos()
        };
        (
            self.cells.iter().map(long).collect(),
            self.beside.iter().map(turn).collect(),
        )
    }

    /// The cells that have changed since it was last laid on them, and their neighbours; from now on it is.
    fn changed(&mut self, now: (Vec<[f64; 3]>, Vec<f64>)) -> Vec<bool> {
        let (long, bent) = (AGAIN * CALM.0, AGAIN * CALM.1.acos());
        let other =
            |(a, b): (&[f64; 3], &[f64; 3])| (0..3).any(|k| (a[k] - b[k]).abs() > long * b[k]);
        let mut hit: Vec<bool> = now.0.iter().zip(&self.laid.0).map(other).collect();
        for ((&[a, b], t), was) in self.beside.iter().zip(&now.1).zip(&self.laid.1) {
            if (t - was).abs() > bent {
                (hit[a as usize], hit[b as usize]) = (true, true);
            }
        }
        let first = hit.clone();
        for &[a, b] in &self.beside {
            let either = first[a as usize] || first[b as usize];
            hit[a as usize] |= either;
            hit[b as usize] |= either;
        }
        for (k, side) in now.0.into_iter().enumerate().filter(|(k, _)| hit[*k]) {
            self.laid.0[k] = side;
        }
        for (k, turn) in now.1.into_iter().enumerate() {
            if self.beside[k].iter().all(|&c| hit[c as usize]) {
                self.laid.1[k] = turn;
            }
        }
        hit
    }

    /// Where each point would be if its cell were flat, and how its cell lies.
    fn flat(&self, all: &[Cell], x: &[DVec3]) -> Lie {
        let corners = |k: u32| {
            all[self.cells[k as usize] as usize]
                .v
                .map(|i| x[i as usize])
        };
        let on = |&(k, w): &(u32, [f64; 3])| (0..3).map(|c| corners(k)[c] * w[c]).sum();
        let frames = (0..self.cells.len() as u32).map(|k| frame(corners(k)));
        (self.home.iter().map(on).collect(), frames.collect())
    }

    /// Each point goes with its cell, which was at `was` and is at `now`.
    fn carry(&mut self, was: &Lie, now: &Lie) {
        for (i, x) in self.x.iter_mut().enumerate() {
            let k = self.home[i].0 as usize;
            *x = now.0[i] + now.1[k] * (was.1[k].transpose() * (*x - was.0[i]));
        }
    }

    /// What has buckled stands off as far as the length to be put away needs it to: so far the points `mine` of
    /// the cells `on` go, each the way that it is off already. Going over the edges alone would find it too, but slowly.
    fn grow(&mut self, now: &Lie, on: &[bool], mine: &[usize]) {
        // Of each cell the sum of the squares of its small sides: as long as they are to be, as they are, and if it were flat.
        let mut sums = vec![[0.0; 3]; on.len()];
        for e in self.edges.iter().filter(|e| on[e.cell as usize]) {
            let [a, b] = e.v.map(|i| i as usize);
            let flat = now.0[a].distance_squared(now.0[b]);
            let sum = &mut sums[e.cell as usize];
            sum[0] += flat.max(e.long * e.long);
            sum[1] += self.x[a].distance_squared(self.x[b]);
            sum[2] += flat;
        }
        let by = |&[want, is, flat]: &[f64; 3]| {
            let (want, has) = (want - flat, is - flat);
            if want < 1e-3 * flat || has <= 0.0 {
                return 1.0;
            }
            (want / has).sqrt().clamp(1.0, GROW.0)
        };
        let each: Vec<f64> = sums.iter().map(by).collect();
        let (mut sum, mut n) = (vec![0.0; self.x.len()], vec![0.0; self.x.len()]);
        for (k, ids) in self.ids.chunks(grid().count()).enumerate() {
            for &i in ids {
                sum[i as usize] += each[k];
                n[i as usize] += 1.0;
            }
        }
        for &i in mine {
            let up = now.1[self.home[i].0 as usize].z_axis;
            let off = up * up.dot(self.x[i] - now.0[i]);
            self.x[i] += off * (sum[i] / n[i] - 1.0);
        }
    }

    /// Lay it on the cells `on`: each point in turn goes where it has the least energy, the others being where they are
    /// (Chen and others 2024, "Vertex block descent"). A sheet pressed twice as hard as it takes doubles its folds in a round.
    fn lay(&mut self, now: &Lie, on: &[bool], time: f64) {
        let each = grid().count();
        let mut mine: Vec<usize> = (0..on.len())
            .filter(|&k| on[k])
            .flat_map(|k| {
                self.ids[k * each..(k + 1) * each]
                    .iter()
                    .map(|&i| i as usize)
            })
            .collect();
        mine.sort_unstable();
        mine.dedup();
        let mut near = vec![false; self.bends.len()];
        mine.iter().for_each(|&i| {
            self.round[1]
                .at(i)
                .iter()
                .for_each(|&b| near[b as usize] = true)
        });
        let near: Vec<usize> = (0..near.len()).filter(|&b| near[b]).collect();
        let first: Vec<f64> = near.iter().map(|&b| self.bends[b].rest).collect();
        // How much each bends beyond what it is to, and which way.
        let mut off = vec![DVec3::ZERO; self.bends.len()];
        let welds: Vec<Vec<u32>> = (self.welds.iter().filter(|w| w.1 > time))
            .map(|w| w.0.clone())
            .collect();
        for round in 0..ROUNDS {
            if round % GROW.1 == 0 && 3 * round < 2 * ROUNDS {
                self.grow(now, on, &mine);
            }
            let x = &mut self.x;
            for (&k, first) in near.iter().zip(&first) {
                let b = &mut self.bends[k];
                let at = b.v.map(|i| x[i as usize]);
                let (way, up): (DVec3, _) = ((0..4).map(|k| at[k] * b.by[k]).sum(), up(at));
                // What it bends further than it springs back stays.
                let more = way.dot(up) - first;
                b.rest = first + more - more.clamp(-b.springs, b.springs);
                off[k] = way - up * b.rest;
            }
            for n in 0..mine.len() {
                let i = mine[if round % 2 == 0 {
                    n
                } else {
                    mine.len() - 1 - n
                }];
                let mut push = (now.0[i] - x[i]) * self.bed[i];
                let mut all = self.bed[i];
                let mut hold = DMat3::ZERO;
                for &e in self.round[0].at(i) {
                    let e = &self.edges[e as usize];
                    let j = (e.v[0] + e.v[1]) as usize - i;
                    let (d, long) = (x[j] - x[i], e.long.max(now.0[i].distance(now.0[j])));
                    let l = d.length().max(1e-9);
                    let d = d / l;
                    push += d * (e.stiff * (l - long));
                    hold += DMat3::from_cols(d * d.x, d * d.y, d * d.z) * e.stiff;
                    all += e.stiff * (1.0 - long / l).max(0.0);
                }
                for &k in self.round[1].at(i) {
                    let b = &self.bends[k as usize];
                    let by = b.by[b.v.iter().position(|&v| v as usize == i).unwrap()];
                    push -= off[k as usize] * (b.stiff * by);
                    all += b.stiff * by * by;
                }
                let go = (hold + DMat3::from_diagonal(DVec3::splat(all))).inverse() * push;
                x[i] += go;
                for &k in self.round[1].at(i) {
                    let b = &self.bends[k as usize];
                    let by = b.by[b.v.iter().position(|&v| v as usize == i).unwrap()];
                    off[k as usize] += go * by;
                }
            }
            for same in &welds {
                let mid = same.iter().map(|&i| x[i as usize]).sum::<DVec3>() / same.len() as f64;
                same.iter().for_each(|&i| x[i as usize] = mid);
            }
        }
        for b in near.iter().map(|&k| &self.bends[k]) {
            let far = (b.rest - b.built).abs();
            let off = ((far - CRACKS[0]) / (CRACKS[1] - CRACKS[0])).clamp(0.0, 1.0);
            for &i in &b.v[2..] {
                let bare = &mut self.bare[i as usize];
                *bare = bare.max(off * (far * b.rolled).min(1.0));
            }
        }
        for &i in &mine {
            self.x[i] = now.0[i] + (self.x[i] - now.0[i]).clamp_length_max(FAR);
        }
    }

    /// As far out of flat as panels are built, the same way for both sides of a tear.
    fn rough(&mut self, all: &[Cell], x: &[DVec3]) {
        let was = self.flat(all, x);
        for (i, p) in self.x.iter_mut().enumerate() {
            let k = self.home[i].0 as usize;
            let c = &all[self.cells[k] as usize];
            // As long as the first waves of a sheet on such a bed (Hetényi).
            // A panel cuts waves in space aslant, which makes them longer.
            let half = std::f64::consts::PI * (plate(c) / bed(c)).powf(0.25) / 1.27;
            *p += was.1[k].z_axis * (ROUGH * waves(*p, half));
        }
    }

    /// How much of the paint at each point has come off.
    fn worn(&self, all: &[Cell]) -> Vec<u8> {
        let of = |(i, bare): (usize, &f64)| {
            let hard = all[self.cells[self.home[i].0 as usize] as usize].metal.e > GIVES;
            (255.0 * bare * f64::from(hard)).round() as u8
        };
        self.bare.iter().enumerate().map(of).collect()
    }

    fn run(mut self, all: &[Cell], x: &[Vec<DVec3>], t: &[f64]) -> Folds {
        self.rough(all, &x[0]);
        let mut was = self.flat(all, &x[0]);
        let mut shift = vec![vec![DVec3::ZERO; self.x.len()]];
        let mut worn = vec![vec![0; self.x.len()]];
        self.laid = self.shape(all, &x[0], &was);
        for f in 1..x.len() {
            let mut most = 0.0f64;
            for &c in &self.cells {
                let v = all[c as usize].v.map(|i| i as usize);
                for (a, b) in SIDES {
                    let long = |x: &[DVec3]| x[v[a]].distance(x[v[b]]);
                    let l = long(&x[0]).max(1e-3);
                    most = most.max((long(&x[f]) - long(&x[f - 1])).abs() / l);
                }
            }
            let steps = ((most / STEP.0).ceil() as usize).clamp(1, STEP.1);
            for s in 1..=steps {
                let u = s as f64 / steps as f64;
                let between = x[f - 1].iter().zip(&x[f]);
                let x: Vec<DVec3> = between.map(|(a, b)| a.lerp(*b, u)).collect();
                let now = self.flat(all, &x);
                self.carry(&was, &now);
                let shape = self.shape(all, &x, &now);
                let on = self.changed(shape);
                if on.contains(&true) {
                    self.lay(&now, &on, t[f - 1] + (t[f] - t[f - 1]) * u);
                }
                was = now;
            }
            shift.push(self.x.iter().zip(&was.0).map(|(x, p)| *x - *p).collect());
            worn.push(self.worn(all));
        }
        let points = self.x.len();
        Folds {
            cells: self.cells,
            ids: self.ids,
            points,
            shift,
            worn,
        }
    }
}

/// Which way two triangles look between them.
fn up([a, b, u, v]: [DVec3; 4]) -> DVec3 {
    ((a - u).cross(a - v) + (b - v).cross(b - u)).normalize_or_zero()
}

/// How stiff the sheet is against being pressed shorter (N/m): it buckles, at the force that folds of that length
/// take on its bed, when it is shorter by `SLACK`. Real metal is far stiffer, which would only be slower.
fn press(c: &Cell) -> f64 {
    2.0 * (plate(c) * bed(c)).sqrt() / SLACK
}

/// How stiff the springs are that hold it to its cell (N/m³).
fn bed(c: &Cell) -> f64 {
    let yields = c.metal.flow.at(0.0).0 as f64 * c.thick * c.thick / 4.0;
    24.0 * yields / (fold::half(HELD, c.thick).powi(3) * PACKED)
}

/// How tight metal bends in a crease (m): over the radius it rolls round in the folds of a crushed box
/// (Wierzbicki and Abramowicz 1983), whose half-length is `fold::half`.
fn rolled(c: &Cell) -> f64 {
    0.72 * (HELD * c.thick * c.thick).cbrt()
}

/// How stiff a plate is against bending (N m).
fn plate(c: &Cell) -> f64 {
    c.metal.e * c.thick.powi(3) / (12.0 * (1.0 - c.metal.nu * c.metal.nu))
}

/// A name for a place on a cell that its neighbours give it too: the corners it lies between, and how
/// near the first of them.
fn name(v: [u32; 3], w: [usize; 3], cell: u32) -> [u32; 5] {
    let mut on: Vec<(u32, usize)> = (0..3).filter(|&k| w[k] > 0).map(|k| (v[k], w[k])).collect();
    on.sort();
    match on[..] {
        [(a, _)] => [a, u32::MAX, u32::MAX, 0, 0],
        [(a, p), (b, _)] => [a, b, u32::MAX, p as u32, 0],
        _ => [v[0], v[1], v[2], (w[0] * 64 + w[1]) as u32, cell],
    }
}

/// Which points of a recording were one, and until when: as `torn.js`.
pub struct Torn<'a> {
    /// How many points the model had; those after it were torn from `from` at `when`.
    pub first: usize,
    pub from: &'a [u32],
    pub when: &'a [f64],
}
impl Torn<'_> {
    fn root(&self, mut i: u32) -> u32 {
        while i as usize >= self.first {
            i = self.from[i as usize - self.first];
        }
        i
    }
    fn parted(&self, mut i: u32, mut j: u32) -> f64 {
        let mut t = f64::MAX;
        while i != j {
            if i < j {
                (i, j) = (j, i);
            }
            let Some(k) = (i as usize).checked_sub(self.first) else {
                return f64::MIN;
            };
            (t, i) = (self.when[k], self.from[k]);
        }
        t
    }
}

/// Those of the cells `on` that were ever bent or pressed, and their neighbours.
fn stirred(all: &[Cell], on: &[u32], x: &[Vec<DVec3>], torn: &Torn) -> Vec<u32> {
    let mut meet = BTreeMap::<[u32; 2], Vec<usize>>::new();
    for (k, &c) in on.iter().enumerate() {
        let v = all[c as usize].v.map(|i| torn.root(i));
        for (a, b) in SIDES {
            let side = [v[a].min(v[b]), v[a].max(v[b])];
            meet.entry(side).or_default().push(k);
        }
    }
    let lie = |x: &[DVec3], k: usize| frame(all[on[k] as usize].v.map(|i| x[i as usize]));
    let was: Vec<DMat3> = (0..on.len()).map(|k| lie(&x[0], k)).collect();
    let mut hit = vec![false; on.len()];
    for x1 in &x[1..] {
        let turned: Vec<DMat3> = (0..on.len())
            .map(|k| lie(x1, k) * was[k].transpose())
            .collect();
        for (k, &c) in on.iter().enumerate() {
            let v = all[c as usize].v.map(|i| i as usize);
            hit[k] |= SIDES.iter().any(|&(a, b)| {
                let long = |x: &[DVec3]| x[v[a]].distance(x[v[b]]);
                (long(x1) / long(&x[0]).max(1e-6) - 1.0).abs() > CALM.0
            });
        }
        for by in meet.values() {
            for (a, b) in by.iter().zip(&by[1..]) {
                // How far one turned beyond the other, the way its face looks.
                let look = |k: usize| turned[k] * was[*a].z_axis;
                if look(*a).dot(look(*b)) < CALM.1 {
                    (hit[*a], hit[*b]) = (true, true);
                }
            }
        }
    }
    let near = hit.clone();
    for by in meet.values().filter(|by| by.iter().any(|&k| near[k])) {
        by.iter().for_each(|&k| hit[k] = true);
    }
    let kept = on.iter().zip(&hit).filter(|(_, h)| **h);
    kept.map(|(c, _)| *c).collect()
}

/// The folds of the cells `on`, whose points were at `x` at the moments `t`.
pub fn folds(all: &[Cell], on: &[u32], x: &[Vec<DVec3>], t: &[f64], torn: &Torn) -> Folds {
    let on = &stirred(all, on, x, torn)[..];
    // Those that hang together, by the points they were built on.
    let mut to: BTreeMap<u32, u32> = BTreeMap::new();
    fn top(to: &mut BTreeMap<u32, u32>, i: u32) -> u32 {
        let up = *to.entry(i).or_insert(i);
        if up == i {
            return i;
        }
        let end = top(to, up);
        to.insert(i, end);
        end
    }
    for &c in on {
        let v = all[c as usize].v.map(|i| torn.root(i));
        for k in 1..3 {
            let (a, b) = (top(&mut to, v[0]), top(&mut to, v[k]));
            to.insert(a, b);
        }
    }
    let mut each = BTreeMap::<u32, Vec<u32>>::new();
    for &c in on {
        let v = torn.root(all[c as usize].v[0]);
        each.entry(top(&mut to, v)).or_default().push(c);
    }
    let jobs: Vec<Vec<u32>> = each.into_values().collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let work = || {
        let mut own = Vec::new();
        while let Some(cells) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
            own.push((cells[0], Sheet::new(all, cells, &x[0], torn).run(all, x, t)));
        }
        own
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut parts: Vec<(u32, Folds)> = std::thread::scope(|s| {
        let on: Vec<_> = (0..threads).map(|_| s.spawn(work)).collect();
        on.into_iter().flat_map(|t| t.join().unwrap()).collect()
    });
    parts.sort_by_key(|p| p.0);
    join(parts.into_iter().map(|p| p.1), x.len())
}

/// All of them as one, without the cells that stayed flat.
fn join(parts: impl Iterator<Item = Folds>, moments: usize) -> Folds {
    let each = grid().count();
    let mut out = Folds {
        shift: vec![Vec::new(); moments],
        worn: vec![Vec::new(); moments],
        ..Default::default()
    };
    for p in parts {
        let mut most = vec![0.0f64; p.points];
        for m in &p.shift {
            m.iter()
                .zip(&mut most)
                .for_each(|(d, m)| *m = m.max(d.length()));
        }
        let mut name = vec![u32::MAX; p.points];
        for (k, c) in p.cells.iter().enumerate() {
            let ids = &p.ids[k * each..(k + 1) * each];
            if ids.iter().all(|&i| most[i as usize] < SEEN) {
                continue;
            }
            out.cells.push(*c);
            for &i in ids {
                if name[i as usize] == u32::MAX {
                    name[i as usize] = out.points as u32;
                    out.points += 1;
                    let of = out.shift.iter_mut().zip(&p.shift);
                    of.for_each(|(to, from)| to.push(from[i as usize]));
                    let of = out.worn.iter_mut().zip(&p.worn);
                    of.for_each(|(to, from)| to.push(from[i as usize]));
                }
                out.ids.push(name[i as usize]);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small turn is what its points say it is, wherever they are.
    #[test]
    fn a_turn_by_its_points() {
        let (u, v) = (DVec3::new(-0.6, 0.0, 0.0), DVec3::new(0.7, 0.0, 0.0));
        for (s, z) in [(0.2, 0.05), (-0.9, -0.02), (0.4, 0.0)] {
            let at = [DVec3::new(s, z, 1.0), DVec3::new(0.1, 0.03, -0.8), u, v];
            let way: DVec3 = (0..4).map(|k| at[k] * turn(at)[k]).sum();
            let real = (z / 1.0f64).atan() + (0.03 / 0.8f64).atan();
            assert!(
                (way.length() - real).abs() < 0.01 * real.abs(),
                "{way} {real}"
            );
            assert!((way.dot(up(at)).abs() - real.abs()).abs() < 0.01 * real.abs());
        }
    }

    /// A flat panel of square cells of side 0.25 m, `n` by `m`, its points and its triangles.
    fn panel(n: u32, m: u32) -> (Vec<DVec3>, Vec<[u32; 3]>) {
        let at = |i: u32, j: u32| DVec3::new(0.25 * i as f64, 0.0, 0.25 * j as f64);
        let x = (0..=n)
            .flat_map(|i| (0..=m).map(move |j| at(i, j)))
            .collect();
        let mut v = Vec::new();
        for i in 0..n {
            for j in 0..m {
                let a = i * (m + 1) + j;
                v.extend([[a, a + 1, a + m + 1], [a + 1, a + m + 2, a + m + 1]]);
            }
        }
        (x, v)
    }

    /// The folds of a panel of `metal` drawn along x by the shares `by`, and how long the lines along x
    /// have become, how far their folds stand off, and how far apart they cross the flat.
    fn drawn(metal: &Material, thick: f64, by: &[f64]) -> (Folds, f64, f64, f64) {
        let (x, v) = panel(6, 3);
        let all: Vec<Cell> = v.iter().map(|&v| Cell { v, thick, metal }).collect();
        let at = |s: &f64| {
            x.iter()
                .map(|p| DVec3::new(p.x * (1.0 + s), p.y, p.z))
                .collect()
        };
        let x: Vec<Vec<DVec3>> = by.iter().map(at).collect();
        let t: Vec<f64> = (0..by.len()).map(|i| i as f64).collect();
        let on: Vec<u32> = (0..all.len() as u32).collect();
        let whole = Torn {
            first: x[0].len(),
            from: &[],
            when: &[],
        };
        let f = folds(&all, &on, &x, &t, &whole);
        let (x, shift) = (x.last().unwrap(), f.shift.last().unwrap());
        // Its points by the line along x that they lie on.
        let mut lines = BTreeMap::<i32, BTreeMap<i32, (DVec3, f64)>>::new();
        for (k, &c) in f.cells.iter().enumerate() {
            for (p, (i, j)) in grid().enumerate() {
                let w = [FINE - i - j, i, j].map(|w| w as f64 / FINE as f64);
                let flat: DVec3 = (0..3)
                    .map(|a| x[all[c as usize].v[a] as usize] * w[a])
                    .sum();
                let d = shift[f.ids[k * grid().count() + p] as usize];
                let line = lines.entry((flat.z * 1e4).round() as i32).or_default();
                line.insert((flat.x * 1e4).round() as i32, (flat + d, d.y));
            }
        }
        let (mut long, mut flat, mut turns, mut far) = (0.0, 0.0, 0, Vec::new());
        for line in lines.values() {
            let p: Vec<_> = line.values().collect();
            for w in p.windows(2) {
                long += w[0].0.distance(w[1].0);
                turns += (w[0].1 * w[1].1 < 0.0) as usize;
            }
            flat += 1.5;
            far.extend(p.iter().map(|p| p.1 * p.1));
        }
        // The mean of the squares of a wave of straight sides is a third of that of its height.
        let far = (3.0 * far.iter().sum::<f64>() / far.len() as f64).sqrt();
        (f, long / flat, far, flat / turns.max(1) as f64)
    }

    fn steel() -> Material {
        Material::steel("a panel", 200e6, 350e6)
    }

    /// A sheet pressed shorter keeps its length, and its folds are as long and as high as they must be.
    #[test]
    fn a_pressed_sheet_folds() {
        let by: Vec<f64> = (0..=10).map(|i| -0.01 * i as f64).collect();
        for n in [4, 7, 11] {
            let e = -by[n - 1];
            let (_, long, far, half) = drawn(&steel(), 0.9e-3, &by[..n]);
            let steep = (2.0 * (e - BOW)).sqrt();
            let h = fold::half(HELD, 0.9e-3) * (PACKED / steep).cbrt();
            let tell = format!("{e:.2} shorter: {long:.3} long, {far:.4} of {:.4} off, a wave is 2 x {half:.4} of {h:.4}", h * steep / 2.0);

            println!("{tell}");
            assert!(
                (long - 1.0 + BOW).abs() < 0.02,
                "{long} of its length at {e}"
            );
            let high = far / (h * steep / 2.0);
            // Longer than that by half, for they keep the length that they had at first.
            assert!((0.5..2.0).contains(&high) && (0.5..2.0).contains(&(half / h)));
        }
    }

    /// The paint of steel comes off along its creases and nowhere else, for good; that of a bumper stays on.
    #[test]
    fn paint_cracks_along_creases() {
        let by = [0.0, -0.05, -0.12, -0.12, -0.1];
        let f = drawn(&steel(), 0.9e-3, &by).0;
        let off = |m: &[u8]| m.iter().filter(|&&w| w > 38).count() as f64 / m.len() as f64;
        let all: Vec<f64> = f.worn.iter().map(|m| off(m)).collect();
        println!("off at {all:.3?} of the points");
        assert!(all[0] == 0.0 && all[1] < 0.02 && (0.02..0.6).contains(&all[4]));
        for m in f.worn.windows(2) {
            assert!(m[0].iter().zip(&m[1]).all(|(a, b)| a <= b));
        }
        let f = drawn(&Material::plastic(), 2.15e-3, &by).0;
        assert!(f.worn.iter().flatten().all(|&w| w == 0));
    }

    /// One that is only pulled, or moved, has none.
    #[test]
    fn a_pulled_sheet_stays_flat() {
        let by: Vec<f64> = (0..=5).map(|i| 0.01 * i as f64).collect();
        let f = drawn(&steel(), 0.9e-3, &by).0;
        let far = |f: &Folds| {
            f.shift
                .iter()
                .flatten()
                .map(|d| d.length())
                .fold(0.0, f64::max)
        };
        assert!(far(&f) < 1e-3, "{}", far(&f));
        assert_eq!(drawn(&steel(), 0.9e-3, &[0.0, 0.0]).0.cells.len(), 0);
    }

    /// Most of the bend of steel stays when it is let go, and little of that of a bumper's plastic.
    #[test]
    fn steel_creases_and_plastic_comes_back() {
        let stays = |metal: &Material, thick: f64| {
            let (x, v) = panel(3, 2);
            let all: Vec<Cell> = v.iter().map(|&v| Cell { v, thick, metal }).collect();
            let on: Vec<u32> = (0..all.len() as u32).collect();
            let whole = Torn {
                first: x.len(),
                from: &[],
                when: &[],
            };
            let mut s = Sheet::new(&all, &on, &x, &whole);
            s.rough(&all, &x);
            let mut was = s.flat(&all, &x);
            for k in 1..=5 {
                let by = 1.0 - 0.01 * k as f64;
                let x: Vec<DVec3> = x.iter().map(|p| DVec3::new(p.x * by, p.y, p.z)).collect();
                let now = s.flat(&all, &x);
                s.carry(&was, &now);
                s.lay(&now, &vec![true; all.len()], 0.0);
                was = now;
            }
            let (mut bent, mut stay) = (0.0, 0.0);
            for b in &s.bends {
                let at = b.v.map(|i| s.x[i as usize]);
                let way: DVec3 = (0..4).map(|k| at[k] * b.by[k]).sum();
                bent += way.dot(up(at)).abs();
                stay += b.rest.abs();
            }
            stay / bent
        };
        let (a, b) = (
            stays(&steel(), 0.9e-3),
            stays(&Material::plastic(), 2.15e-3),
        );
        println!("of a bend {a:.2} stays in steel and {b:.2} in plastic");
        assert!(a > 0.7 && b < 0.5 * a);
    }
}
