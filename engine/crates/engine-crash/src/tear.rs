//! Sheet metal that is drawn too far parts.
//!
//! **When.** A sheet that is drawn out thins evenly until its hardening cannot make up for that any
//! more. From then on it only gives in one place, a neck across the pull, and there it parts.
//! Kept from narrowing, as next to anything stiff, metal whose stress grows as εⁿ necks at ε₁ = n
//! (Hill 1952). If it narrows as it is drawn it goes further, to the same thinness: ε₁ + ε₂ = n. If
//! it is drawn both ways it goes further too, by about half of ε₂ (Keeler 1965, Goodwin 1968). These
//! are the strains of the middle of the sheet, for bending makes no neck, and of the metal: what is
//! folded inside a triangle only makes it look shorter ([`crate::fold`]).
//!
//! In the neck it is drawn on by about 0.54 of its gauge before it parts, however long the sheet is:
//! that is what the rule for ships' plates has (Germanischer Lloyd; Scharrer and others 2002), and
//! Keeler and Brazier's for steel sheet, measured on circles of 2.5 mm, comes to nearly the same. A
//! triangle is longer than a neck, so it bears that much less strain the larger it is.
//!
//! **Where.** Between triangles, along their edges: nothing is taken away, and each keeps the metal
//! and the heat it has. At one of the three corners the sheet round the point is cut in two, by an
//! edge that leads to its border or by two, where most pulls on every metre and millimetre of the
//! cut. So a crack begins, and as its ends are where the metal round it is drawn the most, it runs
//! on from there. Where it meets another or a border the last point goes too.
//!
//! **How it runs on.** Metal is drawn the more the nearer it is to the end of a crack, and a
//! triangle there shows only the mean. So a crack that is there runs on by what it takes and what
//! it gives: to open one more edge takes the work that the neck there does, and gives half of what
//! the metal ahead holds the end together with, times how far the crack is open one edge behind it
//! (virtual crack closure: Rybicki and Kanninen 1977). It opens where it gives more than it takes.
//!
//! **How.** The point becomes two. They have between them the mass that it had, its velocity, and
//! their centre where it was, so momentum, spin and energy stay what they were to the last digit.
//! Each is drawn back into its own side by half of what the neck was drawn out by, since the sheet
//! is only whole up to there; that strains nothing. From then on each side pulls on its own point,
//! and the two are surfaces to each other like any others.
//!
//! A point that something else is tied to parts in the same way, and the lesser side goes free. What
//! this leaves out: metal that shears through without a neck, as strong steel does, for which both
//! laws are too kind; cracks that begin where it is folded sharply; and that a mesh this coarse does
//! not show how much more is drawn at a hole than round about. Members do not tear at all.

use crate::contact::rip::Rip;
use crate::crease::Creases;
use crate::frame::{groups, FREE};
use crate::gather::Gather;
use crate::material::Material;
use crate::model::SKIN;
use crate::pane::{face, Face};
use crate::sheet::Block;
use crate::sim::{Sim, BLOCKS};
use crate::simd::{to_grid, F8, L};
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

/// What a neck is drawn out by before it parts, as a share of the gauge.
const NECK: f64 = 0.54;
/// A cut whose sides would have to be drawn back by more than so many times that to clear it by as
/// much, or by more than this share of a triangle, is not made.
const SLANTS: f64 = 3.0;
const SHARE: f64 = 0.25;

/// One point of a sheet became two.
#[derive(Clone, Debug)]
pub struct Tear {
    /// The step it was at the end of.
    pub step: u64,
    pub time: f64,
    pub from: u32,
    pub new: u32,
    /// The triangles that have the new one, and how far the old one was drawn back (m).
    pub tris: Vec<u32>,
    pub by: DVec3,
}

/// What tells when eight triangles tear.
#[derive(Clone, Copy, Debug)]
struct Limit {
    /// The inverse of their shape at rest as they were made, and half their gauge then (m).
    first: [F8; 4],
    half: F8,
    /// How far they may be drawn before they neck, kept from narrowing, and what the neck adds.
    most: F8,
    neck: F8,
    /// None can be drawn so far while it is thicker than this (half, m).
    thin: F8,
}

#[derive(Clone, Debug, Default)]
pub struct Tears {
    limits: Vec<Limit>,
    /// The triangles round each point, by their places among the metal.
    fans: Vec<Vec<u32>>,
    /// Points of members' skins, which stay as they are.
    skin: Vec<bool>,
    /// Points where two pieces hang together by nothing else since a crack came there, and a
    /// triangle of each.
    hinges: Vec<(u32, [u32; 2])>,
    tips: Vec<Tip>,
    /// The most that a sheet of each material holds, for its gauge as it was made, when it is
    /// drawn and kept from narrowing (Pa).
    holds: Vec<f64>,
    pub all: Vec<Tear>,
    /// The blocks whose stiffness has to be fitted to the step again, and whether what hangs on
    /// points has to be too.
    pub(crate) unfit: BTreeSet<u32>,
    pub(crate) loosened: bool,
}

/// Where a crack ends.
#[derive(Clone, Copy, Debug)]
struct Tip {
    point: u32,
    /// The two points on the sides of the crack next to it, if they are known, and how far apart
    /// those are when it is shut (m).
    lips: Option<[u32; 2]>,
    gap: f64,
}

/// A way to cut a sheet: how hard its sides are pulled apart (Pa), the point, the points it leads
/// to, and the triangles that leave.
type Way = (f64, u32, Vec<u32>, Vec<u32>);

/// How a sheet may be cut at a point.
#[derive(Clone, Debug)]
struct Cut {
    point: u32,
    /// The points that it leads to.
    to: Vec<u32>,
    /// The triangles on the side that leaves, and what of the point's mass goes with them (kg).
    gone: Vec<u32>,
    kg: f64,
    /// How far the point is drawn back, and the new one.
    by: [DVec3; 2],
}

/// The triangles round a point that have each other point.
type Spokes = BTreeMap<u32, Vec<u32>>;

impl Limit {
    fn new(b: &Block, necks: impl Fn(usize) -> Option<f64>) -> Limit {
        let mut l = Limit {
            first: b.at_rest(),
            half: b.half,
            most: F8::all(f32::MAX),
            neck: F8::ZERO,
            thin: F8::ZERO,
        };
        for i in (0..L).filter(|i| b.used >> i & 1 == 1) {
            let Some(n) = necks(i) else { continue };
            let half = b.half.0[i];
            // As long as it would be were it square.
            let long = (b.vol.0[i] / half).sqrt();
            l.neck.0[i] = NECK as f32 * 2.0 * half / long;
            l.most.0[i] = n as f32;
            l.thin.0[i] = half * (-l.most.0[i]).exp();
        }
        l
    }
    /// How far lane `i` of `b` has been drawn before it necked, for what makes it neck; and what
    /// one neck takes of that.
    fn drawn(&self, b: &Block, i: usize) -> [f64; 2] {
        let [most, across] = b.drawn(i, &self.first);
        // The more it narrows the less a neck thins it.
        let neck = self.neck.0[i] as f64 * (1.0 + across.min(0.0) / most.max(1e-9)).max(0.0);
        [most - (0.5 * across).max(-across) - neck, neck]
    }
    /// It has necked, and does not again before it is drawn as much further as that takes.
    fn necked(&mut self, b: &Block, i: usize) {
        if self.thin.0[i] > 0.0 {
            let [now, neck] = self.drawn(b, i).map(|v| v as f32);
            self.most.0[i] = self.most.0[i].max(now) + neck;
            self.thin.0[i] = self.half.0[i] * (-self.most.0[i]).exp();
        }
    }
}

/// Where a block's triangles and creases push.
pub(crate) fn gathers(n: usize, blocks: &[Block], creases: &Creases) -> [Gather; 2] {
    let corners: Vec<[u32; L]> = blocks.iter().flat_map(Block::corners).collect();
    let points: Vec<[u32; L]> = creases.points().collect();
    [
        Gather::new(n, &corners, blocks.chunks(BLOCKS).map(|b| 3 * b.len())),
        Gather::new(n, &points, creases.pieces()),
    ]
}

impl Sim {
    /// The point of the model that a point was, before anything tore there.
    pub fn made(&self, mut i: u32) -> u32 {
        let had = self.x.len() - self.tears.all.len();
        while i as usize >= had {
            i = self.tears.all[i as usize - had].from;
        }
        i
    }

    /// Ready to tear: what a simulation starts with.
    pub(crate) fn whole(&self) -> Tears {
        let mut s = Tears {
            fans: vec![Vec::new(); self.x.len()],
            skin: vec![false; self.x.len()],
            ..Default::default()
        };
        for t in self.tris.iter().filter(|t| t.material == SKIN) {
            t.v.iter().for_each(|&i| s.skin[i as usize] = true);
        }
        for (l, &k) in (0..).zip(&self.metal) {
            let v = self.tris[k as usize].v;
            v.iter().for_each(|&i| s.fans[i as usize].push(l));
        }
        s.holds = self.materials.iter().map(Material::most_held).collect();
        s.limits = (0..)
            .zip(&self.blocks)
            .map(|(n, b)| {
                let of = |i: usize| self.tris[self.metal[n * L + i] as usize].material;
                Limit::new(b, |i| self.materials[of(i) as usize].necks)
            })
            .collect();
        s
    }

    /// Part the sheets where they are drawn too far, as a step ends.
    pub(crate) fn rip(&mut self) {
        let mut over: Vec<(f64, u32)> = Vec::new();
        for (n, (b, l)) in self.blocks.iter().zip(&self.tears.limits).enumerate() {
            for i in (0..L).filter(|&i| b.half.0[i] < l.thin.0[i]) {
                let past = l.drawn(b, i)[0] - l.most.0[i] as f64;
                if past > 0.0 {
                    over.push((past, (n * L + i) as u32));
                }
            }
        }
        let runs = self.running();
        if over.is_empty() && runs.is_empty() && self.tears.hinges.is_empty() {
            return;
        }
        let had = self.x.len();
        // What is near a new crack springs back before it is looked at again.
        let mut near = BTreeSet::new();
        for (k, pair) in std::mem::take(&mut self.tears.hinges) {
            self.unhinge(k, pair, &mut near);
        }
        over.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for (_, l) in over {
            let (b, i) = (l as usize / L, l as usize % L);
            if self.corners(l).iter().any(|i| near.contains(i)) {
                continue;
            }
            match self.choose(l) {
                Some(cut) => {
                    // Those beside the cut have their neck there.
                    if !cut.to.iter().any(|k| self.corners(l).contains(k)) {
                        self.tears.limits[b].necked(&self.blocks[b], i);
                    }
                    self.open(cut, &mut near);
                }
                // Nothing pulls it apart, or there is no room: not before it is thinner.
                None => self.tears.limits[b].thin.0[i] = self.blocks[b].half.0[i],
            }
        }
        for way in runs {
            if !near.contains(&way.1) {
                if let Some(cut) = self.draw(way.1, way.2, way.3) {
                    self.open(cut, &mut near);
                }
            }
        }
        if self.x.len() > had {
            self.pushes = gathers(self.x.len(), &self.blocks, &self.creases);
        }
    }

    /// The cracks that run on now, and how.
    fn running(&mut self) -> Vec<Way> {
        let mut out = Vec::new();
        let mut tips = std::mem::take(&mut self.tears.tips);
        tips.retain_mut(|tip| {
            let at = |k: u32| self.x[k as usize];
            let Some([a, b]) = tip.lips.or_else(|| self.lips(tip.point)) else {
                // Something else parted there.
                return false;
            };
            tip.lips = Some([a, b]);
            let open = at(a) - at(b);
            // Metal pulls at most a few times as hard as it needs to here.
            if open.length() - tip.gap > 0.5 * tip.gap {
                out.extend(self.runs(tip, open));
            }
            true
        });
        self.tears.tips = tips;
        out
    }
    /// The points next to a crack's end on its sides.
    fn lips(&self, k: u32) -> Option<[u32; 2]> {
        let spokes = self.spokes(k);
        let mut sides = spokes.iter().filter(|(_, l)| l.len() == 1);
        let both = [*sides.next()?.0, *sides.next()?.0];
        (sides.next().is_none() && pieces(&spokes, &[]).len() == 1).then_some(both)
    }
    /// How a crack that is this far `open` next to its end runs on, if it does.
    fn runs(&self, tip: &Tip, open: DVec3) -> Option<Way> {
        let k = tip.point;
        if !self.parts(k) {
            return None;
        }
        let spokes = self.spokes(k);
        let first = spokes.values().next()?[0];
        let best = self.cuts(k, first, &spokes).into_iter();
        let best = best.max_by(|a, b| a.0.total_cmp(&b.0))?;
        let [a, _] = tip.lips?;
        let (gone, all) = (&best.3, spokes.values().flatten());
        let rest: BTreeSet<u32> = all.copied().filter(|l| !gone.contains(l)).collect();
        let pull = 0.5 * (self.pull(k, gone.iter()) - self.pull(k, rest.iter()));
        let leaves = gone.iter().any(|&l| self.corners(l).contains(&a));
        let open = open * (1.0 - tip.gap / open.length()) * if leaves { 1.0 } else { -1.0 };
        // Half of every edge is this point's, but the whole of it opens.
        let gives = 0.5 * pull.dot(open) / (2.0 * self.area(k, &best.2, &spokes));
        let (b, i) = (first as usize / L, first as usize % L);
        let tri = self.metal[first as usize] as usize;
        let thick = 2.0 * self.tears.limits[b].half.0[i] as f64;
        let takes = NECK * thick * self.tears.holds[self.tris[tri].material as usize];
        (gives > takes).then_some(best)
    }

    fn corners(&self, l: u32) -> [u32; 3] {
        self.blocks[l as usize / L].v.map(|v| v[l as usize % L])
    }
    /// The two edges of a triangle from its first corner, where its points are `at`.
    fn sides(&self, l: u32, at: impl Fn(u32) -> DVec3) -> [DVec3; 2] {
        let [a, b, c] = self.corners(l).map(at);
        [b - a, c - a]
    }
    /// The triangles round a point that are whole.
    fn fan(&self, i: u32) -> impl Iterator<Item = u32> + '_ {
        let all = self.tears.fans[i as usize].iter().copied();
        all.filter(|&l| !self.panes.fell(self.metal[l as usize] as usize))
    }
    fn spokes(&self, i: u32) -> Spokes {
        let mut all = Spokes::new();
        for l in self.fan(i) {
            for k in self.corners(l).into_iter().filter(|&k| k != i) {
                all.entry(k).or_default().push(l);
            }
        }
        all
    }
    /// The metal a point has of a triangle (kg).
    fn third(&self, l: u32) -> f64 {
        let (b, i) = (&self.blocks[l as usize / L], l as usize % L);
        b.vol.0[i] as f64 * b.metal(i) / 3.0
    }
    /// Whether a point can become two.
    fn parts(&self, i: u32) -> bool {
        let k = i as usize;
        let moves = match self.frames.on[k] {
            FREE => self.inv[k] > 0.0,
            f => self.frames.all[f as usize].inv > 0.0 || self.v[k] == DVec3::ZERO,
        };
        moves && !self.tears.skin[k] && !self.joints.loose.contains(&i)
    }

    /// The cut at a corner of this triangle that is pulled at the hardest, of those that can be
    /// made.
    fn choose(&self, l: u32) -> Option<Cut> {
        let corners = self.corners(l).into_iter().filter(|&i| self.parts(i));
        let mut all: Vec<Way> = corners
            .flat_map(|i| self.cuts(i, l, &self.spokes(i)))
            .collect();
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        all.into_iter()
            .find_map(|(_, i, to, gone)| self.draw(i, to, gone))
    }
    /// The cuts at point `i` of the piece that triangle `l` is in, which its edges are pulled at:
    /// up to a border, or right through.
    fn cuts(&self, i: u32, l: u32, spokes: &Spokes) -> Vec<Way> {
        let whole = pieces(spokes, &[]);
        let Some(mine) = whole.into_iter().find(|p| p.contains(&l)) else {
            return Vec::new();
        };
        let own: Spokes = (spokes.iter())
            .filter(|(_, l)| mine.contains(&l[0]))
            .map(|(&k, l)| (k, l.clone()))
            .collect();
        let inner = own.iter().filter(|(_, l)| l.len() > 1);
        let inner: Vec<u32> = inner.map(|(&k, _)| k).collect();
        let cut = |to: &[u32]| {
            let sides = pieces(&own, to);
            (sides.len() > 1).then(|| self.weigh(i, to, sides, &own))
        };
        let one: Vec<_> = inner.iter().filter_map(|&k| cut(&[k])).collect();
        if !one.is_empty() {
            return one.concat();
        }
        let two = (0..inner.len()).flat_map(|n| (0..n).map(move |m| (m, n)));
        two.filter_map(|(m, n)| cut(&[inner[m], inner[n]]))
            .flatten()
            .collect()
    }

    /// How hard each side of a cut at point `i` is pulled off the rest (Pa), if it is.
    fn weigh(&self, i: u32, to: &[u32], mut sides: Vec<Vec<u32>>, own: &Spokes) -> Vec<Way> {
        let kg = |side: &Vec<u32>| side.iter().map(|&l| self.third(l)).sum::<f64>();
        // The lesser leaves.
        sides.sort_by(|a, b| kg(a).total_cmp(&kg(b)));
        if sides.len() == 2 {
            sides.pop();
        }
        let at = |k: u32| self.x[k as usize];
        let lanes: BTreeSet<u32> = own.values().flatten().copied().collect();
        let area = self.area(i, to, own);
        // From end to end of the cut.
        let along = match to {
            [k] => at(*k) - at(i),
            [m, k, ..] => at(*k) - at(*m),
            [] => DVec3::ZERO,
        };
        let along = along.normalize_or_zero();
        let of = |side: Vec<u32>| {
            let rest: Vec<u32> = lanes
                .iter()
                .copied()
                .filter(|l| !side.contains(l))
                .collect();
            let way = self.way(i, &side) - self.way(i, &rest);
            let way = (way - along * along.dot(way)).normalize_or_zero();
            let pulled = 0.5 * (self.pull(i, side.iter()) - self.pull(i, rest.iter()));
            let pulled = pulled.dot(way) / area;
            (pulled > 0.0).then(|| (pulled, i, to.to_vec(), side))
        };
        sides.into_iter().filter_map(of).collect()
    }

    /// What stretching pulls these triangles' corners at point `i` with (N).
    fn pull<'a>(&self, i: u32, side: impl Iterator<Item = &'a u32>) -> DVec3 {
        let at = |k: u32| self.x[k as usize];
        side.fold(DVec3::ZERO, |sum, &l| {
            let c = self.corners(l).iter().position(|&k| k == i);
            let e = self.sides(l, at);
            sum + self.blocks[l as usize / L].pulls(l as usize % L, &e)[c.unwrap()]
        })
    }
    /// The half next to `i` of the edges from there `to` other points, by the gauge there is (m²).
    fn area(&self, i: u32, to: &[u32], spokes: &Spokes) -> f64 {
        let half = |k: &u32| {
            let gauge = |l: &u32| self.blocks[*l as usize / L].half.0[*l as usize % L] as f64;
            let thick = 2.0 * spokes[k].iter().map(gauge).sum::<f64>() / spokes[k].len() as f64;
            0.5 * thick * self.x[*k as usize].distance(self.x[i as usize])
        };
        to.iter().map(half).sum()
    }

    /// Which way these triangles lie from point `i`, each for as much as it is of what is round it.
    fn way(&self, i: u32, side: &[u32]) -> DVec3 {
        let at = |k: u32| self.x[k as usize] - self.x[i as usize];
        side.iter().fold(DVec3::ZERO, |sum, &l| {
            let v = self.corners(l);
            let mut others = v.into_iter().filter(|&k| k != i).map(at);
            let [a, b] = [others.next(), others.next()].map(|k| k.expect("a triangle has two"));
            let mid = a.normalize_or_zero() + b.normalize_or_zero();
            sum + mid.normalize_or_zero() * a.angle_between(b)
        })
    }

    /// How a point is drawn back on both sides of a cut, if there is room.
    fn draw(&self, i: u32, to: Vec<u32>, gone: Vec<u32>) -> Option<Cut> {
        let at = |k: u32| self.x[k as usize];
        let fan: Vec<u32> = self.fan(i).collect();
        let rest: Vec<u32> = fan.iter().copied().filter(|l| !gone.contains(l)).collect();
        let way = (self.way(i, &gone) - self.way(i, &rest)).try_normalize()?;
        let gauge = |l: &u32| 2.0 * self.tears.limits[*l as usize / L].half.0[*l as usize % L];
        let thick = fan.iter().map(gauge).sum::<f32>() as f64 / fan.len() as f64;
        // From its edges, whichever way they run.
        let clears = |&k: &u32| {
            let along = (at(k) - at(i)).normalize_or_zero();
            (way - along * along.dot(way)).length()
        };
        let least = to.iter().map(clears).fold(1.0, f64::min);
        if least * SLANTS < 1.0 {
            return None;
        }
        let far = way * (NECK * thick / least);
        let kg: f64 = gone.iter().map(|&l| self.third(l)).sum();
        let still = self.frames.on[i as usize] != FREE
            && self.frames.all[self.frames.on[i as usize] as usize].inv == 0.0;
        let share = if still {
            0.0
        } else {
            kg / self.mass[i as usize]
        };
        let by = [-far * share, far * (1.0 - share)];
        let new = self.x.len() as u32;
        for (side, by) in [(&rest, by[0]), (&gone, by[1])] {
            for &l in side {
                let e = self.sides(l, at);
                let v = self.corners(l);
                let c = v.iter().position(|&k| k == i).unwrap();
                let across = at(v[(c + 1) % 3]).distance(at(v[(c + 2) % 3]));
                if by.length() * across > SHARE * e[0].cross(e[1]).length() {
                    return None;
                }
            }
        }
        let named = |l: &u32| {
            let v = self.corners(*l);
            if gone.contains(l) {
                v.map(|k| if k == i { new } else { k })
            } else {
                v
            }
        };
        let round: Vec<[u32; 3]> = fan.iter().map(named).collect();
        let others = self.tris.iter().map(|t| t.v).filter(|v| !v.contains(&i));
        let on = &self.frames.on;
        let clear = (self.contact).is_clear(&round, others, &self.x, on, [i, new], by);
        clear.then_some(Cut {
            point: i,
            to,
            gone,
            kg,
            by,
        })
    }

    /// Make a cut, and part what then only hangs together at its ends. Adds the points about it
    /// to `near`.
    fn open(&mut self, cut: Cut, near: &mut BTreeSet<u32>) {
        let i = cut.point;
        near.insert(i);
        let spokes = self.spokes(i);
        near.extend(spokes.keys());
        let was: Vec<usize> = (cut.to.iter())
            .map(|&k| pieces(&self.spokes(k), &[]).len())
            .collect();
        for k in &cut.to {
            self.loosen(i, *k, &spokes[k]);
        }
        let ends: Vec<(u32, [u32; 2])> = (cut.to.iter())
            .filter_map(|k| {
                let (gone, rest): (Vec<u32>, Vec<u32>) =
                    spokes[k].iter().partition(|l| cut.gone.contains(l));
                Some((*k, [*gone.first()?, *rest.first()?]))
            })
            .collect();
        let gap = (cut.by[1] - cut.by[0]).length();
        self.tears.tips.retain(|t| t.point != i);
        self.part(cut);
        near.insert(self.x.len() as u32 - 1);
        for (pair, was) in ends.into_iter().zip(was) {
            if pieces(&self.spokes(pair.0), &[]).len() > was {
                self.unhinge(pair.0, pair.1, near);
            } else {
                self.tears.tips.push(Tip {
                    point: pair.0,
                    lips: None,
                    gap,
                });
            }
        }
    }

    /// Part two pieces that only hang together at point `k`, or else try again after the next step.
    fn unhinge(&mut self, k: u32, pair: [u32; 2], near: &mut BTreeSet<u32>) {
        if !self.parts(k) {
            return;
        }
        let sides = pieces(&self.spokes(k), &[]);
        let of = |l: u32| sides.iter().find(|p| p.contains(&l));
        let (Some(a), Some(b)) = (of(pair[0]), of(pair[1])) else {
            return;
        };
        if a == b {
            return;
        }
        let kg = |side: &Vec<u32>| side.iter().map(|&l| self.third(l)).sum::<f64>();
        let less = if kg(a) < kg(b) { a } else { b };
        match self.draw(k, Vec::new(), less.clone()) {
            Some(cut) => {
                near.insert(k);
                near.insert(self.x.len() as u32);
                near.extend(self.spokes(k).keys());
                self.part(cut);
            }
            None => self.tears.hinges.push((k, pair)),
        }
    }

    /// The edge from `i` to `k` opens between its triangles `on` it.
    fn loosen(&mut self, i: u32, k: u32, on: &[u32]) {
        let free = self.creases.free_slot();
        let mut folds = BTreeMap::new();
        for &l in on {
            let v = self.corners(l);
            let c = v.iter().position(|&p| p != i && p != k).unwrap();
            let (b, n) = (l as usize / L, l as usize % L);
            let e = self.blocks[b].edge[c][n];
            if e != free {
                let fold = *folds.entry(e).or_insert_with(|| self.creases.open(e));
                self.blocks[b].let_go(n, c, fold, free);
            }
            self.tears.limits[b].necked(&self.blocks[b], n);
        }
    }

    /// A point becomes two.
    fn part(
        &mut self,
        Cut {
            point: i,
            gone,
            kg,
            by,
            ..
        }: Cut,
    ) {
        let (new, old) = (self.x.len() as u32, i as usize);
        let fan: Vec<u32> = self.fan(i).collect();
        let metal: f64 = fan.iter().map(|&l| self.third(l)).sum();
        let faces: BTreeSet<Face> = gone.iter().map(|&l| face(self.corners(l))).collect();
        let free = self.creases.free_slot();
        let creased = |s: &Sim, l: u32| {
            let all = s.blocks[l as usize / L].edge.map(|e| e[l as usize % L]);
            all.into_iter().filter(|&e| e != free).collect::<Vec<u32>>()
        };
        let mut slots = BTreeSet::new();
        for &l in &fan {
            slots.extend(creased(self, l));
        }
        for &l in &gone {
            for e in creased(self, l) {
                self.creases.rename(e, i, new);
            }
            let rename = |v: &mut u32| {
                if *v == i {
                    *v = new;
                }
            };
            let (b, n) = (l as usize / L, l as usize % L);
            (self.blocks[b].v.iter_mut()).for_each(|v| rename(&mut v[n]));
            let tri = self.metal[l as usize] as usize;
            self.tris[tri].v.iter_mut().for_each(rename);
        }
        self.tears.fans[old].retain(|l| !gone.contains(l));
        for tip in &mut self.tears.tips {
            tip.lips = tip.lips.filter(|l| !l.contains(&i));
        }
        self.tears.fans.push(gone.clone());
        self.tears.skin.push(false);

        // Two points that move as the one did.
        let was = self.x[old];
        self.x[old] = was + by[0];
        self.x.push(was + by[1]);
        self.v.push(self.v[old]);
        self.was.push(self.was[old]);
        if !self.went.is_empty() {
            self.went.push(self.went[old]);
        }
        self.mass[old] -= kg;
        self.mass.push(kg);
        let is_free = self.frames.on[old] == FREE;
        self.inv.push(if is_free { 1.0 / kg } else { 0.0 });
        if is_free {
            self.inv[old] = 1.0 / self.mass[old];
        }
        self.force.push([0.0; 4]);
        self.grid.push(to_grid(self.x[new as usize]));

        // Nothing is strained by where they are now.
        let x = &self.x;
        let are = |k: u32| x[k as usize];
        let were = |k: u32| if k == i || k == new { was } else { are(k) };
        slots.iter().for_each(|&e| self.creases.shift(e, were, are));
        for &l in &fan {
            let (b, n) = (l as usize / L, l as usize % L);
            let e = [&self.sides(l, were), &self.sides(l, are)];
            let block = &mut self.blocks[b];
            let fold = block.edge.map(|e| self.creases.angle[e[n] as usize]);
            block.reshape(n, e, fold, &mut self.tears.limits[b].first);
            self.tears.unfit.insert(b as u32);
        }

        self.frames.share(i, kg, by);
        self.joints.grow(is_free);
        if self.joints.is_glued(i, &self.frames) {
            let body = self.frames.by[old];
            let f = &self.frames.all[self.frames.on[old] as usize];
            let own = |k: &u32| self.frames.by[*k as usize] == body;
            let own = f.points.iter().copied().filter(|k| *k != new && own(k));
            let own: Vec<u32> = own
                .filter(|&k| self.joints.is_glued(k, &self.frames))
                .collect();
            self.frames.retie(body, &own);
            self.tears.loosened = true;
        }
        self.tears.loosened |= self.mounts.iter().any(|m| m.is_at(i));
        let kept = 1.0 - kg / metal;
        let mut pivots = std::mem::take(&mut self.pivots);
        pivots.rip([i, new], kept, |k| self.spokes(k).into_keys().collect());
        self.pivots = pivots;
        let rip = Rip {
            i,
            j: new,
            gone: &faces,
        };
        self.contact.rip(&rip, &self.frames.on, kg / metal);
        self.tears.all.push(Tear {
            step: self.steps,
            time: self.time,
            from: i,
            new,
            tris: gone.iter().map(|&l| self.metal[l as usize]).collect(),
            by: by[0],
        });
    }
}

/// The pieces the triangles round a point are in, joined by all its edges but these.
fn pieces(spokes: &Spokes, cut: &[u32]) -> Vec<Vec<u32>> {
    let all = spokes.values().flatten().copied();
    let joined = spokes.iter().filter(|(k, _)| !cut.contains(k));
    let pairs = joined.flat_map(|(_, l)| l.windows(2).map(|w| [w[0], w[1]]));
    groups(all, pairs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::Material;
    use crate::model::{Model, Tri};

    /// The lid of a hood and its lining still hang together at a corner. To part them there it is
    /// drawn back, but not to the other side of the lid: that is no gap too small, for nothing
    /// comes near anything else, and yet the lining would go through.
    #[test]
    fn a_corner_is_not_drawn_through_what_it_hung_on() {
        for (rise, parts) in [(0.1, false), (-0.1, true)] {
            let mut m = Model::default();
            let (steel, part) = (m.material(Material::mild()), m.part("all"));
            let i = m.point([0.0; 3]);
            let ends = |y: f64, z: f64| [[0.12, y, 0.0], [-0.02, 1.2 * y, z]];
            let [a, b] = ends(-0.05, rise).map(|p| m.point(p));
            let [c, d] = ends(0.05, rise).map(|p| m.point(p));
            let [e, f] = [-0.02, 0.02].map(|y| m.point([0.1, y, 0.006]));
            for v in [[i, a, c], [i, b, a], [i, c, d], [i, e, f]] {
                let material = steel;
                m.tris.push(Tri {
                    v,
                    thick: 1e-3,
                    material,
                    part,
                });
            }
            let s = Sim::new(&m);
            let of = |t: u32| s.metal.iter().position(|&k| k == t).unwrap() as u32;
            assert_eq!(s.draw(i, Vec::new(), vec![of(3)]).is_some(), parts);
        }
    }
}
