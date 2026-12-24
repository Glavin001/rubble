//! Which pairs are near each other, and when to look at them again.
//!
//! Three things wait until enough has moved ([`Waits`]): a patch until it may be out of the box
//! its neighbours were looked for in, two neighbouring patches until a pair may be close that is
//! not listed, and eight listed pairs until one of them may touch. All is counted against the
//! drift of everything, so a car flying at 200 km/h costs what a parked one does.

use super::gap::{measure, Cell, SLOP};
use super::hull::{apart, stir};
use super::patch::{Found, Patches};
use super::press::Name;
use super::wait::{Waits, Ways, FAR};
use crate::crew::Crew;
use crate::frame::Frames;
use crate::model::Tri;
use crate::movers::Movers;
use crate::simd::{Grid, Wide, F8, L, SPAN};
use crate::wide;
use glam::DVec3;

/// How far a patch may go before its neighbours are looked for again (m), and for how many
/// steps ahead its box is drawn out the way it is going.
const REACH: f64 = 0.03;
const AHEAD: f64 = 32.0;
/// The most a list's margin need be (m), and how many steps it should last at the speed now.
const MARGIN: f32 = 0.02;
const LAST: f32 = 48.0;
/// Two patches with room between them for so many steps like the next need no list.
const ENOUGH: f32 = 8.0;
/// How much further than it looked the step ahead may go before all are asked again (m).
const SPARE: f32 = 5e-4;
/// The drift is reckoned anew every so many moves.
const CALM: u32 = 16;

/// Two patches near each other.
#[derive(Clone, Debug, Default)]
struct Pair {
    /// Its listed pairs, in eights.
    cells: Vec<u32>,
    /// They share points, so nothing keeps them apart as wholes; else the way they last were.
    joined: bool,
    way: [f32; 3],
}

/// Eight boxes.
#[derive(Clone, Copy, Debug)]
pub struct Boxes {
    lo: [F8; 3],
    hi: [F8; 3],
}

type Box3 = ([f32; 3], [f32; 3]);

#[derive(Clone, Debug, Default)]
pub struct Watches {
    pub patches: Patches,
    /// How each point moves against the drift (m/s), and each patch: its middle, and its points
    /// at most about that; and how far it has gone (m).
    v: Vec<[f32; 4]>,
    stir: Vec<[f32; 4]>,
    far: Vec<(DVec3, f64)>,
    ways: Ways,
    /// How far each was to go when all were last asked, and the most any has added since (m).
    asked: Vec<[f32; 4]>,
    more: f32,
    boxes: Vec<Boxes>,
    out: Waits,
    pairs: Vec<Pair>,
    lists: Waits,
    /// Each patch's pairs.
    of: Vec<Vec<u32>>,
    pub cells: Vec<Cell>,
    waits: Waits,
    /// The cells that have a pair which could touch in the step ahead.
    pub live: Vec<u32>,
    /// Which patches use each point.
    uses: Vec<Vec<u32>>,
    /// The patches whose motion was last reckoned anew.
    pub anew: Vec<bool>,
    changed: Vec<u32>,
    /// The mean velocity of everything, and where it has led.
    drift: DVec3,
    drifted: DVec3,
    moves: u32,
    /// Some points have a new frame, or none, since the last step.
    parted: bool,
    /// Lists made and cells measured so far.
    pub listed: u64,
    pub measured: u64,
    due: Vec<u32>,
    todo: Vec<u32>,
    looks: Vec<Looks>,
    gaps: Vec<Vec<(F8, f32)>>,
}

/// What looking at a pair of patches showed.
#[derive(Clone, Copy, Debug)]
enum Seen {
    /// One thing carries both: nothing to see until they part.
    One,
    /// So much room between them along a way.
    Apart([f32; 3], f32),
    /// So many close pairs, and how far they can come together before there are more.
    Close(usize, f32),
}

/// What one core saw: pair after pair of patches, and all they listed.
#[derive(Clone, Debug, Default)]
struct Looks {
    seen: Vec<Seen>,
    found: Vec<Found>,
    now: Vec<Found>,
}

/// Patches, pairs of them, and cells that one core takes at a time.
const PATCHES: usize = 64;
const PAIRS: usize = 6;
const CELLS: usize = 64;

impl Watches {
    pub fn new(tris: &[Tri], frames: &Frames) -> Self {
        let patches = Patches::new(tris, &frames.on);
        let n = patches.all.len();
        let none = Boxes {
            lo: [F8::all(f32::MAX); 3],
            hi: [F8::all(f32::MIN); 3],
        };
        let mut s = Watches {
            v: vec![[0.0; 4]; frames.on.len()],
            stir: vec![[0.0; 4]; n],
            far: vec![Default::default(); n],
            ways: Ways::new(n),
            asked: vec![[0.0; 4]; n],
            boxes: vec![none; n.div_ceil(L)],
            of: vec![Vec::new(); n],
            anew: vec![true; n],
            uses: vec![Vec::new(); frames.on.len()],
            patches,
            ..Default::default()
        };
        for (k, ids) in s.patches.ids.iter().enumerate() {
            // Against what stands still.
            s.out.add(k as u32, n as u32);
            for &i in ids {
                let uses = &mut s.uses[i as usize];
                if uses.last() != Some(&(k as u32)) {
                    uses.push(k as u32);
                }
            }
        }
        s
    }

    /// The most the pairs of a cell can close in the step ahead (m).
    pub fn ahead(&self, k: u32) -> f32 {
        self.ways.ahead(self.waits.who(k)) + SLOP
    }
    /// The two patches of a cell.
    pub fn who(&self, k: u32) -> (u32, u32) {
        self.waits.who(k)
    }
    /// The pairs the next push goes by.
    pub fn known(&self) -> impl Iterator<Item = Name> + '_ {
        let due = |k: &u32| self.waits.is_due(*k, &self.ways);
        let all = self.pairs.iter().flat_map(|p| &p.cells).copied();
        all.filter(due).flat_map(|k| {
            let c = &self.cells[k as usize];
            (0..c.n as usize).map(|l| (c.v.map(|v| v[l]), c.kind))
        })
    }

    /// Say which pairs may touch now that the points have moved to where they are, `x` and
    /// `grid`, and the gap at which each does.
    pub fn arrive(
        &mut self,
        x: &[DVec3],
        grid: &[Grid],
        v: &[DVec3],
        dt: f64,
        crew: &Crew,
        mut say: impl FnMut(Name, f64),
    ) {
        if self.moves == 0 {
            self.look(x, grid, v, dt, crew);
        }
        let mut due = std::mem::take(&mut self.due);
        if std::mem::take(&mut self.parted) {
            // What has come apart can touch itself.
            self.lists.again(&self.ways, false, &mut due);
            self.examine(&due, x, crew);
        }
        self.waits.again(&self.ways, false, &mut due);
        self.measure(&due, x, grid, crew);
        for &k in &due {
            let c = &self.cells[k as usize];
            for l in 0..c.n as usize {
                if c.gap.0[l] < c.touch.0[l] + SLOP {
                    say((c.v.map(|v| v[l]), c.kind), c.touch.0[l] as f64);
                }
            }
        }
        self.due = due;
    }

    /// Find what could touch while points at `x` (and `grid`) move by `v`·`dt`: afterwards
    /// every pair closer than touching plus what it can close is in a `live` cell, with its gap
    /// measured.
    pub fn look(&mut self, x: &[DVec3], grid: &[Grid], v: &[DVec3], dt: f64, crew: &Crew) {
        if self.moves.is_multiple_of(CALM) {
            self.drift = v.iter().sum::<DVec3>() / v.len().max(1) as f64;
        }
        let drift = self.drift;
        crew.chunks(&mut self.v, 8 * PATCHES, |k, to| {
            let all = to.iter_mut().zip(&v[k * 8 * PATCHES..]);
            all.for_each(|(to, v)| *to = row(*v - drift));
        });
        let (ids, v) = (&self.patches.ids, &self.v);
        crew.chunks(&mut self.stir, PATCHES, |k, to| {
            stir(&ids[k * PATCHES..], v, to)
        });
        for (p, s) in self.stir.iter().enumerate() {
            let to = s.map(|s| s * dt as f32);
            self.ways.go(p, to);
            self.asked[p] = to;
        }
        self.more = 0.0;
        self.anew.fill(true);
        self.search(x, grid, dt, true, crew);
    }

    /// The same, where only what these free points and frames carry has changed its velocity
    /// since; `anew` says which patches that is.
    pub fn again(
        &mut self,
        who: &[u32],
        x: &[DVec3],
        grid: &[Grid],
        m: &Movers,
        dt: f64,
        crew: &Crew,
    ) {
        self.anew.fill(false);
        self.changed.clear();
        for &i in who {
            let one = [i];
            let points = match (i as usize).checked_sub(m.v.len()) {
                Some(f) => &m.frames.all[f].points[..],
                None => &one[..],
            };
            for &i in points {
                self.v[i as usize] = row(m.v[i as usize] - self.drift);
                for &p in &self.uses[i as usize] {
                    if !std::mem::replace(&mut self.anew[p as usize], true) {
                        self.changed.push(p);
                    }
                }
            }
        }
        for &p in &self.changed {
            let p = p as usize;
            let own = p..p + 1;
            stir(&self.patches.ids[own.clone()], &self.v, &mut self.stir[own]);
            let to = self.stir[p].map(|s| s * dt as f32);
            let was = &self.asked[p];
            let d = glam::vec3(to[0] - was[0], to[1] - was[1], to[2] - was[2]);
            self.more = self.more.max(d.length() + (to[3] - was[3]).max(0.0));
            self.ways.go(p, to);
        }
        let full = 2.0 * self.more > 0.9 * SPARE;
        if full {
            self.asked
                .copy_from_slice(&self.ways.goes[..self.stir.len()]);
            self.more = 0.0;
        }
        self.search(x, grid, dt, full, crew);
    }

    /// Ask who needs a look, all or those who said they soon might, and look at them.
    fn search(&mut self, x: &[DVec3], grid: &[Grid], dt: f64, full: bool, crew: &Crew) {
        let mut due = std::mem::take(&mut self.due);
        let ask = |w: &mut Waits, ways: &Ways, due: &mut Vec<u32>| {
            if full {
                w.scan(ways, SPARE, due, crew);
            } else {
                w.again(ways, true, due);
            }
        };
        ask(&mut self.out, &self.ways, &mut due);
        due.iter().for_each(|&p| self.rebox(p, x, dt));
        ask(&mut self.lists, &self.ways, &mut due);
        self.examine(&due, x, crew);
        ask(&mut self.waits, &self.ways, &mut due);
        self.measure(&due, x, grid, crew);
        self.live.clear();
        for &k in &due {
            if self.cells[k as usize].near <= self.ways.ahead(self.waits.who(k)) {
                self.live.push(k);
            }
        }
        self.due = due;
    }

    /// Measure those of these cells that have not been where the points are now.
    fn measure(&mut self, due: &[u32], x: &[DVec3], grid: &[Grid], crew: &Crew) {
        self.todo.clear();
        for &k in due {
            let c = &mut self.cells[k as usize];
            if c.seen == self.moves {
                continue;
            }
            let (a, b) = self.waits.who(k);
            if self.patches.large(a, b) {
                c.measure(x);
                c.seen = self.moves;
                self.waits.set(k, c.near, &self.ways);
            } else {
                self.todo.push(k);
            }
        }
        let (todo, cells) = (&self.todo, &self.cells);
        crew.desks(&mut self.gaps, todo.len().div_ceil(CELLS), |k, to| {
            to.clear();
            let own = k * CELLS..((k + 1) * CELLS).min(todo.len());
            measure(&todo[own], cells, grid, to);
        });
        for (&k, &(gap, near)) in self.todo.iter().zip(self.gaps.iter().flatten()) {
            let c = &mut self.cells[k as usize];
            (c.gap, c.near, c.seen) = (gap, near, self.moves);
            self.waits.set(k, c.near, &self.ways);
        }
        self.measured += self.todo.len() as u64;
    }

    /// Pairs of patches that may have a close pair which is not listed: list them anew, or see
    /// that there is room between them.
    fn examine(&mut self, due: &[u32], x: &[DVec3], crew: &Crew) {
        let mut looks = std::mem::take(&mut self.looks);
        let pieces = due.len().div_ceil(PAIRS);
        crew.desks(&mut looks, pieces, |k, to| {
            to.seen.clear();
            to.found.clear();
            for &k in &due[k * PAIRS..((k + 1) * PAIRS).min(due.len())] {
                let seen = self.see(k, x, &mut to.now);
                to.seen.push(seen);
                to.found.append(&mut to.now);
            }
        });
        for (due, l) in due.chunks(PAIRS).zip(&looks) {
            let mut found = &l.found[..];
            for (&k, &seen) in due.iter().zip(&l.seen) {
                let old = &mut self.pairs[k as usize].cells;
                old.drain(..).for_each(|c| self.waits.drop(c));
                match seen {
                    Seen::One => self.lists.set(k, f32::INFINITY, &self.ways),
                    Seen::Apart(way, room) => {
                        self.pairs[k as usize].way = way;
                        self.lists.part(k, way, room, &self.ways);
                    }
                    Seen::Close(n, left) => {
                        let (own, rest) = found.split_at(n);
                        found = rest;
                        self.listed += 1;
                        for kind in own.chunk_by(|p, q| p.name.1 == q.name.1) {
                            kind.chunks(L).for_each(|f| self.add(k, f));
                        }
                        self.lists.set(k, left, &self.ways);
                    }
                }
            }
        }
        self.looks = looks;
    }

    /// How two patches stand to each other, with the close pairs they have.
    fn see(&self, k: u32, x: &[DVec3], found: &mut Vec<Found>) -> Seen {
        let who = self.lists.who(k);
        let (a, b) = who;
        found.clear();
        if self.patches.as_one(a, b) {
            return Seen::One;
        }
        let own = &self.pairs[k as usize];
        let ahead = self.ways.ahead(who);
        let touch = self.patches.touch(a, b) as f32;
        if !own.joined {
            let ids = &self.patches.ids;
            let enough = touch + MARGIN.max(ENOUGH * ahead);
            let (p, q) = (&ids[a as usize], &ids[b as usize]);
            let mut way = own.way;
            let room = apart(p, q, x, &mut way, enough) - touch - SLOP;
            if room > ENOUGH * ahead + SLOP {
                return Seen::Apart(way, room);
            }
        }
        let margin = (LAST * ahead)
            .clamp(touch, MARGIN.max(touch))
            .max(2.0 * ahead);
        let near = self.patches.close(who, margin, 2.0 * margin, x, found);
        // The nearest together, so that the others can be left alone.
        found.sort_unstable_by(|p, q| (p.name.1.cmp(&q.name.1)).then(p.over.total_cmp(&q.over)));
        let left = if found.is_empty() {
            margin.max(near)
        } else {
            margin
        };
        Seen::Close(found.len(), left)
    }

    /// Put up to eight close pairs of one kind in a cell.
    fn add(&mut self, k: u32, f: &[Found]) {
        let (a, b) = self.lists.who(k);
        let mut c = Cell {
            near: f[0].over,
            kind: f[0].name.1,
            n: f.len() as u8,
            // What is large is measured more exactly than it was found.
            seen: self.moves.wrapping_sub(self.patches.large(a, b) as u32),
            ..Cell::EMPTY
        };
        for l in 0..L {
            let one = f.get(l).unwrap_or(&f[0]);
            (0..4).for_each(|i| c.v[i][l] = one.name.0[i]);
            c.touch.0[l] = one.touch;
            c.gap.0[l] = f.get(l).map_or(f32::MAX, |f| f.gap);
        }
        let at = self.waits.add(a, b);
        if self.cells.len() <= at as usize {
            self.cells.resize(at as usize + L, Cell::EMPTY);
        }
        self.cells[at as usize] = c;
        self.waits.set(at, c.near, &self.ways);
        self.pairs[k as usize].cells.push(at);
    }

    /// Patch `p` may leave its box: draw it a new one if so, and find its neighbours.
    fn rebox(&mut self, p: u32, x: &[DVec3], dt: f64) {
        let (lo, hi) = self.patches.bounds(p, x);
        let (lo, hi) = (lo - self.drifted, hi - self.drifted);
        let thick = self.patches.thickest + ROUND;
        let room = |(l, h): &Box3| {
            let (l, h) = (DVec3::from(l.map(f64::from)), DVec3::from(h.map(f64::from)));
            (lo - l).min_element().min((h - hi).min_element()) - thick
        };
        let (e, l) = (p as usize / L, p as usize % L);
        let old = &self.boxes[e];
        let old = (old.lo.map(|v| v.0[l]), old.hi.map(|v| v.0[l]));
        let mut left = room(&old);
        if left < 0.2 * REACH {
            let [vx, vy, vz, _] = self.stir[p as usize].map(f64::from);
            let way = DVec3::new(vx, vy, vz) * dt * AHEAD;
            let grow = DVec3::splat(REACH + thick);
            let to = lo + way.min(DVec3::ZERO) - grow;
            let from = hi + way.max(DVec3::ZERO) + grow;
            let new: Box3 = (to.as_vec3().into(), from.as_vec3().into());
            for c in 0..3 {
                (self.boxes[e].lo[c].0[l], self.boxes[e].hi[c].0[l]) = (new.0[c], new.1[c]);
            }
            left = room(&new);
            // Two edges side by side can reach as far as both together.
            self.patches.all[p as usize].large = (from - to).max_element() > 0.45 * SPAN;
            self.neighbours(p, &new);
        }
        self.out.set(p, left as f32, &self.ways);
    }

    /// Pair patch `p` with all whose boxes meet its own, and part it from the others.
    fn neighbours(&mut self, p: u32, own: &Box3) {
        let mut near = std::mem::take(&mut self.todo);
        near.clear();
        meets(&self.boxes, own, &mut near);
        let mut had = std::mem::take(&mut self.of[p as usize]);
        had.retain(|&k| {
            let (a, b) = self.lists.who(k);
            let q = if a == p { b } else { a };
            // In order, as they were found.
            if let Ok(i) = near.binary_search(&q) {
                near[i] |= KNOWN;
                return true;
            }
            self.of[q as usize].retain(|&o| o != k);
            let cells = std::mem::take(&mut self.pairs[k as usize].cells);
            cells.into_iter().for_each(|c| self.waits.drop(c));
            self.lists.drop(k);
            false
        });
        self.of[p as usize] = had;
        for &q in near.iter().filter(|&&q| q & KNOWN == 0) {
            let (a, b) = (p.min(q), p.max(q));
            let points = |p: u32| &self.patches.ids[p as usize];
            let new = Pair {
                joined: points(a).iter().any(|i| points(b).contains(i)),
                ..Default::default()
            };
            let k = self.lists.add(a, b);
            if self.pairs.len() <= k as usize {
                self.pairs.resize(k as usize + L, Pair::default());
            }
            self.pairs[k as usize] = new;
            self.of[a as usize].push(k);
            if a != b {
                self.of[b as usize].push(k);
            }
        }
        self.todo = near;
    }

    /// The points have moved on for `dt` as when last looked.
    pub fn moved(&mut self, dt: f64) {
        for (p, s) in self.stir.iter().enumerate() {
            let far = &mut self.far[p];
            let [x, y, z, about] = s.map(f64::from);
            far.0 += DVec3::new(x, y, z) * dt;
            far.1 += about * dt;
            if far.1 + far.0.abs().max_element() > FAR {
                // Too far for small numbers: begin again from here.
                *far = Default::default();
                self.out.hurry(p as u32);
                for &k in &self.of[p] {
                    self.lists.hurry(k);
                    for &c in &self.pairs[k as usize].cells {
                        self.waits.hurry(c);
                    }
                }
            }
            let [x, y, z, _] = row(far.0);
            self.ways.gone[p] = [x, y, z, far.1 as f32];
        }
        self.drifted += self.drift * dt;
        // Nothing measured before is where the points are now.
        self.moves += 1;
    }

    /// Some points are carried by another frame now, or by none: what was one thing may be two,
    /// so lists that left out its own pairs are stale.
    pub fn parted(&mut self, frames: &Frames) {
        for p in self.patches.parted(&frames.on) {
            self.of[p as usize]
                .iter()
                .for_each(|&k| self.lists.hurry(k));
            self.parted = true;
        }
    }
}

/// Boxes as wide as the world are off by this much (m).
const ROUND: f64 = 1e-3;
/// Marks a neighbour that was one before.
const KNOWN: u32 = 1 << 31;

#[inline]
fn row(v: DVec3) -> [f32; 4] {
    [v.x as f32, v.y as f32, v.z as f32, 0.0]
}

wide!(
    /// Which boxes meet `b`, in order.
    fn meets = meets_all(all: &[Boxes], b: &Box3, out: &mut Vec<u32>)
);

#[inline(always)]
fn meets_all<W: Wide>(all: &[Boxes], (lo, hi): &Box3, out: &mut Vec<u32>) {
    for (k, e) in all.iter().enumerate() {
        let mut apart = W::load(&e.lo[0]) - W::all(hi[0]);
        apart = apart.max(W::all(lo[0]) - W::load(&e.hi[0]));
        for c in 1..3 {
            apart = apart.max(W::load(&e.lo[c]) - W::all(hi[c]));
            apart = apart.max(W::all(lo[c]) - W::load(&e.hi[c]));
        }
        let mut bits = !W::bits(apart.gt(W::zero())) & 0xff;
        while bits != 0 {
            out.push((k * L) as u32 + bits.trailing_zeros());
            bits &= bits - 1;
        }
    }
}
