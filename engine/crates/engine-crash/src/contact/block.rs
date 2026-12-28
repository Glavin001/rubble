//! Neighbouring pairs of patches that one core looks after: what is close in them, and when to
//! look at them again.
//!
//! A pair of patches belongs to the block that has its first. So blocks share nothing, and each
//! does all that a search asks of its pairs in one go.

use super::cell::{Cell, Two};
use super::gap::SLOP;
use super::hull::Box3;
use super::lie::Lie;
use super::patch::Patches;
use super::press::Name;
use super::see::{see, Ask, Seen, Sight};
use super::wait::Waits;
use super::watch::Look;
use super::ways::Ways;
use crate::simd::{Wide, F8, L};
use crate::wide;
use glam::DVec3;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// The most a list's margin need be (m), and how many steps it should last at the speed now.
const MARGIN: f32 = 0.02;
const LAST: f32 = 48.0;
/// Two patches with room between them for so many steps like the next need no list.
const ENOUGH: f32 = 8.0;

/// Eight boxes.
#[derive(Clone, Copy, Debug)]
pub struct Boxes {
    pub lo: [F8; 3],
    pub hi: [F8; 3],
}

impl Boxes {
    pub fn get(&self, l: usize) -> Box3 {
        (self.lo.map(|v| v.0[l]), self.hi.map(|v| v.0[l]))
    }
    pub fn set(&mut self, l: usize, b: &Box3) {
        for c in 0..3 {
            (self.lo[c].0[l], self.hi[c].0[l]) = (b.0[c], b.1[c]);
        }
    }
}

/// What all blocks look at.
pub struct World<'a> {
    pub x: &'a [DVec3],
    pub patches: &'a Patches,
    pub lies: &'a [Lie],
    pub ways: &'a Ways,
    pub boxes: &'a [Boxes],
    /// The patches with new boxes, in order.
    pub fresh: &'a [u32],
    /// Those that go much further than when last asked, in order.
    pub wild: &'a [u32],
    /// What must be looked at again whatever was seen before: all about these patches, and what
    /// is close in them.
    pub far: &'a [u32],
    pub parted: &'a [u32],
    /// Which patches now go another way than when last asked.
    pub anew: &'a [AtomicBool],
    pub moves: u32,
    /// Whether to ask all, or those who said that they soon might be due.
    pub look: Look,
    /// How near things may come, as a share of touching.
    pub floor: f32,
}

impl World<'_> {
    #[inline(always)]
    fn two(&self, (a, b): (u32, u32)) -> Two<'_> {
        [a, b].map(|p| (&self.patches.all[p as usize], &self.lies[p as usize]))
    }
}

/// Two patches near each other.
#[derive(Clone, Debug, Default)]
struct Pair {
    /// Its listed pairs, in eights.
    cells: Vec<u32>,
    /// They share points, so nothing keeps them apart as wholes; else the way they last were.
    joined: bool,
    way: [f32; 3],
}

/// A pair that a search found, the gap at which it touches (m), and its two patches.
#[derive(Clone, Copy, Debug)]
pub struct Close {
    pub name: Name,
    pub touch: f32,
    pub who: (u32, u32),
}

/// So many patches in a row have a block: those of one eight of boxes.
pub const PATCHES: usize = L;

#[derive(Clone, Debug, Default)]
pub struct Block {
    pub(super) first: u32,
    /// For each of its patches, the neighbours from itself on, in order, and their pairs.
    pub(super) of: Vec<Vec<(u32, u32)>>,
    /// For each patch there is, which of the block's have it for a neighbour.
    pub(super) met: Vec<u8>,
    pairs: Vec<Pair>,
    lists: Waits,
    cells: Vec<Cell>,
    waits: Waits,
    /// What the last search found.
    pub close: Vec<Close>,
    /// Cells with a pair that could touch in the step ahead, and the pairs in them.
    pub live: (usize, usize),
    /// Lists made and cells measured so far.
    pub listed: u64,
    pub measured: u64,
    due: Vec<u32>,
    near: Vec<u32>,
    sight: Sight,
}

impl Block {
    /// The block of the patches from `first` on, of `all`.
    pub fn new(first: usize, all: usize) -> Self {
        Block {
            first: first as u32,
            of: vec![Vec::new(); PATCHES.min(all - first)],
            met: vec![0; all],
            ..Default::default()
        }
    }

    /// The pairs that the next push goes by, before it leaves out those that do not touch.
    pub fn known<'a>(&'a self, w: &'a World) -> impl Iterator<Item = Name> + 'a {
        let all = self.pairs.iter().flat_map(|p| &p.cells).copied();
        // As [`Block::forget`] has it: about what has gone far all is measured anew.
        let far = |(a, b): (u32, u32)| w.far.contains(&a) || w.far.contains(&b);
        let due = move |&k: &u32| self.waits.is_due(k, w.ways) || far(self.waits.who(k));
        all.filter(due).flat_map(|k| {
            let (c, two) = (&self.cells[k as usize], w.two(self.waits.who(k)));
            (0..c.n as usize).map(move |l| c.name(l, &two))
        })
    }

    /// Mend the lists of neighbours where one has a new box.
    #[inline(always)]
    fn meet<W: Wide>(&mut self, w: &World) {
        let first = self.first;
        let end = first + self.of.len() as u32;
        for &p in w.fresh.iter().skip_while(|&&p| p < first) {
            let own = w.boxes[p as usize / L].get(p as usize % L);
            if p < end {
                // All from itself on.
                self.near.clear();
                let from = p as usize / L;
                meets::<W>(&w.boxes[from..], from, &own, &mut self.near);
                let near = std::mem::take(&mut self.near);
                let mut had = std::mem::take(&mut self.of[(p - first) as usize]);
                had.retain(|&(q, k)| {
                    let stays = near.binary_search(&q).is_ok();
                    if !stays {
                        self.part(k);
                    }
                    stays
                });
                let old = had.len();
                for &q in near.iter().filter(|&&q| q >= p) {
                    if had[..old].binary_search_by_key(&q, |h| h.0).is_err() {
                        had.push((q, self.pair(p, q, w)));
                    }
                }
                had.sort_unstable();
                self.of[(p - first) as usize] = had;
                self.near = near;
            }
            // And those before it, of which most neither meet it nor did.
            let before = (1u32 << (end.min(p) - first)) - 1;
            let meet = beside::<W>(&w.boxes[first as usize / L], &own) & before;
            let mut news = meet ^ (self.met[p as usize] as u32 & before);
            while news != 0 {
                let i = news.trailing_zeros() as usize;
                news &= news - 1;
                let at = self.of[i].binary_search_by_key(&p, |h| h.0);
                match at {
                    Ok(at) => {
                        let (_, k) = self.of[i].remove(at);
                        self.part(k);
                    }
                    Err(at) => {
                        let k = self.pair(first + i as u32, p, w);
                        self.of[i].insert(at, (p, k));
                    }
                }
            }
        }
    }
    /// A new pair of neighbours.
    fn pair(&mut self, a: u32, b: u32, w: &World) -> u32 {
        let points = |p: u32| &w.patches.ids[p as usize];
        let new = Pair {
            joined: points(a).iter().any(|i| points(b).contains(i)),
            ..Default::default()
        };
        let k = self.lists.add(a, b);
        if self.pairs.len() <= k as usize {
            self.pairs.resize(k as usize + L, Pair::default());
        }
        self.pairs[k as usize] = new;
        self.met[b as usize] |= 1 << (a - self.first);
        k
    }
    /// They are neighbours no more.
    fn part(&mut self, k: u32) {
        let cells = std::mem::take(&mut self.pairs[k as usize].cells);
        cells.into_iter().for_each(|c| self.waits.drop(c));
        let (a, b) = self.lists.who(k);
        self.met[b as usize] &= !(1 << (a - self.first));
        self.lists.drop(k);
    }

    /// Its pairs with one of these patches.
    fn wild(&mut self, who: &[u32]) {
        let first = self.first;
        self.near.clear();
        for &p in who.iter().skip_while(|&&p| p < first) {
            if let Some(own) = self.of.get((p - first) as usize) {
                self.near.extend(own.iter().map(|h| h.1));
            }
            let mut met = self.met[p as usize];
            while met != 0 {
                let i = met.trailing_zeros() as usize;
                met &= met - 1;
                let at = self.of[i].binary_search_by_key(&p, |h| h.0);
                self.near.push(self.of[i][at.expect("they met")].1);
            }
        }
    }

    /// What was seen of some patches does not hold any more.
    fn forget(&mut self, w: &World) {
        if w.far.is_empty() && w.parted.is_empty() {
            return;
        }
        let end = self.first + self.of.len() as u32;
        for (a, near) in (self.first..end).zip(&self.of) {
            let either = |all: &[u32], b: u32| {
                all.binary_search(&a).is_ok() || all.binary_search(&b).is_ok()
            };
            for &(b, k) in near {
                if either(w.far, b) {
                    self.lists.hurry(k);
                    let cells = &self.pairs[k as usize].cells;
                    cells.iter().for_each(|&c| self.waits.hurry(c));
                } else if either(w.parted, b) {
                    self.lists.hurry(k);
                }
            }
        }
    }

    /// Two patches may have a close pair that is not listed: list them anew, or see that there
    /// is room between them.
    #[inline(always)]
    fn list<W: Wide>(&mut self, k: u32, w: &World) {
        let who = self.lists.who(k);
        let two = w.two(who);
        let own = &mut self.pairs[k as usize];
        let ahead = w.ways.ahead(who);
        let touch = two[0].0.thick + two[1].0.thick;
        let ask = Ask {
            joined: own.joined,
            way: own.way,
            enough: ENOUGH * ahead,
            margin: (LAST * ahead)
                .clamp(touch, MARGIN.max(touch))
                .max(2.0 * ahead),
        };
        let seen = see::<W>(two, &ask, &mut self.sight);
        own.cells.drain(..).for_each(|c| self.waits.drop(c));
        match seen {
            Seen::One => self.lists.set(k, f32::INFINITY, w.ways),
            Seen::Apart(way, room) => {
                own.way = way;
                self.lists.part(k, way, room, w.ways);
            }
            Seen::Close(left) => {
                self.listed += 1;
                // The nearest together, so that the others can be left alone.
                let found = &mut self.sight.found;
                found.sort_unstable_by(|p, q| {
                    (p.shape.cmp(&q.shape)).then(p.over.total_cmp(&q.over))
                });
                let large = two[0].1.large || two[1].1.large;
                for f in found.chunk_by(|p, q| p.shape == q.shape) {
                    for f in f.chunks(L) {
                        let mut c = Cell::new(f);
                        // What is large is measured more exactly than it was found.
                        c.seen = w.moves.wrapping_sub(large as u32);
                        let at = self.waits.add(who.0, who.1);
                        if self.cells.len() <= at as usize {
                            self.cells.resize(at as usize + L, Cell::EMPTY);
                        }
                        self.cells[at as usize] = c;
                        self.waits.set(at, c.near, w.ways);
                        own.cells.push(at);
                    }
                }
                self.lists.set(k, left, w.ways);
            }
        }
    }

    /// Measure a cell unless it has been where the points are now.
    #[inline(always)]
    fn measure<W: Wide>(&mut self, k: u32, w: &World) {
        let c = &mut self.cells[k as usize];
        if c.seen != w.moves {
            c.measure::<W>(&w.two(self.waits.who(k)), w.x);
            c.seen = w.moves;
            self.waits.set(k, c.near, w.ways);
            self.measured += 1;
        } else {
            self.waits.ask(k, w.ways);
        }
    }
}

wide!(
    /// Find the pairs that may touch where they are now.
    fn here = here_all(b: &mut Block, w: &World)
);
wide!(
    /// Find the pairs that may come nearer than they may in the step ahead, of those that did not
    /// go the same way when last asked.
    fn ahead = ahead_all(b: &mut Block, w: &World)
);

#[inline(always)]
fn here_all<W: Wide>(b: &mut Block, w: &World) {
    b.forget(w);
    let mut due = std::mem::take(&mut b.due);
    if !w.parted.is_empty() {
        // What has come apart can touch itself.
        b.lists.again::<W>(w.ways, false, &mut due);
        for &k in &due {
            b.list::<W>(k, w);
        }
    }
    b.waits.again::<W>(w.ways, false, &mut due);
    b.close.clear();
    for &k in &due {
        b.measure::<W>(k, w);
        let (c, who) = (&b.cells[k as usize], b.waits.who(k));
        for l in 0..c.n as usize {
            if c.gap.0[l] < c.touch.0[l] + SLOP {
                b.close.push(Close {
                    name: c.name(l, &w.two(who)),
                    touch: c.touch.0[l],
                    who,
                });
            }
        }
    }
    b.due = due;
}

#[inline(always)]
fn ahead_all<W: Wide>(b: &mut Block, w: &World) {
    let all = w.look == Look::All;
    // Part of a step may have gone by since any were looked at.
    if w.look != Look::Anew {
        b.forget(w);
    }
    b.meet::<W>(w);
    let mut due = std::mem::take(&mut b.due);
    if all {
        b.lists.scan::<W>(w.ways, &mut due);
    } else {
        b.wild(w.wild);
        for &k in &b.near {
            b.lists.ask(k, w.ways);
        }
        b.lists.again::<W>(w.ways, true, &mut due);
    }
    // (In a closure it would not be compiled for the wide registers.)
    for &k in &due {
        b.list::<W>(k, w);
    }
    if all {
        b.waits.scan::<W>(w.ways, &mut due);
    } else {
        for &k in &b.near {
            for &c in &b.pairs[k as usize].cells {
                b.waits.ask(c, w.ways);
            }
        }
        b.waits.again::<W>(w.ways, true, &mut due);
    }
    b.close.clear();
    b.live = (0, 0);
    for &k in &due {
        let who = b.waits.who(k);
        if !w.anew[who.0 as usize].load(Relaxed) && !w.anew[who.1 as usize].load(Relaxed) {
            continue;
        }
        b.measure::<W>(k, w);
        let c = &b.cells[k as usize];
        let ahead = w.ways.ahead(who);
        if c.near > ahead {
            continue;
        }
        b.live.0 += 1;
        b.live.1 += c.n as usize;
        let two = w.two(who);
        let mut open = c.unclear::<W>(&two, ahead + SLOP, w.floor);
        while open != 0 {
            let l = open.trailing_zeros() as usize;
            open &= open - 1;
            b.close.push(Close {
                name: c.name(l, &two),
                touch: c.touch.0[l],
                who,
            });
        }
    }
    b.due = due;
}

/// Which of eight boxes meet another.
#[inline(always)]
fn beside<W: Wide>(e: &Boxes, (lo, hi): &Box3) -> u32 {
    let mut apart = W::load(&e.lo[0]) - W::all(hi[0]);
    apart = apart.max(W::all(lo[0]) - W::load(&e.hi[0]));
    for c in 1..3 {
        apart = apart.max(W::load(&e.lo[c]) - W::all(hi[c]));
        apart = apart.max(W::all(lo[c]) - W::load(&e.hi[c]));
    }
    !W::bits(apart.gt(W::zero())) & 0xff
}

/// Which boxes meet `b`, in order; the first eight are number `from`.
#[inline(always)]
fn meets<W: Wide>(all: &[Boxes], from: usize, b: &Box3, out: &mut Vec<u32>) {
    for (k, e) in (from..).zip(all) {
        let mut bits = beside::<W>(e, b);
        while bits != 0 {
            out.push((k * L) as u32 + bits.trailing_zeros());
            bits &= bits - 1;
        }
    }
}
