//! Which pairs are near each other, and when to look at them again.
//!
//! Three things wait until enough has moved: a patch until it may be out of the box its
//! neighbours were looked for in, and in [`Block`] two neighbouring patches until a pair may be
//! close that is not listed, and eight listed pairs until one of them may touch. All go by how
//! things have moved against each other ([`Ways`]), so a car flying at 200 km/h costs what a
//! parked one does.

use super::block::{ahead, here, Block, Boxes, World, PATCHES};
use super::hull::Box3;
use super::lie::{go, lay, Lie};
use super::patch::Patches;
use super::press::Name;
use super::spare::still;
use super::wait::STRAY;
use super::ways::{Ways, ROUND};
use crate::crew::{Crew, Split};
use crate::frame::Frames;
use crate::model::Model;
use crate::movers::Movers;
use crate::pane::Lost;
use crate::simd::{Wide, F8, L, V3};
use crate::wide;
use glam::DVec3;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// How far a patch may go before its neighbours are looked for again (m), and for how many
/// steps ahead its box is drawn out the way it is going.
const REACH: f64 = 0.03;
const AHEAD: f64 = 32.0;

/// How far eight patches may go down and up each axis before they leave their boxes, and what
/// each may use up besides (m).
#[derive(Clone, Copy, Debug)]
pub struct Rooms {
    down: [F8; 3],
    up: [F8; 3],
}

/// Every one is out of its box at first.
const NOWHERE: Boxes = Boxes {
    lo: [F8::all(f32::MAX); 3],
    hi: [F8::all(f32::MIN); 3],
};
const NO_ROOM: Rooms = Rooms {
    down: [F8::all(f32::NEG_INFINITY); 3],
    up: [F8::all(f32::NEG_INFINITY); 3],
};

/// Eights of patches, and things that have come to move otherwise, that one core takes at a time.
const EIGHTS: usize = 6;
const THINGS: usize = 16;

#[derive(Debug, Default)]
pub struct Watches {
    pub patches: Patches,
    pub blocks: Vec<Block>,
    lies: Vec<Lie>,
    ways: Ways,
    /// Where each was to be when all about it was last asked (m).
    asked: Vec<[f32; 4]>,
    boxes: Vec<Boxes>,
    rooms: Vec<Rooms>,
    /// Which patches use each point.
    pub(super) uses: Vec<Vec<u32>>,
    /// The patches whose motion was last reckoned anew, those with new boxes, those that have
    /// gone too far to be reckoned with, and those that have a new frame, or none.
    anew: Vec<AtomicBool>,
    fresh: Vec<u32>,
    /// Those that go so much further than when last asked that all about them must be again.
    wild: Vec<u32>,
    far: Vec<u32>,
    pub(super) parted: Vec<u32>,
    /// There are new ones, which have not been looked for yet.
    grown: bool,
    /// How many are in use: all but those of stand-ins at the end that sleep. Which sleep, and
    /// which of those are called for.
    pub used: usize,
    pub asleep: Vec<bool>,
    pub called: Vec<u32>,
    /// Those with their weight outside of what their frame has, called for once they come near
    /// what never moves; and the boxes that has.
    pub outside: Vec<u32>,
    pub still: Vec<[DVec3; 2]>,
    /// The frames that came apart since, and those that came off them.
    pub less: BTreeSet<u32>,
    moves: u32,
    /// After how many moves the points were as `lies` has them.
    pub(super) lain: Option<u32>,
    look: Look,
    desks: Vec<[Vec<u32>; 2]>,
}

impl Watches {
    pub fn new(m: &Model, frames: &Frames) -> Self {
        let patches = Patches::new(m, &frames.on);
        let n = patches.all.len();
        let mut uses = vec![Vec::new(); frames.on.len()];
        for (k, ids) in patches.ids.iter().enumerate() {
            for &i in ids {
                let uses: &mut Vec<u32> = &mut uses[i as usize];
                if uses.last() != Some(&(k as u32)) {
                    uses.push(k as u32);
                }
            }
        }
        let mut s = Watches {
            lies: vec![Lie::default(); n],
            ways: Ways::new(n),
            asked: vec![[0.0; 4]; n + 1],
            boxes: vec![NOWHERE; n.div_ceil(L)],
            rooms: vec![NO_ROOM; n.div_ceil(L)],
            uses,
            anew: (0..n).map(|_| AtomicBool::new(true)).collect(),
            asleep: (0..n).map(|p| p >= patches.real).collect(),
            patches,
            ..Default::default()
        };
        s.use_up_to(s.patches.real);
        s.call(frames.all.len());
        s.still = still(m, &s.patches);
        s
    }

    /// So many patches are in use from now on.
    pub fn use_up_to(&mut self, n: usize) {
        self.used = n;
        let (all, from) = (self.patches.all.len(), self.blocks.len() * PATCHES);
        let new = (from..n).step_by(PATCHES).map(|k| Block::new(k, all));
        self.blocks.extend(new);
    }
    /// There are more patches than there were, and all of them are in use.
    pub fn grow(&mut self) {
        let n = self.patches.all.len();
        self.lies.resize(n, Lie::default());
        self.ways.grow(n);
        self.asked.resize(n + 1, [0.0; 4]);
        self.boxes.resize(n.div_ceil(L), NOWHERE);
        self.rooms.resize(n.div_ceil(L), NO_ROOM);
        self.anew.resize_with(n, || AtomicBool::new(true));
        self.asleep.resize(n, false);
        self.blocks.iter_mut().for_each(|b| b.room_for(n));
        self.use_up_to(n);
        self.grown = true;
    }
    /// The patches with point `i`.
    pub fn uses(&self, i: u32) -> &[u32] {
        &self.uses[i as usize]
    }
    /// Patch `p` leaves the box it has.
    pub fn leaves(&mut self, p: u32) {
        for up in &mut self.rooms[p as usize / L].up {
            up.0[p as usize % L] = f32::NEG_INFINITY;
        }
    }

    fn world<'a>(&'a self, x: &'a [DVec3], floor: f32) -> World<'a> {
        World {
            x,
            patches: &self.patches,
            lies: &self.lies,
            ways: &self.ways,
            boxes: &self.boxes[..self.used.div_ceil(L)],
            fresh: &self.fresh,
            wild: &self.wild,
            far: &self.far,
            parted: &self.parted,
            anew: &self.anew,
            moves: self.moves,
            look: self.look,
            floor,
        }
    }
    /// The pairs the next push goes by, before it leaves out those that do not touch.
    pub fn known(&self) -> Vec<Name> {
        let w = self.world(&[], 0.0);
        self.blocks.iter().flat_map(|b| b.known(&w)).collect()
    }
    /// Whether what a patch does was reckoned anew for the last search.
    pub fn is_anew(&self, p: u32) -> bool {
        self.anew[p as usize].load(Relaxed)
    }

    fn lay(&mut self, x: &[DVec3], crew: &Crew) {
        if self.lain != Some(self.moves) {
            let ids = &self.patches.ids;
            crew.chunks(&mut self.lies[..self.used], EIGHTS * L, |k, to| {
                lay(&ids[k * EIGHTS * L..], x, to);
            });
            self.lain = Some(self.moves);
        }
    }

    /// Say block by block which pairs may touch now that the points have moved to `x`.
    pub fn arrive(
        &mut self,
        x: &[DVec3],
        v: &[DVec3],
        dt: f64,
        crew: &Crew,
        say: impl Fn(usize, &Block) + Sync,
    ) {
        if self.moves == 0 || std::mem::take(&mut self.grown) {
            self.look(x, v, dt, 0.0, crew, |_, _| {});
        }
        self.lay(x, crew);
        self.search(x, 0.0, crew, here, say);
        self.far.clear();
        self.parted.clear();
    }

    /// Say block by block which pairs may come closer than `floor` of touching while the points
    /// at `x` move by `v`·`dt`.
    pub fn look(
        &mut self,
        x: &[DVec3],
        v: &[DVec3],
        dt: f64,
        floor: f32,
        crew: &Crew,
        say: impl Fn(usize, &Block) + Sync,
    ) {
        self.lay(x, crew);
        let all = self.anew[..self.used].iter();
        all.for_each(|a| a.store(true, Relaxed));
        self.go(v, dt, Look::All, crew);
        self.search(x, floor, crew, ahead, say);
        self.far.clear();
    }

    /// The same for the pairs of these free points and frames, in a part of a step: all others go
    /// on along ways that were looked at to their ends.
    #[allow(clippy::too_many_arguments)]
    pub fn go_on(
        &mut self,
        who: &[u32],
        x: &[DVec3],
        m: &Movers,
        dt: f64,
        floor: f32,
        crew: &Crew,
        say: impl Fn(usize, &Block) + Sync,
    ) {
        self.lay(x, crew);
        self.mark(who, m, crew);
        self.go(m.v, dt, Look::Rest, crew);
        self.search(x, floor, crew, ahead, say);
        self.far.clear();
    }

    /// The same for pairs of which one goes another way than when last asked, because these free
    /// points and frames do.
    #[allow(clippy::too_many_arguments)]
    pub fn again(
        &mut self,
        who: &[u32],
        x: &[DVec3],
        m: &Movers,
        dt: f64,
        floor: f32,
        crew: &Crew,
        say: impl Fn(usize, &Block) + Sync,
    ) {
        self.mark(who, m, crew);
        self.go(m.v, dt, Look::Anew, crew);
        self.search(x, floor, crew, ahead, say);
    }

    /// The patches of these free points and frames go another way, and no others.
    fn mark(&mut self, who: &[u32], m: &Movers, crew: &Crew) {
        let all = self.anew[..self.used].iter();
        all.for_each(|a| a.store(false, Relaxed));
        let (anew, uses) = (&self.anew, &self.uses);
        crew.each(who.len().div_ceil(THINGS), |k| {
            for &i in &who[k * THINGS..((k + 1) * THINGS).min(who.len())] {
                let one = [i];
                let points = match (i as usize).checked_sub(m.v.len()) {
                    Some(f) => &m.frames.all[f].points[..],
                    None => &one[..],
                };
                let all = points.iter().flat_map(|&i| &uses[i as usize]);
                all.for_each(|&p| anew[p as usize].store(true, Relaxed));
            }
        });
    }

    /// The points go by `v`·`dt`. Draws new boxes for the patches that would leave theirs.
    fn go(&mut self, v: &[DVec3], dt: f64, look: Look, crew: &Crew) {
        let n = self.used;
        let (lies, boxes) = (Split::new(&mut self.lies), Split::new(&mut self.boxes));
        let (goes, next) = (
            Split::new(&mut self.ways.goes),
            Split::new(&mut self.ways.next),
        );
        let gone = &self.ways.gone;
        let asked = Split::new(&mut self.asked);
        let (ids, anew, thick) = (&self.patches.ids, &self.anew, self.patches.thickest);
        let asleep = &self.asleep;
        let pieces = Split::new(&mut self.rooms);
        let count = n.div_ceil(L).div_ceil(EIGHTS);
        crew.desks(&mut self.desks, count, |k, [fresh, wild]| {
            fresh.clear();
            wild.clear();
            let eights = k * EIGHTS..((k + 1) * EIGHTS).min(n.div_ceil(L));
            let own = eights.start * L..(eights.end * L).min(n);
            // Each piece has patches of its own.
            let some = unsafe {
                Flock {
                    ids: &ids[own.clone()],
                    anew: &anew[own.clone()],
                    asleep: &asleep[own.clone()],
                    gone: &gone[own.clone()],
                    asked: asked.range(own.clone()),
                    lies: lies.range(own.clone()),
                    goes: goes.range(own.clone()),
                    next: next.range(own.clone()),
                    boxes: boxes.range(eights.clone()),
                    rooms: pieces.range(eights),
                }
            };
            set_out(
                some,
                v,
                dt as f32,
                look,
                thick,
                own.start as u32,
                fresh,
                wild,
            );
        });
        self.fresh.clear();
        self.wild.clear();
        for [fresh, wild] in &self.desks[..count] {
            self.fresh.extend_from_slice(fresh);
            self.wild.extend_from_slice(wild);
        }
        self.look = look;
    }

    fn search(
        &mut self,
        x: &[DVec3],
        floor: f32,
        crew: &Crew,
        how: impl Fn(&mut Block, &World) + Sync,
        say: impl Fn(usize, &Block) + Sync,
    ) {
        let mut blocks = std::mem::take(&mut self.blocks);
        let w = self.world(x, floor);
        crew.chunks(&mut blocks, 1, |k, b| {
            how(&mut b[0], &w);
            say(k, &b[0]);
        });
        self.blocks = blocks;
    }

    /// The points have moved on as when last looked.
    pub fn moved(&mut self) {
        self.ways.went(self.used, &mut self.far);
        for k in 0..self.far.len() {
            self.leaves(self.far[k]);
        }
        // Nothing measured before is where the points are now.
        self.moves += 1;
    }

    /// These triangles and edges are gone, and so are their pairs.
    pub fn lose(&mut self, lost: &Lost) {
        let points = lost.faces.iter().flatten();
        let which: BTreeSet<u32> = points
            .flat_map(|&i| &self.uses[i as usize])
            .copied()
            .collect();
        for &p in &which {
            self.patches.all[p as usize].lose(lost);
        }
        self.parted.extend(which);
        self.parted.sort_unstable();
        self.parted.dedup();
    }

    /// These points are carried by another frame now, or by none: what was one thing may be two,
    /// so lists that left out its own pairs are stale.
    pub fn parted(&mut self, frames: &Frames, points: &[u32]) {
        let which = points.iter().flat_map(|&i| &self.uses[i as usize]);
        self.parted.extend(which);
        self.parted.sort_unstable();
        self.parted.dedup();
        for &p in &self.parted {
            let p = &mut self.patches.all[p as usize];
            self.less.extend(p.on);
            p.carried(&frames.on);
            self.less.extend(p.on);
        }
    }
}

/// What a search is for: all there is, as a step begins; those that go another way after a push;
/// or, when part of a step is over, those whose way was not seen to be clear any further.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Look {
    #[default]
    All,
    Anew,
    Rest,
}

/// Some patches, and what is kept of each.
pub struct Flock<'a> {
    ids: &'a [[u32; L]],
    anew: &'a [AtomicBool],
    asleep: &'a [bool],
    gone: &'a [[f32; 4]],
    asked: &'a mut [[f32; 4]],
    lies: &'a mut [Lie],
    goes: &'a mut [[f32; 4]],
    next: &'a mut [[f32; 4]],
    boxes: &'a mut [Boxes],
    rooms: &'a mut [Rooms],
}

wide!(
    /// These patches go by `v`·`dt`. Those that would leave their boxes get new ones and are added
    /// to `fresh`, and those that go too much further than when last asked to `wild`.
    fn set_out = set_out_all(
        s: Flock,
        v: &[DVec3],
        dt: f32,
        look: Look,
        thick: f64,
        first: u32,
        fresh: &mut Vec<u32>,
        wild: &mut Vec<u32>,
    )
);

#[inline(always)]
fn set_out_all<W: Wide>(
    s: Flock,
    v: &[DVec3],
    dt: f32,
    look: Look,
    thick: f64,
    first: u32,
    fresh: &mut Vec<u32>,
    wild: &mut Vec<u32>,
) {
    for (k, ids) in s.ids.iter().enumerate() {
        let anew = s.anew[k].load(Relaxed);
        if s.asleep[k] || look == Look::Anew && !anew {
            continue;
        }
        let Some(by) = go::<W>(ids, v, dt, look == Look::Anew, &mut s.lies[k]) else {
            s.anew[k].store(false, Relaxed);
            continue;
        };
        s.goes[k] = by;
        let (gone, was) = (&s.gone[k], &s.asked[k]);
        let to = [0, 1, 2, 3].map(|c| gone[c] + by[c]);
        s.next[k] = to;
        let d = [0, 1, 2].map(|c| to[c] - was[c]);
        let more = super::ways::length(d) + (to[3] - was[3]).max(0.0);
        let ask = match look {
            Look::All => true,
            Look::Anew => more > STRAY,
            Look::Rest => anew,
        };
        if ask {
            s.asked[k] = to;
            if look != Look::All {
                wild.push(first + k as u32);
            }
        }
    }
    let n = s.next.len();
    for (e, rooms) in s.rooms.iter_mut().enumerate() {
        let at = std::array::from_fn(|l| (e * L + l).min(n - 1) as u32);
        let (d, used) = W::rows(s.next, &at);
        let down: V3<W> = V3::load(&rooms.down) + d;
        let up: V3<W> = V3::load(&rooms.up) - d;
        let least = down.x.min(down.y).min(down.z);
        let left = least.min(up.x.min(up.y).min(up.z)) - used;
        let mut bits = !W::bits(left.gt(W::zero())) & 0xff;
        while bits != 0 {
            let l = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let p = e * L + l;
            if p < n
                && !s.asleep[p]
                && rooms.draw(
                    l,
                    &s.lies[p],
                    &s.goes[p],
                    &s.gone[p],
                    thick,
                    &mut s.boxes[e],
                )
            {
                fresh.push(first + p as u32);
            }
        }
    }
}

/// Boxes as wide as the world are off by this much (m).
const BOXES: f64 = 1e-3;

impl Rooms {
    /// Patch `l` may leave its box: draw it a new one if so.
    fn draw(
        &mut self,
        l: usize,
        lie: &Lie,
        goes: &[f32; 4],
        gone: &[f32; 4],
        thick: f64,
        boxes: &mut Boxes,
    ) -> bool {
        let (lo, hi) = lie.bounds();
        let thick = thick + BOXES;
        let room = |(l, h): &Box3| {
            let (l, h) = (DVec3::from(l.map(f64::from)), DVec3::from(h.map(f64::from)));
            (lo - l - thick, h - hi - thick)
        };
        let (mut down, mut up) = room(&boxes.get(l));
        let new = down.min(up).min_element() < 0.2 * REACH;
        if new {
            let [x, y, z, _] = goes.map(f64::from);
            let way = DVec3::new(x, y, z) * AHEAD;
            let grow = DVec3::splat(REACH + thick);
            let to = lo + way.min(DVec3::ZERO) - grow;
            let from = hi + way.max(DVec3::ZERO) + grow;
            let b = (to.as_vec3().into(), from.as_vec3().into());
            boxes.set(l, &b);
            (down, up) = room(&b);
        }
        for c in 0..3 {
            self.down[c].0[l] = down[c] as f32 - ROUND + gone[3] - gone[c];
            self.up[c].0[l] = up[c] as f32 - ROUND + gone[3] + gone[c];
        }
        new
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::Material;
    use crate::model::Tri;

    /// One of two triangles whirls so far that the sums of its ways begin anew, in the first part
    /// of a step that takes two. The other then comes up to it, and is seen to.
    #[test]
    fn what_whirls_in_a_split_step_is_still_seen() {
        let mut m = Model::default();
        let material = m.material(Material::steel("mild", 200e6, 350e6));
        for x in [0.0, 0.03] {
            let v = [[x, 0.0, 0.0], [x, 0.1, 0.0], [x, 0.0, 0.1]].map(|p| m.point(p));
            m.tris.push(Tri {
                v,
                thick: 1e-3,
                material,
                part: 0,
            });
        }
        let n = m.points.len();
        let frames = Frames::new(&m, &vec![1.0; n], &[]);
        let mut x: Vec<DVec3> = m.points.iter().map(|&p| p.into()).collect();
        let (mut w, alone) = (Watches::new(&m, &frames), Crew::default());
        let still = vec![DVec3::ZERO; n];
        // Round and back to where it was, `far` for its points.
        let whirl = |far: f64| {
            let mut v = still.clone();
            (v[0], v[1]) = (DVec3::Y * far, DVec3::NEG_Y * far);
            v
        };
        let mut part = |x: &[DVec3], v: &[DVec3]| {
            w.look(x, v, 1.0, 0.1, &alone, |_, _| {});
            let near = w.blocks.iter().any(|b| !b.close.is_empty());
            w.moved();
            near
        };
        assert!(!part(&x, &whirl(9.0)));
        assert!(!part(&x, &still));
        assert!(!part(&x, &whirl(9.0)));
        assert!(!part(&x, &still));
        let by = DVec3::NEG_X * 0.003;
        let mut come = vec![DVec3::ZERO; n];
        come[3..].fill(by);
        let near = (0..10).any(|_| {
            let near = part(&x, &come);
            x[3..].iter_mut().for_each(|x| *x += by);
            near
        });
        assert!(near, "it went through unseen");
    }

    /// Two that touch whirl so far that the sums of their ways begin anew: they are known at
    /// every step, that one too.
    #[test]
    fn what_whirls_together_stays_known() {
        let mut m = Model::default();
        for x in [0.0, 1e-7] {
            let v = [[x, 0.0, 0.0], [x, 0.1, 0.0], [x, 0.0, 0.1]].map(|p| m.point(p));
            let (thick, material, part) = (1e-3, crate::model::SKIN, 0);
            m.tris.push(Tri {
                v,
                thick,
                material,
                part,
            });
        }
        let n = m.points.len();
        let frames = Frames::new(&m, &vec![1.0; n], &[]);
        let mut x: Vec<DVec3> = m.points.iter().map(|&p| p.into()).collect();
        let (mut w, alone) = (Watches::new(&m, &frames), Crew::default());
        for step in 0..8 {
            // To and fro.
            let by = if step % 2 == 0 { 5.0 } else { -5.0 };
            let v: Vec<DVec3> = [by, -by, 0.0]
                .repeat(2)
                .iter()
                .map(|&y| DVec3::Y * y)
                .collect();
            w.arrive(&x, &v, 1.0, &alone, |_, _| {});
            w.look(&x, &v, 1.0, 0.1, &alone, |_, _| {});
            w.moved();
            x.iter_mut().zip(&v).for_each(|(x, v)| *x += *v);
            assert!(!w.known().is_empty(), "step {step}");
        }
    }

    /// However little a push changes the way things go, they are looked at again: what is jammed
    /// lies nearer than any change that could be called too small.
    #[test]
    fn the_least_push_is_looked_at() {
        let mut m = Model::default();
        for x in [0.0, 1e-7] {
            let v = [[x, 0.0, 0.0], [x, 0.1, 0.0], [x, 0.0, 0.1]].map(|p| m.point(p));
            let (thick, material, part) = (1e-3, crate::model::SKIN, 0);
            m.tris.push(Tri {
                v,
                thick,
                material,
                part,
            });
        }
        let n = m.points.len();
        let mut frames = Frames::new(&m, &vec![1.0; n], &[]);
        let x: Vec<DVec3> = m.points.iter().map(|&p| p.into()).collect();
        let (mut w, alone) = (Watches::new(&m, &frames), Crew::default());
        let (mut v, dt) = (vec![DVec3::X; n], 1e-4);
        w.look(&x, &v, dt, 0.1, &alone, |_, _| {});
        for (by, seen) in [(0.0, false), (2e-3, true)] {
            v[3..].iter_mut().for_each(|v| *v += DVec3::NEG_X * by);
            let movers = Movers {
                v: &mut v,
                inv: &vec![1.0; n],
                frames: &mut frames,
            };
            w.again(&[3, 4, 5], &x, &movers, dt, 0.1, &alone, |_, _| {});
            assert_eq!(w.is_anew(1), seen, "{by} m/s");
            let close = w.blocks.iter().any(|b| !b.close.is_empty());
            assert_eq!(close, seen, "{by} m/s");
        }
    }
}
