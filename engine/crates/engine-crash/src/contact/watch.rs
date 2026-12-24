//! Which patches are near each other, and when to look at them again.
//!
//! Each two patches near each other have a watch: a list of their close pairs, complete out to a
//! margin, and how close the closest is. Until the two have moved enough to close that gap
//! nothing in the watch can touch; until they use up the margin its list is complete. Both are
//! sums of how far patches have really moved, so a parked car's trembling never adds up to
//! anything, and a car flying at 200 km/h costs what a parked one does.
//!
//! Not even that sum is looked at for most watches. A patch has an alarm: how far it may go,
//! against the drift of everything, before any of its watches could need a look. What could need
//! one within a few steps is kept on a short list that each step goes through.

use super::gap::{Cell, Run, SLOP};
use super::hull::{apart, shape, stir, Cloud, Stir};
use super::patch::Patches;
use super::shape::Kind;
use crate::frame::Frames;
use crate::model::Tri;
use crate::movers::Movers;
use crate::simd::{Grid, SPAN};
use glam::DVec3;

/// How far a patch may go before its neighbours are looked for again (m), and for how many
/// steps ahead its box is drawn out the way it is going.
const REACH: f64 = 0.03;
const AHEAD: f64 = 32.0;
/// The most a list's margin need be (m), and how many steps it should last at the speed now.
const MARGIN: f64 = 0.03;
const LAST: f64 = 24.0;
/// A watch that could need a look within so many steps is on the short list.
const SOON: f64 = 8.0;
/// Boxes that leave room for so many steps like the next are apart enough.
const ENOUGH: f64 = 16.0;
/// Shapes that have changed by more than this are taken down anew (m).
const CHANGE: f64 = 5e-5;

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
    /// Its work this step is booked.
    pub booked: bool,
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
            booked: false,
        }
    }
}

/// How far a patch has moved.
#[derive(Clone, Debug, Default)]
struct Motion {
    /// The fastest any of its points goes against the drift (m/s).
    pace: f64,
    /// Where its middle was first, where it is now, and how it has moved against the drift (m).
    home: DVec3,
    mid: DVec3,
    path: DVec3,
    /// The furthest any of its points can have gone against the drift, by whatever way (m).
    far: f64,
    /// How much its shape has changed since last taken down (m), when that was reckoned, and
    /// the changes of all the times before.
    bent: f64,
    seen: u64,
    before: f64,
    /// `far` at which one of its quiet watches may need a look, and at which it may be out of
    /// its box.
    alarm: f64,
    out: f64,
}

/// The little of a patch's motion that most looks need, so that a look touches little memory.
#[derive(Clone, Copy, Debug, Default)]
struct Brief {
    /// How much its shape can have changed, now and ever before (m).
    still: f64,
    path: [f32; 3],
    /// How far it goes in the step ahead, and its points against that (m).
    go: [f32; 3],
    stir: f32,
}

/// And of a watch: all is well while the two patches' `still`, how far apart they have moved
/// and what they can close in the step ahead come to less than `until`.
#[derive(Clone, Copy, Debug, Default)]
struct Term {
    a: u32,
    b: u32,
    until: f64,
    apart: [f32; 3],
}

/// Where two patches stood when something about them was last checked.
#[derive(Clone, Copy, Debug, Default)]
struct Mark {
    before: f64,
    bent: f64,
    apart: DVec3,
}

/// Two patches near each other.
#[derive(Clone, Debug, Default)]
pub struct Watch {
    pub a: u32,
    pub b: u32,
    pub cells: Vec<Cell>,
    pub springs: Vec<Spring>,
    /// The most any pair of the two can close in the step ahead (m).
    pub closing: f64,
    /// The most they can have closed since listed, one measuring to the next (m), and the number
    /// of moves up to which that counts.
    run: f64,
    fresh: u64,
    /// Pairs not in the list were further than touching by this when it was made.
    margin: f64,
    listed: Mark,
    /// No pair can touch until the two have moved this much since measured.
    quiet: f64,
    measured: Mark,
    /// On the short list; and has a pair that could touch in the step ahead.
    soon: bool,
    live: bool,
    /// They share points, so nothing keeps them apart as wholes; else the way they last were.
    joined: bool,
    way: [f32; 3],
}

/// A box in space that drifts along.
#[derive(Clone, Copy, Debug)]
struct Space {
    lo: DVec3,
    hi: DVec3,
}

#[derive(Clone, Debug, Default)]
pub struct Watches {
    patches: Patches,
    motion: Vec<Motion>,
    /// How each moves now.
    stir: Vec<Stir>,
    space: Vec<Space>,
    pub all: Vec<Watch>,
    brief: Vec<Brief>,
    /// Each one's points now, and when its shape was last taken down.
    cloud: Vec<Cloud>,
    pose: Vec<Cloud>,
    terms: Vec<Term>,
    empty: Vec<u32>,
    /// Each patch's watches.
    of: Vec<Vec<u32>>,
    soon: Vec<u32>,
    /// The watches that have a pair which could touch in the step ahead.
    pub live: Vec<u32>,
    /// Which patches use each point.
    uses: Vec<Vec<u32>>,
    /// The patches whose motion was last reckoned anew.
    pub anew: Vec<bool>,
    changed: Vec<u32>,
    /// The mean velocity of everything, and where it has led.
    drift: DVec3,
    drifted: DVec3,
    moves: u64,
    /// The patches whose points have a new frame, or none, since the last step.
    apart: Vec<u32>,
    /// Lists made and measured so far.
    pub listed: u64,
    pub measured: u64,
}

impl Watches {
    pub fn new(tris: &[Tri], frames: &Frames) -> Self {
        let patches = Patches::new(tris, &frames.on);
        let n = patches.all.len();
        let motion = Motion {
            seen: u64::MAX,
            alarm: f64::MAX,
            out: -1.0,
            ..Default::default()
        };
        let mut s = Watches {
            motion: vec![motion; n],
            stir: vec![Stir::default(); n],
            pose: vec![Cloud::default(); n],
            space: vec![
                Space {
                    lo: DVec3::MAX,
                    hi: DVec3::MIN
                };
                n
            ],
            of: vec![Vec::new(); n],
            brief: vec![Brief::default(); n],
            cloud: vec![Cloud::default(); n],
            anew: vec![true; n],
            patches,
            ..Default::default()
        };
        s.uses.resize(frames.on.len(), Vec::new());
        for (k, p) in s.patches.all.iter().enumerate() {
            p.points
                .iter()
                .for_each(|&i| s.uses[i as usize].push(k as u32));
        }
        s
    }

    /// Half the gauge of what these points span, and of the thickest sheet (m).
    pub fn half(&self, of: &[u32]) -> f64 {
        self.patches.half(of)
    }
    pub fn thickest(&self) -> f64 {
        self.patches.thickest
    }

    /// The watch of two patches, if it is still at `at`.
    pub fn watch(&mut self, who: (u32, u32), at: u32) -> Option<&mut Watch> {
        self.all
            .get_mut(at as usize)
            .filter(|w| (w.a, w.b) == who && w.margin != GONE)
    }

    /// Measure again what could touch while the points moved to where they are, `x` and `grid`:
    /// all that can be touching now is in a `live` watch, with its gap.
    pub fn arrive(&mut self, x: &[DVec3], grid: &[Grid], v: &[DVec3], dt: f64) {
        if self.moves == 0 {
            return self.look(x, grid, v, dt);
        }
        for &k in &self.live {
            let w = &mut self.all[k as usize];
            // Its `closing` is of the step just made: every look reckons it for what is live.
            if std::mem::replace(&mut w.fresh, self.moves) != self.moves {
                w.run += w.closing;
            }
            // Only what could be touching now matters to the push.
            let run = w.run(self.moves, 0.0);
            self.patches.measure((w.a, w.b), &mut w.cells, x, grid, run);
        }
        // What has come apart can touch itself.
        for p in std::mem::take(&mut self.apart) {
            for k in 0..self.of[p as usize].len() {
                self.examine(self.of[p as usize][k], x, grid, dt);
            }
        }
    }

    /// Find what could touch while points at `x` (and `grid`) move by `v`·`dt`: afterwards
    /// every pair closer than touching plus its watch's `closing` is in a `live` watch, with
    /// its gap measured.
    pub fn look(&mut self, x: &[DVec3], grid: &[Grid], v: &[DVec3], dt: f64) {
        self.changed.clear();
        self.changed.extend(0..self.motion.len() as u32);
        stir(&self.changed, &self.patches.ids, v, &mut self.stir);
        let all = self.stir.iter().fold(DVec3::ZERO, |s, m| s + m.mean);
        self.drift = all / self.motion.len().max(1) as f64;
        for k in self.live.drain(..) {
            self.all[k as usize].live = false;
            self.terms[k as usize].until = f64::MIN;
        }
        self.anew.fill(true);
        self.search(x, grid, dt);
    }

    /// The same, where only what these free points and frames carry has changed its velocity
    /// since; `anew` says which patches that is.
    pub fn again(&mut self, who: &[u32], x: &[DVec3], grid: &[Grid], m: &Movers, dt: f64) {
        self.anew.fill(false);
        self.changed.clear();
        for &i in who {
            let one = [i];
            let points = match (i as usize).checked_sub(m.v.len()) {
                Some(f) => &m.frames.all[f].points[..],
                None => &one[..],
            };
            for &p in points.iter().flat_map(|&i| &self.uses[i as usize]) {
                if !std::mem::replace(&mut self.anew[p as usize], true) {
                    self.changed.push(p);
                }
            }
        }
        stir(&self.changed, &self.patches.ids, m.v, &mut self.stir);
        self.search(x, grid, dt);
    }

    fn search(&mut self, x: &[DVec3], grid: &[Grid], dt: f64) {
        let changed = std::mem::take(&mut self.changed);
        for &p in &changed {
            let m = &mut self.motion[p as usize];
            let s = &self.stir[p as usize];
            let go = s.mean - self.drift;
            m.pace = go.length() + s.stir;
            let b = &mut self.brief[p as usize];
            b.go = (go * dt).as_vec3().into();
            b.stir = (s.stir * dt) as f32;
        }
        for &p in &changed {
            let m = &self.motion[p as usize];
            if m.far + m.pace * dt >= m.out {
                self.rebox(p, x, dt);
            }
        }
        for &p in &changed {
            let m = &self.motion[p as usize];
            if m.far + m.pace * dt >= m.alarm {
                self.motion[p as usize].alarm = f64::MAX;
                for k in 0..self.of[p as usize].len() {
                    let k = self.of[p as usize][k];
                    if !self.all[k as usize].soon {
                        self.examine(k, x, grid, dt);
                    }
                }
            }
        }
        self.changed = changed;
        let mut soon = std::mem::take(&mut self.soon);
        soon.retain(|&k| {
            let t = &self.terms[k as usize];
            if !self.anew[t.a as usize] && !self.anew[t.b as usize] {
                return true;
            }
            self.examine(k, x, grid, dt);
            self.all[k as usize].soon
        });
        // Those it was found to be soon for just now.
        soon.append(&mut self.soon);
        self.soon = soon;
    }

    /// How much further the pairs of watch `k` can close before it needs a look, beyond the step
    /// ahead (m).
    #[inline]
    fn left(&self, k: u32) -> f64 {
        let t = &self.terms[k as usize];
        let (p, q) = (&self.brief[t.a as usize], &self.brief[t.b as usize]);
        let (mut gone, mut go) = (0.0f32, 0.0f32);
        for c in 0..3 {
            let d = p.path[c] - q.path[c] - t.apart[c];
            gone += d * d;
            let d = p.go[c] - q.go[c];
            go += d * d;
        }
        let step = go.sqrt() + p.stir + q.stir;
        t.until - p.still - q.still - (gone.sqrt() + step) as f64
    }

    /// See how long watch `k` can be left alone, measuring if need be, and put it where it
    /// belongs.
    fn examine(&mut self, k: u32, x: &[DVec3], grid: &[Grid], dt: f64) {
        let mut left = self.left(k);
        if left <= 0.0 {
            left = self.refresh(k, x, grid, dt);
        }
        let w = &mut self.all[k as usize];
        let ends = [w.a as usize, w.b as usize];
        // Each may use up half of what is left.
        let half = 0.5 * left;
        let pace = ends.map(|p| self.motion[p].pace);
        let soon = w.live || half < SOON * dt * pace[0].max(pace[1]);
        if !soon && half != f64::MAX {
            for p in ends {
                let m = &mut self.motion[p];
                m.alarm = m.alarm.min(m.far + m.pace * dt + half);
            }
        }
        if soon && !std::mem::replace(&mut w.soon, true) {
            self.soon.push(k);
        }
        w.soon = soon;
    }

    /// Reckon exactly how far off the nearest pair of watch `k` is, and return how much further
    /// than the step ahead they can close.
    fn refresh(&mut self, k: u32, x: &[DVec3], grid: &[Grid], dt: f64) -> f64 {
        let w = &mut self.all[k as usize];
        let (a, b) = (w.a, w.b);
        if self.patches.as_one(a, b) {
            // Until they part.
            self.terms[k as usize].until = f64::MAX;
            return f64::MAX;
        }
        for p in [a, b] {
            self.shape(p, x);
        }
        let w = &mut self.all[k as usize];
        let (p, q) = (&self.motion[a as usize], &self.motion[b as usize]);
        let now = Mark {
            before: p.before + q.before,
            bent: p.bent + q.bent,
            apart: p.path - q.path,
        };
        let between = (p.mid - q.mid).as_vec3().to_array();
        let since =
            |m: &Mark| now.before - m.before + now.bent + m.bent + (now.apart - m.apart).length();
        let (s, t) = (&self.stir[a as usize], &self.stir[b as usize]);
        w.closing = (s.stir + t.stir + (s.mean - t.mean).length()) * dt + SLOP;
        let held = !w.springs.is_empty();
        let mut quiet = w.quiet - since(&w.measured);
        if quiet <= w.closing || held {
            // What it has closed since `measured`, which is about to be now, unless counted.
            if std::mem::replace(&mut w.fresh, self.moves) != self.moves {
                w.run += since(&w.measured);
            }
            quiet = f64::MIN;
            if !w.live && !held && !w.joined {
                let thick = self.patches.touch(a, b);
                let enough = (thick + ENOUGH * w.closing) as f32;
                let (p, q) = (&self.cloud[a as usize], &self.cloud[b as usize]);
                quiet = apart(p, q, between, &mut w.way, enough) as f64 - thick;
            }
            // Where a plane keeps the two well apart there is no need to know more.
            if quiet < 4.0 * w.closing {
                let used = since(&w.listed);
                if used + w.closing > w.margin {
                    w.margin = (LAST * w.closing)
                        .clamp(self.patches.touch(a, b), MARGIN)
                        .max(1.5 * w.closing);
                    let (cells, seen) = (&mut w.cells, self.moves as u32);
                    quiet = self.patches.list((a, b), w.margin, cells, x, grid, seen);
                    (w.listed, w.run) = (now, 0.0);
                    self.listed += 1;
                } else {
                    let run = w.run(self.moves, w.closing);
                    let nearest = self.patches.measure((a, b), &mut w.cells, x, grid, run);
                    quiet = nearest.min(w.margin - used);
                    self.measured += 1;
                }
                if (quiet <= w.closing || held) && !std::mem::replace(&mut w.live, true) {
                    self.live.push(k);
                }
            }
            (w.quiet, w.measured) = (quiet, now);
        }
        let m = &w.measured;
        let t = &mut self.terms[k as usize];
        t.until = w.quiet + m.before - m.bent - SLOP;
        t.apart = m.apart.as_vec3().into();
        if w.live {
            t.until = f64::MIN;
        }
        quiet - w.closing
    }

    /// Where the points of patch `p` are now, and how much its shape has changed.
    fn shape(&mut self, p: u32, x: &[DVec3]) {
        let m = &mut self.motion[p as usize];
        if std::mem::replace(&mut m.seen, self.moves) == self.moves {
            return;
        }
        let (cloud, pose) = (&mut self.cloud[p as usize], &mut self.pose[p as usize]);
        let (mid, bent) = shape(&self.patches.ids[p as usize], x, pose, cloud);
        if pose.is_none() {
            (m.home, *pose) = (mid, *cloud);
        } else {
            m.bent = bent;
            if bent > CHANGE {
                (m.before, m.bent, *pose) = (m.before + bent, 0.0, *cloud);
            }
        }
        (m.mid, m.path) = (mid, mid - m.home - self.drifted);
        self.brief[p as usize].still = m.before + m.bent;
        self.brief[p as usize].path = m.path.as_vec3().into();
    }

    /// Patch `p` may have left its box: draw it a new one if so, and find its neighbours.
    fn rebox(&mut self, p: u32, x: &[DVec3], dt: f64) {
        let (lo, hi) = self.patches.bounds(p, x);
        let (lo, hi) = (lo - self.drifted, hi - self.drifted);
        let s = &mut self.space[p as usize];
        let room = |s: &Space| (lo - s.lo).min_element().min((s.hi - hi).min_element());
        let thick = self.patches.thickest;
        if room(s) - thick < 0.2 * REACH {
            let way = (self.stir[p as usize].mean - self.drift) * dt * AHEAD;
            let grow = DVec3::splat(REACH + thick);
            *s = Space {
                lo: lo + way.min(DVec3::ZERO) - grow,
                hi: hi + way.max(DVec3::ZERO) + grow,
            };
            let s = *s;
            // Two edges side by side can reach as far as both together.
            self.patches.all[p as usize].large = (s.hi - s.lo).max_element() > 0.45 * SPAN;
            let mut had = std::mem::take(&mut self.of[p as usize]);
            had.retain(|&k| {
                let w = &self.all[k as usize];
                let q = if w.a == p { w.b } else { w.a };
                // A spring that still holds energy gives it back however far its patches are.
                let keep = s.meets(&self.space[q as usize]) || !w.springs.is_empty();
                if !keep {
                    self.of[q as usize].retain(|&o| o != k);
                    self.drop(k);
                }
                keep
            });
            self.of[p as usize] = had;
            for q in 0..self.space.len() as u32 {
                if s.meets(&self.space[q as usize]) && !self.has(p, q) {
                    self.add(p.min(q), p.max(q));
                }
            }
        }
        let m = &mut self.motion[p as usize];
        m.out = m.far + room(&self.space[p as usize]) - thick;
    }

    fn has(&self, p: u32, q: u32) -> bool {
        let who = (p.min(q), p.max(q));
        self.of[p as usize].iter().any(|&k| {
            let w = &self.all[k as usize];
            (w.a, w.b) == who
        })
    }

    fn add(&mut self, a: u32, b: u32) {
        let (p, q) = (&self.patches.all[a as usize], &self.patches.all[b as usize]);
        let w = Watch {
            a,
            b,
            joined: p.points.iter().any(|i| q.points.contains(i)),
            margin: -1.0,
            quiet: -1.0,
            fresh: u64::MAX,
            soon: true,
            ..Default::default()
        };
        let k = match self.empty.pop() {
            Some(k) => {
                self.all[k as usize] = w;
                k
            }
            None => {
                self.all.push(w);
                self.terms.push(Term::default());
                self.all.len() as u32 - 1
            }
        };
        self.terms[k as usize] = Term {
            a,
            b,
            until: f64::MIN,
            apart: [0.0; 3],
        };
        self.of[a as usize].push(k);
        if a != b {
            self.of[b as usize].push(k);
        }
        self.soon.push(k);
    }

    fn drop(&mut self, k: u32) {
        let w = &mut self.all[k as usize];
        if w.soon {
            self.soon.retain(|&o| o != k);
        }
        if w.live {
            self.live.retain(|&o| o != k);
        }
        *w = Watch {
            margin: GONE,
            ..Default::default()
        };
        self.empty.push(k);
    }

    /// The points have moved on for `dt` as when last looked.
    pub fn moved(&mut self, dt: f64) {
        let each = self.motion.iter_mut().zip(&mut self.brief).zip(&self.stir);
        for ((m, b), s) in each {
            m.path += (s.mean - self.drift) * dt;
            m.far += m.pace * dt;
            b.path = m.path.as_vec3().into();
            b.still += s.stir * dt;
        }
        self.drifted += self.drift * dt;
        // Nothing measured before is where the points are now.
        self.moves += 1;
    }

    /// Some points are carried by another frame now, or by none: what was one thing may be two,
    /// so lists that left out its own pairs are stale.
    pub fn parted(&mut self, frames: &Frames) {
        self.apart = self.patches.parted(&frames.on);
        for &p in &self.apart {
            for k in 0..self.of[p as usize].len() {
                let k = self.of[p as usize][k];
                let w = &mut self.all[k as usize];
                (w.margin, w.quiet, w.fresh) = (-1.0, -1.0, u64::MAX);
                self.terms[k as usize].until = f64::MIN;
                if !std::mem::replace(&mut w.soon, true) {
                    self.soon.push(k);
                }
            }
        }
    }
}

/// The margin of a watch that is not in use.
const GONE: f64 = -2.0;

impl Space {
    #[inline]
    fn meets(&self, o: &Space) -> bool {
        self.lo.cmple(o.hi).all() && o.lo.cmple(self.hi).all()
    }
}

impl Watch {
    fn run(&self, moves: u64, within: f64) -> Run {
        Run {
            run: self.run as f32,
            within: within as f32,
            seen: moves as u32,
        }
    }
}
