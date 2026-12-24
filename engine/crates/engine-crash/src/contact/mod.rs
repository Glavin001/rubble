//! Contact: surfaces never pass through each other, and take nothing but friction.
//!
//! 1. **Find** every pair that could touch within the step, from how far things can move.
//! 2. **Push** within the sheets' true thickness, with a spring that starts slack and so only
//!    gives back what was put in.
//! 3. **Stop**, before positions move, any pair that would still cross: exactly its closing
//!    speed is removed, equally and oppositely, together with every other pair it leans on.
//!
//! Nothing is crossed when a step starts and nothing is crossed when it ends, so the side a
//! thing is on is never in question. There is no padding, no pushing back out, no memory of
//! sides, and no motion is scaled or frozen.

mod gap;
mod patch;
pub mod shape;

use crate::frame::Frames;
use crate::model::Tri;
use crate::movers::{Couple, Movers};
use crate::simd::Grid;
use glam::DVec3;
use patch::{Patches, Spring};
use shape::{clearance, meet, near, Kind, Near};
use std::collections::BTreeMap;

/// A pair of a watch: which two patches, and where that watch was when last seen.
#[derive(Clone, Copy, Debug)]
struct Place {
    who: (u32, u32),
    watch: u32,
    kind: Kind,
}

/// A pair pressing within its thickness this step.
#[derive(Clone, Copy, Debug)]
struct Press {
    at: Place,
    /// Its spring's place in the watch.
    spring: u32,
    v: [u32; 4],
    n: Near,
    /// What it weighs along its push (kg), and what its spring held as the step began (J).
    mass: f64,
    bank: f64,
    /// Its impulse (kg m/s).
    push: f64,
    /// What keeps it from adding spin.
    couple: Option<Couple>,
}

/// A pair the step must stop.
#[derive(Clone, Copy, Debug)]
struct Stop {
    at: Place,
    v: [u32; 4],
    w: [f64; 4],
    n: DVec3,
    touch: f64,
    /// What the pair weighs along its push (kg).
    mass: f64,
    /// The speed to part at (m/s): nothing, or a hair a step.
    part: f64,
    /// The impulses so far: along n, and across.
    push: f64,
    rub: DVec3,
    /// The spin its impulses would have added and the couples have taken back.
    lost: DVec3,
}

/// Counts for reports.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tally {
    /// Pairs looked at, pressing, and stopped, over all steps.
    pub looked: u64,
    pub pressing: u64,
    pub stopped: u64,
    /// Rounds of stopping, the most in one step, and steps that had to be split.
    pub rounds: u64,
    pub most_rounds: u32,
    pub splits: u64,
    /// Smallest gap seen, as a share of touching.
    pub thinnest: f64,
}

pub struct Contact {
    patches: Patches,
    /// Coulomb friction of metal on metal.
    pub friction: f64,
    pub tally: Tally,
    /// Momentum given to each point this step: by pushing, and by rubbing (kg m/s).
    pub push: Vec<DVec3>,
    pub rub: Vec<DVec3>,
    /// How many springs lean on each point, then on each frame, by weight.
    lean: Vec<f64>,
    /// The pairs that press now.
    pressing: Vec<Press>,
    stops: Vec<Stop>,
    /// The couples that keep the stops from adding spin, and the pairs they are for.
    couples: Vec<(Place, [u32; 4], Couple)>,
    /// Stops of the earlier parts of a split step.
    done: Vec<Stop>,
    /// The springs the last step worked: where they are, and their points.
    books: Vec<(Place, usize, [u32; 4])>,
    started: bool,
}

/// Rounds of stopping before the step is split.
const ROUNDS: u32 = 12;
/// The gap kept, as a share of touching.
const FLOOR: f64 = 0.1;
/// Two sheets squeezed closer than that may close no further than this a step, and what stops
/// them opens them by as much (m), so that rounding cannot add up to a crossing however long
/// they are squeezed.
const HAIR: f64 = 1e-8;

impl Contact {
    pub fn new(tris: &[Tri], frames: &Frames) -> Self {
        let n = frames.on.len();
        Contact {
            patches: Patches::new(tris, &frames.on),
            friction: 0.3,
            tally: Tally {
                thinnest: f64::MAX,
                ..Default::default()
            },
            push: vec![DVec3::ZERO; n],
            rub: vec![DVec3::ZERO; n],
            lean: vec![0.0; n + frames.all.len()],
            pressing: Vec::new(),
            stops: Vec::new(),
            done: Vec::new(),
            couples: Vec::new(),
            books: Vec::new(),
            started: false,
        }
    }

    /// Some frames have come apart: what one of them carried can now meet itself.
    pub fn parted(&mut self, frames: &Frames) {
        self.patches.parted(&frames.on);
        self.lean.resize(frames.on.len() + frames.all.len(), 0.0);
    }

    /// Lists of close pairs made, and measured, so far.
    pub fn renewed(&self) -> (u64, u64) {
        (self.patches.listed, self.patches.measured)
    }

    /// Push apart what is closer than its thickness, changing the velocities, which were `was`
    /// a step ago.
    pub fn press(&mut self, x: &[DVec3], grid: &[Grid], was: &[DVec3], m: &mut Movers, dt: f64) {
        self.push.fill(DVec3::ZERO);
        self.rub.fill(DVec3::ZERO);
        self.lean.fill(0.0);
        self.patches.renew(x, grid, m.v, dt);
        // What presses, and how much leans on each point.
        self.pressing.clear();
        for &i in &self.patches.live {
            let w = &mut self.patches.watches[i as usize];
            for c in &w.cells {
                for l in 0..c.n as usize {
                    self.tally.looked += 1;
                    if c.gap.0[l] > c.touch.0[l] {
                        continue;
                    }
                    let v = c.v.map(|v| v[l]);
                    if !w.springs.iter().any(|s| s.v == v && s.kind == c.kind) {
                        // Sheets that start out closer than their gauge rest there.
                        let slack = if self.started {
                            c.touch.0[l]
                        } else {
                            c.gap.0[l].min(c.touch.0[l])
                        };
                        w.springs
                            .push(Spring::new(c.kind, v, c.touch.0[l] as f64, slack as f64));
                    }
                }
            }
            let mut k = 0;
            while k < w.springs.len() {
                let p = &mut w.springs[k];
                let n = near(p.kind, &p.v.map(|i| x[i as usize]));
                self.tally.thinnest = self.tally.thinnest.min(n.gap / p.touch);
                assert!(
                    self.started || n.gap > 10.0 * HAIR,
                    "surfaces touch as the run starts, so neither has a side: points {:?} at {:?}",
                    p.v,
                    x[p.v[0] as usize]
                );
                if n.gap >= p.touch && p.bank <= 0.0 {
                    w.springs.swap_remove(k);
                    continue;
                }
                k += 1;
                let idle = n.gap >= p.slack && p.bank <= 0.0;
                let held = |c: usize| n.w[c] == 0.0 || !m.frames.movable(p.v[c], m.inv);
                if idle || (0..4).all(held) {
                    (p.slack, p.k, p.bank) = (p.touch.min(n.gap), 0.0, 0.0);
                    continue;
                }
                (0..4).for_each(|c| self.lean[m.frames.owner(p.v[c]) as usize] += n.w[c].abs());
                self.pressing.push(Press {
                    at: Place {
                        who: (w.a, w.b),
                        watch: i,
                        kind: p.kind,
                    },
                    spring: k as u32 - 1,
                    v: p.v,
                    n,
                    mass: 0.0,
                    bank: 0.0,
                    push: 0.0,
                    couple: None,
                });
            }
        }
        self.started = true;
        for s in &mut self.pressing {
            let p = &mut self.patches.watches[s.at.watch as usize].springs[s.spring as usize];
            let way = p.v.map(|i| m.give_way(i, s.n.n));
            // The stiffest spring the step can carry with all that leans on these points.
            let lean = |i: u32| self.lean[m.frames.owner(i) as usize];
            let most = (0..4)
                .filter(|&c| way[c] * s.n.w[c] != 0.0)
                .map(|c| 0.5 * STIFF / (dt * dt * way[c] * lean(p.v[c])))
                .fold(f64::MAX, f64::min);
            let mut pen = (p.slack - s.n.gap).max(0.0);
            if p.k == 0.0 {
                p.k = most;
            } else if p.k > most {
                // A softer spring holding the same energy.
                pen *= (p.k / most).sqrt();
                p.k = most;
            }
            // It may hold more than its squeeze shows: a stopped blow, or surfaces that slid
            // apart faster than it could follow. It gives that back too.
            pen = pen.max((2.0 * p.bank / p.k).sqrt());
            p.slack = s.n.gap + pen;
            s.bank = p.bank;
            s.mass = m.weigh(&s.v, &s.n.w, s.n.n);
            s.push = (p.k * pen * dt).min(cover(s, 0.0, was, m));
        }
        self.tally.pressing += self.pressing.len() as u64;
        for s in &self.pressing {
            m.give(&s.v, &s.n.w, s.n.n * s.push, &mut self.push);
        }
        // Springs that share points move each other: hold every one to its account.
        for _ in 0..4 {
            for s in &mut self.pressing {
                let less = cover(s, s.push, was, m).min(s.push);
                if less < s.push {
                    m.give(&s.v, &s.n.w, s.n.n * (less - s.push), &mut self.push);
                    s.push = less;
                }
            }
        }
        for s in &mut self.pressing {
            let j =
                (-m.across(&s.v, &s.n.w, s.n.n) * s.mass).clamp_length_max(self.friction * s.push);
            m.give(&s.v, &s.n.w, j, &mut self.rub);
            s.couple = m.untwist(&s.v, x, s.n.n.cross(j) * s.n.gap);
        }
        m.spread();
    }

    /// Book each spring's work now that the step's velocities are final; what a stop took from
    /// the motion goes into its spring too. Returns the energy the springs hold, and the work
    /// done by the couples, which `push` and `rub` leave out.
    pub fn settle(
        &mut self,
        was: &[DVec3],
        v: &[DVec3],
        inv: &[f64],
        frames: &Frames,
    ) -> (f64, f64) {
        self.done.append(&mut self.stops);
        let work = |at: &[u32; 4], w: &[f64; 4], n: DVec3, push: f64| {
            0.5 * push * n.dot(relative(at, w, was) + relative(at, w, v))
        };
        self.books.clear();
        let mut turned = 0.0;
        for s in &self.pressing {
            let more = s.couple.map_or(0.0, |c| c.work(was, v, frames));
            turned += more;
            if let Some(w) = self.patches.watch(s.at.who, s.at.watch) {
                let spring = s.spring as usize;
                w.springs[spring].bank -= work(&s.v, &s.n.w, s.n.n, s.push) + more;
                self.books.push((s.at, spring, s.v));
            }
        }
        for s in &self.done {
            let Some(w) = self.patches.watch(s.at.who, s.at.watch) else {
                continue;
            };
            let at = w
                .springs
                .iter()
                .position(|p| p.v == s.v && p.kind == s.at.kind)
                .unwrap_or_else(|| {
                    w.springs
                        .push(Spring::new(s.at.kind, s.v, s.touch, s.touch));
                    w.springs.len() - 1
                });
            w.springs[at].bank -= work(&s.v, &s.w, s.n, s.push);
            self.books.push((s.at, at, s.v));
        }
        self.done.clear();
        for (at, v4, c) in self.couples.drain(..) {
            let more = c.work(was, v, frames);
            turned += more;
            if let Some(w) = self.patches.watch(at.who, at.watch) {
                let mine = |p: &&mut Spring| p.v == v4 && p.kind == at.kind;
                if let Some(p) = w.springs.iter_mut().find(mine) {
                    p.bank -= more;
                }
            }
        }
        self.square(inv, frames);
        let mut held = 0.0;
        for p in self.patches.watches.iter_mut().flat_map(|w| &mut w.springs) {
            p.bank = p.bank.max(0.0);
            held += p.bank;
        }
        (held, turned)
    }

    /// Pairs that lean on each other push through each other, so one can end a step having given
    /// more than it held while another holds the difference. Each debt is paid by the pairs it
    /// is joined to, in proportion to what they hold.
    fn square(&mut self, inv: &[f64], frames: &Frames) {
        let patches = &mut self.patches;
        let mut bank = |(at, k, _): &(Place, usize, [u32; 4])| -> f64 {
            patches
                .watch(at.who, at.watch)
                .map_or(0.0, |w| w.springs[*k].bank)
        };
        if self.books.iter().all(|b| bank(b) >= 0.0) {
            return;
        }
        // Which group each point, or the frame that carries it, is in: those of one pair are in one.
        let mut group: BTreeMap<u32, u32> = BTreeMap::new();
        fn root(group: &mut BTreeMap<u32, u32>, mut i: u32) -> u32 {
            loop {
                let up = *group.entry(i).or_insert(i);
                if up == i {
                    return i;
                }
                let over = *group.entry(up).or_insert(up);
                group.insert(i, over);
                i = up;
            }
        }
        let mine = |v: &[u32; 4]| {
            let v = v.map(|i| frames.movable(i, inv).then(|| frames.owner(i)));
            v.into_iter().flatten()
        };
        let free = |v: &[u32; 4]| mine(v).next();
        for (_, _, v) in &self.books {
            let Some(first) = free(v) else { continue };
            for i in mine(v) {
                let (a, b) = (root(&mut group, first), root(&mut group, i));
                group.insert(a.max(b), a.min(b));
            }
        }
        // What each group holds and owes. A pair may have pressed and been stopped: count it once.
        self.books.sort_by_key(|(at, k, _)| (at.who, at.watch, *k));
        self.books.dedup_by_key(|(at, k, _)| (at.who, at.watch, *k));
        let mut sums: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
        for b in &self.books {
            let (Some(i), e) = (free(&b.2), bank(b)) else {
                continue;
            };
            let sum = sums.entry(root(&mut group, i)).or_default();
            sum.0 += e.max(0.0);
            sum.1 -= e.min(0.0);
        }
        for (at, k, v) in &self.books {
            let Some(i) = free(v) else { continue };
            let (held, owed) = sums[&root(&mut group, i)];
            if let Some(w) = patches.watch(at.who, at.watch) {
                let e = &mut w.springs[*k].bank;
                *e = if *e < 0.0 {
                    // Whatever the group cannot cover stays owed.
                    -(owed - held).max(0.0) * -*e / owed
                } else {
                    *e * (1.0 - (owed / held.max(1e-300)).min(1.0))
                };
            }
        }
    }

    /// Pairs of patches near each other, pairs of shapes watched in them, and springs: how busy
    /// contact is.
    pub fn busy(&self) -> (usize, usize, usize) {
        let live = self.patches.live.iter();
        let watches = live.map(|&i| &self.patches.watches[i as usize]);
        watches.fold((0, 0, 0), |(a, b, c), w| {
            let pairs = w.cells.iter().map(|c| c.n as usize).sum::<usize>();
            (a + 1, b + pairs, c + w.springs.len())
        })
    }

    /// What presses now: the four points of each pair, its gap as a share of touching, and its
    /// push (N) over a step of `dt`.
    pub fn pressed(&self, dt: f64) -> Vec<([u32; 4], f64, f64)> {
        let one = |p: &Press| {
            let w = &self.patches.watches[p.at.watch as usize];
            let touch = w
                .springs
                .iter()
                .find(|s| s.v == p.v)
                .map_or(1.0, |s| s.touch);
            (p.v, p.n.gap / touch, p.push / dt)
        };
        self.pressing.iter().map(one).collect()
    }

    /// Find what could touch while points at `x` move by `v`·`dt`; `stop` needs this first.
    pub fn look(&mut self, x: &[DVec3], grid: &[Grid], v: &[DVec3], dt: f64) {
        self.patches.renew(x, grid, v, dt);
    }

    /// Change velocities so that moving by them for `dt` crosses nothing. Returns how much of
    /// the step is safe: 1, or less if it must be split there.
    pub fn stop(&mut self, x: &[DVec3], grid: &[Grid], m: &mut Movers, dt: f64) -> f64 {
        self.done.append(&mut self.stops);
        for round in 0..=ROUNDS {
            if round > 0 {
                self.patches.renew(x, grid, m.v, dt);
            }
            let known = self.stops.len();
            let mut first = 1.0f64;
            for &i in &self.patches.live {
                let w = &self.patches.watches[i as usize];
                for c in &w.cells {
                    for l in 0..c.n as usize {
                        let touch = c.touch.0[l] as f64;
                        if c.gap.0[l] as f64 > w.closing + FLOOR * touch {
                            continue;
                        }
                        let ids = c.v.map(|v| v[l]);
                        if let Some((t, stop)) = check(c.kind, ids, touch, x, m, dt) {
                            first = first.min(t);
                            if let Some(s) = stop {
                                let at = Place {
                                    who: (w.a, w.b),
                                    watch: i,
                                    kind: c.kind,
                                };
                                self.stops.push(Stop { at, ..s });
                            }
                        }
                    }
                }
            }
            if self.stops.len() == known && first == 1.0 {
                self.tally.rounds += round as u64;
                self.tally.most_rounds = self.tally.most_rounds.max(round);
                return 1.0;
            }
            if round == ROUNDS {
                self.tally.splits += 1;
                return first;
            }
            self.tally.stopped += (self.stops.len() - known) as u64;
            self.solve(x, m, dt);
        }
        unreachable!()
    }

    /// Impulses for all the stops together, by sweeps until none is closing.
    fn solve(&mut self, x: &[DVec3], m: &mut Movers, dt: f64) {
        for _ in 0..200 {
            let mut worst: f64 = 0.0;
            for k in 0..self.stops.len() {
                let mut s = self.stops[k];
                let short = s.part - m.relative(&s.v, &s.w).dot(s.n);
                let push = (s.push + short * s.mass).max(0.0);
                let change = push - s.push;
                worst = worst.max(change.abs() / s.mass);
                s.push = push;
                m.give(&s.v, &s.w, s.n * change, &mut self.push);
                let rub = (s.rub - m.across(&s.v, &s.w, s.n) * s.mass)
                    .clamp_length_max(self.friction * s.push);
                m.give(&s.v, &s.w, rub - s.rub, &mut self.rub);
                s.rub = rub;
                self.stops[k] = s;
            }
            if worst < (0.1 * HAIR / dt).min(1e-4) {
                break;
            }
        }
        for s in &mut self.stops {
            let apart = (0..4).fold(DVec3::ZERO, |d, c| d + x[s.v[c] as usize] * s.w[c]);
            let lost = apart.cross(s.n * s.push + s.rub);
            if let Some(c) = m.untwist(&s.v, x, lost - s.lost) {
                self.couples.push((s.at, s.v, c));
            }
            s.lost = lost;
        }
        m.spread();
    }

    /// The points have moved by `v`·`dt`.
    pub fn moved(&mut self, v: &[DVec3], dt: f64) {
        self.patches.moved(v, dt);
    }
}

/// When a pair would meet in the step ahead, if it would, and what must stop it: nothing where
/// none of its points can be moved.
fn check(
    kind: Kind,
    ids: [u32; 4],
    touch: f64,
    x: &[DVec3],
    m: &Movers,
    dt: f64,
) -> Option<(f64, Option<Stop>)> {
    let at = ids.map(|i| x[i as usize]);
    let go = ids.map(|i| m.v[i as usize] * dt);
    let n = near(kind, &at);
    let tight = n.gap < FLOOR * touch;
    let floor = (FLOOR * touch).min(n.gap - HAIR.min(0.2 * n.gap));
    if clearance(kind, &at, &go, n.n) > floor {
        return None;
    }
    let (t, n) = meet(kind, &at, &go, floor)?;
    let mass = m.weigh(&ids, &n.w, n.n);
    let at = Place {
        who: (0, 0),
        watch: 0,
        kind,
    };
    let stop = Stop {
        at,
        v: ids,
        w: n.w,
        n: n.n,
        touch,
        mass,
        part: if tight { HAIR / dt } else { 0.0 },
        push: 0.0,
        rub: DVec3::ZERO,
        lost: DVec3::ZERO,
    };
    Some((t, (mass > 0.0).then_some(stop)))
}

/// Springs take this share of the stiffness the step could carry on their points alone; the
/// metal's own takes the rest.
const STIFF: f64 = 0.5;

/// The largest impulse a spring already giving `now` may give in all: over the step it does
/// push·(mean parting speed) of work, which its account must cover.
fn cover(s: &Press, now: f64, was: &[DVec3], m: &Movers) -> f64 {
    let u = 0.5
        * s.n
            .n
            .dot(relative(&s.v, &s.n.w, was) + m.relative(&s.v, &s.n.w))
        - 0.5 * now / s.mass;
    (s.mass * (-u + (u * u + 2.0 * s.bank / s.mass).sqrt())).max(0.0)
}
fn relative(at: &[u32; 4], w: &[f64; 4], v: &[DVec3]) -> DVec3 {
    (0..4).fold(DVec3::ZERO, |a, c| a + v[at[c] as usize] * w[c])
}
