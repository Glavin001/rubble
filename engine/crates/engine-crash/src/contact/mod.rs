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

mod audit;
mod gap;
mod hull;
mod patch;
pub mod shape;
mod solve;
mod watch;

use crate::clock::{Clock, Stage};
use crate::frame::Frames;
use crate::grip::Grip;
use crate::model::Tri;
use crate::movers::Movers;
use crate::simd::Grid;
use glam::DVec3;
use shape::{clearance, meet, near, Kind, Near};
use solve::{Groups, Place, Solver, Stop};
use watch::{Spring, Watch, Watches};

/// A spring: its pair, its place in the watch, and its points.
type Book = (Place, u32, [u32; 4]);

/// A pair pressing within its thickness this step.
#[derive(Clone, Copy, Debug)]
struct Press {
    at: Place,
    /// Its spring's place in the watch.
    spring: u32,
    grip: Grip,
    n: Near,
    /// What it weighs along its push (kg), and what its spring held as the step began (J).
    mass: f64,
    bank: f64,
    /// Its impulse (kg m/s).
    push: f64,
    /// The impulse it rubs with.
    rub: DVec3,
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

/// A step's books (J): what the springs hold now, and what pushing and rubbing did to the motion.
#[derive(Clone, Copy, Debug, Default)]
pub struct Settled {
    pub held: f64,
    pub pushed: f64,
    pub rubbed: f64,
}

pub struct Contact {
    watches: Watches,
    /// Coulomb friction of metal on metal.
    pub friction: f64,
    pub tally: Tally,
    /// Momentum given to each point this step: by pushing, and by rubbing (kg m/s).
    pub push: Vec<DVec3>,
    pub rub: Vec<DVec3>,
    /// How many springs lean on each point, then on each frame, by weight.
    lean: Vec<f64>,
    /// The springs of pairs closer than touching now: their points, kind, watch and place there.
    near: Vec<([u32; 4], Kind, u32, u32)>,
    /// The pairs that press now.
    pressing: Vec<Press>,
    stops: Vec<Stop>,
    solver: Solver,
    /// Pairs that would meet and that no push can stop: when, and their two patches.
    stuck: Vec<(f64, u32, u32)>,
    /// Stops of the earlier parts of a split step.
    done: Vec<Stop>,
    /// The springs the last step worked: where they are, and their points.
    books: Vec<Book>,
    groups: Groups,
    started: bool,
}

/// A speed that does not matter (m/s).
const FINE: f64 = 1e-6;
/// Rounds of stopping before the step is split.
const ROUNDS: u32 = 12;
/// The gap kept, as a share of touching.
const FLOOR: f64 = 0.1;
/// A pair may end a step closer than that, or than it began if it was closer already, by this
/// share: surfaces that slide and turn come closer along a curve, which stopping them along a
/// line does not see.
const DIP: f64 = 0.1;
/// What stops a pair closer than the gap kept also opens it by this share of what it lacks, so
/// dips cannot add up.
const OPEN: f64 = 0.1;

impl Contact {
    pub fn new(tris: &[Tri], frames: &Frames) -> Self {
        let n = frames.on.len();
        Contact {
            watches: Watches::new(tris, frames),
            friction: 0.3,
            tally: Tally {
                thinnest: f64::MAX,
                ..Default::default()
            },
            push: vec![DVec3::ZERO; n],
            rub: vec![DVec3::ZERO; n],
            lean: vec![0.0; n + frames.all.len()],
            near: Vec::new(),
            pressing: Vec::new(),
            stops: Vec::new(),
            stuck: Vec::new(),
            done: Vec::new(),
            solver: Solver::default(),
            books: Vec::new(),
            groups: Groups::default(),
            started: false,
        }
    }

    /// Some frames have come apart: what one of them carried can now meet itself.
    pub fn parted(&mut self, frames: &Frames) {
        self.watches.parted(frames);
        self.lean.resize(frames.on.len() + frames.all.len(), 0.0);
    }

    /// Lists of close pairs made, and measured, so far.
    pub fn renewed(&self) -> (u64, u64) {
        (self.watches.listed, self.watches.measured)
    }

    /// Push apart what is closer than its thickness, changing the velocities, which were `was`
    /// a step ago.
    pub fn press(
        &mut self,
        x: &[DVec3],
        grid: &[Grid],
        was: &[DVec3],
        m: &mut Movers,
        dt: f64,
        clock: &mut Clock,
    ) {
        self.push.fill(DVec3::ZERO);
        self.rub.fill(DVec3::ZERO);
        self.lean.fill(0.0);
        self.watches.arrive(x, grid, m.v, dt);
        clock.lap(Stage::Find);
        self.gather(x);
        // How much leans on each point.
        self.pressing.clear();
        for &(v, kind, i, k) in &self.near {
            let w = &mut self.watches.all[i as usize];
            let p = &mut w.springs[k as usize];
            let n = near(kind, &v.map(|i| x[i as usize]));
            self.tally.thinnest = self.tally.thinnest.min(n.gap / p.touch);
            assert!(
                self.started || n.gap > 1e-7,
                "surfaces touch as the run starts, so neither has a side: points {v:?} at {:?}",
                x[v[0] as usize]
            );
            let idle = n.gap >= p.slack && p.bank <= 0.0;
            let held = |c: usize| n.w[c] == 0.0 || !m.frames.movable(v[c], m.inv);
            if idle || (0..4).all(held) {
                (p.slack, p.k, p.bank) = (p.touch.min(n.gap), 0.0, 0.0);
                continue;
            }
            (0..4).for_each(|c| self.lean[m.frames.owner(v[c]) as usize] += n.w[c].abs());
            self.pressing.push(Press {
                at: Place {
                    who: (w.a, w.b),
                    watch: i,
                    kind,
                },
                spring: k,
                grip: Grip::new(v, n.w, x, m),
                n,
                mass: 0.0,
                bank: 0.0,
                push: 0.0,
                rub: DVec3::ZERO,
            });
        }
        self.started = true;
        for s in &mut self.pressing {
            let p = &mut self.watches.all[s.at.watch as usize].springs[s.spring as usize];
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
            s.mass = s.grip.weigh(m, s.n.n);
            s.push = (p.k * pen * dt).min(cover(s, 0.0, was, m));
        }
        self.tally.pressing += self.pressing.len() as u64;
        for s in &self.pressing {
            s.grip.give(m, s.n.n * s.push, &mut self.push);
        }
        // Springs that share points move each other: hold every one to its account.
        for _ in 0..4 {
            for s in &mut self.pressing {
                let less = cover(s, s.push, was, m).min(s.push);
                if less < s.push {
                    s.grip.give(m, s.n.n * (less - s.push), &mut self.push);
                    s.push = less;
                }
            }
        }
        for s in &mut self.pressing {
            if s.push <= 0.0 {
                continue;
            }
            let slide = s.grip.across(m, s.n.n);
            let mass = s.grip.weigh(m, slide.normalize_or_zero());
            s.rub = (slide * -mass).clamp_length_max(self.friction * s.push);
            s.grip.give(m, s.rub, &mut self.rub);
        }
        m.spread();
        clock.lap(Stage::Press);
    }

    /// List the springs of all pairs closer than touching, or that still hold energy. In an order
    /// that is the pairs' own, so that how they were found makes no difference to the last bit.
    fn gather(&mut self, x: &[DVec3]) {
        self.near.clear();
        for &i in &self.watches.live {
            let w = &mut self.watches.all[i as usize];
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
            w.springs.retain(|p| {
                p.bank > 0.0 || near(p.kind, &p.v.map(|i| x[i as usize])).gap < p.touch
            });
            let each = w.springs.iter().enumerate();
            self.near
                .extend(each.map(|(k, p)| (p.v, p.kind, i, k as u32)));
        }
        self.near.sort_unstable();
    }

    /// Book each spring's work now that the step's velocities are final; what a stop took from
    /// the motion goes into its spring too.
    pub fn settle(&mut self, was: &[DVec3], v: &[DVec3], inv: &[f64], frames: &Frames) -> Settled {
        self.done.append(&mut self.stops);
        self.books.clear();
        let mut sum = Settled::default();
        for s in &self.pressing {
            let work = s.grip.work(s.n.n * s.push, was, v, frames);
            sum.pushed += work;
            sum.rubbed += s.grip.work(s.rub, was, v, frames);
            if let Some(w) = self.watches.watch(s.at.who, s.at.watch) {
                let p = &mut w.springs[s.spring as usize];
                p.bank -= work;
                p.booked = true;
                self.books.push((s.at, s.spring, s.grip.v));
            }
        }
        for s in &self.done {
            let g = &s.grip;
            let work = g.work(s.n * s.push, was, v, frames);
            sum.pushed += work;
            sum.rubbed += g.work(s.rub, was, v, frames);
            let Some(w) = self.watches.watch(s.at.who, s.at.watch) else {
                continue;
            };
            let same = |p: &Spring| p.v == g.v && p.kind == s.at.kind;
            let at = w.springs.iter().position(same).unwrap_or_else(|| {
                w.springs
                    .push(Spring::new(s.at.kind, g.v, s.touch, s.touch));
                w.springs.len() - 1
            });
            let p = &mut w.springs[at];
            p.bank -= work;
            // A pair may have pressed and been stopped, or stopped more than once.
            if !std::mem::replace(&mut p.booked, true) {
                self.books.push((s.at, at as u32, g.v));
            }
        }
        self.done.clear();
        self.square(inv, frames);
        for &k in &self.watches.live {
            for p in &mut self.watches.all[k as usize].springs {
                (p.bank, p.booked) = (p.bank.max(0.0), false);
                sum.held += p.bank;
            }
        }
        sum
    }

    /// Pairs that lean on each other push through each other, so one can end a step having given
    /// more than it held while another holds the difference. Each debt is paid by the pairs it
    /// is joined to, in proportion to what they hold.
    fn square(&mut self, inv: &[f64], frames: &Frames) {
        let watches = &mut self.watches.all;
        let bank = |w: &[Watch], b: &Book| w[b.0.watch as usize].springs[b.1 as usize].bank;
        if self.books.iter().all(|b| bank(watches, b) >= 0.0) {
            return;
        }
        // Which group each point, or the frame that carries it, is in: those of one pair are in one.
        let g = &mut self.groups;
        let mine = |v: &[u32; 4]| {
            let v = v.map(|i| frames.movable(i, inv).then(|| frames.owner(i)));
            v.into_iter().flatten()
        };
        for (_, _, v) in &self.books {
            let mut all = mine(v);
            let Some(first) = all.next() else { continue };
            g.enter(first);
            for i in all {
                g.enter(i);
                g.join(first, i);
            }
        }
        // What each group holds and owes.
        for b in &self.books {
            let (Some(i), e) = (mine(&b.2).next(), bank(watches, b)) else {
                continue;
            };
            let sum = g.sum(i);
            sum.0 += e.max(0.0);
            sum.1 -= e.min(0.0);
        }
        for b in &self.books {
            let Some(i) = mine(&b.2).next() else { continue };
            let (held, owed) = *g.sum(i);
            let e = &mut watches[b.0.watch as usize].springs[b.1 as usize].bank;
            *e = if *e < 0.0 {
                // Whatever the group cannot cover stays owed.
                -(owed - held).max(0.0) * -*e / owed
            } else {
                *e * (1.0 - (owed / held.max(1e-300)).min(1.0))
            };
        }
        g.clear();
    }

    /// Pairs of patches near each other, pairs of shapes watched in them, and springs: how busy
    /// contact is.
    pub fn busy(&self) -> (usize, usize, usize) {
        let live = self.watches.live.iter();
        let watches = live.map(|&i| &self.watches.all[i as usize]);
        watches.fold((0, 0, 0), |(a, b, c), w| {
            let pairs = w.cells.iter().map(|c| c.n as usize).sum::<usize>();
            (a + 1, b + pairs, c + w.springs.len())
        })
    }

    /// What presses now: the four points of each pair, its gap as a share of touching, and its
    /// push (N) over a step of `dt`.
    pub fn pressed(&self, dt: f64) -> Vec<([u32; 4], f64, f64)> {
        let one = |p: &Press| {
            let w = &self.watches.all[p.at.watch as usize];
            let touch = w
                .springs
                .iter()
                .find(|s| s.v == p.grip.v)
                .map_or(1.0, |s| s.touch);
            (p.grip.v, p.n.gap / touch, p.push / dt)
        };
        self.pressing.iter().map(one).collect()
    }

    /// Find what could touch while points at `x` move by `v`·`dt`; `stop` needs this first.
    pub fn look(&mut self, x: &[DVec3], grid: &[Grid], v: &[DVec3], dt: f64, clock: &mut Clock) {
        self.watches.look(x, grid, v, dt);
        clock.lap(Stage::Find);
    }

    /// Change velocities so that moving by them for `dt` crosses nothing. Returns how much of
    /// the step is safe: 1, or less if it must be split there.
    pub fn stop(
        &mut self,
        x: &[DVec3],
        grid: &[Grid],
        m: &mut Movers,
        dt: f64,
        clock: &mut Clock,
    ) -> f64 {
        self.done.append(&mut self.stops);
        self.solver.clear();
        self.stuck.clear();
        for round in 0..=ROUNDS {
            if round > 0 {
                self.watches.again(self.solver.touched(), x, grid, m, dt);
                clock.lap(Stage::Find);
            }
            let known = self.stops.len();
            // What moves as it did in the last round is not asked again.
            let anew = &self.watches.anew;
            self.stuck
                .retain(|s| !anew[s.1 as usize] && !anew[s.2 as usize]);
            let mut first = self.stuck.iter().fold(1.0f64, |t, s| t.min(s.0));
            for &i in &self.watches.live {
                let w = &self.watches.all[i as usize];
                if !self.watches.anew[w.a as usize] && !self.watches.anew[w.b as usize] {
                    continue;
                }
                for c in &w.cells {
                    for l in 0..c.n as usize {
                        let touch = c.touch.0[l] as f64;
                        if c.gap.0[l] as f64 > w.closing + FLOOR * touch {
                            continue;
                        }
                        let ids = c.v.map(|v| v[l]);
                        if let Some((t, stop)) = check(c.kind, ids, touch, x, m, dt) {
                            first = first.min(t);
                            let Some(s) = stop else {
                                self.stuck.push((t, w.a, w.b));
                                continue;
                            };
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
            clock.lap(Stage::Check);
            if self.stops.len() == known && first == 1.0 {
                self.tally.rounds += round as u64;
                self.tally.most_rounds = self.tally.most_rounds.max(round);
                return 1.0;
            }
            // Nothing left to push, or too much.
            if round == ROUNDS || self.stops.len() == known {
                self.tally.splits += 1;
                return first;
            }
            self.tally.stopped += (self.stops.len() - known) as u64;
            // In the pairs' own order, as in `gather`.
            self.stops[known..].sort_unstable_by_key(|s| (s.grip.v, s.at.kind));
            let (push, rub) = (&mut self.push, &mut self.rub);
            self.solver
                .solve(&mut self.stops, m, self.friction, FINE, push, rub);
            m.spread();
            clock.lap(Stage::Stop);
        }
        unreachable!()
    }

    /// The points have moved by `v`·`dt`, for all or part of a step.
    pub fn moved(&mut self, dt: f64) {
        self.watches.moved(dt);
    }
}

/// When a pair would meet in the step ahead, if it would, and what must stop it, if a push can.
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
    let keep = FLOOR * touch;
    let floor = (1.0 - DIP) * keep.min(n.gap);
    if clearance(kind, &at, &go, n.n) > floor {
        return None;
    }
    let part = OPEN * (keep - n.gap).max(0.0) / dt;
    let (t, n) = meet(kind, &at, &go, floor)?;
    let grip = Grip::new(ids, n.w, x, m);
    // Turning, they go along arcs, and the straight way of a whole step cuts across: a ring's
    // corner through the post it spins round. If it does by more than the gap they keep, only a
    // shorter way tells whether they meet.
    let arc = (m.relative(&ids, &n.w) - grip.parting(m)).length() * dt / 4.0;
    if arc > keep {
        return Some((0.5 * keep / arc, None));
    }
    // Along the straight ways they go in a step two things can close at another speed than they
    // do at this moment: each may be turning, and they may be out of line. A push may only stop
    // what they do at this moment; to ask for more would throw them back, and a splinter caught
    // between two walls would gain speed off each. Where that is not enough a shorter way is.
    let felt = grip.parting(m).dot(n.n);
    if felt > -FINE || grip.weigh(m, n.n) == 0.0 {
        return Some((t, None));
    }
    let bend = m.relative(&ids, &n.w).dot(n.n) - felt;
    let part = part - bend.max(0.0);
    let at = Place {
        who: (0, 0),
        watch: 0,
        kind,
    };
    let stop = Stop {
        at,
        grip,
        n: n.n,
        touch,
        part,
        push: 0.0,
        rub: DVec3::ZERO,
    };
    Some((t, Some(stop)))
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
            .dot(relative(&s.grip.v, &s.n.w, was) + s.grip.parting(m))
        - 0.5 * now / s.mass;
    (s.mass * (-u + (u * u + 2.0 * s.bank / s.mass).sqrt())).max(0.0)
}
fn relative(at: &[u32; 4], w: &[f64; 4], v: &[DVec3]) -> DVec3 {
    (0..4).fold(DVec3::ZERO, |a, c| a + v[at[c] as usize] * w[c])
}
