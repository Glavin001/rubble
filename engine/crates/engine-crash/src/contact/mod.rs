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
mod block;
mod cell;
mod clear;
mod gap;
mod group;
mod hold;
mod hull;
mod lie;
mod patch;
mod press;
mod rough;
mod see;
pub mod shape;
mod solve;
mod tied;
mod wait;
mod watch;
mod ways;

use crate::clock::{Clock, Stage};
use crate::crew::{Crew, Split};
use crate::frame::Frames;
use crate::grip::Grip;
use crate::model::Model;
use crate::movers::Movers;
use block::{Block, Close};
use glam::DVec3;
use hold::Hold;
pub use press::Settled;
use press::{Name, Springs};
use rough::Rough;
use shape::{clearance, meet, near};
use solve::{Solver, Stop};
use watch::Watches;

/// Counts for reports.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tally {
    /// Pairs pressing, and stopped, over all steps.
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
    watches: Watches,
    /// Coulomb friction, by the point that has the most of a pair's four.
    pub rough: Rough,
    pub tally: Tally,
    /// Momentum given to each point by the last step (kg m/s).
    pub given: Vec<DVec3>,
    /// How many springs lean on each point, then on each frame, by weight.
    lean: Vec<f64>,
    /// What metal there is at each point to take a blow.
    holds: Vec<Hold>,
    springs: Springs,
    stops: Vec<Stop>,
    solver: Solver,
    /// What a round has pushed: free points and frames.
    pushed: Vec<u32>,
    /// Pairs that would meet and that no push can stop: when, and their two patches.
    stuck: Vec<(f64, u32, u32)>,
    /// Stops of the earlier parts of a split step.
    done: Vec<Stop>,
    /// All of a step's stops, by their blocks.
    order: Vec<(u32, u32)>,
    started: bool,
    /// What each block would have cross.
    finds: Vec<Finds>,
}

/// Pairs that would cross: those a push can stop, those none can, and when the first meets.
#[derive(Clone, Debug, Default)]
struct Finds {
    stops: Vec<Stop>,
    stuck: Vec<(f64, u32, u32)>,
    first: f64,
}

/// A speed that does not matter (m/s).
const FINE: f64 = 1e-6;
/// Turns of rubbing and pushing, as each shifts the other's answer. With one, what lies jammed on
/// the ground walks four times as fast as with three; with ten it lies still, but a crash's stops
/// cost three times as much.
const TURNS: usize = 3;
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
    pub fn new(m: &Model, frames: &Frames) -> Self {
        let n = frames.on.len();
        let watches = Watches::new(m, frames);
        Contact {
            springs: Springs::new(watches.blocks.len()),
            watches,
            rough: Rough::new(m, n),
            tally: Tally {
                thinnest: f64::MAX,
                ..Default::default()
            },
            given: vec![DVec3::ZERO; n],
            lean: vec![0.0; n + frames.all.len()],
            holds: Hold::all(m),
            stops: Vec::new(),
            stuck: Vec::new(),
            done: Vec::new(),
            order: Vec::new(),
            solver: Solver::default(),
            pushed: Vec::new(),
            started: false,
            finds: Vec::new(),
        }
    }

    /// Some frames have come apart and do not carry these points any more: what one of them carried
    /// can now meet itself.
    pub fn parted(&mut self, frames: &Frames, points: &[u32]) {
        self.watches.parted(frames, points);
        self.lean.resize(frames.on.len() + frames.all.len(), 0.0);
    }

    /// Lists of close pairs made, and measured, so far.
    pub fn renewed(&self) -> (u64, u64) {
        let all = self.watches.blocks.iter();
        all.fold((0, 0), |(l, m), b| (l + b.listed, m + b.measured))
    }

    /// Eights of close pairs that could touch in the step ahead, the pairs in them, and springs:
    /// how busy contact is.
    pub fn busy(&self) -> (usize, usize, usize) {
        let all = self.watches.blocks.iter().map(|b| b.live);
        let (cells, pairs) = all.fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        (cells, pairs, self.springs.len())
    }

    /// Change velocities so that moving the points at `x` by them for `dt` crosses nothing.
    /// Returns how much of the step is safe: 1, or less if it must be split there.
    pub fn stop(
        &mut self,
        x: &[DVec3],
        m: &mut Movers,
        dt: f64,
        clock: &mut Clock,
        crew: &Crew,
    ) -> f64 {
        self.done.append(&mut self.stops);
        self.solver.clear();
        self.stuck.clear();
        let blocks = self.watches.blocks.len();
        self.finds.resize_with(blocks, Finds::default);
        for round in 0..=ROUNDS {
            let finds = Split::new(&mut self.finds);
            let still = &*m;
            // Each block has a desk of its own.
            let say = |k: usize, b: &Block| look(&b.close, x, still, dt, unsafe { finds.at(k) });
            let floor = FLOOR as f32;
            if round == 0 {
                self.watches.look(x, still.v, dt, floor, crew, say);
            } else {
                // What moves as it did in the last round is not asked again.
                let who = &mut self.pushed;
                who.extend_from_slice(self.solver.touched());
                self.watches.again(who, x, still, dt, floor, crew, say);
            }
            let known = self.stops.len();
            let w = &self.watches;
            self.stuck.retain(|s| !w.is_anew(s.1) && !w.is_anew(s.2));
            let mut first = self.stuck.iter().fold(1.0f64, |t, s| t.min(s.0));
            for (k, f) in self.finds.iter_mut().enumerate() {
                first = first.min(f.first);
                f.stops.iter_mut().for_each(|s| s.block = k as u32);
                self.stops.extend_from_slice(&f.stops);
                self.stuck.extend_from_slice(&f.stuck);
            }
            clock.lap(Stage::Find);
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
            // In the order of their names, as the springs are.
            self.stops[known..].sort_unstable_by_key(|s| (s.grip.v, s.kind));
            self.solver.tie(&self.stops, m, crew);
            self.pushed.clear();
            for turn in 0..=TURNS {
                let rub = (turn < TURNS).then_some(&self.rough);
                let mut slid = self.solver.push(&mut self.stops, m, rub, FINE, crew);
                if let Some(rough) = rub {
                    // What presses on anything that a stop has pushed slides otherwise now.
                    let hit = |who: u32| self.solver.hit(who);
                    slid |= self.springs.rub(m, hit, rough, FINE, &mut self.pushed);
                }
                if !slid {
                    break;
                }
            }
            m.spread(x, dt, crew);
            clock.lap(Stage::Stop);
        }
        unreachable!()
    }

    /// The points have moved as when last looked, for all or part of a step.
    pub fn moved(&mut self) {
        self.watches.moved();
    }
}

/// Which of these pairs would cross in the step ahead.
fn look(all: &[Close], x: &[DVec3], m: &Movers, dt: f64, to: &mut Finds) {
    to.stops.clear();
    to.stuck.clear();
    to.first = 1.0;
    for &Close { name, touch, who } in all {
        let Some((t, stop)) = check(name, touch as f64, x, m, dt) else {
            continue;
        };
        to.first = to.first.min(t);
        match stop {
            Some(s) => to.stops.push(s),
            None => to.stuck.push((t, who.0, who.1)),
        }
    }
}

/// When a pair would meet in the step ahead, if it would, and what must stop it, if a push can.
fn check(
    (ids, kind): Name,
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
    let arc = (m.relative(&ids, &n.w) - m.parting(&grip)).length() * dt / 4.0;
    if arc > keep {
        return Some((0.5 * keep / arc, None));
    }
    // Along the straight ways they go in a step two things can close at another speed than they
    // do at this moment: each may be turning, and they may be out of line. A push may only stop
    // what they do at this moment; to ask for more would throw them back, and a splinter caught
    // between two walls would gain speed off each. Where that is not enough, or would push
    // nothing, a shorter way is.
    let felt = m.parting(&grip).dot(n.n);
    let bend = m.relative(&ids, &n.w).dot(n.n) - felt;
    let part = part - bend.max(0.0);
    if felt > part.min(0.0) - FINE || m.weigh(&grip, n.n) == 0.0 {
        return Some((t, None));
    }
    let stop = Stop {
        kind,
        grip,
        n: n.n,
        block: 0,
        touch,
        part,
        push: 0.0,
        rub: DVec3::ZERO,
    };
    Some((t, Some(stop)))
}
