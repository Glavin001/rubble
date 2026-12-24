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
mod group;
mod hold;
mod hull;
mod patch;
mod press;
pub mod shape;
mod solve;
mod wait;
mod watch;

use crate::clock::{Clock, Stage};
use crate::crew::Crew;
use crate::frame::Frames;
use crate::grip::Grip;
use crate::model::Model;
use crate::movers::Movers;
use crate::simd::Grid;
use glam::DVec3;
use hold::Hold;
pub use press::Settled;
use press::{Press, Springs};
use shape::{clearance, meet, near, Kind, Near};
use solve::{Solver, Stop};
use watch::Watches;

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
    watches: Watches,
    /// Coulomb friction of metal on metal.
    pub friction: f64,
    pub tally: Tally,
    /// Momentum given to each point this step: by pushing, and by rubbing (kg m/s).
    pub push: Vec<DVec3>,
    pub rub: Vec<DVec3>,
    /// How many springs lean on each point, then on each frame, by weight.
    lean: Vec<f64>,
    /// What metal there is at each point to take a blow.
    holds: Vec<Hold>,
    springs: Springs,
    /// The pairs that press now.
    pressing: Vec<Press>,
    stops: Vec<Stop>,
    solver: Solver,
    /// Pairs that would meet and that no push can stop: when, and their two patches.
    stuck: Vec<(f64, u32, u32)>,
    /// Stops of the earlier parts of a split step.
    done: Vec<Stop>,
    started: bool,
    /// What each piece of a check finds, and the works each piece of the books counts.
    finds: Vec<Finds>,
    works: Vec<Vec<[f64; 2]>>,
    grips: Vec<Vec<(Near, Option<Grip>)>>,
}

/// Pairs that would cross: those a push can stop, those none can, and when the first meets.
#[derive(Clone, Debug, Default)]
struct Finds {
    stops: Vec<Stop>,
    stuck: Vec<(f64, u32, u32)>,
    first: f64,
}

/// Cells and springs that one core takes at a time.
const CELLS: usize = 6;
const SPRINGS: usize = 24;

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
    pub fn new(m: &Model, frames: &Frames) -> Self {
        let n = frames.on.len();
        Contact {
            watches: Watches::new(&m.tris, frames),
            friction: 0.3,
            tally: Tally {
                thinnest: f64::MAX,
                ..Default::default()
            },
            push: vec![DVec3::ZERO; n],
            rub: vec![DVec3::ZERO; n],
            lean: vec![0.0; n + frames.all.len()],
            holds: Hold::all(m),
            springs: Springs::default(),
            pressing: Vec::new(),
            stops: Vec::new(),
            stuck: Vec::new(),
            done: Vec::new(),
            solver: Solver::default(),
            started: false,
            finds: Vec::new(),
            works: Vec::new(),
            grips: Vec::new(),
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

    /// Eights of close pairs that could touch in the step ahead, the pairs in them, and springs:
    /// how busy contact is.
    pub fn busy(&self) -> (usize, usize, usize) {
        let w = &self.watches;
        let pairs = w.live.iter().map(|&k| w.cells[k as usize].n as usize).sum();
        (w.live.len(), pairs, self.springs.all.len())
    }

    /// Find what could touch while points at `x` move by `v`·`dt`; `stop` needs this first.
    pub fn look(
        &mut self,
        x: &[DVec3],
        grid: &[Grid],
        v: &[DVec3],
        dt: f64,
        clock: &mut Clock,
        crew: &Crew,
    ) {
        self.watches.look(x, grid, v, dt, crew);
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
        crew: &Crew,
    ) -> f64 {
        self.done.append(&mut self.stops);
        self.solver.clear();
        self.stuck.clear();
        for round in 0..=ROUNDS {
            if round > 0 {
                self.watches
                    .again(self.solver.touched(), x, grid, m, dt, crew);
                clock.lap(Stage::Find);
            }
            let known = self.stops.len();
            // What moves as it did in the last round is not asked again.
            let anew = &self.watches.anew;
            self.stuck
                .retain(|s| !anew[s.1 as usize] && !anew[s.2 as usize]);
            let mut first = self.stuck.iter().fold(1.0f64, |t, s| t.min(s.0));
            let (watches, still) = (&self.watches, &*m);
            let pieces = watches.live.len().div_ceil(CELLS);
            crew.desks(&mut self.finds, pieces, |k, to| {
                to.stops.clear();
                to.stuck.clear();
                to.first = 1.0;
                let live = &watches.live[k * CELLS..];
                for &k in &live[..live.len().min(CELLS)] {
                    let (a, b) = watches.who(k);
                    if anew[a as usize] || anew[b as usize] {
                        look(watches, k, x, still, dt, to);
                    }
                }
            });
            for f in &self.finds[..pieces] {
                first = first.min(f.first);
                self.stops.extend_from_slice(&f.stops);
                self.stuck.extend_from_slice(&f.stuck);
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
            // In the order of their names, as the springs are.
            self.stops[known..].sort_unstable_by_key(|s| (s.grip.v, s.kind));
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

/// Which pairs of cell `k` would cross in the step ahead.
fn look(w: &Watches, k: u32, x: &[DVec3], m: &Movers, dt: f64, to: &mut Finds) {
    let c = &w.cells[k as usize];
    let ahead = w.ahead(k) as f64;
    for l in 0..c.n as usize {
        let touch = c.touch.0[l] as f64;
        if c.gap.0[l] as f64 > ahead + FLOOR * touch {
            continue;
        }
        let ids = c.v.map(|v| v[l]);
        if let Some((t, stop)) = check(c.kind, ids, touch, x, m, dt) {
            to.first = to.first.min(t);
            match stop {
                Some(s) => to.stops.push(s),
                None => {
                    let (a, b) = w.who(k);
                    to.stuck.push((t, a, b));
                }
            }
        }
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
    let stop = Stop {
        kind,
        grip,
        n: n.n,
        touch,
        part,
        push: 0.0,
        rub: DVec3::ZERO,
    };
    Some((t, Some(stop)))
}
