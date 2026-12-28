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
pub mod rip;
mod rough;
mod see;
pub mod shape;
mod slide;
mod solve;
mod spare;
mod tied;
mod wait;
mod watch;
mod ways;

use crate::clock::{Clock, Stage};
use crate::crew::{Crew, Split};
use crate::frame::{Frames, FREE};
use crate::grip::Grip;
use crate::model::Model;
use crate::movers::Movers;
use crate::pane::{face, Face, Lost};
use block::{Block, Close};
use glam::DVec3;
use hold::Hold;
pub use press::Settled;
use press::{Name, Springs};
use rough::Rough;
use shape::{clearance, meet, near};
use solve::{Solver, Stop};
use std::collections::BTreeSet;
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
    once: Once,
    /// Pairs that this may make meet: their blocks, names and gauges.
    threats: Vec<(u32, Name, f64)>,
    /// Pairs that would meet and that no push can stop.
    stuck: Vec<Stuck>,
    /// What this step was looked for already, and the free points and frames whose way since is
    /// known to be clear for a part of it only.
    looked: bool,
    /// How often to look again within one try.
    rounds: u32,
    behind: Vec<u32>,
    /// Stops of the earlier parts of a split step.
    done: Vec<Stop>,
    /// All of a step's stops, by their blocks.
    order: Vec<(u32, u32)>,
    started: bool,
    /// What each block would have cross.
    finds: Vec<Finds>,
    /// The panes that fell to dice, and the points that are left of them, in order.
    gone: BTreeSet<Face>,
    dice: Vec<u32>,
}

/// Tells what is in a list for the first time.
#[derive(Clone, Debug, Default)]
struct Once {
    seen: Vec<u32>,
    lists: u32,
}

impl Once {
    /// Drop from a list of numbers below `n` those that were in it before.
    fn keep(&mut self, all: &mut Vec<u32>, n: usize) {
        self.lists = self.lists.wrapping_add(1);
        if self.lists == 0 || self.seen.len() < n {
            self.lists = 1;
            self.seen.clear();
            self.seen.resize(n, 0);
        }
        all.retain(|&i| std::mem::replace(&mut self.seen[i as usize], self.lists) != self.lists);
    }
}

/// Pairs that would cross: those a push can stop, those none can, and when the first meets.
#[derive(Clone, Debug, Default)]
struct Finds {
    stops: Vec<Stop>,
    stuck: Vec<Stuck>,
    first: f64,
}

/// A pair that no push can stop: when it meets, as a share of the way ahead, its two patches and
/// its points.
#[derive(Clone, Copy, Debug)]
struct Stuck {
    at: f64,
    patches: (u32, u32),
    points: [u32; 4],
}

/// A speed that does not matter (m/s).
const FINE: f64 = 1e-6;
/// Turns of rubbing and pushing, as each shifts the other's answer. With one, what lies jammed on
/// the ground walks four times as fast as with three; with ten it lies still, but a crash's stops
/// cost three times as much.
const TURNS: usize = 3;
/// Rounds of stopping before the step is split, and how often one asks the springs at most.
const ROUNDS: u32 = 12;
const LOOKS: usize = 100;
/// The gap kept, as a share of touching.
const FLOOR: f64 = 0.1;
/// A pair may end a step closer than that, or than it began if it was closer already, by this
/// share: surfaces that slide and turn come closer along a curve, which stopping them along a
/// line does not see.
const DIP: f64 = 0.1;
/// What stops a pair closer than the gap kept also opens it by this share of what it lacks, so
/// dips cannot add up. That takes work where something squeezes it, so one that owes some is only
/// stopped until it has paid. Its dips do add up, a tenth at a time: one came to 1e-12 m, and no
/// step was short enough to part what was there. So below this share of the gap kept nothing dips
/// any more, but for a hair (m/s). (To open what had come there made 400 W in a wreck that lay
/// still: it dipped, was opened against all that squeezed it, and dipped again.) Only at half
/// that is it opened whatever it owes.
const OPEN: f64 = 0.1;
const LAST: f64 = 0.5;
const HAIR: f64 = 10.0 * FINE;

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
            looked: false,
            rounds: ROUNDS,
            behind: Vec::new(),
            done: Vec::new(),
            order: Vec::new(),
            solver: Solver::default(),
            pushed: Vec::new(),
            once: Once::default(),
            threats: Vec::new(),
            started: false,
            finds: Vec::new(),
            gone: BTreeSet::new(),
            dice: Vec::new(),
        }
    }

    /// Some frames have come apart and do not carry these points any more: what one of them carried
    /// can now meet itself.
    pub fn parted(&mut self, frames: &Frames, points: &[u32]) {
        self.watches.parted(frames, points);
        self.lean.resize(frames.on.len() + frames.all.len(), 0.0);
    }

    /// Panes fell to dice.
    pub fn shatter(&mut self, lost: Lost) {
        self.watches.lose(&lost);
        self.springs.lose(&lost);
        self.dice.extend(&lost.points);
        self.dice.sort_unstable();
        self.gone.extend(lost.faces);
    }

    /// Those of these triangles that anything can touch: all but the stand-ins that sleep and the
    /// panes that broke. What is left of those are points, each given as a triangle of three times
    /// the same.
    pub fn awake(&self, tris: &[[u32; 3]]) -> Vec<[u32; 3]> {
        let whole = |t: &&[u32; 3]| !self.gone.contains(&face(**t)) && !self.watches.sleeps(t);
        let dice = self.dice.iter().map(|&i| [i; 3]);
        tris.iter().filter(whole).copied().chain(dice).collect()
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

    /// The frames in pairs that no push could stop.
    pub fn caught(&self, frames: &Frames) -> Vec<u32> {
        let points = self.stuck.iter().flat_map(|s| s.points);
        let on = points.map(|i| frames.on[i as usize]);
        let mut all: Vec<u32> = on.filter(|&f| f != FREE).collect();
        all.sort_unstable();
        all.dedup();
        all
    }

    /// Change velocities so that moving the points at `x` by them for `dt` crosses nothing, where
    /// so much of the step is `left`. Returns how much of that is safe: 1, or less if the way must
    /// be shorter.
    pub fn stop(
        &mut self,
        x: &[DVec3],
        m: &mut Movers,
        [dt, left]: [f64; 2],
        clock: &mut Clock,
        crew: &Crew,
    ) -> f64 {
        self.done.append(&mut self.stops);
        self.solver.clear();
        self.stuck.clear();
        let blocks = self.watches.blocks.len();
        self.finds.resize_with(blocks, Finds::default);
        for round in 0..=self.rounds {
            let finds = Split::new(&mut self.finds);
            let still = &*m;
            // Each block has a desk of its own.
            let say = |k: usize, b: &Block| look(&b.close, x, still, dt, unsafe { finds.at(k) });
            let floor = FLOOR as f32;
            if round == 0 && !self.looked {
                self.watches.look(x, still.v, dt, floor, crew, say);
                self.looked = true;
            } else if round == 0 {
                // All else goes on along a way that was seen to be clear to its end.
                let who = &self.behind;
                self.watches.go_on(who, x, still, dt, floor, crew, say);
            } else {
                // What moves as it did in the last round is not asked again.
                let who = &mut self.pushed;
                self.once.keep(who, self.lean.len());
                self.watches.again(who, x, still, dt, floor, crew, say);
                self.behind.extend_from_slice(who);
            }
            let known = self.stops.len();
            let w = &self.watches;
            let anew = |s: &Stuck| w.is_anew(s.patches.0) || w.is_anew(s.patches.1);
            self.stuck.retain(|s| !anew(s));
            let mut first = self.stuck.iter().fold(1.0f64, |t, s| t.min(s.at));
            for (k, f) in self.finds.iter_mut().enumerate() {
                first = first.min(f.first);
                for s in &mut f.stops {
                    s.block = k as u32;
                    self.springs.afford(s);
                }
                self.stops.extend_from_slice(&f.stops);
                self.stuck.extend_from_slice(&f.stuck);
            }
            clock.lap(Stage::Find);
            if self.stops.len() == known && first == 1.0 {
                self.tally.rounds += round as u64;
                self.tally.most_rounds = self.tally.most_rounds.max(round);
                self.fall_behind(dt < left, m.frames);
                return 1.0;
            }
            // Nothing left to push, or too much.
            if round == self.rounds || self.stops.len() == known {
                self.tally.splits += 1;
                self.fall_behind(dt < left, m.frames);
                let unmet = self.stops[known..].iter().flat_map(|s| s.grip.v);
                self.behind.extend(unmet.map(|i| m.frames.owner(i)));
                return first;
            }
            self.settle_on(x, m, dt, known, crew);
            m.spread(x, dt, crew);
            clock.lap(Stage::Stop);
        }
        unreachable!()
    }

    /// All was looked at for as far as it goes now. If that is but `part` of what is left of the
    /// step, whatever has changed its way since a longer look is seen no further; and what no push
    /// could stop will go another.
    fn fall_behind(&mut self, part: bool, frames: &Frames) {
        if !part {
            self.behind.clear();
        }
        let caught = self.stuck.iter().flat_map(|s| s.points);
        self.behind.extend(caught.map(|i| frames.owner(i)));
    }

    /// Find the pushes and the rubbing of all stops, those from number `known` on new, and of all
    /// that those pushes would make meet in turn.
    ///
    /// Springs tell at once whether their pair is one of those: nearly all are, and looking
    /// everywhere again for the few that come with each round took a third of a crash. They are
    /// asked only after rubbing, which holds a good deal by itself: a pair that is stopped may
    /// not close at all from then on, and stopping some that did not need it takes half as much
    /// again out of a crash as what smaller steps come to.
    fn settle_on(&mut self, x: &[DVec3], m: &mut Movers, dt: f64, mut known: usize, crew: &Crew) {
        self.pushed.clear();
        let mut turns = 0;
        for _ in 0..LOOKS {
            if known < self.stops.len() {
                self.tally.stopped += (self.stops.len() - known) as u64;
                // In the order of their names, as the springs are.
                self.stops[known..].sort_unstable_by_key(|s| (s.grip.v, s.kind));
                self.solver.tie(&self.stops, m, crew);
                self.springs.find(|who| self.solver.hit(who), crew);
                known = self.stops.len();
                turns = 0;
            }
            // What presses on anything that a stop has pushed slides otherwise now.
            let slid = self.push(m, true, crew) | self.springs.rub(m, &mut self.pushed);
            if slid {
                self.push(m, false, crew);
            }
            turns += 1;
            self.springs.threatened(m, dt, &mut self.threats, crew);
            if !self.threats.is_empty() {
                let points = self.threats.iter().flat_map(|t| t.1 .0);
                m.tell(points, x, dt);
            }
            for (block, name, touch) in self.threats.drain(..) {
                if let Some((_, Some(s))) = check(name, touch, x, m, dt) {
                    let mut s = Stop { block, ..s };
                    self.springs.afford(&mut s);
                    self.stops.push(s);
                }
            }
            if known == self.stops.len() && (turns == TURNS || !slid) {
                break;
            }
        }
    }

    /// Push with every stop, and rub them if so asked; whether any slid.
    fn push(&mut self, m: &mut Movers, rub: bool, crew: &Crew) -> bool {
        let (known, rough) = (self.pushed.len(), rub.then_some(&self.rough));
        let to = &mut self.pushed;
        let slid = self.solver.push(&mut self.stops, m, rough, FINE, to, crew);
        self.springs.stir(&self.pushed[known..], self.lean.len());
        slid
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
            None => to.stuck.push(Stuck {
                at: t,
                patches: who,
                points: name.0,
            }),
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
    let comes_to = clearance(kind, &at, &go, n.n);
    // No one plane may stay between long edges that turn, and yet they do not meet.
    let meets = match comes_to > floor {
        true => None,
        false => meet(kind, &at, &go, floor),
    };
    // What dips but a little is stopped if a push can do that, and needs no shorter way if not.
    let little = meets.is_none();
    let least = n.gap - HAIR * dt;
    let dips = || comes_to < least && near(kind, &[0, 1, 2, 3].map(|c| at[c] + go[c])).gap < least;
    if little && !(n.gap < LAST * keep && dips()) {
        return None;
    }
    let [part, owing] = [keep, 0.5 * LAST * keep].map(|to| OPEN * (to - n.gap).max(0.0) / dt);
    let (t, n) = meets.unwrap_or((1.0, n));
    let grip = Grip::new(ids, n.w, x, m);
    // Turning, they go along arcs, and the straight way of a whole step cuts across: a ring's
    // corner through the post it spins round. If it does by more than the gap they keep, only a
    // shorter way tells whether they meet.
    let arc = (m.relative(&ids, &n.w) - m.parting(&grip)).length() * dt / 4.0;
    if arc > keep && !little {
        return Some((0.5 * keep / arc, None));
    }
    // Along the straight ways they go in a step two things can close at another speed than they
    // do at this moment: each may be turning, and they may be out of line. A push may only stop
    // what they do at this moment; to ask for more would throw them back, and a splinter caught
    // between two walls would gain speed off each. Where that is not enough, or would push
    // nothing, a shorter way is.
    let felt = m.parting(&grip).dot(n.n);
    let bend = m.relative(&ids, &n.w).dot(n.n) - felt;
    let [part, owing] = [part, owing].map(|p| p - bend.max(0.0));
    if felt > part.min(0.0) - FINE || m.weigh(&grip, n.n) == 0.0 {
        return (!little).then_some((t, None));
    }
    let stop = Stop {
        kind,
        grip,
        n: n.n,
        block: 0,
        touch,
        part,
        owing: owing.max(0.0),
        push: 0.0,
        rub: DVec3::ZERO,
    };
    Some((t, Some(stop)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::Material;
    use crate::model::Tri;
    use shape::Kind;

    /// A try that ends before what it found last could be pushed leaves that in the way: the
    /// shorter try that follows looks at it again, for all that it went on as before.
    #[test]
    fn what_was_found_too_late_is_found_again() {
        let mut m = Model::default();
        let material = m.material(Material::steel("mild", 200e6, 350e6));
        for x in [0.0, 4e-3] {
            let v = [[x, 0.0, 0.0], [x, 0.1, 0.0], [x, 0.0, 0.1]].map(|p| m.point(p));
            m.tris.push(Tri {
                v,
                thick: 1e-3,
                material,
                part: 0,
            });
        }
        let x: Vec<DVec3> = m.points.iter().map(|&p| p.into()).collect();
        let mut frames = Frames::new(&m, &[1.0; 6], &[]);
        let (mut contact, dt) = (Contact::new(&m, &frames), 1e-4);
        let (mut clock, alone) = (Clock::default(), Crew::default());
        let mut v = vec![DVec3::ZERO; 6];
        v[..3].fill(DVec3::X * 80.0);
        let mut movers = Movers {
            v: &mut v,
            inv: &[1.0; 6],
            frames: &mut frames,
        };
        contact.rounds = 0;
        let safe = contact.stop(&x, &mut movers, [dt, dt], &mut clock, &alone);
        assert!(safe < 0.5, "they were not seen to meet: {safe}");
        contact.rounds = ROUNDS;
        let safe = contact.stop(&x, &mut movers, [0.8 * dt, dt], &mut clock, &alone);
        assert_eq!(safe, 1.0);
        let gap = 4e-3 + (v[3].x - v[0].x) * 0.8 * dt;
        assert!(gap > 0.0, "one goes through the other, {gap} m deep");
    }

    /// A pair that owes energy may sink to half the gap kept and little further: from there on the
    /// least dip is stopped, and at a quarter it is asked to open. Were it not, its dips would add
    /// up until no step were short enough.
    #[test]
    fn what_owes_sinks_to_a_floor() {
        let (touch, dt) = (1e-3, 1e-4);
        let keep = FLOOR * touch;
        let asked = |share: f64| {
            let mut m = Model::default();
            let material = m.material(Material::steel("mild", 200e6, 350e6));
            for x in [0.0, share * keep] {
                let v = [[x, 0.0, 0.0], [x, 0.1, 0.0], [x, 0.0, 0.1]].map(|p| m.point(p));
                m.tris.push(Tri {
                    v,
                    thick: touch,
                    material,
                    part: 0,
                });
            }
            let (n, x) = (6, m.points.iter().map(|&p| p.into()).collect::<Vec<_>>());
            let mut frames = Frames::new(&m, &[1.0; 6], &[]);
            let mut v = vec![DVec3::ZERO; n];
            v[3..].fill(DVec3::NEG_X);
            let movers = Movers {
                v: &mut v,
                inv: &[1.0; 6],
                frames: &mut frames,
            };
            let pair = ([3, 0, 1, 2], Kind::Face);
            let (_, stop) = check(pair, touch, &x, &movers, dt).expect("they meet");
            let s = stop.expect("a push can stop them");
            (s.part * dt / keep, s.owing * dt / keep)
        };
        let near = |(a, b): (f64, f64), to: (f64, f64)| {
            assert!(
                (a - to.0).abs() < 1e-6 && (b - to.1).abs() < 1e-6,
                "{a} {b}"
            )
        };
        near(asked(1.0), (0.0, 0.0));
        near(asked(0.6), (0.04, 0.0));
        near(asked(0.4), (0.06, 0.0));
        near(asked(0.1), (0.09, 0.015));
    }

    /// Two long edges side by side, 13 microns apart, turn together: no plane stays between them for
    /// the step, but they come only a twentieth closer. So far under the gap kept that is stopped too.
    #[test]
    fn what_turns_sinks_no_further_either() {
        let (touch, dt) = (1.4e-3, 1e-4);
        let gap = 13e-6;
        let mut m = Model::default();
        let material = m.material(Material::steel("mild", 200e6, 350e6));
        for (x, side) in [(0.0, 0.1), (-gap, -0.1)] {
            let v = [[x, 0.0, 0.0], [x, 0.0, 0.1], [x + side, 0.0, 0.0]].map(|p| m.point(p));
            m.tris.push(Tri {
                v,
                thick: touch,
                material,
                part: 0,
            });
        }
        let x: Vec<DVec3> = m.points.iter().map(|&p| p.into()).collect();
        let mut frames = Frames::new(&m, &[1.0; 6], &[]);
        // How far each end goes, in microns.
        let mut v = [80.0, 36.0, 0.0, 80.7, 36.7, 0.0].map(|go| DVec3::X * (go * 1e-6 / dt));
        let movers = Movers {
            v: &mut v,
            inv: &[1.0; 6],
            frames: &mut frames,
        };
        let pair = ([0, 1, 3, 4], Kind::Edge);
        let (_, stop) = check(pair, touch, &x, &movers, dt).expect("they sink");
        assert!(stop.expect("a push can stop them").owing > 0.0);
    }
}
