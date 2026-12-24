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

use crate::model::Tri;
use crate::simd::Grid;
use glam::DVec3;
use patch::{Patches, Spring};
use shape::{clearance, meet, near, Kind, Near};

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
    /// The impulses so far: along n, and across.
    push: f64,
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

pub struct Contact {
    patches: Patches,
    /// Coulomb friction of metal on metal.
    pub friction: f64,
    pub tally: Tally,
    /// Momentum given to each point this step: by pushing, and by rubbing (kg m/s).
    pub push: Vec<DVec3>,
    pub rub: Vec<DVec3>,
    /// How many springs lean on each point, by weight.
    lean: Vec<f64>,
    /// The pairs that press now.
    pressing: Vec<Press>,
    stops: Vec<Stop>,
    /// Stops of the earlier parts of a split step.
    done: Vec<Stop>,
    started: bool,
}

/// Rounds of stopping before the step is split.
const ROUNDS: u32 = 12;
/// The gap kept, as a share of touching.
const FLOOR: f64 = 0.1;

impl Contact {
    pub fn new(tris: &[Tri], n: usize) -> Self {
        Contact {
            patches: Patches::new(tris, n),
            friction: 0.3,
            tally: Tally {
                thinnest: f64::MAX,
                ..Default::default()
            },
            push: vec![DVec3::ZERO; n],
            rub: vec![DVec3::ZERO; n],
            lean: vec![0.0; n],
            pressing: Vec::new(),
            stops: Vec::new(),
            done: Vec::new(),
            started: false,
        }
    }

    /// Lists of close pairs made, and measured, so far.
    pub fn renewed(&self) -> (u64, u64) {
        (self.patches.listed, self.patches.measured)
    }

    /// Push apart what is closer than its thickness, changing velocities `v`, which were `was`
    /// a step ago.
    pub fn press(
        &mut self,
        x: &[DVec3],
        grid: &[Grid],
        was: &[DVec3],
        v: &mut [DVec3],
        inv: &[f64],
        dt: f64,
    ) {
        self.push.fill(DVec3::ZERO);
        self.rub.fill(DVec3::ZERO);
        self.lean.fill(0.0);
        self.patches.renew(x, grid, v, dt);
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
                if n.gap >= p.touch && p.bank <= 0.0 {
                    w.springs.swap_remove(k);
                    continue;
                }
                k += 1;
                let idle = n.gap >= p.slack && p.bank <= 0.0;
                if idle || (0..4).all(|c| inv[p.v[c] as usize] * n.w[c] == 0.0) {
                    (p.slack, p.k, p.bank) = (p.touch.min(n.gap), 0.0, 0.0);
                    continue;
                }
                (0..4).for_each(|c| self.lean[p.v[c] as usize] += n.w[c].abs());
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
                });
            }
        }
        self.started = true;
        for s in &mut self.pressing {
            let p = &mut self.patches.watches[s.at.watch as usize].springs[s.spring as usize];
            let m = p.v.map(|i| inv[i as usize]);
            // The stiffest spring the step can carry with all that leans on these points.
            let most = (0..4)
                .filter(|&c| m[c] * s.n.w[c] != 0.0)
                .map(|c| 0.5 * STIFF / (dt * dt * m[c] * self.lean[p.v[c] as usize]))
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
            s.mass = weigh(&s.n.w, &m);
            s.push = (p.k * pen * dt).min(cover(s, 0.0, was, v));
        }
        self.tally.pressing += self.pressing.len() as u64;
        for s in &self.pressing {
            give(&s.v, &s.n.w, s.n.n * s.push, v, inv, &mut self.push);
        }
        // Springs that share points move each other: hold every one to its account.
        for _ in 0..4 {
            for s in &mut self.pressing {
                let less = cover(s, s.push, was, v).min(s.push);
                if less < s.push {
                    give(
                        &s.v,
                        &s.n.w,
                        s.n.n * (less - s.push),
                        v,
                        inv,
                        &mut self.push,
                    );
                    s.push = less;
                }
            }
        }
        for s in &self.pressing {
            let j =
                (-across(&s.v, &s.n.w, s.n.n, v) * s.mass).clamp_length_max(self.friction * s.push);
            give(&s.v, &s.n.w, j, v, inv, &mut self.rub);
        }
    }

    /// Book each spring's work now that the step's velocities are final; what a stop took from
    /// the motion goes into its spring too. Returns the energy the springs hold.
    pub fn settle(&mut self, was: &[DVec3], v: &[DVec3]) -> f64 {
        self.done.append(&mut self.stops);
        let work = |at: &[u32; 4], w: &[f64; 4], n: DVec3, push: f64| {
            0.5 * push * n.dot(relative(at, w, was) + relative(at, w, v))
        };
        for s in &self.pressing {
            if let Some(w) = self.patches.watch(s.at.who, s.at.watch) {
                w.springs[s.spring as usize].bank -= work(&s.v, &s.n.w, s.n.n, s.push);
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
        }
        self.done.clear();
        let mut held = 0.0;
        for p in self.patches.watches.iter_mut().flat_map(|w| &mut w.springs) {
            p.bank = p.bank.max(0.0);
            held += p.bank;
        }
        held
    }

    /// Find what could touch while points at `x` move by `v`·`dt`; `stop` needs this first.
    pub fn look(&mut self, x: &[DVec3], grid: &[Grid], v: &[DVec3], dt: f64) {
        self.patches.renew(x, grid, v, dt);
    }

    /// Change velocities `v` so that moving by `v`·`dt` crosses nothing. Returns how much of
    /// the step is safe: 1, or less if it must be split there.
    pub fn stop(
        &mut self,
        x: &[DVec3],
        grid: &[Grid],
        v: &mut [DVec3],
        inv: &[f64],
        dt: f64,
    ) -> f64 {
        self.done.append(&mut self.stops);
        for round in 0..=ROUNDS {
            if round > 0 {
                self.patches.renew(x, grid, v, dt);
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
                        if let Some((t, stop)) = check(c.kind, ids, touch, x, v, inv, dt) {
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
            self.solve(v, inv);
        }
        unreachable!()
    }

    /// Impulses for all the stops together, by sweeps until none is closing.
    fn solve(&mut self, v: &mut [DVec3], inv: &[f64]) {
        for _ in 0..200 {
            let mut worst: f64 = 0.0;
            for k in 0..self.stops.len() {
                let mut s = self.stops[k];
                let short = -relative(&s.v, &s.w, v).dot(s.n);
                let push = (s.push + short * s.mass).max(0.0);
                let change = push - s.push;
                worst = worst.max(change.abs() / s.mass);
                s.push = push;
                give(&s.v, &s.w, s.n * change, v, inv, &mut self.push);
                let rub = (s.rub - across(&s.v, &s.w, s.n, v) * s.mass)
                    .clamp_length_max(self.friction * s.push);
                give(&s.v, &s.w, rub - s.rub, v, inv, &mut self.rub);
                s.rub = rub;
                self.stops[k] = s;
            }
            if worst < 1e-4 {
                break;
            }
        }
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
    v: &[DVec3],
    inv: &[f64],
    dt: f64,
) -> Option<(f64, Option<Stop>)> {
    let at = ids.map(|i| x[i as usize]);
    let go = ids.map(|i| v[i as usize] * dt);
    let n = near(kind, &at);
    let floor = (FLOOR * touch).min(0.8 * n.gap);
    if clearance(kind, &at, &go, n.n) > floor {
        return None;
    }
    let (t, n) = meet(kind, &at, &go, floor)?;
    let mass = weigh(&n.w, &ids.map(|i| inv[i as usize]));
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
        push: 0.0,
        rub: DVec3::ZERO,
    };
    Some((t, (mass > 0.0).then_some(stop)))
}

/// Springs take this share of the stiffness the step could carry on their points alone; the
/// metal's own takes the rest.
const STIFF: f64 = 0.5;

fn weigh(w: &[f64; 4], inv: &[f64; 4]) -> f64 {
    let s: f64 = (0..4).map(|c| w[c] * w[c] * inv[c]).sum();
    if s > 0.0 {
        1.0 / s
    } else {
        0.0
    }
}
/// The largest impulse a spring already giving `now` may give in all: over the step it does
/// push·(mean parting speed) of work, which its account must cover.
fn cover(s: &Press, now: f64, was: &[DVec3], v: &[DVec3]) -> f64 {
    let u = 0.5
        * s.n
            .n
            .dot(relative(&s.v, &s.n.w, was) + relative(&s.v, &s.n.w, v))
        - 0.5 * now / s.mass;
    (s.mass * (-u + (u * u + 2.0 * s.bank / s.mass).sqrt())).max(0.0)
}
fn relative(at: &[u32; 4], w: &[f64; 4], v: &[DVec3]) -> DVec3 {
    (0..4).fold(DVec3::ZERO, |a, c| a + v[at[c] as usize] * w[c])
}
fn across(at: &[u32; 4], w: &[f64; 4], n: DVec3, v: &[DVec3]) -> DVec3 {
    let u = relative(at, w, v);
    u - n * u.dot(n)
}
fn give(at: &[u32; 4], w: &[f64; 4], j: DVec3, v: &mut [DVec3], inv: &[f64], log: &mut [DVec3]) {
    for c in 0..4 {
        let i = at[c] as usize;
        v[i] += j * (w[c] * inv[i]);
        log[i] += j * w[c];
    }
}
