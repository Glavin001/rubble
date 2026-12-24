//! Pushing apart what is closer than its thickness, and rubbing it.
//!
//! Each pair has a spring that starts slack and an account of the energy it has taken. It may
//! give no more than that, however far things move in a step, so contact adds nothing. Nor can it
//! hold more than its own metal does before it yields ([`Hold`]).

use super::hold::Hold;
use super::shape::{near, Kind, Near};
use super::solve::Groups;
use super::{Contact, SPRINGS};
use crate::clock::{Clock, Stage};
use crate::crew::{Crew, Split};
use crate::frame::Frames;
use crate::grip::Grip;
use crate::movers::Movers;
use crate::simd::Grid;
use glam::DVec3;

/// A pair's points and kind, always written the same way: springs are kept and used in this
/// order, so how pairs are found makes no difference to the last bit.
pub type Name = ([u32; 4], Kind);

/// The spring of a pair within its thickness.
#[derive(Clone, Copy, Debug)]
pub struct Spring {
    pub name: Name,
    /// The gap at which the two sheets' faces touch (m).
    pub touch: f64,
    /// Slack from this gap (m); stiffness (N/m), 0 while idle; the energy it has taken and not
    /// yet given back (J).
    slack: f64,
    k: f64,
    pub bank: f64,
    /// Its work this step is booked.
    booked: bool,
}

/// The springs, in the order of their names but for those the last stops added.
#[derive(Clone, Debug, Default)]
pub struct Springs {
    pub all: Vec<Spring>,
    /// How many are in order.
    sorted: usize,
    /// Those the last step worked, and how much each leaned on its points.
    books: Vec<(u32, [f64; 4])>,
    groups: Groups,
}

/// A pair pressing within its thickness this step.
#[derive(Clone, Copy, Debug)]
pub struct Press {
    /// Its spring's place.
    spring: u32,
    pub grip: Grip,
    pub n: Near,
    /// What it weighs along its push (kg), and what its spring held as the step began (J).
    mass: f64,
    bank: f64,
    /// Its impulse (kg m/s).
    pub push: f64,
    /// The impulse it rubs with.
    rub: DVec3,
}

impl Press {
    fn push(&self) -> DVec3 {
        self.n.n * self.push
    }
}

/// A step's books (J): what the springs hold now, and what pushing and rubbing did to the motion.
#[derive(Clone, Copy, Debug, Default)]
pub struct Settled {
    pub held: f64,
    pub pushed: f64,
    pub rubbed: f64,
    /// What the pairs' metal could not hold.
    pub dented: f64,
}

/// Springs take this share of the stiffness the step could carry on their points alone; the
/// metal's own takes the rest.
const STIFF: f64 = 0.5;

impl Springs {
    /// The spring of a pair, a new one if it has none.
    fn of(&mut self, name: Name, touch: f64) -> usize {
        let (known, new) = self.all.split_at(self.sorted);
        if let Ok(k) = known.binary_search_by_key(&name, |s| s.name) {
            return k;
        }
        if let Some(k) = new.iter().position(|s| s.name == name) {
            return self.sorted + k;
        }
        self.all.push(Spring {
            name,
            touch,
            slack: touch,
            k: 0.0,
            bank: 0.0,
            booked: false,
        });
        self.all.len() - 1
    }

    /// Put them all in order.
    fn sort(&mut self) {
        if self.sorted < self.all.len() {
            self.all.sort_by_key(|s| s.name);
        }
        self.sorted = self.all.len();
    }

    /// Book the work of spring `k`, which leans on its points by `w`.
    fn book(&mut self, k: usize, work: f64, w: [f64; 4]) {
        let p = &mut self.all[k];
        p.bank -= work;
        // A pair may have pressed and been stopped, or stopped more than once.
        if !std::mem::replace(&mut p.booked, true) {
            self.books.push((k as u32, w));
        }
    }

    /// Pairs that lean on each other push through each other, so one can end a step having given
    /// more than it held while another holds the difference. Each debt is paid by the pairs it
    /// is joined to, in proportion to what they hold.
    fn square(&mut self, inv: &[f64], frames: &Frames) {
        let all = &mut self.all;
        if self.books.iter().all(|b| all[b.0 as usize].bank >= 0.0) {
            return;
        }
        // Which group each point, or the frame that carries it, is in: those of one pair are in one.
        let g = &mut self.groups;
        let mine = |s: &Spring| {
            let v = s.name.0;
            let v = v.map(|i| frames.movable(i, inv).then(|| frames.owner(i)));
            v.into_iter().flatten()
        };
        for &(k, _) in &self.books {
            let mut own = mine(&all[k as usize]);
            let Some(first) = own.next() else { continue };
            g.enter(first);
            for i in own {
                g.enter(i);
                g.join(first, i);
            }
        }
        // What each group holds and owes.
        for &(k, _) in &self.books {
            let s = &all[k as usize];
            let Some(i) = mine(s).next() else { continue };
            let sum = g.sum(i);
            sum.0 += s.bank.max(0.0);
            sum.1 -= s.bank.min(0.0);
        }
        for &(k, _) in &self.books {
            let s = &mut all[k as usize];
            let Some(i) = mine(s).next() else { continue };
            let (held, owed) = *g.sum(i);
            s.bank = if s.bank < 0.0 {
                // Whatever the group cannot cover stays owed.
                -(owed - held).max(0.0) * -s.bank / owed
            } else {
                s.bank * (1.0 - (owed / held.max(1e-300)).min(1.0))
            };
        }
        g.clear();
    }

    /// Take from each spring what its metal cannot hold; return that, and what they hold now (J).
    /// Those that lean on one point share what there is of it.
    ///
    /// What a pair owes stays owed, and its next blow pays it before anything is a dent. Two parts
    /// pressed together dip and open again as they turn: were the dip a dent at once and the debt
    /// forgiven, they would make heat out of nothing each time.
    fn close(&mut self, holds: &[Hold], lean: &mut [f64]) -> (f64, f64) {
        lean.fill(0.0);
        for (k, w) in &self.books {
            let v = self.all[*k as usize].name.0;
            (0..4).for_each(|c| lean[v[c] as usize] += w[c].abs());
        }
        let mut sum = 0.0;
        for (k, w) in &self.books {
            let s = &mut self.all[*k as usize];
            let at = |c: usize| {
                let i = s.name.0[c] as usize;
                (holds[i], w[c], lean[i])
            };
            let most = Hold::most((0..4).map(at));
            sum += (s.bank - most).max(0.0);
            s.bank = s.bank.min(most);
        }
        let held = self.all.iter_mut().map(|s| {
            s.booked = false;
            s.bank
        });
        (sum, held.sum())
    }
}

impl Contact {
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
        crew: &Crew,
    ) {
        self.push.fill(DVec3::ZERO);
        self.rub.fill(DVec3::ZERO);
        self.lean.fill(0.0);
        let springs = &mut self.springs;
        let looked = &mut self.tally.looked;
        self.watches.arrive(x, grid, m.v, dt, crew, |name, touch| {
            *looked += 1;
            springs.of(name, touch);
        });
        springs.sort();
        clock.lap(Stage::Find);
        self.gather(x, m, crew);
        let (still, all) = (&*m, Split::new(&mut self.springs.all));
        let one = |s: &mut Press| {
            let m = still;
            // Each presses with a spring of its own.
            let p = unsafe { all.at(s.spring as usize) };
            let v = p.name.0;
            let way = v.map(|i| m.give_way(i, s.n.n));
            // The stiffest spring the step can carry with all that leans on these points.
            let lean = |i: u32| self.lean[m.frames.owner(i) as usize];
            let most = (0..4)
                .filter(|&c| way[c] * s.n.w[c] != 0.0)
                .map(|c| 0.5 * STIFF / (dt * dt * way[c] * lean(v[c])))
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
            pen = pen.max((2.0 * p.bank.max(0.0) / p.k).sqrt());
            p.slack = s.n.gap + pen;
            s.bank = p.bank;
            s.mass = s.grip.weigh(m, s.n.n);
            s.push = (p.k * pen * dt).min(cover(s, 0.0, was, m));
        };
        crew.chunks(&mut self.pressing, SPRINGS, |_, some| {
            some.iter_mut().for_each(one)
        });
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

    /// Drop the springs of pairs that have parted, and list what presses and how much leans on
    /// each point.
    fn gather(&mut self, x: &[DVec3], m: &Movers, crew: &Crew) {
        self.pressing.clear();
        let all = &self.springs.all;
        let pieces = all.len().div_ceil(SPRINGS);
        crew.desks(&mut self.grips, pieces, |k, to| {
            to.clear();
            let some = &all[k * SPRINGS..((k + 1) * SPRINGS).min(all.len())];
            to.extend(some.iter().map(|p| {
                let (v, kind) = p.name;
                let n = near(kind, &v.map(|i| x[i as usize]));
                let near = n.gap < p.touch || p.bank > 0.0;
                (n, near.then(|| Grip::new(v, n.w, x, m)))
            }));
        });
        let mut kept = 0;
        for (k, &(n, grip)) in self.grips[..pieces].iter().flatten().enumerate() {
            let Some(grip) = grip else { continue };
            let mut p = self.springs.all[k];
            let v = p.name.0;
            self.tally.thinnest = self.tally.thinnest.min(n.gap / p.touch);
            assert!(
                self.started || n.gap > 1e-7,
                "surfaces touch as the run starts, so neither has a side: points {v:?} at {:?}",
                x[v[0] as usize]
            );
            if !self.started {
                // Sheets that start out closer than their gauge rest there.
                p.slack = n.gap;
            }
            let idle = n.gap >= p.slack && p.bank <= 0.0;
            let held = |c: usize| n.w[c] == 0.0 || !m.frames.movable(v[c], m.inv);
            if idle || (0..4).all(held) {
                (p.slack, p.k, p.bank) = (p.touch.min(n.gap), 0.0, 0.0);
            } else {
                (0..4).for_each(|c| self.lean[m.frames.owner(v[c]) as usize] += n.w[c].abs());
                self.pressing.push(Press {
                    spring: kept as u32,
                    grip,
                    n,
                    mass: 0.0,
                    bank: 0.0,
                    push: 0.0,
                    rub: DVec3::ZERO,
                });
            }
            self.springs.all[kept] = p;
            kept += 1;
        }
        self.springs.all.truncate(kept);
        self.springs.sorted = kept;
        self.started = true;
    }

    /// Book each spring's work now that the step's velocities are final; what a stop took from
    /// the motion goes into its spring too.
    pub fn settle(
        &mut self,
        was: &[DVec3],
        v: &[DVec3],
        inv: &[f64],
        frames: &Frames,
        crew: &Crew,
    ) -> Settled {
        self.done.append(&mut self.stops);
        self.springs.books.clear();
        let mut sum = Settled::default();
        // What each did to the motion by pushing and by rubbing: first the springs, then the stops.
        let (pressing, done) = (&self.pressing, &self.done);
        let n = pressing.len();
        let pieces = (n + done.len()).div_ceil(SPRINGS);
        crew.desks(&mut self.works, pieces, |k, to| {
            to.clear();
            let own = k * SPRINGS..((k + 1) * SPRINGS).min(n + done.len());
            to.extend(own.map(|k| {
                let (grip, push, rub) = match k.checked_sub(n) {
                    None => (&pressing[k].grip, pressing[k].push(), pressing[k].rub),
                    Some(k) => (&done[k].grip, done[k].n * done[k].push, done[k].rub),
                };
                [push, rub].map(|j| grip.work(j, was, v, frames))
            }));
        });
        for (k, &[pushed, rubbed]) in self.works[..pieces].iter().flatten().enumerate() {
            sum.pushed += pushed;
            sum.rubbed += rubbed;
            let (spring, grip) = match k.checked_sub(n) {
                None => (self.pressing[k].spring as usize, &self.pressing[k].grip),
                Some(k) => {
                    let s = &self.done[k];
                    (self.springs.of((s.grip.v, s.kind), s.touch), &s.grip)
                }
            };
            self.springs.book(spring, pushed, grip.w);
        }
        self.done.clear();
        self.springs.square(inv, frames);
        (sum.dented, sum.held) = self.springs.close(&self.holds, &mut self.lean);
        sum
    }

    /// What presses now: the four points of each pair, its gap as a share of touching, and its
    /// push (N) over a step of `dt`.
    pub fn pressed(&self, dt: f64) -> Vec<([u32; 4], f64, f64)> {
        let one = |p: &Press| {
            let touch = self.springs.all[p.spring as usize].touch;
            (p.grip.v, p.n.gap / touch, p.push / dt)
        };
        self.pressing.iter().map(one).collect()
    }
}

/// The largest impulse a spring already giving `now` may give in all: over the step it does
/// push·(mean parting speed) of work, which its account must cover. One that owes may only take:
/// what it owes, or all there is to take.
fn cover(s: &Press, now: f64, was: &[DVec3], m: &Movers) -> f64 {
    let u = 0.5
        * s.n
            .n
            .dot(relative(&s.grip.v, &s.n.w, was) + s.grip.parting(m))
        - 0.5 * now / s.mass;
    (s.mass * (-u + (u * u + 2.0 * s.bank / s.mass).max(0.0).sqrt())).max(0.0)
}
fn relative(at: &[u32; 4], w: &[f64; 4], v: &[DVec3]) -> DVec3 {
    (0..4).fold(DVec3::ZERO, |a, c| a + v[at[c] as usize] * w[c])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::Material;

    #[test]
    fn a_debt_is_paid_before_anything_is_a_dent() {
        let holds = [Hold::of(&Material::mild(), 1e-6); 4];
        let most = Hold::most(holds.iter().map(|&h| (h, 1.0, 1.0)));
        let mut springs = Springs::default();
        let k = springs.of(([0, 1, 2, 3], Kind::Face), 1e-3);
        let mut step = |work: f64| {
            springs.books.clear();
            springs.book(k, work, [1.0; 4]);
            springs.close(&holds, &mut [0.0; 4])
        };
        // It gives more than it has, is struck, and struck again.
        assert_eq!(step(10.0 * most), (0.0, -10.0 * most));
        assert_eq!(step(-4.0 * most), (0.0, -6.0 * most));
        let (dented, held) = step(-9.0 * most);
        assert!((held / most - 1.0).abs() < 1e-9 && (dented / most - 2.0).abs() < 1e-9);
    }
}
