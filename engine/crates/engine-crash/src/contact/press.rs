//! Pushing apart what is closer than its thickness, and rubbing it.
//!
//! Each pair has a spring that starts slack and an account of the energy it has taken. It may
//! give no more than that, however far things move in a step, so contact adds nothing. Nor can it
//! hold more than its own metal does before it yields ([`Hold`]).

use super::block::Block;
use super::hold::Hold;
use super::shape::{near, Kind, Near};
use super::solve::{Groups, Stop};
use super::Contact;
use crate::clock::{Clock, Stage};
use crate::crew::{Crew, Split};
use crate::frame::Frames;
use crate::grip::Grip;
use crate::movers::Movers;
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

/// The springs of the pairs of one block.
#[derive(Clone, Debug, Default)]
pub struct Shelf {
    /// In the order of their names but for those the last stops added, and how many are.
    all: Vec<Spring>,
    sorted: usize,
    /// The pairs that press now.
    pub pressing: Vec<Press>,
    /// The springs the last step worked, and how much each leaned on its points.
    books: Vec<(u32, [f64; 4])>,
    sum: Settled,
    /// Smallest gap seen, as a share of touching.
    thinnest: f64,
}

/// All springs, each on the shelf of its pair's block.
#[derive(Clone, Debug, Default)]
pub struct Springs {
    shelves: Vec<Shelf>,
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

impl Shelf {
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

    /// Give those that are within touching a spring, drop the springs of pairs that have parted,
    /// and list what presses. Before the first step, `started` is false.
    fn gather(&mut self, b: &Block, x: &[DVec3], m: &Movers, started: bool) {
        for c in &b.close {
            self.of(c.name, c.touch as f64);
        }
        self.sort();
        self.pressing.clear();
        self.thinnest = f64::MAX;
        let mut kept = 0;
        for k in 0..self.all.len() {
            let mut p = self.all[k];
            let (v, kind) = p.name;
            let n = near(kind, &v.map(|i| x[i as usize]));
            if n.gap >= p.touch && p.bank <= 0.0 {
                continue;
            }
            self.thinnest = self.thinnest.min(n.gap / p.touch);
            assert!(
                started || n.gap > 1e-7,
                "surfaces touch as the run starts, so neither has a side: points {v:?} at {:?}",
                x[v[0] as usize]
            );
            if !started {
                // Sheets that start out closer than their gauge rest there.
                p.slack = n.gap;
            }
            let idle = n.gap >= p.slack && p.bank <= 0.0;
            let held = |c: usize| n.w[c] == 0.0 || !m.frames.movable(v[c], m.inv);
            if idle || (0..4).all(held) {
                (p.slack, p.k, p.bank) = (p.touch.min(n.gap), 0.0, 0.0);
            } else {
                self.pressing.push(Press {
                    spring: kept as u32,
                    grip: Grip::new(v, n.w, x, m),
                    n,
                    mass: 0.0,
                    bank: 0.0,
                    push: 0.0,
                    rub: DVec3::ZERO,
                });
            }
            self.all[kept] = p;
            kept += 1;
        }
        self.all.truncate(kept);
        self.sorted = kept;
    }

    /// What each that presses would push with by itself, given how much `leans` on each thing.
    fn push(&mut self, leans: &[f64], was: &[DVec3], m: &Movers, dt: f64) {
        for s in &mut self.pressing {
            let p = &mut self.all[s.spring as usize];
            let v = p.name.0;
            // The stiffest spring the step can carry with all that leans on these points.
            let most = (0..4)
                .map(|c| (c, m.give_way(v[c], s.n.n)))
                .filter(|&(c, way)| way * s.n.w[c] != 0.0)
                .map(|(c, way)| {
                    let lean = leans[m.frames.owner(v[c]) as usize];
                    0.5 * STIFF / (dt * dt * way * lean)
                })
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
        }
    }

    /// Book what each push and each of these stops did to the motion.
    fn settle<'a>(
        &mut self,
        stops: impl Iterator<Item = &'a Stop>,
        was: &[DVec3],
        v: &[DVec3],
        frames: &Frames,
    ) {
        self.books.clear();
        self.sum = Settled::default();
        for k in 0..self.pressing.len() {
            let s = &self.pressing[k];
            let work = [s.n.n * s.push, s.rub].map(|j| s.grip.work(j, was, v, frames));
            self.book(s.spring as usize, work, s.grip.w);
        }
        for s in stops {
            let work = [s.n * s.push, s.rub].map(|j| s.grip.work(j, was, v, frames));
            let k = self.of((s.grip.v, s.kind), s.touch);
            self.book(k, work, s.grip.w);
        }
    }

    /// Book the work of spring `k` and of its rubbing; it leans on its points by `w`.
    fn book(&mut self, k: usize, [pushed, rubbed]: [f64; 2], w: [f64; 4]) {
        self.sum.pushed += pushed;
        self.sum.rubbed += rubbed;
        let p = &mut self.all[k];
        p.bank -= pushed;
        // A pair may have pressed and been stopped, or stopped more than once.
        if !std::mem::replace(&mut p.booked, true) {
            self.books.push((k as u32, w));
        }
    }

    /// Take from each spring what its metal cannot hold, and count what they hold now (J).
    /// Those that lean on one point share what there is of it.
    ///
    /// What a pair owes stays owed, and its next blow pays it before anything is a dent. Two parts
    /// pressed together dip and open again as they turn: were the dip a dent at once and the debt
    /// forgiven, they would make heat out of nothing each time.
    fn close(&mut self, holds: &[Hold], leans: &[f64]) {
        for (k, w) in &self.books {
            let s = &mut self.all[*k as usize];
            let at = |c: usize| {
                let i = s.name.0[c] as usize;
                (holds[i], w[c], leans[i])
            };
            let most = Hold::most((0..4).map(at));
            self.sum.dented += (s.bank - most).max(0.0);
            s.bank = s.bank.min(most);
        }
        for s in &mut self.all {
            s.booked = false;
            self.sum.held += s.bank;
        }
    }
}

impl Springs {
    pub fn new(blocks: usize) -> Self {
        Springs {
            shelves: vec![Shelf::default(); blocks],
            ..Default::default()
        }
    }
    pub fn len(&self) -> usize {
        self.shelves.iter().map(|s| s.all.len()).sum()
    }

    /// Pairs that lean on each other push through each other, so one can end a step having given
    /// more than it held while another holds the difference. Each debt is paid by the pairs it
    /// is joined to, in proportion to what they hold.
    fn square(&mut self, inv: &[f64], frames: &Frames) {
        let shelves = &mut self.shelves;
        let owes = |s: &Shelf| s.books.iter().any(|b| s.all[b.0 as usize].bank < 0.0);
        if !shelves.iter().any(owes) {
            return;
        }
        // Which group each point, or the frame that carries it, is in: those of one pair are in one.
        let g = &mut self.groups;
        let mine = |s: &Spring| {
            let v = s.name.0;
            let v = v.map(|i| frames.movable(i, inv).then(|| frames.owner(i)));
            v.into_iter().flatten()
        };
        let all = || shelves.iter();
        for s in all().flat_map(|s| s.books.iter().map(|b| &s.all[b.0 as usize])) {
            let mut own = mine(s);
            let Some(first) = own.next() else { continue };
            g.enter(first);
            for i in own {
                g.enter(i);
                g.join(first, i);
            }
        }
        // What each group holds and owes.
        for s in all().flat_map(|s| s.books.iter().map(|b| &s.all[b.0 as usize])) {
            let Some(i) = mine(s).next() else { continue };
            let sum = g.sum(i);
            sum.0 += s.bank.max(0.0);
            sum.1 -= s.bank.min(0.0);
        }
        for Shelf { all, books, .. } in shelves {
            for &(k, _) in books.iter() {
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
        }
        g.clear();
    }
}

impl Contact {
    /// Push apart what is closer than its thickness, changing the velocities, which were `was`
    /// a step ago.
    pub fn press(
        &mut self,
        x: &[DVec3],
        was: &[DVec3],
        m: &mut Movers,
        dt: f64,
        clock: &mut Clock,
        crew: &Crew,
    ) {
        self.push.fill(DVec3::ZERO);
        self.rub.fill(DVec3::ZERO);
        let (still, started) = (&*m, self.started);
        let shelves = Split::new(&mut self.springs.shelves);
        self.watches.arrive(x, still.v, dt, crew, |k, b| {
            // Each block has a shelf of its own.
            unsafe { shelves.at(k) }.gather(b, x, still, started);
        });
        self.started = true;
        let shelves = &mut self.springs.shelves;
        self.lean.fill(0.0);
        for s in shelves.iter() {
            self.tally.thinnest = self.tally.thinnest.min(s.thinnest);
            self.tally.pressing += s.pressing.len() as u64;
            for p in &s.pressing {
                let owner = p.grip.v.map(|i| m.frames.owner(i) as usize);
                (0..4).for_each(|c| self.lean[owner[c]] += p.n.w[c].abs());
            }
        }
        clock.lap(Stage::Find);
        let (still, lean) = (&*m, &self.lean);
        crew.chunks(shelves, 1, |_, s| s[0].push(lean, was, still, dt));
        for s in shelves.iter().flat_map(|s| &s.pressing) {
            s.grip.give(m, s.n.n * s.push, &mut self.push);
        }
        // Springs that share points move each other: hold every one to its account.
        for _ in 0..4 {
            for s in shelves.iter_mut().flat_map(|s| &mut s.pressing) {
                let less = cover(s, s.push, was, m).min(s.push);
                if less < s.push {
                    s.grip.give(m, s.n.n * (less - s.push), &mut self.push);
                    s.push = less;
                }
            }
        }
        for s in shelves.iter_mut().flat_map(|s| &mut s.pressing) {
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
        let done = &self.done;
        crew.chunks(&mut self.springs.shelves, 1, |k, s| {
            let own = done.iter().filter(|s| s.block == k as u32);
            s[0].settle(own, was, v, frames);
        });
        self.done.clear();
        self.springs.square(inv, frames);
        self.lean.fill(0.0);
        for s in &self.springs.shelves {
            for (k, w) in &s.books {
                let v = s.all[*k as usize].name.0;
                (0..4).for_each(|c| self.lean[v[c] as usize] += w[c].abs());
            }
        }
        let (holds, lean) = (&self.holds, &self.lean);
        crew.chunks(&mut self.springs.shelves, 1, |_, s| s[0].close(holds, lean));
        let all = self.springs.shelves.iter().map(|s| s.sum);
        all.fold(Settled::default(), |a, b| Settled {
            held: a.held + b.held,
            pushed: a.pushed + b.pushed,
            rubbed: a.rubbed + b.rubbed,
            dented: a.dented + b.dented,
        })
    }

    /// What presses now: the four points of each pair, its gap as a share of touching, and its
    /// push (N) over a step of `dt`.
    pub fn pressed(&self, dt: f64) -> Vec<([u32; 4], f64, f64)> {
        let one = |s: &Shelf, p: &Press| {
            let touch = s.all[p.spring as usize].touch;
            (p.grip.v, p.n.gap / touch, p.push / dt)
        };
        let all = self.springs.shelves.iter();
        all.flat_map(|s| s.pressing.iter().map(|p| one(s, p)))
            .collect()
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
        let mut shelf = Shelf::default();
        let k = shelf.of(([0, 1, 2, 3], Kind::Face), 1e-3);
        let mut step = |work: f64| {
            shelf.books.clear();
            shelf.sum = Settled::default();
            shelf.book(k, [work, 0.0], [1.0; 4]);
            shelf.close(&holds, &[1.0; 4]);
            (shelf.sum.dented, shelf.sum.held)
        };
        // It gives more than it has, is struck, and struck again.
        assert_eq!(step(10.0 * most), (0.0, -10.0 * most));
        assert_eq!(step(-4.0 * most), (0.0, -6.0 * most));
        let (dented, held) = step(-9.0 * most);
        assert!((held / most - 1.0).abs() < 1e-9 && (dented / most - 2.0).abs() < 1e-9);
    }
}
