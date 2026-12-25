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
use crate::frame::{Frames, FREE};
use crate::grip::Grip;
use crate::movers::{Line, Movers};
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
    pushes: Vec<Push>,
    /// Those of them that give more than they may.
    over: Vec<u32>,
    books: Vec<Book>,
    sum: Settled,
    /// Smallest gap seen, as a share of touching.
    thinnest: f64,
}

/// A spring that the last step worked.
#[derive(Clone, Copy, Debug)]
struct Book {
    spring: u32,
    /// How much it leaned on its points, and one of the things it moved.
    w: [f64; 4],
    on: u32,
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
    /// The impulse it rubs with.
    rub: DVec3,
}

/// How it pushes.
#[derive(Clone, Copy, Debug)]
struct Push {
    line: Line,
    /// What the pair weighs along its push (kg), how fast it parted a step ago, and what its
    /// spring held as the step began (J).
    mass: f64,
    was: f64,
    bank: f64,
    /// Its impulse (kg m/s).
    now: f64,
}

impl Push {
    /// The largest impulse it may give in all: over the step it does push·(mean parting speed) of
    /// work, which its spring's account must cover. One that owes may only take: what it owes, or
    /// all there is to take.
    #[inline]
    fn cover(&self, m: &Movers) -> f64 {
        let u = 0.5 * (self.was + self.line.parting(m) - self.now / self.mass);
        let root = (u * u + 2.0 * self.bank / self.mass).max(0.0).sqrt();
        (self.mass * (root - u)).max(0.0)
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
        self.pushes.clear();
        for s in &self.pressing {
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
            let (line, mass) = Line::new(&s.grip, s.n.n, m);
            let was = (0..4).fold(DVec3::ZERO, |a, c| a + was[v[c] as usize] * s.n.w[c]);
            let mut push = Push {
                line,
                mass,
                was: was.dot(s.n.n),
                bank: p.bank,
                now: 0.0,
            };
            push.now = (p.k * pen * dt).min(push.cover(m));
            self.pushes.push(push);
        }
    }

    /// Which of them give more than they may.
    fn look(&mut self, m: &Movers) {
        self.over.clear();
        let all = (0..).zip(&self.pushes);
        let over = all.filter(|(_, p)| p.now > 0.0 && p.cover(m) < p.now);
        self.over.extend(over.map(|(k, _)| k));
    }

    /// Book what each push and each of these stops did to the motion.
    fn settle<'a>(
        &mut self,
        stops: impl Iterator<Item = &'a Stop>,
        was: &[DVec3],
        v: &[DVec3],
        inv: &[f64],
        frames: &Frames,
    ) {
        let on = |g: &Grip| {
            let mut all = g.holds().iter().map(|h| h.who);
            all.find(|&w| frames.gives(w, inv)).unwrap_or(FREE)
        };
        self.books.clear();
        self.sum = Settled::default();
        for k in 0..self.pressing.len() {
            let s = &self.pressing[k];
            let work = [s.n.n * self.pushes[k].now, s.rub].map(|j| s.grip.work(j, was, v, frames));
            self.book(s.spring as usize, work, s.grip.w, on(&s.grip));
        }
        for s in stops {
            let work = [s.n * s.push, s.rub].map(|j| s.grip.work(j, was, v, frames));
            let k = self.of((s.grip.v, s.kind), s.touch);
            self.book(k, work, s.grip.w, on(&s.grip));
        }
    }

    /// Book the work of spring `k` and of its rubbing; it leans on its points by `w`, and moves
    /// thing `on`.
    fn book(&mut self, k: usize, [pushed, rubbed]: [f64; 2], w: [f64; 4], on: u32) {
        self.sum.pushed += pushed;
        self.sum.rubbed += rubbed;
        let p = &mut self.all[k];
        p.bank -= pushed;
        // A pair may have pressed and been stopped, or stopped more than once.
        if !std::mem::replace(&mut p.booked, true) {
            let spring = k as u32;
            self.books.push(Book { spring, w, on });
        }
    }

    /// Take from each spring what its metal cannot hold, and count what they hold now (J).
    /// Those that lean on one point share what there is of it.
    ///
    /// What a pair owes stays owed, and its next blow pays it before anything is a dent. Two parts
    /// pressed together dip and open again as they turn: were the dip a dent at once and the debt
    /// forgiven, they would make heat out of nothing each time.
    fn close(&mut self, holds: &[Hold], leans: &[f64]) {
        for b in &self.books {
            let s = &mut self.all[b.spring as usize];
            let at = |c: usize| {
                let i = s.name.0[c] as usize;
                (holds[i], b.w[c], leans[i])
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
    fn square<'a>(
        &mut self,
        stops: impl Iterator<Item = &'a Grip>,
        inv: &[f64],
        frames: &Frames,
        crew: &Crew,
    ) {
        let owes = |s: &Shelf| s.books.iter().any(|b| s.all[b.spring as usize].bank < 0.0);
        if !self.shelves.iter().any(owes) {
            return;
        }
        // Which group each thing is in: those that one pair moves are in one.
        let groups = &mut self.groups;
        let mut join = |g: &Grip| {
            let who = g.holds().iter().map(|h| h.who);
            groups.join(who.filter(|&w| frames.gives(w, inv)));
        };
        for s in &self.shelves {
            s.pressing.iter().for_each(|p| join(&p.grip));
        }
        stops.for_each(join);
        // What each group holds and owes.
        for s in &mut self.shelves {
            for b in s.books.iter_mut().filter(|b| b.on != FREE) {
                b.on = groups.top(b.on);
                let sum = &mut groups.sums[b.on as usize];
                let bank = s.all[b.spring as usize].bank;
                sum.0 += bank.max(0.0);
                sum.1 -= bank.min(0.0);
            }
        }
        let sums = &groups.sums;
        crew.chunks(&mut self.shelves, 8, |_, some| {
            for Shelf { all, books, .. } in some {
                for b in books.iter().filter(|b| b.on != FREE) {
                    let ((held, owed), bank) =
                        (sums[b.on as usize], &mut all[b.spring as usize].bank);
                    *bank = if *bank < 0.0 {
                        // Whatever the group cannot cover stays owed.
                        -(owed - held).max(0.0) * -*bank / owed
                    } else {
                        *bank * (1.0 - (owed / held.max(1e-300)).min(1.0))
                    };
                }
            }
        });
        groups.clear();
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
        for p in shelves.iter().flat_map(|s| &s.pushes) {
            p.line.push(m, p.now);
        }
        // Springs that share points move each other: hold every one to its account.
        for _ in 0..4 {
            let still = &*m;
            crew.chunks(shelves, 4, |_, some| {
                some.iter_mut().for_each(|s| s.look(still))
            });
            let mut right = true;
            for Shelf { over, pushes, .. } in shelves.iter_mut() {
                for &k in &*over {
                    let p = &mut pushes[k as usize];
                    let less = p.cover(m);
                    if less < p.now {
                        p.line.push(m, less - p.now);
                        (p.now, right) = (less, false);
                    }
                }
            }
            if right {
                break;
            }
        }
        for s in shelves.iter_mut() {
            for (s, p) in s.pressing.iter_mut().zip(&s.pushes) {
                if p.now <= 0.0 {
                    continue;
                }
                let slide = m.parting(&s.grip);
                let slide = slide - s.n.n * slide.dot(s.n.n);
                let mass = m.weigh(&s.grip, slide.normalize_or_zero());
                s.rub = (slide * -mass).clamp_length_max(self.friction * p.now);
                s.grip.give(m, s.rub);
            }
        }
        m.spread(crew);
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
        self.order.clear();
        let all = (0..).zip(&self.done);
        self.order.extend(all.map(|(i, s)| (s.block, i)));
        self.order.sort_unstable();
        let (done, order) = (&self.done, &self.order[..]);
        crew.chunks(&mut self.springs.shelves, 1, |k, s| {
            let own = &order[order.partition_point(|o| o.0 < k as u32)..];
            let own = own.iter().take_while(|o| o.0 == k as u32);
            s[0].settle(own.map(|o| &done[o.1 as usize]), was, v, inv, frames);
        });
        crew.chunks(&mut self.given, 1024, |_, some| some.fill(DVec3::ZERO));
        let mut give = |g: &Grip, j: DVec3| {
            (0..4).for_each(|c| self.given[g.v[c] as usize] += j * g.w[c]);
        };
        for s in &self.springs.shelves {
            for (s, p) in s.pressing.iter().zip(&s.pushes) {
                give(&s.grip, s.n.n * p.now + s.rub);
            }
        }
        for s in &self.done {
            give(&s.grip, s.n * s.push + s.rub);
        }
        let stops = self.done.iter().map(|s| &s.grip);
        self.springs.square(stops, inv, frames, crew);
        self.done.clear();
        self.lean.fill(0.0);
        for s in &self.springs.shelves {
            for b in &s.books {
                let v = s.all[b.spring as usize].name.0;
                (0..4).for_each(|c| self.lean[v[c] as usize] += b.w[c].abs());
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
        let one = |s: &Shelf, k: usize| {
            let p = &s.pressing[k];
            let touch = s.all[p.spring as usize].touch;
            (p.grip.v, p.n.gap / touch, s.pushes[k].now / dt)
        };
        let all = self.springs.shelves.iter();
        all.flat_map(|s| (0..s.pressing.len()).map(move |k| one(s, k)))
            .collect()
    }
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
            shelf.book(k, [work, 0.0], [1.0; 4], FREE);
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
