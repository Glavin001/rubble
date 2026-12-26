//! Pushing apart what is closer than its thickness, and rubbing it.
//!
//! Each pair has a spring that starts slack and an account of the energy it has taken. It may
//! give no more than that, however far things move in a step, so contact adds nothing. Nor can it
//! hold more than its own metal does before it yields ([`Hold`]).

use super::block::Block;
use super::hold::Hold;
use super::rough::Rough;
use super::shape::{near, Kind, Near};
use super::slide::{self, Slide};
use super::solve::Stop;
use super::tied::Tied;
use super::{Contact, FINE, FLOOR};
use crate::clock::{Clock, Stage};
use crate::crew::{Crew, Split};
use crate::dues::{pay, Dues};
use crate::frame::{Frames, FREE};
use crate::grip::Grip;
use crate::movers::{Gift, Line, Movers};
use crate::pane::{face, Lost};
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
    /// What its metal could not hold of it (J).
    lost: f64,
    /// Its work this step is booked.
    booked: bool,
}

/// The springs of the pairs of one block.
#[derive(Clone, Debug, Default)]
pub struct Shelf {
    /// In the order of their names but for those the last stops added, and how many are.
    pub all: Vec<Spring>,
    sorted: usize,
    /// The pairs that press now.
    pub pressing: Vec<Press>,
    pushes: Vec<Push>,
    pub slides: Vec<Slide>,
    /// Those of them that give more than they may, and those that lean on what the stops push on.
    over: Vec<u32>,
    pub near: Vec<u32>,
    books: Vec<Book>,
    /// How much its pairs lean on each thing, what they give each when they push, and what they
    /// gave each point in all (kg m/s) and how much they leaned on it.
    leans: Dues<f64>,
    gifts: Dues<Gift>,
    given: Dues<(DVec3, f64)>,
    /// By the lowest thing of each group of pairs that lean on each other: what those of this
    /// shelf hold and owe (J).
    debts: Vec<(u32, f64, f64)>,
    owes: bool,
    /// What the springs of pairs that parted still held (J).
    left: f64,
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
    pub shelves: Vec<Shelf>,
    tied: Tied,
    /// What each group holds and owes.
    sums: Vec<(f64, f64)>,
    /// How often each thing has come to move otherwise; and what may meet, piece by piece.
    pub stirs: Vec<u32>,
    pub threats: Vec<Vec<(u32, Name, f64)>>,
}

/// A pair pressing within its thickness this step.
#[derive(Clone, Copy, Debug)]
pub struct Press {
    /// Its spring's place.
    pub spring: u32,
    pub grip: Grip,
    pub n: Near,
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

/// Whether what the spring of a parted pair holds is still its to give: more than can be told, and
/// enough to turn the pair round if it closes.
fn gives(grip: &Grip, n: DVec3, bank: f64, m: &Movers) -> bool {
    let (line, mass) = Line::new(grip, n, m);
    let (parting, fast) = (line.parting(m), (2.0 * bank.max(0.0) / mass).sqrt());
    fast > FINE && parting > -fast
}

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
            lost: 0.0,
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
    ///
    /// A stopped blow, or surfaces that part faster than their spring can follow, leave it with
    /// something to give beyond touching. Once it has given that it goes: were it kept for the
    /// last bit of it, it would push from wherever the pair turned back, through the air.
    fn gather(&mut self, b: &Block, x: &[DVec3], m: &Movers, started: bool) {
        for c in &b.close {
            self.of(c.name, c.touch as f64);
        }
        self.sort();
        self.pressing.clear();
        self.leans.clear();
        self.thinnest = f64::MAX;
        let mut kept = 0;
        for k in 0..self.all.len() {
            let mut p = self.all[k];
            let (v, kind) = p.name;
            let n = near(kind, &v.map(|i| x[i as usize]));
            let grip = Grip::new(v, n.w, x, m);
            if n.gap >= p.touch && !gives(&grip, n.n, p.bank, m) {
                self.left += p.bank.max(0.0);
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
                (p.slack, p.k) = (p.touch.min(n.gap), 0.0);
                (p.bank, p.lost) = (0.0, 0.0);
            } else {
                for c in (0..4).filter(|&c| n.w[c] != 0.0) {
                    self.leans.add(m.frames.owner(v[c]), n.w[c].abs());
                }
                self.pressing.push(Press {
                    spring: kept as u32,
                    grip,
                    n,
                });
            }
            self.all[kept] = p;
            kept += 1;
        }
        self.all.truncate(kept);
        self.sorted = kept;
    }

    /// What each that presses would push with by itself, given how much `leans` on each thing.
    fn push(&mut self, leans: &[f64], rough: &Rough, was: &[DVec3], m: &Movers, dt: f64) {
        self.pushes.clear();
        self.slides.clear();
        self.gifts.clear();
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
            push.line.owe(push.now, &mut self.gifts);
            let floor = FLOOR * p.touch;
            let way = (s.n.n, s.n.gap);
            let slide = Slide::new(&s.grip, way, floor, push.now, rough, m);
            self.slides.push(slide);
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
        tied: &Tied,
    ) {
        self.books.clear();
        self.given.clear();
        self.sum = Settled {
            dented: std::mem::take(&mut self.left),
            ..Default::default()
        };
        // What one pair moves is in one group.
        let tie = |g: &Grip| {
            let who = g.holds().iter().map(|h| h.who);
            let mut who = who.filter(|&w| frames.gives(w, inv));
            let first = who.next().unwrap_or(FREE);
            who.for_each(|w| tied.tie(first, w));
            first
        };
        for k in 0..self.pressing.len() {
            let s = &self.pressing[k];
            let both = [s.n.n * self.pushes[k].now, self.slides[k].rub];
            let work = both.map(|j| s.grip.work(j, was, v, frames));
            let (spring, g) = (s.spring as usize, s.grip);
            self.book(spring, work, &g, both[0] + both[1], tie(&g));
        }
        for s in stops {
            let both = [s.n * s.push, s.rub];
            let work = both.map(|j| s.grip.work(j, was, v, frames));
            let k = self.of((s.grip.v, s.kind), s.touch);
            self.book(k, work, &s.grip, both[0] + both[1], tie(&s.grip));
        }
        self.owes = self
            .books
            .iter()
            .any(|b| self.all[b.spring as usize].bank < 0.0);
    }

    /// Book the work of spring `k` and of its rubbing, by the impulse `j` on `grip`; `on` is one
    /// of the things it moves.
    fn book(&mut self, k: usize, [pushed, rubbed]: [f64; 2], grip: &Grip, j: DVec3, on: u32) {
        self.sum.pushed += pushed;
        self.sum.rubbed += rubbed;
        let p = &mut self.all[k];
        p.bank -= pushed;
        // A pair may have pressed and been stopped, or stopped more than once.
        let new = !std::mem::replace(&mut p.booked, true);
        let (spring, w) = (k as u32, grip.w);
        if new {
            self.books.push(Book { spring, w, on });
        }
        for c in (0..4).filter(|&c| w[c] != 0.0) {
            let lean = if new { w[c].abs() } else { 0.0 };
            self.given.add(grip.v[c], (j * w[c], lean));
        }
    }

    /// Add up what its pairs hold and owe, group by group.
    fn count(&mut self, tied: &Tied) {
        self.debts.clear();
        for b in self.books.iter_mut().filter(|b| b.on != FREE) {
            b.on = tied.top(b.on);
            let bank = self.all[b.spring as usize].bank;
            let known = self.debts.iter_mut().find(|d| d.0 == b.on);
            let sum = match known {
                Some(d) => d,
                None => {
                    self.debts.push((b.on, 0.0, 0.0));
                    self.debts.last_mut().unwrap()
                }
            };
            sum.1 += bank.max(0.0);
            sum.2 -= bank.min(0.0);
        }
    }
    /// Pay from what each group holds what it owes.
    fn pay(&mut self, sums: &[(f64, f64)]) {
        for b in self.books.iter().filter(|b| b.on != FREE) {
            let ((held, owed), bank) = (sums[b.on as usize], &mut self.all[b.spring as usize].bank);
            *bank = if *bank < 0.0 {
                // Whatever the group cannot cover stays owed.
                -(owed - held).max(0.0) * -*bank / owed
            } else {
                *bank * (1.0 - (owed / held.max(1e-300)).min(1.0))
            };
        }
    }

    /// Take from each spring what its metal cannot hold, and count what they hold now (J).
    /// Those that lean on one point share what there is of it.
    ///
    /// What a pair owes stays owed, and its next blow pays it before anything is a dent. Two parts
    /// pressed together dip and open again as they turn: were the dip a dent at once and the debt
    /// forgiven, they would make heat out of nothing each time.
    ///
    /// Where every point is on something `stiff`, nothing on either side can bend for the blow: a
    /// corner yields.
    fn close(&mut self, holds: &[Hold], leans: &[f64], stiff: impl Fn(u32) -> bool) {
        for b in &self.books {
            let s = &mut self.all[b.spring as usize];
            let at = |c: usize| {
                let i = s.name.0[c] as usize;
                (holds[i], b.w[c], leans[i])
            };
            let corner = (0..4).all(|c| b.w[c] == 0.0 || stiff(s.name.0[c]));
            let corner = corner.then(|| (0.5 * s.touch, (s.bank + s.lost).max(0.0)));
            let over = (s.bank - Hold::most((0..4).map(at), corner)).max(0.0);
            self.sum.dented += over;
            s.bank -= over;
            s.lost += over;
        }
        for s in &mut self.all {
            s.booked = false;
            // What a pair owes it has given from nothing until it pays: no other's store hides it.
            self.sum.held += s.bank.max(0.0);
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

    /// These triangles and edges are gone.
    pub fn lose(&mut self, lost: &Lost) {
        let edge = |a: u32, b: u32| lost.edges.contains(&[a.min(b), a.max(b)]);
        self.drop(|([a, b, c, d], kind)| match kind {
            Kind::Face => lost.faces.contains(&face([b, c, d])),
            Kind::Edge => edge(a, b) || edge(c, d),
        });
    }
    /// Some pairs are none any more. What their springs held has crushed them.
    pub fn drop(&mut self, gone: impl Fn(Name) -> bool) {
        for s in &mut self.shelves {
            s.sort();
            s.all.retain(|p| {
                let gone = gone(p.name);
                if gone {
                    s.left += p.bank.max(0.0);
                }
                !gone
            });
            s.sorted = s.all.len();
        }
    }

    /// A pair that holds nothing only stops, unless it has come much too close: were it to open too,
    /// an edge squeezed in a fold would make energy with every step it is held there. That goes for
    /// one that owes nothing either: of several that hold one thing up it would open what others
    /// pay for.
    pub fn afford(&self, s: &mut Stop) {
        let Shelf { all, sorted, .. } = &self.shelves[s.block as usize];
        let (known, name) = (&all[..*sorted], (s.grip.v, s.kind));
        let spring = known.binary_search_by_key(&name, |s| s.name);
        if !spring.is_ok_and(|k| known[k].bank > 0.0) {
            s.part = s.part.min(s.owing);
        }
    }

    /// Pairs that lean on each other push through each other, so one can end a step having given
    /// more than it held while another holds the difference. Each debt is paid by the pairs it
    /// is joined to, in proportion to what they hold.
    fn square(&mut self, crew: &Crew) {
        if !self.shelves.iter().any(|s| s.owes) {
            return;
        }
        let (tied, sums) = (&self.tied, &mut self.sums);
        crew.chunks(&mut self.shelves, 8, |_, some| {
            some.iter_mut().for_each(|s| s.count(tied))
        });
        let all = || self.shelves.iter().flat_map(|s| &s.debts);
        let most = all().map(|d| d.0 as usize + 1).max().unwrap_or(0);
        sums.resize(most.max(sums.len()), (0.0, 0.0));
        all().for_each(|d| sums[d.0 as usize] = (0.0, 0.0));
        for d in all() {
            let sum = &mut sums[d.0 as usize];
            (sum.0, sum.1) = (sum.0 + d.1, sum.1 + d.2);
        }
        let sums = &*sums;
        crew.chunks(&mut self.shelves, 8, |_, some| {
            some.iter_mut().for_each(|s| s.pay(sums))
        });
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
        self.looked = false;
        self.watches.rouse(x);
        let blocks = self.watches.blocks.len();
        self.springs.shelves.resize_with(blocks, Shelf::default);
        let (still, started) = (&*m, self.started);
        let shelves = Split::new(&mut self.springs.shelves);
        self.watches.arrive(x, still.v, dt, crew, |k, b| {
            // Each block has a shelf of its own.
            unsafe { shelves.at(k) }.gather(b, x, still, started);
        });
        self.started = true;
        let shelves = &mut self.springs.shelves;
        for s in shelves.iter() {
            self.tally.thinnest = self.tally.thinnest.min(s.thinnest);
            self.tally.pressing += s.pressing.len() as u64;
        }
        let (all, lean) = (&*shelves, Split::new(&mut self.lean));
        pay(lean.len(), crew, |own| {
            let to = unsafe { lean.range(own.clone()) };
            to.fill(0.0);
            let dues = all.iter().flat_map(|s| s.leans.of(&own));
            dues.for_each(|(i, w)| to[i - own.start] += w);
        });
        clock.lap(Stage::Find);
        let (still, lean) = (&*m, &self.lean);
        let rough = &self.rough;
        crew.chunks(shelves, 1, |_, s| s[0].push(lean, rough, was, still, dt));
        m.pour(|| shelves.iter().map(|s| &s.gifts), crew);
        // Springs that share points move each other: hold every one to its account.
        for _ in 0..4 {
            let still = &*m;
            crew.chunks(shelves, 4, |_, some| {
                some.iter_mut().for_each(|s| s.look(still))
            });
            let mut right = true;
            for s in shelves.iter_mut() {
                for &k in &s.over {
                    let p = &mut s.pushes[k as usize];
                    let less = p.cover(m);
                    if less < p.now {
                        p.line.push(m, less - p.now);
                        s.slides[k as usize].pushed(less);
                        (p.now, right) = (less, false);
                    }
                }
            }
            if right {
                break;
            }
        }
        shelves
            .iter_mut()
            .for_each(|s| slide::rub(&mut s.slides, m));
        m.spread(x, dt, crew);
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
        let Springs { shelves, tied, .. } = &mut self.springs;
        tied.clear(v.len() + frames.all.len(), crew);
        let tied = &*tied;
        crew.chunks(shelves, 1, |k, s| {
            let own = &order[order.partition_point(|o| o.0 < k as u32)..];
            let own = own.iter().take_while(|o| o.0 == k as u32);
            let own = own.map(|o| &done[o.1 as usize]);
            s[0].settle(own, was, v, inv, frames, tied);
        });
        let (all, given) = (&*shelves, Split::new(&mut self.given));
        let lean = Split::new(&mut self.lean);
        pay(given.len(), crew, |own| {
            let (given, lean) = unsafe { (given.range(own.clone()), lean.range(own.clone())) };
            given.fill(DVec3::ZERO);
            lean.fill(0.0);
            for (i, (j, w)) in all.iter().flat_map(|s| s.given.of(&own)) {
                given[i - own.start] += *j;
                lean[i - own.start] += w;
            }
        });
        self.springs.square(crew);
        self.done.clear();
        let (holds, lean) = (&self.holds, &self.lean);
        let dice = &self.dice;
        let stiff =
            |i: u32| frames.loose(i) || !frames.movable(i, inv) || dice.binary_search(&i).is_ok();
        crew.chunks(&mut self.springs.shelves, 1, |_, s| {
            s[0].close(holds, lean, stiff)
        });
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
        let most = Hold::most(holds.iter().map(|&h| (h, 1.0, 1.0)), None);
        let mut shelf = Shelf::default();
        let k = shelf.of(([0, 1, 2, 3], Kind::Face), 1e-3);
        let mut grip = Grip::default();
        grip.w = [1.0; 4];
        let mut step = |work: f64| {
            shelf.books.clear();
            shelf.sum = Settled::default();
            shelf.book(k, [work, 0.0], &grip, DVec3::ZERO, FREE);
            shelf.close(&holds, &[1.0; 4], |_| false);
            (shelf.sum.dented, shelf.sum.held, shelf.all[k].bank)
        };
        // It gives more than it has, is struck, and struck again.
        assert_eq!(step(10.0 * most), (0.0, 0.0, -10.0 * most));
        assert_eq!(step(-4.0 * most), (0.0, 0.0, -6.0 * most));
        let (dented, held, bank) = step(-9.0 * most);
        assert!((held / most - 1.0).abs() < 1e-9 && (dented / most - 2.0).abs() < 1e-9);
        assert_eq!(held, bank);
    }

    /// An edge squeezed in a fold: opening it further takes work, which must be there to spend.
    #[test]
    fn who_holds_nothing_opens_no_further() {
        let mut springs = Springs::new(1);
        let shelf = &mut springs.shelves[0];
        let name = ([0, 1, 2, 3], Kind::Edge);
        let k = shelf.of(name, 1e-3);
        shelf.sort();
        let mut part = |bank: f64, part: f64, owing: f64| {
            springs.shelves[0].all[k].bank = bank;
            let mut s = Stop {
                kind: name.1,
                block: 0,
                grip: Grip::default(),
                n: DVec3::Y,
                touch: 1e-3,
                part,
                owing,
                push: 0.0,
                rub: DVec3::ZERO,
            };
            s.grip.v = name.0;
            springs.afford(&mut s);
            s.part
        };
        assert_eq!(
            [1.0, 0.0, -1.0].map(|bank| part(bank, 0.2, 0.0)),
            [0.2, 0.0, 0.0]
        );
        // One that may close further still may, and one much too close opens as far as it must.
        assert_eq!(part(-1.0, -0.2, 0.0), -0.2);
        assert_eq!(part(-1.0, 0.2, 0.1), 0.1);
    }
}
