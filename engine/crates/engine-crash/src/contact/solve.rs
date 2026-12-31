//! The impulses that stop every pair about to cross, all together and exactly.
//!
//! A stop may only push. It must leave its pair parting at no less than a given speed, and it
//! pushes only if that is what holds the pair there ([`Group`]). Stops that push on one thing lean
//! on each other; those that do not, however far that goes on, have nothing to do with each other,
//! and different cores take them.

use super::group::{solve, Group};
use super::rough::Rough;
use super::shape::Kind;
use crate::crew::{Crew, Split};
use crate::frame::{Ease, FREE};
use crate::grip::Grip;
use crate::movers::Movers;
use glam::DVec3;

/// A pair the step must stop.
#[derive(Clone, Copy, Debug)]
pub struct Stop {
    pub kind: Kind,
    /// The block that has its two patches.
    pub block: u32,
    /// Its points, and how they take its impulses; n leads from B to A.
    pub grip: Grip,
    pub n: DVec3,
    pub touch: f64,
    /// The speed to part at (m/s), nothing or a hair a step, and the most of it if the pair owes.
    pub part: f64,
    pub owing: f64,
    /// The impulses so far: along n, and across.
    pub push: f64,
    pub rub: DVec3,
}

#[derive(Clone, Debug, Default)]
pub struct Solver {
    /// The stops that lean on each other have the same root.
    root: Vec<u32>,
    /// For each thing the stops push on, the first of them, and its place in its knot.
    seat: Vec<(u32, u32)>,
    touched: Vec<u32>,
    order: Vec<(u32, u32)>,
    ends: Vec<usize>,
    /// Each at the number of its first stop, which stays when others are tied to it.
    knots: Vec<Knot>,
    spare: usize,
}

/// Something that the stops of a knot push on: how it moves, and what they have given it.
#[derive(Clone, Copy, Debug)]
struct Thing {
    who: u32,
    /// The last of the knot's parts that pushes on it.
    last: u32,
    inv: f64,
    ease: Ease,
    v: DVec3,
    spin: DVec3,
    dv: DVec3,
    dw: DVec3,
    gain: DVec3,
}

impl Thing {
    #[inline(always)]
    fn give(&mut self, dv: DVec3, dw: DVec3, l: DVec3) {
        self.v += dv;
        self.spin += dw;
        self.dv += dv;
        self.dw += dw;
        self.gain += l;
    }
}

/// What a unit push of a stop gives one thing: momentum and a moment, and what comes of them.
#[derive(Clone, Copy, Debug)]
struct Part {
    stop: u32,
    thing: u32,
    /// The part before it that pushes on the same thing.
    last: u32,
    line: DVec3,
    lever: DVec3,
    dv: DVec3,
    dw: DVec3,
}

/// A stop in its knot.
#[derive(Clone, Copy, Debug)]
struct Row {
    stop: u32,
    /// Its last part, and the place of what each of its holds has; [`FREE`] for what does not
    /// give.
    end: u32,
    at: [u32; 4],
    /// How what does not give moves, and how fast the pair must part.
    still: DVec3,
    part: f64,
    push: f64,
    rub: DVec3,
}

/// Stops that lean on each other.
#[derive(Clone, Debug, Default)]
struct Knot {
    things: Vec<Thing>,
    parts: Vec<Part>,
    rows: Vec<Row>,
    group: Group,
    /// Just tied; its last rubbing changed something; and it has something to pass on.
    new: bool,
    slid: bool,
    gives: bool,
}

impl Solver {
    pub fn clear(&mut self) {
        for i in self.touched.drain(..) {
            self.seat[i as usize] = (FREE, FREE);
        }
        // Also those that were tied to another.
        for k in self.knots.iter_mut().take(self.root.len()) {
            k.rows.clear();
        }
        self.root.clear();
    }

    /// Whether they push on this one.
    pub fn hit(&self, who: u32) -> bool {
        self.seat[who as usize].0 != FREE
    }

    fn top(&mut self, mut i: u32) -> u32 {
        while self.root[i as usize] != i {
            let up = self.root[i as usize];
            self.root[i as usize] = self.root[up as usize];
            i = up;
        }
        i
    }

    /// Take in stop number `self.root.len()`.
    fn add(&mut self, s: &Stop, m: &Movers) {
        let i = self.root.len() as u32;
        self.root.push(i);
        for h in s.grip.holds().iter().filter(|h| m.answers(h.who).0 > 0.0) {
            let first = &mut self.seat[h.who as usize].0;
            if *first == FREE {
                *first = i;
                self.touched.push(h.who);
            } else {
                let first = *first;
                let (a, b) = (self.top(i), self.top(first));
                self.root[a.max(b) as usize] = a.min(b);
            }
        }
    }

    /// Sort all the stops, those of before among them, into knots.
    pub fn tie(&mut self, stops: &[Stop], m: &Movers, crew: &Crew) {
        let things = m.frames.on.len() + m.frames.all.len();
        self.seat.resize(things, (FREE, FREE));
        while self.root.len() < stops.len() {
            self.add(&stops[self.root.len()], m);
        }
        self.order.clear();
        for i in 0..stops.len() as u32 {
            let top = self.top(i);
            self.order.push((top, i));
        }
        self.order.sort_unstable();
        for &i in &self.touched {
            self.seat[i as usize].1 = FREE;
        }
        // Each thing gets its place in its knot.
        self.ends.clear();
        self.ends.push(0);
        for own in self.order.chunk_by(|a, b| a.0 == b.0) {
            let mut places = 0;
            for &(_, i) in own {
                for h in stops[i as usize].grip.holds() {
                    let (first, place) = &mut self.seat[h.who as usize];
                    if *first != FREE && *place == FREE {
                        *place = places;
                        places += 1;
                    }
                }
            }
            self.ends.push(self.ends[self.ends.len() - 1] + own.len());
        }
        if self.knots.len() < stops.len() {
            self.knots.resize_with(stops.len(), Knot::default);
        }
        // What others could do while one core has the largest of them (µs).
        let each = self.ends.windows(2).map(|e| (e[1] - e[0]).pow(2));
        self.spare = (each.clone().sum::<usize>() - each.max().unwrap_or(0)) / 100;
        let (seat, knots) = (&self.seat, Split::new(&mut self.knots));
        let (ends, order) = (&self.ends, &self.order);
        crew.over(self.spare).each(ends.len() - 1, |k| {
            let own = &order[ends[k]..ends[k + 1]];
            // Each has another first stop.
            let knot = unsafe { knots.at(own[0].0 as usize) };
            knot.tie(own, stops, m, seat);
        });
    }

    /// Find the impulses that keep every stop from closing, given how everything moves now, and
    /// change the velocities by them; then `rub`, as `rough` as things are, and say whether that changed
    /// any slide by `fine` (m/s). What comes to move otherwise goes `to`.
    pub fn push(
        &mut self,
        stops: &mut [Stop],
        m: &mut Movers,
        rub: Option<&Rough>,
        fine: f64,
        to: &mut Vec<u32>,
        crew: &Crew,
    ) -> bool {
        let (ends, order, all, still) = (&self.ends, &self.order, &*stops, &*m);
        let knots = Split::new(&mut self.knots);
        crew.over(self.spare).each(ends.len() - 1, |k| {
            let own = &order[ends[k]..ends[k + 1]];
            let knot = unsafe { knots.at(own[0].0 as usize) };
            knot.gives = knot.look(still, fine);
            if knot.gives {
                knot.push(own, all, fine);
                knot.slid = rub.is_some_and(|rough| knot.rub(own, all, rough, fine));
            }
        });
        self.pass_on(stops, m, to)
    }

    /// Give everything what the knots gave it, and each stop its impulses. Whether any slid.
    fn pass_on(&self, stops: &mut [Stop], m: &mut Movers, to: &mut Vec<u32>) -> bool {
        let mut slid = false;
        for own in self.ends.windows(2).map(|e| &self.order[e[0]..e[1]]) {
            let knot = &self.knots[own[0].0 as usize];
            if !knot.gives {
                continue;
            }
            slid |= knot.slid;
            for t in &knot.things {
                if t.dv != DVec3::ZERO || t.dw != DVec3::ZERO {
                    m.change(t.who, t.dv, t.dw, t.gain);
                    to.push(t.who);
                }
            }
            for (&(_, i), r) in own.iter().zip(&knot.rows) {
                (stops[i as usize].push, stops[i as usize].rub) = (r.push, r.rub);
            }
        }
        slid
    }
}

impl Knot {
    /// Put together what these stops push on, and how they answer each other. If those that were
    /// here come first, they stay as they are.
    fn tie(&mut self, own: &[(u32, u32)], stops: &[Stop], m: &Movers, seat: &[(u32, u32)]) {
        let mut old = self.rows.len();
        if old == own.len() {
            return;
        }
        let same = |(r, o): (&Row, &(u32, u32))| r.stop == o.1;
        if old == 0 || old > own.len() || !self.rows.iter().zip(own).all(same) {
            self.things.clear();
            self.parts.clear();
            self.rows.clear();
            old = 0;
        }
        (self.new, self.slid) = (true, false);
        let (a, long) = self.group.grow(old, own.len());
        for (r, &(_, i)) in own.iter().enumerate().skip(old) {
            let s = &stops[i as usize];
            let mut row = Row {
                stop: i,
                end: 0,
                at: [FREE; 4],
                still: DVec3::ZERO,
                part: s.part,
                push: s.push,
                rub: s.rub,
            };
            for (c, h) in s.grip.holds().iter().enumerate() {
                let ((v, spin), (inv, ease)) = (m.moves(h.who), m.answers(h.who));
                if inv == 0.0 {
                    row.still += v * h.line + spin.cross(h.arm);
                    continue;
                }
                let t = seat[h.who as usize].1;
                row.at[c] = t;
                if t as usize == self.things.len() {
                    self.things.push(Thing {
                        who: h.who,
                        last: FREE,
                        inv,
                        ease,
                        v,
                        spin,
                        dv: DVec3::ZERO,
                        dw: DVec3::ZERO,
                        gain: DVec3::ZERO,
                    });
                }
                let (line, lever) = s.grip.share(c, s.n);
                let thing = &mut self.things[t as usize];
                let p = Part {
                    stop: r as u32,
                    thing: t,
                    last: thing.last,
                    line,
                    lever,
                    dv: line * inv,
                    dw: ease.of(lever),
                };
                thing.last = self.parts.len() as u32;
                self.parts.push(p);
                let mut k = thing.last;
                while k != FREE {
                    let q = &self.parts[k as usize];
                    a[r * long + q.stop as usize] += p.line.dot(q.dv) + p.lever.dot(q.dw);
                    k = q.last;
                }
            }
            row.end = self.parts.len() as u32;
            self.rows.push(row);
        }
        self.group.ready(old);
    }

    /// See how its things move now; whether there is anything to do for it.
    fn look(&mut self, m: &Movers, fine: f64) -> bool {
        let mut new = self.new || self.slid;
        for t in &mut self.things {
            let (v, spin) = m.moves(t.who);
            // Its own changes added up another way are none.
            new |= v.distance(t.v) + spin.distance(t.spin) > 1e-3 * fine;
            (t.v, t.spin) = (v, spin);
            (t.dv, t.dw, t.gain) = (DVec3::ZERO, DVec3::ZERO, DVec3::ZERO);
        }
        (self.new, self.slid) = (false, false);
        new
    }

    /// The pushes alone, given how everything moves.
    fn push(&mut self, own: &[(u32, u32)], stops: &[Stop], fine: f64) {
        let Knot {
            things,
            parts,
            rows,
            group,
            ..
        } = self;
        let mut first = 0;
        group.look(rows.iter().zip(own).map(|(r, &(_, i))| {
            let some = &parts[first..r.end as usize];
            first = r.end as usize;
            let still = r.still.dot(stops[i as usize].n);
            let parting = some.iter().fold(still, |u, p| {
                let t = &things[p.thing as usize];
                u + t.v.dot(p.line) + t.spin.dot(p.lever)
            });
            (r.push, parting - r.part)
        }));
        if !solve(group, fine) {
            return;
        }
        let mut first = 0;
        for (r, &push) in rows.iter_mut().zip(&group.push) {
            let by = push - r.push;
            for p in &parts[first..r.end as usize] {
                things[p.thing as usize].give(p.dv * by, p.dw * by, p.lever * by);
            }
            (first, r.push) = (r.end as usize, push);
        }
    }

    /// Rub every pair that is pushed; whether that changed anything.
    fn rub(&mut self, own: &[(u32, u32)], stops: &[Stop], rough: &Rough, fine: f64) -> bool {
        let mut most: f64 = 0.0;
        let things = &mut self.things;
        for (r, &(_, i)) in self.rows.iter_mut().zip(own) {
            if r.push <= 0.0 && r.rub == DVec3::ZERO {
                continue;
            }
            let (g, n) = (&stops[i as usize].grip, stops[i as usize].n);
            let still = (DVec3::ZERO, DVec3::ZERO);
            let u = g.parting(|c, _| match things.get(r.at[c] as usize) {
                Some(t) => (t.v, t.spin),
                None => still,
            });
            let u = u + r.still;
            let slide = u - n * u.dot(n);
            let speed = slide.length();
            let way = if speed > 0.0 { slide / speed } else { continue };
            let none = (0.0, Ease::default());
            let answers = |c: usize| {
                things
                    .get(r.at[c] as usize)
                    .map_or(none, |t| (t.inv, t.ease))
            };
            let mass = g.weigh(|c, _| answers(c), way);
            let to = (r.rub - slide * mass).clamp_length_max(rough.of(g) * r.push);
            let by = (to - r.rub).length() / mass;
            if by < fine {
                continue;
            }
            most = most.max(by);
            for (c, &t) in r.at[..g.holds().len()].iter().enumerate() {
                let (j, l) = g.share(c, to - r.rub);
                if let Some(t) = things.get_mut(t as usize) {
                    t.give(j * t.inv, t.ease.of(l), l);
                }
            }
            r.rub = to;
        }
        most >= fine
    }
}
