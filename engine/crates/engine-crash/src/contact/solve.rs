//! The impulses that stop every pair about to cross, all together and exactly.
//!
//! A stop may only push. It must leave its pair parting at no less than a given speed, and it
//! pushes only if that is what holds the pair there ([`Group`]).

use super::group::Group;
use super::shape::Kind;
use crate::frame::FREE;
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
    /// The speed to part at (m/s): nothing, or a hair a step.
    pub part: f64,
    /// The impulses so far: along n, and across.
    pub push: f64,
    pub rub: DVec3,
}

/// What a stop pushes on: a free point, or a frame at one or more of its points.
#[derive(Clone, Copy, Debug)]
struct Part {
    stop: u32,
    /// The part added before it that pushes on the same thing.
    last: u32,
    inv: f64,
    /// What it gets of a unit push: momentum, and about a frame's centre a moment; and the spin
    /// that gives it.
    line: DVec3,
    lever: DVec3,
    answer: DVec3,
}

/// Added to what each stop answers to itself, as a share: two stops for one pair would else
/// leave nothing to say which of them pushes, and stops that cannot all be met would push
/// without end. It lets a pair close at this share of the speed it is stopped from.
pub const EVEN: f64 = 1e-6;
/// Rounds of rubbing between two of pushing.
const RUBS: usize = 3;

#[derive(Clone, Debug, Default)]
pub struct Solver {
    parts: Vec<Part>,
    /// Each thing's latest part.
    latest: Vec<u32>,
    touched: Vec<u32>,
    /// How each stop's parting speed answers each earlier one's push, and its own.
    answers: Vec<f64>,
    /// The stops that push on things joined by stops have the same root.
    root: Vec<u32>,
    order: Vec<(u32, u32)>,
    groups: Vec<Group>,
}

/// Where row `i` of the answers starts.
fn row(i: usize) -> usize {
    i * (i + 1) / 2
}

impl Solver {
    pub fn clear(&mut self) {
        for i in self.touched.drain(..) {
            self.latest[i as usize] = FREE;
        }
        self.parts.clear();
        self.answers.clear();
        self.root.clear();
    }

    /// The free points and frames the stops push on.
    pub fn touched(&self) -> &[u32] {
        &self.touched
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
    fn add(&mut self, stops: &[Stop], m: &Movers) {
        let i = self.root.len();
        let s = &stops[i];
        self.root.push(i as u32);
        self.answers.resize(row(i + 1), 0.0);
        self.latest
            .resize(m.frames.on.len() + m.frames.all.len(), FREE);
        for (c, h) in s.grip.holds().iter().enumerate() {
            let (line, lever) = s.grip.share(c, s.n);
            let mut p = Part {
                stop: i as u32,
                last: FREE,
                inv: m.inv[h.point as usize],
                line,
                lever,
                answer: DVec3::ZERO,
            };
            if h.on != FREE {
                let f = &m.frames.all[h.on as usize];
                (p.inv, p.answer) = (f.inv, f.answer(lever));
            }
            if p.inv == 0.0 {
                continue;
            }
            let owner = m.frames.owner(h.point) as usize;
            p.last = self.latest[owner];
            self.latest[owner] = self.parts.len() as u32;
            if p.last == FREE {
                self.touched.push(owner as u32);
            }
            self.parts.push(p);
            let mut k = self.latest[owner];
            while k != FREE {
                let q = self.parts[k as usize];
                self.answers[row(i) + q.stop as usize] +=
                    p.inv * p.line.dot(q.line) + p.lever.dot(q.answer);
                k = q.last;
            }
            if p.last != FREE {
                let (a, b) = (
                    self.top(i as u32),
                    self.top(self.parts[p.last as usize].stop),
                );
                self.root[a.max(b) as usize] = a.min(b);
            }
        }
        self.answers[row(i) + i] *= 1.0 + EVEN;
    }

    /// Impulses for all the stops, those of before among them, changing the velocities. `fine`
    /// is the speed (m/s) that does not matter.
    pub fn solve(
        &mut self,
        stops: &mut [Stop],
        m: &mut Movers,
        friction: f64,
        fine: f64,
        push: &mut [DVec3],
        rub: &mut [DVec3],
    ) {
        while self.root.len() < stops.len() {
            self.add(stops, m);
        }
        self.order.clear();
        for i in 0..stops.len() as u32 {
            let top = self.top(i);
            self.order.push((top, i));
        }
        self.order.sort_unstable();
        // Rubbing changes how they move, not how they answer to pushes.
        let own = self.order.chunk_by(|a, b| a.0 == b.0);
        let n = own.clone().count();
        if self.groups.len() < n {
            self.groups.resize_with(n, Group::default);
        }
        for (own, g) in own.zip(&mut self.groups) {
            g.gather(own.len(), |r, c| {
                self.answers[row(own[r].1 as usize) + own[c].1 as usize]
            });
        }
        for k in 0..=RUBS {
            self.push(stops, m, fine, push);
            if k == RUBS {
                break;
            }
            let mut most: f64 = 0.0;
            for s in stops
                .iter_mut()
                .filter(|s| s.push > 0.0 || s.rub != DVec3::ZERO)
            {
                let slide = s.grip.across(m, s.n);
                let speed = slide.length();
                let way = if speed > 0.0 { slide / speed } else { continue };
                let mass = s.grip.weigh(m, way);
                let to = (s.rub - slide * mass).clamp_length_max(friction * s.push);
                most = most.max((to - s.rub).length() / mass);
                s.grip.give(m, to - s.rub, rub);
                s.rub = to;
            }
            if most < fine {
                break;
            }
        }
    }

    /// The pushes alone, given how everything moves.
    fn push(&mut self, stops: &mut [Stop], m: &mut Movers, fine: f64, log: &mut [DVec3]) {
        let own = self.order.chunk_by(|a, b| a.0 == b.0);
        for (own, g) in own.zip(&mut self.groups) {
            let own = own.iter().map(|&(_, i)| i as usize);
            g.look(own.clone().map(|i| {
                let s = &stops[i];
                (s.push, s.grip.parting(m).dot(s.n) - s.part)
            }));
            if g.solve(fine) {
                for (i, &push) in own.zip(&g.push) {
                    let s = &mut stops[i];
                    s.grip.give(m, s.n * (push - s.push), log);
                    s.push = push;
                }
            }
        }
    }
}

/// Points and frames in groups, with what the pairs of each hold and owe.
#[derive(Clone, Debug, Default)]
pub struct Groups {
    /// Each one's leader, or a leader's; [`FREE`] while it is in none.
    up: Vec<u32>,
    sums: Vec<(f64, f64)>,
    entered: Vec<u32>,
}

impl Groups {
    pub fn enter(&mut self, i: u32) {
        if self.up.len() <= i as usize {
            self.up.resize(i as usize + 1, FREE);
            self.sums.resize(i as usize + 1, (0.0, 0.0));
        }
        if self.up[i as usize] == FREE {
            self.up[i as usize] = i;
            self.entered.push(i);
        }
    }
    fn top(&mut self, mut i: u32) -> u32 {
        while self.up[i as usize] != i {
            let up = self.up[i as usize];
            self.up[i as usize] = self.up[up as usize];
            i = up;
        }
        i
    }
    pub fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (self.top(a), self.top(b));
        self.up[a.max(b) as usize] = a.min(b);
    }
    pub fn sum(&mut self, i: u32) -> &mut (f64, f64) {
        let i = self.top(i);
        &mut self.sums[i as usize]
    }
    pub fn clear(&mut self) {
        for i in self.entered.drain(..) {
            self.up[i as usize] = FREE;
            self.sums[i as usize] = (0.0, 0.0);
        }
    }
}
