//! The impulses that stop every pair about to cross, all together and exactly.
//!
//! A stop may only push. It must leave its pair parting at no less than a given speed, and it
//! pushes only if that is what holds the pair there. Which of them push is guessed, the guess
//! solved directly, and those that came out wrong are swapped over, until none are: many at a
//! time while that helps, else one at a time, which always ends (block principal pivoting).
//! Sweeping over the pairs instead takes hundreds of rounds where thin sheet is caught between
//! heavy things, and that is what a crash is.

use super::shape::Kind;
use crate::frame::FREE;
use crate::movers::{Couple, Movers};
use glam::DVec3;

/// A pair of a watch: which two patches, and where that watch was when last seen.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub who: (u32, u32),
    pub watch: u32,
    pub kind: Kind,
}

/// A pair the step must stop.
#[derive(Clone, Copy, Debug)]
pub struct Stop {
    pub at: Place,
    pub v: [u32; 4],
    pub w: [f64; 4],
    pub n: DVec3,
    pub touch: f64,
    /// The speed to part at (m/s): nothing, or a hair a step.
    pub part: f64,
    /// The impulses so far: along n, and across.
    pub push: f64,
    pub rub: DVec3,
    /// The spin its impulses would have added and the couples have taken back.
    pub lost: DVec3,
}

/// What a stop pushes on: a free point, or a frame at one or more of its points.
#[derive(Clone, Copy, Debug)]
struct Part {
    stop: u32,
    /// The part added before it that pushes on the same thing.
    last: u32,
    inv: f64,
    /// The sum of its points' weights; the moment a unit push has about the frame's centre,
    /// and the spin that gives it.
    line: f64,
    lever: DVec3,
    answer: DVec3,
}

/// Added to what each stop answers to itself, as a share: two stops for one pair would else
/// leave nothing to say which of them pushes, and stops that cannot all be met would push
/// without end. It lets a pair close at this share of the speed it is stopped from.
const EVEN: f64 = 1e-6;
/// Guesses before sweeping instead, and how many sweeps.
const GUESSES: usize = 40;
const SWEEPS: usize = 200;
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
    group: Group,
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
        let on = s.v.map(|i| m.frames.on[i as usize]);
        for c in 0..4 {
            let f = on[c];
            let mut p = Part {
                stop: i as u32,
                last: FREE,
                inv: m.inv[s.v[c] as usize],
                line: s.w[c],
                lever: DVec3::ZERO,
                answer: DVec3::ZERO,
            };
            if f != FREE {
                if on[..c].contains(&f) {
                    continue;
                }
                let mut arm = DVec3::ZERO;
                p.line = 0.0;
                for d in (c..4).filter(|&d| on[d] == f) {
                    p.line += s.w[d];
                    arm += m.frames.arm[s.v[d] as usize] * s.w[d];
                }
                let f = &m.frames.all[f as usize];
                p.inv = f.inv;
                p.lever = arm.cross(s.n);
                p.answer = f.answer(p.lever);
            }
            if p.inv == 0.0 {
                continue;
            }
            let owner = m.frames.owner(s.v[c]) as usize;
            p.last = self.latest[owner];
            self.latest[owner] = self.parts.len() as u32;
            self.touched.push(owner as u32);
            self.parts.push(p);
            let mut k = self.latest[owner];
            while k != FREE {
                let q = self.parts[k as usize];
                let n = s.n.dot(stops[q.stop as usize].n);
                self.answers[row(i) + q.stop as usize] +=
                    p.inv * p.line * q.line * n + p.lever.dot(q.answer);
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
                let slide = m.across(&s.v, &s.w, s.n);
                let speed = slide.length();
                let way = if speed > 0.0 { slide / speed } else { continue };
                let mass = m.weigh(&s.v, &s.w, way);
                let to = (s.rub - slide * mass).clamp_length_max(friction * s.push);
                most = most.max((to - s.rub).length() / mass);
                m.give(&s.v, &s.w, to - s.rub, rub);
                s.rub = to;
            }
            if most < fine {
                break;
            }
        }
    }

    /// The pushes alone, given how everything moves.
    fn push(&mut self, stops: &mut [Stop], m: &mut Movers, fine: f64, log: &mut [DVec3]) {
        for own in self.order.chunk_by(|a, b| a.0 == b.0) {
            let g = &mut self.group;
            g.gather(own, stops, m, &self.answers);
            if g.solve(fine) {
                for (&(_, i), &push) in own.iter().zip(&g.push) {
                    let s = &mut stops[i as usize];
                    m.give(&s.v, &s.w, s.n * (push - s.push), log);
                    s.push = push;
                }
            }
        }
    }
}

/// Stops that lean on each other.
#[derive(Clone, Debug, Default)]
struct Group {
    n: usize,
    /// The whole matrix of answers.
    a: Vec<f64>,
    /// How fast each pair would part, over what it must, without any pushes.
    bare: Vec<f64>,
    push: Vec<f64>,
    old: Vec<f64>,
    over: Vec<f64>,
    /// Which push, and their matrix's factor.
    on: Vec<bool>,
    who: Vec<usize>,
    l: Vec<f64>,
    y: Vec<f64>,
}

impl Group {
    fn gather(&mut self, own: &[(u32, u32)], stops: &[Stop], m: &Movers, answers: &[f64]) {
        let n = own.len();
        self.n = n;
        self.a.clear();
        self.a.resize(n * n, 0.0);
        self.push.clear();
        self.on.clear();
        self.bare.clear();
        self.over.clear();
        for (r, &(_, i)) in own.iter().enumerate() {
            let s = &stops[i as usize];
            self.push.push(s.push);
            for (c, &(_, j)) in own[..=r].iter().enumerate() {
                let w = answers[row(i as usize) + j as usize];
                (self.a[r * n + c], self.a[c * n + r]) = (w, w);
            }
            self.over.push(m.relative(&s.v, &s.w).dot(s.n) - s.part);
        }
        for r in 0..n {
            self.bare
                .push(self.over[r] - dot(&self.a[r * n..][..n], &self.push));
        }
    }

    /// Find the pushes; returns whether they changed.
    fn solve(&mut self, fine: f64) -> bool {
        let n = self.n;
        let wrong = |push: f64, over: f64| push < 0.0 || over < -fine || push > 0.0 && over > fine;
        if (0..n).all(|i| !wrong(self.push[i], self.over[i])) {
            return false;
        }
        self.old.clone_from(&self.push);
        self.on
            .extend((0..n).map(|i| self.push[i] > 0.0 || self.over[i] < 0.0));
        let (mut fewest, mut tries) = (n + 1, 3usize);
        for _ in 0..GUESSES {
            self.direct();
            let off = |s: &Self, i: usize| {
                if s.on[i] {
                    s.push[i] * s.a[i * n + i] < -fine
                } else {
                    s.over[i] < -fine
                }
            };
            let count = (0..n).filter(|&i| off(self, i)).count();
            if count == 0 {
                self.push.iter_mut().for_each(|p| *p = p.max(0.0));
                return true;
            }
            let all = count < fewest || tries > 0;
            if count < fewest {
                (fewest, tries) = (count, 3);
            } else {
                tries = tries.saturating_sub(1);
            }
            for i in (0..n).rev() {
                if off(self, i) {
                    self.on[i] = !self.on[i];
                    if !all {
                        break;
                    }
                }
            }
        }
        // Rounding keeps the guesses going round. Sweeps only ever take energy out.
        self.push.clone_from(&self.old);
        for _ in 0..SWEEPS {
            let mut worst = 0.0f64;
            for i in 0..n {
                let a = &self.a[i * n..][..n];
                let over = self.bare[i] + dot(a, &self.push);
                let push = (self.push[i] - over / a[i]).max(0.0);
                worst = worst.max((push - self.push[i]).abs() * a[i]);
                self.push[i] = push;
            }
            if worst < fine {
                break;
            }
        }

        true
    }

    /// The pushes of those that push, and how fast the others then part.
    fn direct(&mut self) {
        let n = self.n;
        self.who.clear();
        self.who.extend((0..n).filter(|&i| self.on[i]));
        let k = self.who.len();
        self.l.clear();
        self.l.resize(k * k, 0.0);
        self.y.clear();
        for r in 0..k {
            let i = self.who[r];
            let (done, mine) = self.l.split_at_mut(r * k);
            for c in 0..r {
                let theirs = &done[c * k..][..=c];
                let v = self.a[i * n + self.who[c]] - dot(&mine[..c], &theirs[..c]);
                mine[c] = v * theirs[c];
            }
            let own = self.a[i * n + i];
            let left = (own - dot(&mine[..r], &mine[..r])).max(EVEN * own);
            // Kept as its inverse.
            mine[r] = 1.0 / left.sqrt();
            let y = (-self.bare[i] - dot(&mine[..r], &self.y)) * mine[r];
            self.y.push(y);
        }
        self.push.fill(0.0);
        for r in (0..k).rev() {
            let x = self.y[r] * self.l[r * k + r];
            self.push[self.who[r]] = x;
            for c in 0..r {
                self.y[c] -= self.l[r * k + c] * x;
            }
        }
        for i in 0..n {
            self.over[i] = if self.on[i] {
                0.0
            } else {
                self.bare[i] + dot(&self.a[i * n..][..n], &self.push)
            };
        }
    }
}

/// Σ aᵢ bᵢ, four at a time.
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (a4, b4) = (a.chunks_exact(4), b.chunks_exact(4));
    let rest: f64 = a4
        .remainder()
        .iter()
        .zip(b4.remainder())
        .map(|(a, b)| a * b)
        .sum();
    let mut s = [0.0; 4];
    for (a, b) in a4.zip(b4) {
        (0..4).for_each(|k| s[k] += a[k] * b[k]);
    }
    s[0] + s[1] + s[2] + s[3] + rest
}

/// A stop's couple goes with it.
pub type Turned = (Place, [u32; 4], Couple);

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
