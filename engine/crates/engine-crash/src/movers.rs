//! Pushing things about: free points by themselves, carried ones by their frame.
//!
//! Each has a number ([`Frames::owner`]). What a frame gets stays in its [`Motion`] until
//! [`Movers::spread`] passes it on to its points.

use crate::crew::{Crew, Split};
use crate::dues::{pay, Dues};
use crate::frame::{Ease, Frames, FREE};
use crate::grip::Grip;
use glam::DVec3;

/// Everything that moves, and how it answers a push at points: free ones by themselves, carried
/// ones by their frame.
pub struct Movers<'a> {
    pub v: &'a mut [DVec3],
    pub inv: &'a [f64],
    pub frames: &'a mut Frames,
}

impl Movers<'_> {
    /// How the thing with this number moves and spins.
    #[inline(always)]
    pub fn moves(&self, who: u32) -> (DVec3, DVec3) {
        match self.v.get(who as usize) {
            Some(&v) => (v, DVec3::ZERO),
            None => {
                let f = &self.frames.motion[who as usize - self.v.len()];
                (f.v, f.spin)
            }
        }
    }
    /// How it answers momentum (1/kg), and a moment.
    #[inline(always)]
    pub fn answers(&self, who: u32) -> (f64, Ease) {
        match self.inv.get(who as usize) {
            Some(&inv) => (inv, Ease::default()),
            None => {
                let f = &self.frames.motion[who as usize - self.v.len()];
                (f.inv, f.ease)
            }
        }
    }
    /// Give it momentum and a moment.
    #[inline(always)]
    pub fn push(&mut self, who: u32, j: DVec3, l: DVec3) {
        let (inv, ease) = self.answers(who);
        self.change(who, j * inv, ease.of(l), l);
    }
    /// Change its velocity and spin, for that much angular momentum.
    #[inline(always)]
    pub fn change(&mut self, who: u32, dv: DVec3, dw: DVec3, l: DVec3) {
        let n = self.v.len();
        match self.v.get_mut(who as usize) {
            Some(v) => *v += dv,
            None => self.frames.motion[who as usize - n].change(dv, dw, l),
        }
    }
    /// Give everything at once what each of these pushes along its line gives it.
    pub fn pour<'a, I: Iterator<Item = &'a Dues<Gift>>>(
        &mut self,
        from: impl Fn() -> I + Sync,
        crew: &Crew,
    ) {
        let n = self.v.len();
        let (v, motion) = (Split::new(self.v), Split::new(&mut self.frames.motion));
        pay(n + motion.len(), crew, |own| {
            for (i, g) in from().flat_map(|d| d.of(&own)) {
                // Each thing is in one piece.
                match i.checked_sub(n) {
                    None => *unsafe { v.at(i) } += g.dv,
                    Some(f) => unsafe { motion.at(f) }.change(g.dv, g.dw, g.l),
                }
            }
        });
    }
    /// How fast a pair parts, and what it weighs along `n`.
    #[inline]
    pub fn parting(&self, g: &Grip) -> DVec3 {
        g.parting(|_, h| self.moves(h.who))
    }
    #[inline]
    pub fn weigh(&self, g: &Grip, n: DVec3) -> f64 {
        g.weigh(|_, h| self.answers(h.who), n)
    }
    /// How fast A's nearest point leaves B's along the straight ways they go in the step ahead:
    /// Σ wᵢ vᵢ. Every frame's changes must have been passed on.
    #[inline]
    pub fn relative(&self, at: &[u32; 4], w: &[f64; 4]) -> DVec3 {
        (0..4).fold(DVec3::ZERO, |a, c| a + self.v[at[c] as usize] * w[c])
    }
    /// How far a unit push along `n` at point `i` alone moves it: 1/kg.
    pub fn give_way(&self, i: u32, n: DVec3) -> f64 {
        match self.frames.on[i as usize] {
            FREE => self.inv[i as usize],
            f => {
                let f = &self.frames.motion[f as usize];
                let a = self.frames.arm[i as usize].cross(n);
                f.inv + a.dot(f.ease.of(a))
            }
        }
    }
    /// Pass the frames' changes on to all their points, which are at `x` and have `dt` to go.
    pub fn spread(&mut self, x: &[DVec3], dt: f64, crew: &Crew) {
        let fs = &mut *self.frames;
        let (v, home) = (Split::new(self.v), &fs.home);
        let motion = Split::new(&mut fs.motion);
        crew.chunks(&mut fs.all, PIECE, |k, some| {
            // No point is carried by two frames.
            let own = unsafe { motion.range(k * PIECE..k * PIECE + some.len()) };
            for (f, m) in some.iter_mut().zip(own).filter(|(_, m)| m.hit || m.ahead) {
                if m.hit {
                    f.gained(m);
                }
                f.lead(x, home, &v, dt);
                (m.gain, m.hit, m.ahead) = (DVec3::ZERO, false, false);
            }
        });
    }
    /// Pass them on to these points only, for now.
    pub fn tell(&mut self, points: impl Iterator<Item = u32>, x: &[DVec3], dt: f64) {
        let fs = &mut *self.frames;
        for (f, m) in fs.all.iter_mut().zip(&mut fs.motion).filter(|(_, m)| m.hit) {
            f.gained(m);
            (m.gain, m.hit, m.ahead) = (DVec3::ZERO, false, true);
        }
        for i in points {
            let f = fs.on[i as usize];
            if f != FREE && fs.motion[f as usize].ahead {
                self.v[i as usize] = fs.all[f as usize].way(dt).of(i, x, &fs.home);
            }
        }
    }
}

/// Frames that one core takes at a time.
const PIECE: usize = 32;

/// What a push gives a thing: a change of its velocity and spin, for that angular momentum.
#[derive(Clone, Copy, Debug)]
pub struct Gift {
    dv: DVec3,
    dw: DVec3,
    l: DVec3,
}

/// What a push along one line does to each thing it moves.
#[derive(Clone, Copy, Debug, Default)]
pub struct Line {
    n: usize,
    part: [Part; 4],
}

/// One of them: the momentum and the moment that a unit push gives it, and what comes of those.
#[derive(Clone, Copy, Debug, Default)]
struct Part {
    who: u32,
    line: DVec3,
    lever: DVec3,
    dv: DVec3,
    dw: DVec3,
}

impl Line {
    /// Along `n`; and what the pair weighs along it (kg), 0 if nothing can move it.
    pub fn new(g: &Grip, n: DVec3, m: &Movers) -> (Self, f64) {
        let mut l = Line {
            n: g.holds().len(),
            ..Default::default()
        };
        let mut give = 0.0;
        for (c, h) in g.holds().iter().enumerate() {
            let ((line, lever), (inv, ease)) = (g.share(c, n), m.answers(h.who));
            let (dv, dw) = (line * inv, ease.of(lever));
            give += line.dot(dv) + lever.dot(dw);
            l.part[c] = Part {
                who: h.who,
                line,
                lever,
                dv,
                dw,
            };
        }
        (l, if give > 0.0 { 1.0 / give } else { 0.0 })
    }
    /// How fast the pair parts along it.
    #[inline]
    pub fn parting(&self, m: &Movers) -> f64 {
        self.part[..self.n].iter().fold(0.0, |u, p| {
            let (v, spin) = m.moves(p.who);
            u + v.dot(p.line) + spin.dot(p.lever)
        })
    }
    /// Write down what a push of `by` along it gives each.
    pub fn owe(&self, by: f64, to: &mut Dues<Gift>) {
        for p in &self.part[..self.n] {
            let (dv, dw, l) = (p.dv * by, p.dw * by, p.lever * by);
            to.add(p.who, Gift { dv, dw, l });
        }
    }
    #[inline]
    pub fn push(&self, m: &mut Movers, by: f64) {
        for p in &self.part[..self.n] {
            m.change(p.who, p.dv * by, p.dw * by, p.lever * by);
        }
    }
}
