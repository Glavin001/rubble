//! How the springs rub, and which of them the stops concern.
//!
//! A step rubs every spring once, and those that lean on what a stop pushes again with every turn
//! of the stops, and asks them each time whether their pair may meet now. One after the other:
//! that is what one core of a crash has most to do. So what it takes is kept close together,
//! apart from the rest of what is known of a spring, and written by all cores.

use super::press::{Name, Springs};
use super::rough::Rough;
use super::FINE;
use crate::crew::{Crew, Split};
use crate::frame::Ease;
use crate::grip::Grip;
use crate::movers::Movers;
use crate::simd::Wide;
use crate::wide;
use glam::{DMat3, DVec3};

/// A pair that presses, as its rubbing sees it.
#[derive(Clone, Copy, Debug)]
pub struct Slide {
    /// What it holds, by how many holds, and how each takes an impulse ([`Grip`]).
    who: [u32; 4],
    holds: u32,
    /// How often those had come to move otherwise when it last rubbed, and when it last said
    /// whether its pair may meet.
    seen: Option<u32>,
    asked: Option<u32>,
    line: [f64; 4],
    arm: [DVec3; 4],
    /// Out of the other's face; the gap, and the least of it that may be left (m).
    n: DVec3,
    gap: f64,
    floor: f64,
    /// How rough it is, the most it may rub with, and what it does (kg m/s); and how that changes
    /// the slide.
    rough: f64,
    most: f64,
    pub rub: DVec3,
    gives: Ease,
    twist: Option<DMat3>,
}

impl Slide {
    /// Of a pair with this grip and gap, `floor` of which must be left, that pushes with `now`.
    pub fn new(
        g: &Grip,
        (n, gap): (DVec3, f64),
        floor: f64,
        now: f64,
        rough: &Rough,
        m: &Movers,
    ) -> Self {
        let rough = rough.of(g);
        let mut s = Slide {
            who: [0; 4],
            holds: g.holds().len() as u32,
            seen: None,
            asked: None,
            line: [0.0; 4],
            arm: [DVec3::ZERO; 4],
            n,
            gap,
            floor,
            rough,
            most: rough * now,
            rub: DVec3::ZERO,
            gives: g.gives(|_, h| m.answers(h.who)),
            twist: g.twist(),
        };
        for (c, h) in g.holds().iter().enumerate() {
            (s.who[c], s.line[c], s.arm[c]) = (h.who, h.line, h.arm);
        }
        s
    }
    /// It pushes with `now` after all.
    pub fn pushed(&mut self, now: f64) {
        self.most = self.rough * now;
    }
    fn who(&self) -> &[u32] {
        &self.who[..self.holds as usize]
    }
    /// How often the things it leans on have come to move otherwise, all together.
    #[inline(always)]
    fn stirred(&self, stirs: &[u32]) -> u32 {
        let all = self.who().iter();
        all.fold(0, |n, &w| n.wrapping_add(stirs[w as usize]))
    }
    /// How fast the pair parts.
    #[inline(always)]
    fn parting(&self, m: &Movers) -> DVec3 {
        let mut u = DVec3::ZERO;
        for c in 0..self.holds as usize {
            let (v, spin) = m.moves(self.who[c]);
            u += v * self.line[c] + spin.cross(self.arm[c]);
        }
        let Some(how) = &self.twist else { return u };
        let whirl = (0..self.holds as usize).fold(DVec3::ZERO, |w, c| {
            w + m.moves(self.who[c]).0.cross(self.arm[c])
        });
        u + how.transpose() * whirl
    }
    /// Give the pair the impulse `j`.
    #[inline(always)]
    fn give(&self, m: &mut Movers, j: DVec3) {
        for c in 0..self.holds as usize {
            let (j, l) = match &self.twist {
                None => (j * self.line[c], self.arm[c].cross(j)),
                Some(how) => (j * self.line[c] + self.arm[c].cross(*how * j), DVec3::ZERO),
            };
            m.push(self.who[c], j, l);
        }
    }
    /// Rub with what keeps the pair from sliding, all along the way it slides, or with the most it
    /// may. Whether that changes its slide by enough to matter; if not it does nothing.
    #[inline(always)]
    fn rub(&mut self, m: &mut Movers) -> bool {
        if self.most <= 0.0 {
            return false;
        }
        let u = self.parting(m);
        let slide = u - self.n * u.dot(self.n);
        let give = slide.dot(self.gives.of(slide));
        if give <= 0.0 {
            return false;
        }
        let mass = slide.length_squared() / give;
        let mut to = self.rub - slide * mass;
        // A spring waits for what the one before it did: every root and division counts.
        let hard = to.length_squared();
        if hard > self.most * self.most {
            to *= self.most / hard.sqrt();
        }
        let (by, matters) = (to - self.rub, FINE * mass);
        if by.length_squared() < matters * matters {
            return false;
        }
        self.give(m, by);
        self.rub = to;
        true
    }
}

wide!(
    /// Rub each of these.
    fn rub = rub_all(all: &mut [Slide], m: &mut Movers)
);

#[inline(always)]
#[allow(clippy::extra_unused_type_parameters)] // Which registers: the compiler does the rest.
fn rub_all<W: Wide>(all: &mut [Slide], m: &mut Movers) {
    all.iter_mut().for_each(|s| _ = s.rub(m));
}

wide!(
    /// Rub those `which` whose things have moved otherwise since they last were. What this moves
    /// goes `to`.
    fn again = again_all(
        all: &mut [Slide],
        which: &[u32],
        stirs: &mut [u32],
        m: &mut Movers,
        to: &mut Vec<u32>,
    )
);

#[inline(always)]
#[allow(clippy::extra_unused_type_parameters)]
fn again_all<W: Wide>(
    all: &mut [Slide],
    which: &[u32],
    stirs: &mut [u32],
    m: &mut Movers,
    to: &mut Vec<u32>,
) {
    for &i in which {
        let s = &mut all[i as usize];
        if s.seen == Some(s.stirred(stirs)) {
            continue;
        }
        if s.rub(m) {
            for &w in s.who() {
                to.push(w);
                let n = &mut stirs[w as usize];
                *n = n.wrapping_add(1);
            }
        }
        s.seen = Some(s.stirred(stirs));
    }
}

wide!(
    /// Those `which` whose things have moved otherwise since they were last asked, and that come
    /// closer in `dt` than the gap that is kept.
    fn close = close_all(
        all: &mut [Slide],
        which: &[u32],
        stirs: &[u32],
        m: &Movers,
        dt: f64,
        say: &mut dyn FnMut(u32),
    )
);

#[inline(always)]
#[allow(clippy::extra_unused_type_parameters)]
fn close_all<W: Wide>(
    all: &mut [Slide],
    which: &[u32],
    stirs: &[u32],
    m: &Movers,
    dt: f64,
    say: &mut dyn FnMut(u32),
) {
    for &i in which {
        let s = &mut all[i as usize];
        let stirred = Some(s.stirred(stirs));
        if s.asked == stirred {
            continue;
        }
        s.asked = stirred;
        if s.gap + s.parting(m).dot(s.n) * dt < s.floor {
            say(i);
        }
    }
}

/// Shelves that one core takes at a time, where there is little to do for each.
const SHELVES: usize = 32;

impl Springs {
    /// Which springs lean on anything that the stops push on (`hit`).
    pub fn find(&mut self, hit: impl Fn(u32) -> bool + Sync, crew: &Crew) {
        let all: usize = self.shelves.iter().map(|s| s.slides.len()).sum();
        crew.over(all / 50)
            .chunks(&mut self.shelves, SHELVES, |_, some| {
                for s in some {
                    s.near.clear();
                    let all = (0..).zip(&s.slides);
                    let hit = all.filter(|(_, s)| s.who().iter().any(|&w| hit(w)));
                    s.near.extend(hit.map(|(i, _)| i));
                }
            });
    }

    /// These of so many `things` have come to move otherwise.
    pub fn stir(&mut self, moved: &[u32], things: usize) {
        self.stirs.resize(things, 0);
        for &w in moved {
            let n = &mut self.stirs[w as usize];
            *n = n.wrapping_add(1);
        }
    }

    /// Those that were found, whose things have moved otherwise since they were last asked, and
    /// that come closer in `dt` than the gap that is kept: their blocks, names and gauges.
    pub fn threatened(&mut self, m: &Movers, dt: f64, to: &mut Vec<(u32, Name, f64)>, crew: &Crew) {
        let stirs = &self.stirs;
        let near: usize = self.shelves.iter().map(|s| s.near.len()).sum();
        let pieces = self.shelves.len().div_ceil(SHELVES);
        let shelves = Split::new(&mut self.shelves);
        let n = shelves.len();
        crew.over(near / 30)
            .desks(&mut self.threats, pieces, |k, to| {
                to.clear();
                let own = k * SHELVES..((k + 1) * SHELVES).min(n);
                // Each piece has shelves of its own.
                for (k, s) in own.clone().zip(unsafe { shelves.range(own) }) {
                    let (pressing, all) = (&s.pressing, &s.all);
                    close(&mut s.slides, &s.near, stirs, m, dt, &mut |i| {
                        let spring = &all[pressing[i as usize].spring as usize];
                        to.push((k as u32, spring.name, spring.touch));
                    });
                }
            });
        to.clear();
        to.extend(self.threats[..pieces].iter().flatten());
    }

    /// Rub anew those that were found and whose things have moved otherwise since they last were,
    /// for they slide otherwise now: left alone, what lies on the ground would walk, a hair with
    /// every stop somewhere in it. The things that this moves go `to`. Whether there were any.
    pub fn rub(&mut self, m: &mut Movers, to: &mut Vec<u32>) -> bool {
        let known = to.len();
        for s in self.shelves.iter_mut().filter(|s| !s.near.is_empty()) {
            again(&mut s.slides, &s.near, &mut self.stirs, m, to);
        }
        to.len() > known
    }
}
