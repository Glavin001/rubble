//! Members: rails, pillars, sills. A chain of stations (frames) joined by lengths of real
//! section, each of which stretches, bends, shears, twists, yields and folds.
//!
//! A length's shape is six numbers: how long it is, how far its ends have twisted against each
//! other, and how far each end has turned from the line between them, two ways. None of them
//! changes when the whole moves or turns, and the forces are exactly the slopes of the work in
//! them, so momentum and spin are kept whatever the metal does.
//!
//! What those six cost the metal is [`crate::span`]'s business.

use crate::crew::{Crew, Split};
use crate::fiber::MOST;
use crate::fold::Law;
use crate::frame::{Frames, Mass};
use crate::joint::Brace;
use crate::material::Material;
use crate::model::Model;
use crate::ring::{self, Ring, Share, Slope};
use crate::section::Shape;
use crate::sheet::Tally;
use crate::simd::{Wide, L};
use crate::span::{Six, Span, Tried, UNTRIED};
use crate::swing::{End, Turned, Twisted};
use crate::wide;
use glam::{DMat3, DVec3};

#[derive(Clone, Debug)]
pub struct Beam {
    /// The bodies at its ends.
    pub ends: [u32; 2],
    /// Where its ends were in the model, and its axes: along it, and the section's y and z.
    home: [DVec3; 2],
    axes: DMat3,
    pub part: u16,
    pub span: Span,
    turned: [Turned; 2],
    twisted: Twisted,
    /// Its share of its two bodies, the squared frequency a step can carry, and its shape when
    /// last its pitch was reckoned.
    shares: [Share; 2],
    most: f64,
    seen: Six,
    /// How much harder it made each of its bodies to turn, to be as stiff as it is (kg m²).
    extra: f64,
    /// The six numbers, what they met, and the damping's part, a step ago.
    pose: Six,
    push: Six,
    drag: Six,
}

#[derive(Clone, Debug, Default)]
pub struct Beams {
    pub all: Vec<Beam>,
    /// What each does to its two bodies: a push, and a turn about the frame's centre.
    pulls: Vec<[[DVec3; 2]; 2]>,
    /// The lengths that end at each body, and which of their ends that is.
    at: Vec<Vec<[u32; 2]>>,
    tallies: Vec<Tally>,
}

/// Lengths, and bodies, that one core takes at a time.
const PIECE: usize = 12;
const BODIES: usize = 128;

impl Beams {
    /// The model's members, and the mass each gives its two bodies.
    pub fn new(m: &Model) -> (Beams, Vec<Vec<Mass>>) {
        let mut masses = vec![Vec::new(); m.bodies.len()];
        let all: Vec<Beam> = m
            .members
            .iter()
            .map(|b| {
                let home = b.at.map(DVec3::from);
                let span = home[1] - home[0];
                let length = span.length();
                let material = &m.materials[b.material as usize];
                let e1 = span / length;
                let side = DVec3::from(b.side);
                let e2 = (side - e1 * side.dot(e1)).normalize();
                assert!(e2.is_finite(), "a member's side runs along it");
                let axes = DMat3::from_cols(e1, e2, e1.cross(e2));
                let section = &m.sections[b.section as usize];
                let mut shape = Shape::new(section, material, 0.5 * length);
                if m.resolved {
                    shape.strips.iter_mut().for_each(|s| s.law = Law::NEVER);
                }
                assert!(
                    shape.strips.len() <= MOST * L,
                    "a section of more than {} walls: merge the shortest",
                    MOST * L / 4
                );
                let volume = shape.area * length;
                let kg = 0.5 * volume * material.density;
                // Each half goes with its end as a solid piece.
                let middle = shape.middle;
                let [zz, yy, yz] = [
                    shape.bend[0] / shape.area - middle.y * middle.y,
                    shape.bend[1] / shape.area - middle.x * middle.x,
                    shape.bend[2] / shape.area - middle.x * middle.y,
                ];
                let along = length * length / 48.0;
                let own = DMat3::from_cols(
                    DVec3::new(yy + zz, 0.0, 0.0),
                    DVec3::new(0.0, along + zz, -yz),
                    DVec3::new(0.0, -yz, along + yy),
                );
                let inertia = axes * own * axes.transpose() * kg;
                for (k, &body) in b.ends.iter().enumerate() {
                    let at = [0.25, 0.75][k] * length;
                    let at = home[0] + axes * DVec3::new(at, middle.x, middle.y);
                    masses[body as usize].push(Mass { kg, at, inertia });
                }
                Beam {
                    ends: b.ends,
                    home,
                    axes,
                    part: b.part,
                    span: Span::new(&shape, material, b.material, length),
                    turned: [Turned::NONE; 2],
                    twisted: Twisted::NONE,
                    shares: Default::default(),
                    most: f64::INFINITY,
                    seen: straight(length),
                    extra: 0.0,
                    pose: [length, 0.0, 0.0, 0.0, 0.0, 0.0],
                    push: [0.0; 6],
                    drag: [0.0; 6],
                }
            })
            .collect();
        let pulls = vec![[[DVec3::ZERO; 2]; 2]; all.len()];
        let mut at = vec![Vec::new(); m.bodies.len()];
        for (k, b) in (0..).zip(&all) {
            (0..2).for_each(|e| at[b.ends[e] as usize].push([k, e as u32]));
        }
        let beams = Beams {
            all,
            pulls,
            at,
            tallies: Vec::new(),
        };
        (beams, masses)
    }

    /// Every member's pull on its bodies, which nothing has pulled on yet this step.
    pub fn forces(
        &mut self,
        frames: &mut Frames,
        m: &[Material],
        dt: f64,
        damping: f64,
        crew: &Crew,
    ) -> Tally {
        self.tallies
            .resize(self.all.len().div_ceil(PIECE), Tally::default());
        let (pulls, tallies) = (Split::new(&mut self.pulls), Split::new(&mut self.tallies));
        let still = &*frames;
        crew.chunks(&mut self.all, PIECE, |k, some| {
            // Each length has places of its own.
            let pulls = unsafe { pulls.range(k * PIECE..k * PIECE + some.len()) };
            unsafe { *tallies.at(k) = forces(some, still, pulls, m, dt, damping) };
        });
        let (pulls, at) = (&self.pulls, &self.at);
        crew.chunks(&mut frames.parts, BODIES, |k, some| {
            for (p, at) in some.iter_mut().zip(&at[k * BODIES..]) {
                (p.force, p.torque) = (DVec3::ZERO, DVec3::ZERO);
                for &[b, end] in at {
                    let [f, t] = pulls[b as usize][end as usize];
                    p.force += f;
                    p.torque += t;
                }
            }
        });
        let mut all = Tally::default();
        self.tallies.iter().for_each(|t| all.add(t));
        all
    }

    /// Soften what a step of squared frequency `most` (1/s²) cannot carry.
    ///
    /// Turning goes first: a station may be made harder to turn, which leaves every member as
    /// stiff as its metal and hardly slows a car's own turning. What is left over softens.
    ///
    /// `taken`: the share of that which other things have at each body. Once `started`, they hold
    /// what they held, and how hard stations are to turn stays: were one to get easier, it would
    /// have to turn faster, with energy from nowhere. The energy let go of (J).
    pub fn fit(&mut self, frames: &mut Frames, most: f64, taken: &[f64], started: bool) -> f64 {
        let mut let_go = 0.0;
        let share = shares(&self.all, frames);
        let mut more = vec![0.0; frames.parts.len()];
        for b in &mut self.all {
            b.shares = b.ends_of(frames, &share);
            let ring = b.straight();
            let [i, j] = b.ends.map(|e| taken[e as usize]);
            let most = most * (1.0 - i.max(j));
            let room = 0.5 * most;
            if !started {
                // Where turning adds no more than a third to what swaying asks, more would not
                // help.
                let enough = room.max(1.3 * ring.bend(f64::INFINITY));
                if ring.bend(0.0) > enough {
                    let (mut lo, mut hi) = (1e-9f64, 1e3f64);
                    for _ in 0..40 {
                        let mid = (lo * hi).sqrt();
                        if ring.bend(mid) > enough {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    b.extra = hi;
                }
                b.ends.iter().for_each(|&f| more[f as usize] += b.extra);
            }
            let bend = ring.bend(b.extra);
            let stiff = (room / bend).min(1.0);
            let firm = ((most - stiff * bend) / (stiff * ring.stretch())).min(1.0);
            b.most = most;
            if started {
                b.weigh(frames, &share);
                let l = b.look(frames);
                // As in every step: it wears by its shape once that has changed enough.
                let mut worn = [1.0, 1.0];
                if b.seen != straight(b.span.length) || ring::changed(&b.seen, &l.pose) {
                    worn = b.worn(&l, [stiff, firm], worn);
                    b.seen = l.pose;
                }
                let_go += b.span.refit([stiff, firm], worn);
            } else {
                b.span.soften(stiff, firm);
                b.seen = b.pose;
            }
        }
        if !started {
            frames.weigh_down(&more);
            let all = self.all.iter_mut();
            all.for_each(|b| b.weigh(frames, &share));
        }
        let_go
    }

    /// The largest squared frequency any member rings at with its metal's true stiffness.
    pub fn stiffest(&self, frames: &Frames) -> f64 {
        let share = shares(&self.all, frames);
        let each = self.all.iter().map(|b| {
            let b = Beam {
                shares: b.ends_of(frames, &share),
                ..b.clone()
            };
            let r = b.straight();
            r.bend(0.0) + r.stretch()
        });
        each.fold(0.0, f64::max)
    }

    /// The least of its own stiffness any member has, bending and stretching.
    pub fn softest(&self) -> [f64; 2] {
        self.all.iter().fold([1.0f64; 2], |[a, b], m| {
            [a.min(m.span.stiff), b.min(m.span.stiff * m.span.firm)]
        })
    }
}

impl Beam {
    /// Its share of what its bodies were made harder to turn by.
    fn weigh(&mut self, frames: &Frames, share: &[f64]) {
        for (s, &k) in self.shares.iter_mut().zip(&self.ends) {
            let more = frames.parts[k as usize].extra / share[k as usize];
            s.inertia += DMat3::from_diagonal(DVec3::splat(more));
        }
    }
    /// The most any strip of it has flowed, and folded.
    pub fn strain(&self) -> [f32; 2] {
        self.span.strain()
    }
    /// Its pull (N), twist (N m) and bending moments at its ends, about y and z (N m).
    pub fn load(&self) -> [f64; 6] {
        self.push
    }
    pub fn at(&self, end: usize) -> DVec3 {
        self.home[end]
    }
    /// What it adds where something else holds its two bodies together too: a plate welded to
    /// both, say. It cannot bend then, but the plate's welds do not carry all that passes
    /// between them.
    pub fn brace(&self) -> Brace {
        let (middle, firm, turning) = self.span.strength();
        let half = DVec3::new(0.5 * self.span.length, middle.x, middle.y);
        Brace {
            bodies: self.ends,
            at: self.home[0] + self.axes * half,
            firm,
            turning: self.axes * turning * self.axes.transpose(),
        }
    }
    /// Its share of its two bodies: `n` lengths share each.
    fn ends_of(&self, frames: &Frames, n: &[f64]) -> [Share; 2] {
        [0, 1].map(|k| {
            let body = self.ends[k] as usize;
            let (p, n) = (&frames.parts[body], n[body]);
            let i = p.mass.inertia;
            let line = 1e-6 * (i.x_axis.x + i.y_axis.y + i.z_axis.z);
            let inertia = (i + DMat3::from_diagonal(DVec3::splat(line))) * (1.0 / n);
            Share {
                light: if p.fixed { 0.0 } else { n / p.mass.kg },
                inertia: if p.fixed { DMat3::ZERO } else { inertia },
                arm: self.home[k] - p.mass.at,
            }
        })
    }
    /// How it rings when straight.
    fn straight(&self) -> Ring {
        let slopes = ring::straight(&self.axes, self.span.length, &self.shares);
        Ring::new(&self.span, &self.shares, &slopes)
    }
    /// How it lies between its two frames.
    #[inline(always)]
    fn look<'a>(&mut self, frames: &'a Frames) -> Look<'a> {
        let on = |k: usize| frames.parts[self.ends[k] as usize].frame as usize;
        let (fa, fb) = (&frames.all[on(0)], &frames.all[on(1)]);
        let arms = [
            fa.stands * (self.home[0] - fa.home),
            fb.stands * (self.home[1] - fb.home),
        ];
        let line = (fb.x + arms[1]) - (fa.x + arms[0]);
        let long = line.length();
        let e = line / long;
        let [a, c] = [fa, fb].map(|f| {
            let m = f.stands * self.axes;
            [m.x_axis, m.y_axis, m.z_axis]
        });
        let [ta, tb] = &mut self.turned;
        let (ea, eb) = (ta.end(a, e), tb.end(c, e));
        let (twist, by_twist) = self.twisted.between(a, c);
        let pose = [long, twist, ea.turn[0], ea.turn[1], eb.turn[0], eb.turn[1]];
        Look {
            stands: [&fa.stands, &fb.stands],
            arms,
            e,
            long,
            on: [ea, eb],
            by_twist,
            pose,
        }
    }
    /// It is no longer the shape its stiffness, `stiff` and `firm` as [`Span::soften`] has them,
    /// was fitted to a step for: how much of that it can keep, and sideways, of what it had.
    #[cold]
    fn worn(&self, l: &Look, [stiff, firm]: [f64; 2], [left, sway]: [f64; 2]) -> [f64; 2] {
        let zero = DVec3::ZERO;
        let turns = |k: usize, i: usize| -> Slope {
            let lean = l.on[k].by_line[i];
            let push = (lean - l.e * lean.dot(l.e)) / l.long;
            let mut turn = [zero; 2];
            turn[k] = l.on[k].by_frame[i];
            [[-push, push], turn]
        };
        let mut slopes = [
            [[-l.e, l.e], [zero, zero]],
            [[zero, zero], [-l.by_twist, l.by_twist]],
            turns(0, 0),
            turns(0, 1),
            turns(1, 0),
            turns(1, 1),
        ];
        for [pull, turn] in &mut slopes {
            for k in 0..2 {
                let own = l.stands[k].transpose();
                turn[k] = own * turn[k] + self.shares[k].arm.cross(own * pull[k]);
            }
        }
        let ring = Ring::new(&self.span, &self.shares, &slopes);
        let [bend, sways] = ring.apart();
        // Pushed sideways it rings faster the shorter it gets, and that alone must soften:
        // packed metal still has to hold what presses on its ends.
        let (all, room) = (stiff * (bend + firm * ring.stretch()), 0.75 * self.most);
        let left = left.min(room / all);
        let short = (l.long / self.span.length).powi(2).min(1.0);
        [
            left,
            sway.min((self.most - left * all) / (stiff * left * short * sways)),
        ]
    }
}

/// The six numbers of one that is as it was made.
fn straight(length: f64) -> Six {
    [length, 0.0, 0.0, 0.0, 0.0, 0.0]
}

/// How a member lies: from its frames' middles to its ends, the way from one end to the other and
/// how far that is, how its ends lean on that and what twists it; its six numbers.
struct Look<'a> {
    stands: [&'a DMat3; 2],
    arms: [DVec3; 2],
    e: DVec3,
    long: f64,
    on: [End; 2],
    by_twist: DVec3,
    pose: Six,
}

/// How many members share each body's mass.
fn shares(all: &[Beam], frames: &Frames) -> Vec<f64> {
    let mut n = vec![0.0; frames.parts.len()];
    all.iter()
        .flat_map(|b| b.ends)
        .for_each(|f| n[f as usize] += 1.0);
    n
}

wide!(
    fn forces = every(
        all: &mut [Beam],
        frames: &Frames,
        pulls: &mut [[[DVec3; 2]; 2]],
        materials: &[Material],
        dt: f64,
        damping: f64,
    ) -> Tally
);

#[inline(always)]
fn every<W: Wide>(
    all: &mut [Beam],
    frames: &Frames,
    pulls: &mut [[[DVec3; 2]; 2]],
    materials: &[Material],
    dt: f64,
    damping: f64,
) -> Tally {
    let (mut tally, mut now) = (Tally::default(), UNTRIED);
    for (b, pull) in all.iter_mut().zip(pulls) {
        *pull = one::<W>(b, frames, materials, dt, damping, &mut tally, &mut now);
    }
    tally
}

#[inline(always)]
fn one<W: Wide>(
    b: &mut Beam,
    frames: &Frames,
    materials: &[Material],
    dt: f64,
    damping: f64,
    tally: &mut Tally,
    now: &mut Tried,
) -> [[DVec3; 2]; 2] {
    let l = b.look(frames);
    let (pose, long, e) = (l.pose, l.long, l.e);
    if ring::changed(&b.seen, &pose) {
        let s = &b.span;
        let worn = b.worn(&l, [s.stiff, s.firm], [s.left, s.sway]);
        [b.span.left, b.span.sway] = worn;
        b.seen = pose;
    }
    let (push, elastic, heat) = b.span.answer::<W>(&pose, materials, dt, now);
    tally.elastic += elastic;
    tally.plastic += heat;
    // The metal's damping, on the six numbers: it can neither push nor turn the whole.
    let mut all = [0.0; 6];
    let mut heat = 0.0;
    for k in 0..6 {
        let drag = (push[k] - b.push[k]) * damping;
        heat += (drag + b.drag[k]) * (pose[k] - b.pose[k]);
        b.drag[k] = drag;
        all[k] = push[k] + drag;
    }
    (b.pose, b.push) = (pose, push);
    tally.damped += 0.5 * heat;

    let Look {
        on: [ea, eb],
        arms,
        by_twist,
        ..
    } = l;
    let [pull, twist, a2, a3, b2, b3] = all;
    let lean = ea.by_line[0] * a2 + ea.by_line[1] * a3 + eb.by_line[0] * b2 + eb.by_line[1] * b3;
    let force = -(e * pull + (lean - e * lean.dot(e)) / long);
    let turn_a = -(ea.by_frame[0] * a2 + ea.by_frame[1] * a3 + by_twist * twist);
    let turn_b = -(eb.by_frame[0] * b2 + eb.by_frame[1] * b3 - by_twist * twist);
    [
        [-force, turn_a + arms[0].cross(-force)],
        [force, turn_b + arms[1].cross(force)],
    ]
}
