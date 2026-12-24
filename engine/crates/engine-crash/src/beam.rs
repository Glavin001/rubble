//! Members: rails, pillars, sills. A chain of stations (frames) joined by lengths of real
//! section, each of which stretches, bends, shears, twists, yields and folds.
//!
//! A length's shape is six numbers: how long it is, how far its ends have twisted against each
//! other, and how far each end has turned from the line between them, two ways. None of them
//! changes when the whole moves or turns, and the forces are exactly the slopes of the work in
//! them, so momentum and spin are kept whatever the metal does.
//!
//! What those six cost the metal is [`crate::span`]'s business.

use crate::fiber::MOST;
use crate::fold::Law;
use crate::frame::{Frames, Mass};
use crate::material::Material;
use crate::model::Model;
use crate::section::Shape;
use crate::sheet::Tally;
use crate::simd::{Wide, L};
use crate::span::{Six, Span};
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
    /// The six numbers, what they met, and the damping's part, a step ago.
    pose: Six,
    push: Six,
    drag: Six,
}

#[derive(Clone, Debug, Default)]
pub struct Beams {
    pub all: Vec<Beam>,
}

/// θ/sin θ and its slope against c = cos θ.
#[inline(always)]
fn swing(c: f64) -> (f64, f64) {
    let u = 1.0 - c;
    if u < 0.01 {
        let f = 1.0 + u * (1.0 / 3.0 + u * (2.0 / 15.0 + u * (2.0 / 35.0 + u * 8.0 / 315.0)));
        let d = 1.0 / 3.0 + u * (4.0 / 15.0 + u * (6.0 / 35.0 + u * 32.0 / 315.0));
        return (f, -d);
    }
    let c = c.max(-0.999);
    let s2 = 1.0 - c * c;
    let f = c.acos() / s2.sqrt();
    (f, (c * f - 1.0) / s2)
}

impl Beams {
    /// The model's members, and the mass each gives its two bodies.
    pub fn new(m: &Model) -> (Beams, Vec<Vec<Mass>>) {
        let mut masses = vec![Vec::new(); m.bodies.len()];
        let all = m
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
                let walls = &m.sections[b.section as usize].walls;
                let mut shape = Shape::new(walls, material, 0.5 * length);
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
                    pose: [length, 0.0, 0.0, 0.0, 0.0, 0.0],
                    push: [0.0; 6],
                    drag: [0.0; 6],
                }
            })
            .collect();
        (Beams { all }, masses)
    }

    /// Add every member's pull to its frames.
    pub fn forces(&mut self, frames: &mut Frames, m: &[Material], dt: f64, damping: f64) -> Tally {
        forces(&mut self.all, frames, m, dt, damping)
    }

    /// Soften what a step of squared frequency `most` (1/s²) cannot carry.
    ///
    /// Turning goes first: a station may be made harder to turn, which leaves every member as
    /// stiff as its metal and hardly slows a car's own turning. What is left over softens.
    pub fn fit(&mut self, frames: &mut Frames, most: f64, started: bool) {
        let share = shares(&self.all, frames);
        let mut more = vec![0.0; frames.parts.len()];
        for b in &mut self.all {
            let ring = Ring::new(b, frames, &share);
            let room = 0.5 * most;
            // Where turning adds no more than a third to what swaying asks, more would not help.
            let enough = room.max(1.3 * ring.bend(f64::INFINITY));
            let mut extra = 0.0;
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
                extra = hi;
            }
            b.ends.iter().for_each(|&f| more[f as usize] += extra);
            let bend = ring.bend(extra);
            let stiff = (room / bend).min(1.0);
            let firm = ((most - stiff * bend) / (stiff * ring.stretch())).min(1.0);
            b.span.soften(stiff, firm);
        }
        frames.weigh_down(&more, started);
    }

    /// The largest squared frequency any member rings at with its metal's true stiffness.
    pub fn stiffest(&self, frames: &Frames) -> f64 {
        let share = shares(&self.all, frames);
        let each = self.all.iter().map(|b| {
            let r = Ring::new(b, frames, &share);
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
    /// The most any strip of it has flowed, and folded.
    pub fn strain(&self) -> [f32; 2] {
        let [a, b] = &self.span.slices;
        [a.strain().max(b.strain()), a.folded().max(b.folded())]
    }
    /// Its pull (N), twist (N m) and bending moments at its ends, about y and z (N m).
    pub fn load(&self) -> [f64; 6] {
        self.push
    }
    pub fn at(&self, end: usize) -> DVec3 {
        self.home[end]
    }
}

/// How many members share each body's mass.
fn shares(all: &[Beam], frames: &Frames) -> Vec<f64> {
    let mut n = vec![0.0; frames.parts.len()];
    all.iter()
        .flat_map(|b| b.ends)
        .for_each(|f| n[f as usize] += 1.0);
    n
}

/// How a straight member rings against its share of its two bodies' mass. Members' own top
/// pitches bound the whole's (the element theorem), however the mass is shared out, and whatever
/// its bodies are welded to: welds may break.
struct Ring {
    /// For each of stretch, twist, S-bending ×2 and C-bending ×2, scaled by the root of its
    /// stiffness: the push on each end, and the turn about its frame's centre.
    pull: [[DVec3; 2]; 6],
    turn: [[DVec3; 2]; 6],
    light: [f64; 2],
    inertia: [DMat3; 2],
}

impl Ring {
    fn new(b: &Beam, frames: &Frames, share: &[f64]) -> Ring {
        let m = &b.span;
        let (l, e, g) = (m.length, m.young, m.shear);
        let [e1, e2, e3] = [b.axes.x_axis, b.axes.y_axis, b.axes.z_axis];
        let s = |bend: f64, web: f64| {
            1.0 / (l / (12.0 * e * bend.max(1e-30)) + 1.0 / (g * web.max(1e-30) * l))
        };
        let area = m.volume / l;
        let stiffness = [
            e * area / l,
            g * (m.cell + m.flat) / l,
            s(m.bend[0], m.webs[0]),
            s(m.bend[1], m.webs[1]),
            e * m.bend[0] / l,
            e * m.bend[1] / l,
        ];
        let zero = DVec3::ZERO;
        // Pushes on a and b, turns of a and b, for a unit of each number's effort.
        let shapes = [
            ([-e1, e1], [zero, zero]),
            ([zero, zero], [-e1, e1]),
            ([-e3 / l, e3 / l], [e2 * 0.5, e2 * 0.5]),
            ([e2 / l, -e2 / l], [e3 * 0.5, e3 * 0.5]),
            ([zero, zero], [-e2, e2]),
            ([zero, zero], [-e3, e3]),
        ];
        let mut r = Ring {
            pull: [[zero; 2]; 6],
            turn: [[zero; 2]; 6],
            light: [0.0; 2],
            inertia: [DMat3::ZERO; 2],
        };
        for k in 0..2 {
            let p = &frames.parts[b.ends[k] as usize];
            let n = share[b.ends[k] as usize];
            if !p.fixed {
                r.light[k] = n / p.mass.kg;
                let i = p.mass.inertia;
                let line = 1e-6 * (i.x_axis.x + i.y_axis.y + i.z_axis.z);
                r.inertia[k] = (i + DMat3::from_diagonal(DVec3::splat(line))) * (1.0 / n);
            }
            let arm = b.home[k] - p.mass.at;
            for j in 0..6 {
                let by = stiffness[j].sqrt();
                r.pull[j][k] = shapes[j].0[k] * by;
                r.turn[j][k] = (shapes[j].1[k] + arm.cross(shapes[j].0[k])) * by;
            }
        }
        r
    }
    /// The top squared frequency of the numbers `of`, with `extra` inertia at each end.
    fn top(&self, of: std::ops::Range<usize>, extra: f64) -> f64 {
        let give = [0, 1].map(|k| {
            if self.light[k] == 0.0 || extra == f64::INFINITY {
                DMat3::ZERO
            } else {
                (self.inertia[k] + DMat3::from_diagonal(DVec3::splat(extra))).inverse()
            }
        });
        let mut m = [[0.0; 6]; 6];
        for i in of.clone() {
            for j in of.clone() {
                m[i][j] = (0..2)
                    .map(|k| {
                        self.pull[i][k].dot(self.pull[j][k]) * self.light[k]
                            + self.turn[i][k].dot(give[k] * self.turn[j][k])
                    })
                    .sum();
            }
        }
        // Power iteration: symmetric, and at most five wide.
        let mut v = [1.0, 0.9, 1.1, 0.8, 1.2, 0.7];
        let mut top = 0.0;
        for _ in 0..60 {
            let mut w = [0.0; 6];
            for i in of.clone() {
                w[i] = of.clone().map(|j| m[i][j] * v[j]).sum();
            }
            top = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if top == 0.0 {
                return 0.0;
            }
            v = w.map(|x| x / top);
        }
        // It closes in from below.
        1.02 * top
    }
    fn bend(&self, extra: f64) -> f64 {
        self.top(1..6, extra)
    }
    fn stretch(&self) -> f64 {
        self.top(0..1, 0.0)
    }
}

wide!(
    fn forces = every(
        all: &mut [Beam],
        frames: &mut Frames,
        materials: &[Material],
        dt: f64,
        damping: f64,
    ) -> Tally
);

#[inline(always)]
fn every<W: Wide>(
    all: &mut [Beam],
    frames: &mut Frames,
    materials: &[Material],
    dt: f64,
    damping: f64,
) -> Tally {
    let mut tally = Tally::default();
    for b in all {
        one::<W>(b, frames, materials, dt, damping, &mut tally);
    }
    tally
}

/// The slopes of an end's two turns against the frame's turning and the line's direction.
struct End {
    turn: [f64; 2],
    by_frame: [DVec3; 2],
    by_line: [DVec3; 2],
}

/// How far an end's axes stand from the line `e`, about its own y and z.
#[inline(always)]
fn end(a: &DMat3, e: DVec3) -> End {
    let (f, d) = swing(a.x_axis.dot(e));
    let (y, z) = (a.y_axis.dot(e), a.z_axis.dot(e));
    let (over, along) = (a.x_axis.cross(e), a.x_axis);
    End {
        turn: [f * z, -f * y],
        by_frame: [
            a.z_axis.cross(e) * f + over * (d * z),
            a.y_axis.cross(e) * -f - over * (d * y),
        ],
        by_line: [
            a.z_axis * f + along * (d * z),
            a.y_axis * -f - along * (d * y),
        ],
    }
}

#[inline(always)]
fn one<W: Wide>(
    b: &mut Beam,
    frames: &mut Frames,
    materials: &[Material],
    dt: f64,
    damping: f64,
    tally: &mut Tally,
) {
    let on = |k: usize| frames.parts[b.ends[k] as usize].frame as usize;
    let (fa, fb) = (&frames.all[on(0)], &frames.all[on(1)]);
    let arms = [
        fa.stands * (b.home[0] - fa.home),
        fb.stands * (b.home[1] - fb.home),
    ];
    let line = (fb.x + arms[1]) - (fa.x + arms[0]);
    let long = line.length();
    let e = line / long;
    let (a, c) = (fa.stands * b.axes, fb.stands * b.axes);
    let (ea, eb) = (end(&a, e), end(&c, e));
    let across = a.z_axis.cross(c.y_axis) - a.y_axis.cross(c.z_axis);
    let level = a.y_axis.cross(c.y_axis) + a.z_axis.cross(c.z_axis);
    let sin = a.z_axis.dot(c.y_axis) - a.y_axis.dot(c.z_axis);
    let cos = a.y_axis.dot(c.y_axis) + a.z_axis.dot(c.z_axis);
    let twist = sin.atan2(cos);
    let by_twist = (across * cos - level * sin) / (sin * sin + cos * cos).max(1e-12);

    let pose = [long, twist, ea.turn[0], ea.turn[1], eb.turn[0], eb.turn[1]];
    let (push, elastic, heat) = b.span.answer::<W>(&pose, materials, dt);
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

    let [pull, twist, a2, a3, b2, b3] = all;
    let lean = ea.by_line[0] * a2 + ea.by_line[1] * a3 + eb.by_line[0] * b2 + eb.by_line[1] * b3;
    let force = -(e * pull + (lean - e * lean.dot(e)) / long);
    let turn_a = -(ea.by_frame[0] * a2 + ea.by_frame[1] * a3 + by_twist * twist);
    let turn_b = -(eb.by_frame[0] * b2 + eb.by_frame[1] * b3 - by_twist * twist);
    for (k, f, t) in [(0, -force, turn_a), (1, force, turn_b)] {
        frames.push(b.ends[k], f, t + arms[k].cross(f));
    }
}
