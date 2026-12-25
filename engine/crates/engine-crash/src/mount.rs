//! Mounts: rubber, bushings, hinges, latches, springs. Six numbers say how far the two sides have
//! shifted and turned against each other; forces are the slopes of the energy in them, put on both
//! sides at the same place, so momentum and spin are exact. Each way it moves it can yield, and
//! after enough work of that it breaks.

use crate::frame::Frames;
use crate::model::{Anchor, Model, Mount};
use crate::sheet::Tally;
use glam::{DMat3, DQuat, DVec3};

/// Shifts along its axes (m), and twice the vector of the turn (rad while small).
type Six = [f64; 6];

#[derive(Clone, Debug)]
pub struct Held {
    pub what: Mount,
    body: u32,
    other: Anchor,
    /// Where it is and its axes, in the model.
    home: DVec3,
    axes: DMat3,
    /// Its stiffness and its damper in the step, and where it is slack once it yielded.
    stiff: Six,
    damper: Six,
    slack: Six,
    /// How firm its stops are, and how far yielding moved them.
    stop: Six,
    shoved: Six,
    /// The six numbers, what they met and the damping's part, a step ago; and the turn.
    pose: Six,
    push: Six,
    drag: Six,
    turn: DQuat,
    /// The work of yielding so far (J).
    pub worked: f64,
    pub broken: bool,
}

/// Squared frequency times the step's square that mounts may have of what a step can carry (4),
/// beside the metal's and contact's.
const SHARE: f64 = 0.2;

pub fn all(m: &Model) -> Vec<Held> {
    let each = m.mounts.iter().map(|&what| {
        let (body, other) = match what.ends {
            [Anchor::Body(b), o] | [o, Anchor::Body(b)] => (b, o),
            _ => panic!("a mount between two points: tie one to a body"),
        };
        let home = match other {
            Anchor::Point(i) => m.points[i as usize].into(),
            Anchor::Body(_) => what.at.into(),
        };
        let x = DVec3::from(what.axes[0]).normalize();
        let y = DVec3::from(what.axes[1]);
        let y = (y - x * y.dot(x)).normalize();
        assert!(y.is_finite(), "a mount's two axes are the same");
        Held {
            what,
            body,
            other,
            home,
            axes: DMat3::from_cols(x, y, x.cross(y)),
            stiff: [0.0; 6],
            damper: [0.0; 6],
            slack: what.slack,
            stop: [0.0; 6],
            shoved: [0.0; 6],
            pose: [0.0; 6],
            push: [0.0; 6],
            drag: [0.0; 6],
            turn: DQuat::IDENTITY,
            worked: 0.0,
            broken: false,
        }
    });
    each.collect()
}

/// Give every mount its stiffness, or what a step of `dt` can carry of it.
pub fn fit(all: &mut [Held], frames: &Frames, mass: &[f64], dt: f64) {
    let mut n = vec![0.0; frames.parts.len()];
    for h in all.iter() {
        n[h.body as usize] += 1.0;
        if let Anchor::Body(b) = h.other {
            n[b as usize] += 1.0;
        }
    }
    for h in all {
        // How far a unit of push and of turning move each side, at most; whatever it is welded
        // to counts for nothing, as that may come off.
        let give = |b: u32| {
            let p = &frames.parts[b as usize];
            if p.fixed {
                return [0.0; 2];
            }
            let i = p.firm.inertia;
            let trace = |m: DMat3| m.x_axis.x + m.y_axis.y + m.z_axis.z;
            let line = DMat3::from_diagonal(DVec3::splat(1e-6 * trace(i) + p.extra));
            let i = (i + line).inverse();
            let r = h.home - p.firm.at;
            let cross = DMat3::from_cols(r.cross(DVec3::X), r.cross(DVec3::Y), r.cross(DVec3::Z));
            let turn = trace(i);
            let swing = trace(cross.transpose() * i * cross);
            let swing = if swing.is_finite() { swing } else { 0.0 };
            [
                n[b as usize] * (1.0 / p.firm.kg + swing),
                n[b as usize] * if turn.is_finite() { turn } else { 0.0 },
            ]
        };
        let (a, b) = (
            give(h.body),
            match h.other {
                Anchor::Body(b) => give(b),
                Anchor::Point(i) => [1.0 / mass[i as usize], 0.0],
            },
        );
        for k in 0..6 {
            let give = a[k / 3] + b[k / 3];
            let most = 0.5 * SHARE / (dt * dt * give);
            let most = if most.is_finite() { most } else { 0.0 };
            let new = h.what.stiff[k].min(most);
            h.damper[k] = h.what.drag[k].min(most * dt);
            // What it holds stays.
            if h.stiff[k] > 0.0 && new > 0.0 {
                let held = (h.pose[k] - h.slack[k]) * (h.stiff[k] / new).sqrt();
                h.slack[k] = h.pose[k] - held;
            } else {
                h.push[k] = new * (h.pose[k] - h.slack[k]);
            }
            h.stiff[k] = new;
            if h.what.travel[k] < Mount::FIRM {
                let (past, new) = (h.past(k, h.pose[k]), most - new);
                if past != 0.0 && new > 0.0 {
                    h.shoved[k] += past * (1.0 - (h.stop[k] / new).sqrt());
                }
                h.stop[k] = new;
            }
        }
    }
}

/// Add every mount's forces to its body and to its other side: a body, or a point's `force`.
pub fn forces(
    all: &mut [Held],
    frames: &mut Frames,
    x: &[DVec3],
    force: &mut [[f32; 4]],
    dt: f64,
    damping: f64,
) -> Tally {
    let mut tally = Tally::default();
    for h in all.iter_mut().filter(|h| !h.broken) {
        h.one(frames, x, force, dt, damping, &mut tally);
    }
    tally
}

impl Held {
    /// What it carries: along and about its axes (N, N m).
    pub fn load(&self) -> [f64; 6] {
        self.push
    }
    /// How far past a stop it is.
    fn past(&self, k: usize, pose: f64) -> f64 {
        let (from, most) = (pose - self.shoved[k], self.what.travel[k]);
        from - from.clamp(-most, most)
    }
    /// The energy it holds (J).
    pub fn holds(&self) -> f64 {
        (0..6)
            .map(|k| {
                let past = self.past(k, self.pose[k]);
                let held = self.push[k] - self.stop[k] * past;
                let spring = if self.stiff[k] > 0.0 {
                    0.5 * held * held / self.stiff[k]
                } else {
                    0.0
                };
                spring + 0.5 * self.stop[k] * past * past
            })
            .sum()
    }
    /// How far it has shifted and turned.
    pub fn pose(&self) -> [f64; 6] {
        self.pose
    }

    fn one(
        &mut self,
        frames: &mut Frames,
        x: &[DVec3],
        force: &mut [[f32; 4]],
        dt: f64,
        damping: f64,
        tally: &mut Tally,
    ) {
        let a = &frames.all[frames.parts[self.body as usize].frame as usize];
        let near = a.x + a.stands * (self.home - a.home);
        let axes = a.stands * self.axes;
        let (far, mut turn) = match self.other {
            Anchor::Point(i) => (x[i as usize], DQuat::IDENTITY),
            Anchor::Body(b) => {
                let b = &frames.all[frames.parts[b as usize].frame as usize];
                (
                    b.x + b.stands * (self.home - b.home),
                    a.turn.conjugate() * b.turn,
                )
            }
        };
        if turn.dot(self.turn) < 0.0 {
            turn = -turn;
        }
        self.turn = turn;
        let back = |m: &DMat3, v: DVec3| {
            DVec3::new(m.x_axis.dot(v), m.y_axis.dot(v), m.z_axis.dot(v)).to_array()
        };
        let shift = back(&axes, far - near);
        let bent = back(&self.axes, turn.xyz() * 2.0);
        let mut pose = [0.0; 6];
        pose[..3].copy_from_slice(&shift);
        pose[3..].copy_from_slice(&bent);

        let mut push = [0, 1, 2, 3, 4, 5].map(|k| {
            self.stiff[k] * (pose[k] - self.slack[k]) + self.stop[k] * self.past(k, pose[k])
        });
        let over = (0..6)
            .map(|k| (push[k] / self.what.most[k]).powi(2))
            .sum::<f64>()
            .sqrt();
        if over > 1.0 {
            for k in 0..6 {
                let stopped = self.past(k, pose[k]) != 0.0;
                let stiff = self.stiff[k] + if stopped { self.stop[k] } else { 0.0 };
                if stiff > 0.0 {
                    let slip = push[k] * (1.0 - 1.0 / over) / stiff;
                    push[k] /= over;
                    self.slack[k] += slip;
                    self.shoved[k] += if stopped { slip } else { 0.0 };
                    self.worked += push[k] * slip;
                    tally.plastic += push[k] * slip;
                }
            }
        }
        let was = std::mem::replace(&mut self.push, push);
        let moved = [0, 1, 2, 3, 4, 5].map(|k| pose[k] - self.pose[k]);
        self.pose = pose;
        let holds = self.holds();
        if self.worked > self.what.tough {
            // What it still held goes as the crack of its breaking.
            self.broken = true;
            self.push = [0.0; 6];
            tally.plastic += holds;
            return;
        }
        tally.elastic += holds;
        let mut all = [0.0; 6];
        for k in 0..6 {
            let moved = moved[k];
            let drag = (push[k] - was[k]) * damping + self.damper[k] * moved / dt;
            tally.damped += 0.5 * (drag + self.drag[k]) * moved;
            self.drag[k] = drag;
            all[k] = push[k] + drag;
        }

        // On the far side, and the opposite on the near one at the same place.
        let mut f = -(axes * DVec3::new(all[0], all[1], all[2]));
        let v = self.axes.transpose() * turn.xyz();
        let g = DVec3::new(all[3], all[4], all[5]);
        let t = -(axes * (g * turn.w + v.cross(g)));
        let from_a = far - a.x;
        match self.other {
            Anchor::Point(i) => {
                // The sheets' forces are 32-bit: both sides get the same number.
                let to = &mut force[i as usize];
                let single = f.to_array().map(|c| c as f32);
                (0..3).for_each(|c| to[c] += single[c]);
                f = DVec3::from(single.map(|c| c as f64));
            }
            Anchor::Body(b) => {
                let c = frames.all[frames.parts[b as usize].frame as usize].x;
                frames.push(b, f, t + (far - c).cross(f));
            }
        }
        frames.push(self.body, -f, -t - from_a.cross(f));
    }
}
