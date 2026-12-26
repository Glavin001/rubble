//! Mounts: rubber, bushings, hinges, latches, springs. Six numbers say how far the two sides have
//! shifted and turned against each other; forces are the slopes of the energy in them, put on both
//! sides at the same place, so momentum and spin are exact. Each way it moves it can yield, and
//! after enough work of that it breaks.
//!
//! That one place is on its second side, and its axes turn with the first. Once the two have been
//! drawn apart the first is pushed with a lever as long as that, so the first is whichever is
//! harder to turn; and a mount gets softer as its lever grows, for a step to carry it still.

use crate::between::{Push, Pushes};
use crate::crew::Crew;
use crate::frame::{Frame, Frames};
use crate::lag::Lag;
use crate::model::{Air, Anchor, Model, Mount};
use crate::room::{self, Want};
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
    /// How far its air can be squeezed.
    least: f64,
    lever: Lever,
    /// The six numbers, what they met and the damping's part, a step ago; and the turn.
    pose: Six,
    push: Six,
    drag: Six,
    /// All that it pushed with then, and the energy it held (N, N m; J).
    gave: Six,
    held: f64,
    /// What else it loses.
    lag: Lag,
    turn: DQuat,
    /// The work of yielding so far (J).
    pub worked: f64,
    pub broken: bool,
}

/// What a mount's place does to how fast it rings: a push on its first side, away from that one's
/// middle, turns it as well.
#[derive(Clone, Copy, Debug, Default)]
struct Lever {
    /// The middle of the body on its first side, in the model, and how that moves and turns for a
    /// unit of push and of turning.
    mid: DVec3,
    light: f64,
    turns: DMat3,
    /// How far its second side moves for a unit of push along each of its axes, at most.
    other: DVec3,
    /// Its stiffness and damper in all, as a step meets them, as fitted: for each of its axes.
    firm: DVec3,
    /// About how far the first side moves for a unit of push, when last reckoned, and the most
    /// that turns it.
    seen: f64,
    turn: f64,
    /// How much of what was fitted is left.
    left: f64,
}

impl Lever {
    /// Longer by this share it is reckoned again.
    const LITTLE: f64 = 0.1;

    /// About how far a unit of push `arm` from its middle moves the first side.
    fn gives(&self, arm: DVec3) -> f64 {
        self.light + self.turn * arm.length_squared()
    }
    /// How fast the mount rings with that arm, along `axes`, both as the model has them.
    fn rings(&self, arm: DVec3, axes: &DMat3) -> f64 {
        let along = |k: usize| {
            let by = arm.cross(axes.col(k));
            self.firm[k] * (self.light + by.dot(self.turns * by) + self.other[k])
        };
        along(0) + along(1) + along(2)
    }
}

/// How hard a body is to turn; what has no size is not to be turned.
fn heavy(frames: &Frames, b: u32) -> f64 {
    let p = &frames.parts[b as usize];
    let i = p.firm.inertia;
    if p.fixed {
        f64::INFINITY
    } else {
        i.x_axis.x + i.y_axis.y + i.z_axis.z
    }
}

pub fn all(m: &Model, frames: &Frames) -> Vec<Held> {
    let each = m.mounts.iter().map(|&what| {
        // The other way round it is the same mount along the opposite axes.
        let (body, other, way) = match what.ends {
            [Anchor::Body(a), Anchor::Body(b)] if heavy(frames, b) > heavy(frames, a) => {
                (b, Anchor::Body(a), -1.0)
            }
            [Anchor::Body(b), o] => (b, o, 1.0),
            [o, Anchor::Body(b)] => (b, o, 1.0),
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
            axes: DMat3::from_cols(x, y, x.cross(y)) * way,
            stiff: [0.0; 6],
            damper: [0.0; 6],
            slack: what.slack,
            stop: [0.0; 6],
            shoved: [0.0; 6],
            least: 1.0,
            lever: Lever::default(),
            pose: [0.0; 6],
            push: [0.0; 6],
            drag: [0.0; 6],
            gave: [0.0; 6],
            held: 0.0,
            lag: Lag::default(),
            turn: DQuat::IDENTITY,
            worked: 0.0,
            broken: false,
        }
    });
    each.collect()
}

/// Give every mount its stiffness, or what a step of `dt` can carry of it.
pub fn fit(all: &mut [Held], frames: &Frames, members: &[bool], mass: &[f64], dt: f64) {
    // A damper takes room as a spring does.
    let want: Vec<[Want; 6]> = (all.iter())
        .map(|h| {
            std::array::from_fn(|k| Want {
                stiff: (h.what.stiff[k] * h.stiffer(k) + Lag::seals(&h.what, k))
                    .max(h.what.drag[k] / dt),
                stop: h.what.travel[k] < Mount::FIRM,
            })
        })
        .collect();
    let most = room::fit(all, &want, &frames.parts, members, mass, dt);
    for (h, most) in all.iter_mut().zip(most) {
        for (k, most) in most.into_iter().enumerate() {
            // Air has its own room, for as hard as it is squeezed, but no more than half of it.
            let mut most = most;
            if let Some(air) = h.what.air.filter(|_| k == 0) {
                h.least = air.least(0.5 * most);
                most -= air.pushes(-air.deep, h.least).2.min(0.5 * most);
            }
            let seal = Lag::seals(&h.what, k).min(0.5 * most);
            let new = h.what.stiff[k].min((most - seal) / h.stiffer(k));
            h.damper[k] = h.what.drag[k].min(most * dt);
            let stop = if h.what.travel[k] < Mount::FIRM {
                most - seal - new * h.stiffer(k)
            } else {
                0.0
            };
            h.firm(k, new, stop);
            h.lag.firm(&h.what, k, h.rubbery(k, new), seal);
        }
        h.lever = h.lever(frames, mass, dt);
    }
}

impl Air {
    /// Of the atmosphere (Pa), and how much steeper than its density its pressure grows.
    const OUTSIDE: f64 = 101_325.0;
    const STEEP: f64 = 1.4;
    /// Squeezed further than this share of its length it only pushes on. Its cells are full of
    /// their own folded walls before that.
    const LEAST: f64 = 0.2;

    /// How short it can get, as a share of its length, before it is stiffer than `most` (N/m).
    fn least(&self, most: f64) -> f64 {
        let first = Self::STEEP * Self::OUTSIDE * self.area / self.deep;
        (first / most)
            .powf(1.0 / (1.0 + Self::STEEP))
            .clamp(Self::LEAST, 1.0)
    }
    /// What it pushes its two sides apart with (N), the energy in it (J) and its stiffness (N/m),
    /// with both compared to the atmosphere's, once they are `apart` further than in the model.
    /// Shorter than `least` it is no harder.
    fn pushes(&self, apart: f64, least: f64) -> (f64, f64, f64) {
        let long = (1.0 + apart / self.deep).max(least);
        let further = self.deep * long - (self.deep + apart);
        let whole = Self::OUTSIDE * self.area;
        let more = long.powf(-Self::STEEP);
        let force = whole * (more - 1.0);
        let work = (more * long - 1.0) / (Self::STEEP - 1.0) - (1.0 - long);
        let stiff = Self::STEEP * whole * more / long / self.deep;
        (force, whole * self.deep * work + force * further, stiff)
    }
}

/// What is left of a load that is over a joint's most, Σ (load/most)² = 1, once it has given; nothing
/// if it is not. It gives as metal flows, in each way as that way bears on the limit, load/most²:
/// a hinge bent open does not come out of its door for that, however hard it is bent.
fn yields(load: &Six, most: &Six, stiff: &Six) -> Option<Six> {
    let share: Six = std::array::from_fn(|k| (load[k] / most[k]).powi(2));
    if share.iter().sum::<f64>() <= 1.0 {
        return None;
    }
    let soft: Six = std::array::from_fn(|k| stiff[k] / most[k] / most[k]);
    // How far it gives, by Newton's method on one over the load, which is nearly straight.
    let mut far = 0.0;
    for _ in 0..50 {
        let (mut sum, mut slope) = (0.0, 0.0);
        for k in 0..6 {
            let less = 1.0 / (1.0 + far * soft[k]);
            let left = share[k] * less * less;
            sum += left;
            slope += left * less * soft[k];
        }
        let over = sum.sqrt();
        if (over - 1.0).abs() < 1e-12 {
            break;
        }
        far += (over - 1.0) * sum / slope;
    }
    Some(std::array::from_fn(|k| load[k] / (1.0 + far * soft[k])))
}

/// Add every mount's forces to its body and to its other side: a body, or a point's `force`. Also
/// whether any broke.
pub fn forces(
    all: &mut [Held],
    frames: &mut Frames,
    x: &[DVec3],
    force: &mut [[f32; 4]],
    [dt, damping]: [f64; 2],
    pushes: &mut Pushes,
    crew: &Crew,
) -> (Tally, bool) {
    let broken = |all: &[Held]| all.iter().filter(|h| h.broken).count();
    let (had, still) = (broken(all), &*frames);
    let of = |b: u32| &still.all[still.parts[b as usize].frame as usize];
    let tally = pushes.of(all, crew, |h, tally| h.one(of, x, dt, damping, tally));
    for (h, p) in all.iter().zip(pushes.each()).filter(|(h, _)| !h.broken) {
        match h.other {
            Anchor::Point(i) => {
                let single = p.force.to_array().map(|c| c as f32);
                (0..3).for_each(|c| force[i as usize][c] += single[c]);
            }
            Anchor::Body(b) => frames.push(b, p.force, p.turns[1]),
        }
        frames.push(h.body, -p.force, p.turns[0]);
    }
    (tally, broken(all) > had)
}

impl Held {
    /// The body it is on, and what is on its other side.
    pub(crate) fn sides(&self) -> (u32, Anchor) {
        (self.body, self.other)
    }
    /// Where it was in the model, and its axes there.
    pub(crate) fn home(&self) -> DVec3 {
        self.home
    }
    /// Whether it hangs on this point of a sheet.
    pub(crate) fn is_at(&self, i: u32) -> bool {
        matches!(self.other, Anchor::Point(k) if k == i)
    }
    pub(crate) fn axes(&self) -> DMat3 {
        self.axes
    }
    /// How stiff the rubber is one way: what is firm has none.
    fn rubbery(&self, k: usize, stiff: f64) -> f64 {
        if self.what.stiff[k] < Mount::FIRM {
            stiff
        } else {
            0.0
        }
    }
    fn stiffer(&self, k: usize) -> f64 {
        if self.what.stiff[k] < Mount::FIRM {
            Lag::stiffer(&self.what)
        } else {
            1.0
        }
    }
    /// Make it as stiff as this one way, and its stop. What it holds stays.
    fn firm(&mut self, k: usize, stiff: f64, stop: f64) {
        if self.stiff[k] > 0.0 && stiff > 0.0 {
            let held = (self.pose[k] - self.slack[k]) * (self.stiff[k] / stiff).sqrt();
            self.slack[k] = self.pose[k] - held;
        } else {
            self.push[k] = stiff * (self.pose[k] - self.slack[k]);
        }
        self.stiff[k] = stiff;
        let past = self.past(k, self.pose[k]);
        if past != 0.0 && stop > 0.0 {
            self.shoved[k] += past * (1.0 - (self.stop[k] / stop).sqrt());
        }
        self.stop[k] = stop;
    }
    /// Its lever as the model has it, once it is as firm as a step of `dt` can carry there.
    fn lever(&self, frames: &Frames, mass: &[f64], dt: f64) -> Lever {
        let of = |b: u32| {
            let p = &frames.parts[b as usize];
            let (light, turns) = if p.fixed {
                (0.0, DMat3::ZERO)
            } else {
                room::eases(p)
            };
            (p.firm.at, light, turns)
        };
        let (mid, light, turns) = of(self.body);
        let other = match self.other {
            Anchor::Point(i) => DVec3::splat(1.0 / mass[i as usize]),
            Anchor::Body(b) => {
                let (at, light, turns) = of(b);
                let along = |k: usize| {
                    let by = (self.home - at).cross(self.axes.col(k));
                    light + by.dot(turns * by)
                };
                DVec3::new(along(0), along(1), along(2))
            }
        };
        let firm = |k: usize| self.stiff[k] + self.stop[k] + self.lag.more(k) + self.damper[k] / dt;
        let mut l = Lever {
            mid,
            light,
            turns,
            other,
            firm: DVec3::new(firm(0), firm(1), firm(2)),
            seen: 0.0,
            turn: turns.x_axis.x + turns.y_axis.y + turns.z_axis.z,
            left: 1.0,
        };
        l.seen = l.gives(self.home - mid);
        l
    }
    /// Its lever has changed: how much of its stiffness a step can still carry. `arm`: from its
    /// first side's middle, as the model has that.
    #[cold]
    fn wear(&mut self, arm: DVec3) {
        let l = self.lever;
        let first = l.rings(self.home - l.mid, &self.axes);
        let left = (first / l.rings(arm, &self.axes)).min(1.0);
        let by = left / l.left;
        for k in 0..3 {
            self.damper[k] *= by;
            self.firm(k, self.stiff[k] * by, self.stop[k] * by);
        }
        for k in 0..6 {
            let seal = self.lag.sealed(k) * if k < 3 { by } else { 1.0 };
            self.lag
                .firm(&self.what, k, self.rubbery(k, self.stiff[k]), seal);
        }
        (self.lever.seen, self.lever.left) = (l.gives(arm), left);
    }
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
        let air = (self.what.air).map_or(0.0, |a| a.pushes(self.pose[0], self.least).1);
        let lag = self.lag.holds();
        air + lag
            + (0..6)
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
                .sum::<f64>()
    }
    /// How far it has shifted and turned.
    pub fn pose(&self) -> [f64; 6] {
        self.pose
    }

    /// What it pushes its other side with, where the frame of a body is `of` it.
    fn one<'a>(
        &mut self,
        of: impl Fn(u32) -> &'a Frame,
        x: &[DVec3],
        dt: f64,
        damping: f64,
        tally: &mut Tally,
    ) -> Push {
        if self.broken {
            return Push::default();
        }
        let a = of(self.body);
        let near = a.x + a.stands * (self.home - a.home);
        let axes = a.stands * self.axes;
        let (far, mut turn) = match self.other {
            Anchor::Point(i) => (x[i as usize], DQuat::IDENTITY),
            Anchor::Body(b) => {
                let b = of(b);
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

        let arm = a.stands.transpose() * (far - a.x) + a.home - self.lever.mid;
        let gives = self.lever.gives(arm);
        if (gives - self.lever.seen).abs() > Lever::LITTLE * self.lever.seen {
            self.wear(arm);
        }

        let mut push = [0, 1, 2, 3, 4, 5].map(|k| {
            self.stiff[k] * (pose[k] - self.slack[k]) + self.stop[k] * self.past(k, pose[k])
        });
        let stopped = [0, 1, 2, 3, 4, 5].map(|k| self.past(k, pose[k]) != 0.0);
        let stiff: Six =
            std::array::from_fn(|k| self.stiff[k] + if stopped[k] { self.stop[k] } else { 0.0 });
        let already = tally.plastic;
        if let Some(left) = yields(&push, &self.what.most, &stiff) {
            for k in 0..6 {
                if stiff[k] > 0.0 {
                    let slip = (push[k] - left[k]) / stiff[k];
                    push[k] = left[k];
                    self.slack[k] += slip;
                    self.shoved[k] += if stopped[k] { slip } else { 0.0 };
                    self.worked += push[k] * slip;
                    // The mean of its push before and after is what it took from the motion.
                    tally.plastic += 0.5 * (self.push[k] + push[k]) * slip;
                }
            }
        }
        let was = std::mem::replace(&mut self.push, push);
        let moved = [0, 1, 2, 3, 4, 5].map(|k| pose[k] - self.pose[k]);
        self.pose = pose;
        let (lags, heat) = self.lag.go(&self.what, &moved, dt);
        tally.damped += heat;
        let holds = self.holds();
        if self.worked > self.what.tough {
            // What it held goes as the crack of its breaking, and what it took from the motion since:
            // its push has gone from what it was to nothing.
            self.broken = true;
            self.push = [0.0; 6];
            let took: f64 = (0..6).map(|k| 0.5 * self.gave[k] * moved[k]).sum();
            tally.plastic = already + self.held + took - heat;
            return Push::default();
        }
        self.held = holds;
        tally.elastic += holds;
        let mut all = [0.0; 6];
        for k in 0..6 {
            let moved = moved[k];
            let drag = (push[k] - was[k]) * damping + self.damper[k] * moved / dt;
            tally.damped += 0.5 * (drag + self.drag[k]) * moved;
            self.drag[k] = drag;
            all[k] = push[k] + lags[k] + drag;
        }
        // Where something else yields, its air does not.
        all[0] -= self
            .what
            .air
            .map_or(0.0, |a| a.pushes(pose[0], self.least).0);
        self.gave = all;

        // On the far side, and the opposite on the near one at the same place.
        let mut f = -(axes * DVec3::new(all[0], all[1], all[2]));
        let v = a.stands * turn.xyz();
        let g = axes * DVec3::new(all[3], all[4], all[5]);
        let t = -(g * turn.w + v.cross(g));
        let other = match self.other {
            Anchor::Point(_) => {
                // The sheets' forces are 32-bit: both sides get the same number.
                f = DVec3::from(f.to_array().map(|c| c as f32 as f64));
                DVec3::ZERO
            }
            Anchor::Body(b) => t + (far - of(b).x).cross(f),
        };
        Push {
            force: f,
            turns: [-t - (far - a.x).cross(f), other],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Air's force is the slope of its energy, and it obeys the gas law: at half its length it is
    /// 2^1.4 times as hard.
    #[test]
    fn air_is_a_gas() {
        let air = Air {
            area: 0.01,
            deep: 0.4,
        };
        let pushes = |apart| air.pushes(apart, Air::LEAST);
        assert_eq!((pushes(0.0).0, pushes(0.0).1), (0.0, 0.0));
        let half = pushes(-0.2).0 / (101_325.0 * 0.01);
        assert!((half - (2f64.powf(1.4) - 1.0)).abs() < 1e-9, "{half}");
        for apart in [-0.41, -0.35, -0.3, -0.1, 0.05] {
            let e = 1e-6;
            let [(f0, w0, _), (f1, w1, _)] = [apart - e, apart + e].map(pushes);
            let (force, _, stiff) = pushes(apart);
            assert!((force - (w0 - w1) / (2.0 * e)).abs() < 1e-5 * force.abs());
            let slope = (f0 - f1) / (2.0 * e);
            assert!(slope == 0.0 || (stiff / slope - 1.0).abs() < 1e-5);
        }
        let least = air.least(2e4);
        assert!((air.pushes(-0.4, least).2 / 2e4 - 1.0).abs() < 1e-9 && least > Air::LEAST);
    }

    /// Overloaded it is left with its most, whatever its stiffness; what it bears that has little
    /// to do with the overload it hardly loses.
    #[test]
    fn it_gives_the_way_it_is_overloaded() {
        let most = [10e3, 20e3, Mount::FIRM, Mount::FIRM, 100.0, 50.0];
        for stiff in [
            [1e8, 1e8, 1e8, 0.0, 1e3, 1e3],
            [1e6, 1e9, 0.0, 0.0, 1e5, 1e2],
        ] {
            let load = [2e3, 1e3, 5e3, 0.0, 400.0, 0.0];
            let left = yields(&load, &most, &stiff).unwrap();
            let sum = (0..6).map(|k| (left[k] / most[k]).powi(2)).sum::<f64>();
            assert!((sum - 1.0).abs() < 1e-9, "{sum}");
            // Each way's slip is as its share of the limit: load over most squared.
            let slip = |k: usize| (load[k] - left[k]) / stiff[k];
            let by = |k: usize| slip(k) / (left[k] / most[k] / most[k]);
            for k in [0, 1] {
                let ratio = by(k) / by(4);
                assert!((ratio - 1.0).abs() < 1e-6, "{ratio}: {left:?}");
            }
            assert_eq!(left[2], load[2]);
        }
        assert!(yields(&[9e3, 0.0, 0.0, 0.0, 0.0, 0.0], &most, &[1e8; 6]).is_none());
    }
}
