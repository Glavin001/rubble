//! What a joint's load does to its spots: how they share it, and when they let go.
//!
//! A spot holds with its strength and no more, and holds on while it is drawn open, as sheet round
//! a weld does, until it has given so far. So no spot fails for being the most loaded: the two
//! sides move against each other only if the spots cannot hold the load between them however they
//! share it, and then the way that takes the most to hold.

use crate::frame::{spread, Frames, Mass};
use crate::model::{Spot, Weld};
use crate::share::{across, Block, Six};
use glam::{DMat3, DVec3};

/// A spot, and what is left of it.
#[derive(Clone, Copy, Debug)]
pub struct Grip {
    at: DVec3,
    normal: DVec3,
    pull: f64,
    shear: f64,
    open: [f64; 2],
    rate: f64,
    /// How fast it opens, and the share of what it can that it has (m/s, 1).
    speed: f64,
    gone: f64,
}

/// How far from a spot's middle it can still hold against prying (m): half a weld flange.
const FLANGE: f64 = 0.008;
/// How much more than its pull a spot holds when pressed shut: the sheets lie on each other.
const SHUT: f64 = 30.0;
/// The speed at which a spot holds with nearly all its strength (m/s).
const CREEP: f64 = 1e-3;

impl Grip {
    pub fn new(s: &Spot) -> Self {
        Grip {
            at: s.at.into(),
            normal: DVec3::from(s.normal).normalize(),
            pull: s.pull,
            shear: s.shear,
            open: s.open,
            rate: s.rate,
            speed: 0.0,
            gone: 0.0,
        }
    }
    /// How many times as much it holds, as fast as it opens, as when slow.
    fn lift(&self) -> f64 {
        1.0 + self.rate * (self.speed / CREEP).max(1.0).ln()
    }
    /// It opened by `drawn` apart and by `slid` sideways (m): whether it holds on still.
    fn give(&mut self, drawn: f64, slid: f64) -> bool {
        self.gone += (drawn / self.open[0]).hypot(slid / self.open[1]);
        self.gone <= 1.0
    }
    /// The share of its strength that `f` takes, what the first side does to the second, and
    /// `pry`, its turning in the spot itself over half a flange (N).
    fn used(&self, f: DVec3, pry: DVec3) -> f64 {
        let n = self.normal;
        let (along, about) = (f.dot(n), pry.dot(n));
        let pull = (-along).max(0.0).hypot((pry - n * about).length());
        let shear = (f - n * along).length().hypot(about);
        (pull / self.pull).hypot(shear / self.shear) / self.lift()
    }
    /// Carry `f` by itself, for `dt`, for something of `kg`: whether it lets go. What is beyond
    /// its strength draws it open.
    pub fn carry(&mut self, f: DVec3, kg: f64, dt: f64) -> bool {
        let share = self.used(f, DVec3::ZERO);
        if share <= 1.0 && self.speed == 0.0 {
            return false;
        }
        let along = f.dot(self.normal);
        let (across, pull) = ((f - self.normal * along).length(), along.min(0.0));
        let size = across.hypot(pull);
        let most = if share > 1e-6 {
            size / share
        } else {
            self.pull.min(self.shear) * self.lift()
        };
        self.speed = (self.speed + (size - most) / kg * dt).max(0.0);
        let far = self.speed * dt / size.max(1e-9);
        !self.give(-pull * far, across * far)
    }

    /// Its sides part by `v`, a speed and a spin about `middle`: how fast that draws it open, and
    /// slides it (m/s).
    fn opens(&self, v: Six, middle: DVec3) -> [f64; 2] {
        let (n, at) = (self.normal, v[0] + v[1].cross(self.at - middle));
        let (along, about) = (at.dot(n), v[1].dot(n));
        let bent = (v[1] - n * about).length() * FLANGE;
        let slid = (at - n * along).length();
        [along.max(0.0).hypot(bent), slid.hypot(about * FLANGE)]
    }
    /// What holding on takes then (W), and adds what it holds with, and how that grows with the
    /// speed, to `push` and `firm`.
    fn holds(&self, v: Six, middle: DVec3, push: &mut Six, firm: &mut Block) -> f64 {
        let (n, r) = (self.normal, self.at - middle);
        let at = v[0] + v[1].cross(r);
        let nn = DMat3::from_cols(n * n.x, n * n.y, n * n.z);
        let flat = DMat3::IDENTITY - nn;
        let lift = self.lift() * self.lift();
        let (p, s) = (self.pull * self.pull * lift, self.shear * self.shear * lift);
        let shut = if at.dot(n) < 0.0 { SHUT * SHUT } else { 1.0 };
        let slide = nn * (p * shut) + flat * s;
        let pry = (flat * p + nn * s) * (FLANGE * FLANGE);
        let (f, t) = (slide * at, pry * v[1]);
        let creep = CREEP * self.pull.min(self.shear);
        let work = (at.dot(f) + v[1].dot(t) + creep * creep).sqrt();
        let g = [f / work, (r.cross(f) + t) / work];
        push[0] += g[0];
        push[1] += g[1];
        let x = across(r);
        let b = slide * x;
        let less = |a: DVec3, b: DVec3| DMat3::from_cols(a * b.x, a * b.y, a * b.z);
        let own = Block([
            [slide - less(g[0], g[0]), -b - less(g[0], g[1])],
            [x * slide - less(g[1], g[0]), pry - x * b - less(g[1], g[1])],
        ]);
        firm.add(&own, 1.0 / work);
        work
    }
}

/// Two bodies held together.
#[derive(Clone, Debug)]
pub struct Seam {
    pub bodies: [u32; 2],
    spots: Vec<Grip>,
    /// The middle of its spots, and the inverse of their spread about it.
    middle: DVec3,
    spread: DMat3,
    /// How far the furthest is from the middle, and the load that every one of them surely
    /// carries, however it lies and pries (m, N).
    reach: f64,
    safe: f64,
    /// What it takes to move its sides against each other there, and how fast they do.
    heft: Block,
    parts: Six,
    /// What the first body does to the second there (N, N m), in the world's axes.
    pub load: Six,
}

impl Seam {
    pub fn new(w: &Weld, frames: &Frames) -> Self {
        assert!(!w.spots.is_empty(), "a weld without spots");
        let mut s = Seam {
            bodies: w.bodies,
            spots: w.spots.iter().map(Grip::new).collect(),
            middle: DVec3::ZERO,
            spread: DMat3::ZERO,
            reach: 0.0,
            safe: 0.0,
            heft: Block::NONE,
            parts: [DVec3::ZERO; 2],
            load: [DVec3::ZERO; 2],
        };
        s.settle(frames);
        s
    }
    pub fn holds(&self) -> usize {
        self.spots.len()
    }
    /// Its place, and how stiff it is against a pull and a turning there, beside other joints: as
    /// stiff as it is strong.
    pub fn stiffness(&self) -> (DVec3, f64, DMat3) {
        let most: f64 = self.spots.iter().map(|g| g.pull.min(g.shear)).sum();
        let turning = self.spread.inverse() * (most / self.spots.len() as f64);
        (self.middle, most, turning)
    }

    /// Of its spots that still hold.
    pub fn settle(&mut self, frames: &Frames) {
        if self.spots.is_empty() {
            return;
        }
        let was = self.middle;
        let n = self.spots.len() as f64;
        self.middle = self.spots.iter().fold(DVec3::ZERO, |a, s| a + s.at) / n;
        self.parts[0] += self.parts[1].cross(self.middle - was);
        let own = DMat3::from_diagonal(DVec3::splat(FLANGE * FLANGE));
        let sum = |a: DMat3, s: &Grip| a + spread(s.at - self.middle) + own;
        self.spread = self.spots.iter().fold(DMat3::ZERO, sum).inverse();
        let far = |s: &Grip| s.at.distance(self.middle);
        self.reach = self.spots.iter().map(far).fold(0.0, f64::max);
        let safe = |s: &Grip| 0.7 * s.pull.min(s.shear);
        self.safe = self.spots.iter().map(safe).fold(f64::MAX, f64::min);
        let mut gives = Block::NONE;
        for b in self.bodies {
            let p = &frames.parts[b as usize];
            if !p.fixed {
                gives.add(&give(&p.firm, p.extra, self.middle), 1.0);
            }
        }
        self.heft = gives.inverse();
    }

    /// Carry a load, what the first side does to the second in the model's axes, for `dt`: how
    /// many spots let go.
    pub fn carry(&mut self, load: Six, dt: f64) -> u32 {
        let still = self.parts == [DVec3::ZERO; 2];
        let each = load[0] / self.spots.len() as f64;
        let twist = self.spread * load[1];
        if still && each.length() + twist.length() * (self.reach + FLANGE) < self.safe {
            return 0;
        }
        // While it can hold without any sharing it does, once whatever parted has stopped.
        let of = |g: &Grip| each + twist.cross(g.at - self.middle);
        let holds = |g: &Grip| g.used(of(g), twist * FLANGE) <= 1.0 && g.speed == 0.0;
        if self.spots.iter().all(holds) {
            self.parts = [DVec3::ZERO; 2];
            return 0;
        }
        self.parts = self.part(load, dt);
        let (v, middle) = (self.parts, self.middle);
        let n = self.spots.len();
        self.spots.retain_mut(|g| {
            let [drawn, slid] = g.opens(v, middle);
            let fast = drawn.hypot(slid);
            // Some of it is only how holding is reckoned.
            g.speed = (fast - 3.0 * CREEP).max(0.0);
            let far = g.speed * dt / fast.max(CREEP);
            g.give(drawn * far, slid * far)
        });
        (n - self.spots.len()) as u32
    }

    /// How fast its sides part after `dt` of that load: where the least is left of their motion's
    /// energy and what holding on takes, which is where the forces balance.
    fn part(&self, load: Six, dt: f64) -> Six {
        let dot = |a: Six, b: Six| a[0].dot(b[0]) + a[1].dot(b[1]);
        let along = |a: Six, b: Six, by: f64| [a[0] + b[0] * by, a[1] + b[1] * by];
        let left = |v: Six| {
            let moved = self.heft.of(along(v, self.parts, -1.0));
            let mut push = [moved[0] / dt + load[0], moved[1] / dt + load[1]];
            let mut all = 0.5 * dot(along(v, self.parts, -1.0), moved) / dt + dot(v, load);
            let mut firm = Block::NONE;
            firm.add(&self.heft, 1.0 / dt);
            for g in &self.spots {
                all += g.holds(v, self.middle, &mut push, &mut firm);
            }
            (all, push, firm)
        };
        // Newton's way, as far each time as brings it down.
        let mut v = self.parts;
        let mut now = left(v);
        for _ in 0..50 {
            let step = now.2.inverse().of(now.1);
            let gain = dot(step, now.1);
            if gain < 1e-6 * now.0.abs().max(1e-9) {
                break;
            }
            let mut by = 1.0;
            loop {
                let next = along(v, step, -by);
                let then = left(next);
                if then.0 <= now.0 - 0.1 * by * gain {
                    (v, now) = (next, then);
                    break;
                }
                by *= 0.4;
                if by < 1e-9 {
                    return v;
                }
            }
        }
        v
    }
}

/// How fast a pull and a turning at `at` set a thing going there, its velocity and its spin.
fn give(m: &Mass, extra: f64, at: DVec3) -> Block {
    let i = m.inertia;
    let size = i.x_axis.x + i.y_axis.y + i.z_axis.z;
    let least = DMat3::from_diagonal(DVec3::splat(1e-6 * size + extra + 1e-9 * m.kg));
    let (i, x) = ((i + least).inverse(), across(at - m.at));
    let l = DMat3::from_diagonal(DVec3::splat(1.0 / m.kg));
    Block([[l - x * i * x, -(x * i)], [i * x, i]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Model;

    /// Four spots 0.1 m apart on a heavy thing.
    fn seam(pull: f64, shear: f64) -> Seam {
        let mut m = Model::default();
        let part = m.part("block");
        let a = m.block([-0.5, 0.0, 0.0], [1.0; 3], 100.0, 1e-3, part).0;
        let b = m.block([0.5, 0.0, 0.0], [1.0; 3], 100.0, 1e-3, part).0;
        m.bodies[a as usize].fixed = true;
        let at = [[-0.05, -0.05], [0.05, -0.05], [0.05, 0.05], [-0.05, 0.05]];
        let spot = |[y, z]: [f64; 2]| Spot {
            at: [0.0, y, z],
            normal: [1.0, 0.0, 0.0],
            pull,
            shear,
            open: [1e-3; 2],
            rate: 0.0,
        };
        let w = Weld {
            bodies: [a, b],
            spots: at.map(spot).into(),
        };
        let mass = vec![0.0; m.points.len()];
        Seam::new(&w, &Frames::new(&m, &mass, &[vec![], vec![]]))
    }
    /// The share of `load` at which its sides start to part.
    fn holds(s: &Seam, load: Six) -> f64 {
        let (mut low, mut high) = (0.0, 100.0);
        while high - low > 1e-4 * high {
            let by = 0.5 * (low + high);
            let v = s.part([load[0] * by, load[1] * by], 100.0);
            if v[0].length() + v[1].length() * 0.05 > 1.0 {
                high = by;
            } else {
                low = by;
            }
        }
        low
    }

    /// Loads that every spot shares are held to all their strengths' sum, and a turning one until
    /// the far spots and the near ones both hold with all they have.
    #[test]
    fn spots_share_until_none_can_take_more() {
        let (p, q) = (3e3, 5e3);
        let s = seam(p, q);
        let near = |a: f64, b: f64| assert!((a / b - 1.0).abs() < 0.01, "{a} {b}");
        near(holds(&s, [-DVec3::X * p, DVec3::ZERO]), 4.0);
        near(holds(&s, [DVec3::Y * q, DVec3::ZERO]), 4.0);
        // Twisted, all four slide round the middle, 0.0707 m from it.
        let turn = 4.0 * q * f64::hypot(0.05 * 2f64.sqrt(), FLANGE);
        near(holds(&s, [DVec3::ZERO, DVec3::X * turn]), 1.0);
        // Bent about y it turns on the two spots pressed shut, and pulls the other two open,
        // 0.1 m away; prying helps all of them.
        let turn = 2.0 * p * f64::hypot(0.1, FLANGE) + 2.0 * p * FLANGE;
        near(holds(&s, [DVec3::ZERO, DVec3::Y * turn]), 1.0);
    }
}
