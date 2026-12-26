//! Spots that a thing can turn about.
//!
//! What a sheet holds at three corners or more cannot turn without drawing them off it. A crash
//! leaves pieces on one spot, or on some in a line, and a corner that is only held in place is a
//! ball joint: nothing would keep such a piece from going round and round. In a car it cannot,
//! because the sheet has to bend round the spot. That is a plate with a rigid boss in it, of the
//! spot's radius a, that a couple turns:
//!
//! - it springs by θ = M (ln R/a − (R² − a²)/(R² + a²)) / 4πD, where the sheet's corners at R do
//!   not turn: the exact solution, w = (Ar + B/r + Cr³ + Er ln r) cos φ;
//! - it holds no more than M = 21 m₀ a, where m₀ = σt²/4 is what a metre of the sheet holds. That
//!   is the least that any way of bending takes by von Mises' rule, and is the same within
//!   0.5 % for sheets from ten to three hundred times as wide as the spot.
//!
//! Turned about the sheet's normal a spot holds about twice that; it is taken to hold as little.
//! Where a thing has three corners or more this is nothing beside what those hold.

use crate::between::{Push, Pushes};
use crate::crew::Crew;
use crate::frame::{spread, Frames, FREE};
use crate::model::{Anchor, Model, SKIN};
use crate::mount::Held;
use crate::sheet::Tally;
use glam::{DMat3, DQuat, DVec3};
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// The couple over m₀a.
const HOLDS: f64 = 21.0;
/// The squared frequency that this may have, as a share of what a step can carry.
const SHARE: f64 = 0.2;

/// The sheet round a corner that something is tied to.
#[derive(Clone, Debug, Default)]
struct Fan {
    ring: Vec<u32>,
    /// What a couple turns it by (N m), the most it holds (N m), and the spot's radius (m).
    stiff: f64,
    most: f64,
    spot: f64,
}

#[derive(Clone, Debug)]
struct Pivot {
    point: u32,
    fan: u32,
    body: u32,
    /// Where its ring was from it, and how its frame stood, a step ago.
    ring: Vec<DVec3>,
    turn: DQuat,
    /// How stiff it is in the step, and what the sheet does to the body and the damping's part, in
    /// the body's axes (N m).
    stiff: f64,
    load: DVec3,
    drag: DVec3,
}

#[derive(Clone, Debug, Default)]
pub struct Pivots {
    /// The sheets round the points that something is tied to, and which is whose.
    fans: Vec<Fan>,
    whose: BTreeMap<u32, u32>,
    all: Vec<Pivot>,
    /// Something came loose since they were found.
    pub due: bool,
}

/// The radius of a spot weld's nugget, d = 5√t (mm).
fn nugget(t: f64) -> f64 {
    2.5e-3 * (t * 1e3).sqrt()
}

impl Fan {
    fn add(&mut self, m: &Model, tri: &crate::model::Tri, i: u32) {
        let c = tri.v.iter().position(|&j| j == i).unwrap();
        let next = [tri.v[(c + 1) % 3], tri.v[(c + 2) % 3]];
        let at = |j: u32| DVec3::from(m.points[j as usize]);
        let [a, b] = next.map(|j| at(j) - at(i));
        // It is that much of the sheet round the spot.
        let share = a.angle_between(b) / (2.0 * PI);
        let (of, t) = (&m.materials[tri.material as usize], tri.thick);
        let spot = nugget(t);
        let far = (0.5 * (a.length() + b.length()) / spot).max(2.0);
        let soft = far.ln() - (far * far - 1.0) / (far * far + 1.0);
        let plate = of.e * t.powi(3) / (12.0 * (1.0 - of.nu * of.nu));
        self.stiff += share * 4.0 * PI * plate / soft;
        self.most += share * HOLDS * 0.25 * of.folding() * t * t * spot;
        self.spot = self.spot.max(spot);
        for j in next {
            if !self.ring.contains(&j) {
                self.ring.push(j);
            }
        }
    }
}

impl Pivots {
    pub fn new(m: &Model) -> Self {
        let spots = m.ties.iter().filter(|t| !t.glued);
        let mut fans: BTreeMap<u32, Fan> = spots.map(|t| (t.point, Fan::default())).collect();
        for t in m.tris.iter().filter(|t| t.material != SKIN) {
            for i in t.v {
                if let Some(f) = fans.get_mut(&i) {
                    f.add(m, t, i);
                }
            }
        }
        fans.retain(|_, f| !f.ring.is_empty());
        Pivots {
            whose: fans.keys().copied().zip(0..).collect(),
            fans: fans.into_values().collect(),
            all: Vec::new(),
            due: true,
        }
    }

    /// Find what can turn about its own spots, whatever else it is joined to, and what hangs on
    /// nothing: `joined` are the bodies that members and webs join.
    /// Returns what those that let go still held (J).
    pub fn find(
        &mut self,
        frames: &mut Frames,
        x: &[DVec3],
        mounts: &[Held],
        joined: impl Iterator<Item = [u32; 2]>,
    ) -> f64 {
        let on: Vec<u32> = frames.parts.iter().map(|p| p.frame).collect();
        let mut held: Vec<Vec<u32>> = vec![Vec::new(); frames.all.len()];
        let mut pairs: Vec<[u32; 2]> = joined.collect();
        for h in mounts.iter().filter(|h| !h.broken) {
            match h.sides() {
                (a, Anchor::Body(b)) => pairs.push([a, b]),
                (a, Anchor::Point(i)) => held[on[a as usize] as usize].push(i),
            }
        }
        let mut with = vec![false; frames.all.len()];
        for [a, b] in pairs.into_iter().map(|p| p.map(|b| on[b as usize])) {
            with[a as usize] |= a != b;
            with[b as usize] |= a != b;
        }
        let mut old: BTreeMap<(u32, u32), Pivot> = std::mem::take(&mut self.all)
            .into_iter()
            .map(|p| ((p.point, p.body), p))
            .collect();
        for (k, f) in frames.all.iter_mut().enumerate() {
            let own = f.points.iter().copied();
            let spots: Vec<u32> = own.filter(|i| self.whose.contains_key(i)).collect();
            let all = spots.iter().chain(&held[k]).map(|&i| x[i as usize]);
            let all: Vec<DVec3> = all.collect();
            f.loose = f.inv > 0.0 && all.is_empty() && !with[k];
            let wide = spots
                .iter()
                .map(|i| self.fans[self.whose[i] as usize].spot)
                .fold(0.0, f64::max);
            if f.inv == 0.0 || !in_line(&all, wide) {
                continue;
            }
            for i in spots {
                let (body, fan) = (frames.by[i as usize], self.whose[&i]);
                let ring = &self.fans[fan as usize].ring;
                let new = || Pivot {
                    point: i,
                    fan,
                    body,
                    ring: ring.iter().map(|&j| from(x, i, j)).collect(),
                    turn: f.turn,
                    stiff: 0.0,
                    load: DVec3::ZERO,
                    drag: DVec3::ZERO,
                };
                self.all.push(old.remove(&(i, body)).unwrap_or_else(new));
            }
        }
        old.values().map(Pivot::holds).sum()
    }

    /// A sheet tore at point `i`, and `j` has what is on the other side. So much of the sheet round
    /// `i` is `kept`, and `round` says which points are round one now.
    pub fn rip(&mut self, [i, j]: [u32; 2], kept: f64, round: impl Fn(u32) -> Vec<u32>) {
        for (&p, &k) in &self.whose {
            let fan = &mut self.fans[k as usize];
            if p == i {
                (fan.stiff, fan.most) = (fan.stiff * kept, fan.most * kept);
            } else if !fan.ring.contains(&i) {
                continue;
            }
            // Each was where the one was that it came of.
            let of = |n: u32| {
                let of = if n == j { i } else { n };
                fan.ring.iter().position(|&r| r == of).map(|at| (n, at))
            };
            let now: Vec<(u32, usize)> = round(p).into_iter().filter_map(of).collect();
            for q in self.all.iter_mut().filter(|q| q.fan == k) {
                q.ring = now.iter().map(|&(_, at)| q.ring[at]).collect();
            }
            fan.ring = now.into_iter().map(|n| n.0).collect();
        }
    }

    /// Add what the sheets do to the frames that can turn, and the opposite to the corners round
    /// about. A step carries a squared frequency of `most` (1/s²).
    pub fn forces(
        &mut self,
        frames: &mut Frames,
        x: &[DVec3],
        mass: &[f64],
        force: &mut [[f32; 4]],
        [most, damping]: [f64; 2],
        pushes: &mut Pushes,
        crew: &Crew,
    ) -> Tally {
        let (still, fans) = (&*frames, &self.fans);
        let tally = pushes.of(&mut self.all, crew, |p, tally| {
            p.one(&fans[p.fan as usize], still, x, mass, most, damping, tally)
        });
        for (p, push) in self.all.iter().zip(pushes.each()) {
            let [turns, own] = push.turns;
            // The corners take the opposite, as they counted; and the spot what is left over.
            let mut rest = [0.0f32; 3];
            for (&j, r) in fans[p.fan as usize].ring.iter().zip(&p.ring) {
                let one = (turns.cross(*r) / r.length_squared()).to_array();
                for (c, one) in one.into_iter().enumerate() {
                    force[j as usize][c] += one as f32;
                    rest[c] -= one as f32;
                }
            }
            (0..3).for_each(|c| force[p.point as usize][c] += rest[c]);
            frames.push(p.body, DVec3::ZERO, own);
        }
        tally
    }

    /// The spots that something can turn about, and what the sheet does to it there (N m).
    pub fn loads(&self) -> impl Iterator<Item = (u32, f64)> + '_ {
        self.all.iter().map(|p| (p.point, p.load.length()))
    }
}

fn from(x: &[DVec3], i: u32, j: u32) -> DVec3 {
    x[j as usize] - x[i as usize]
}

/// Whether these are one point, or on a line that none is further from than `wide`; none are not.
fn in_line(all: &[DVec3], wide: f64) -> bool {
    let far = |p: DVec3| {
        let d = |a: &&DVec3| a.distance_squared(p);
        all.iter().max_by(|a, b| d(a).total_cmp(&d(b))).copied()
    };
    let Some(a) = all.first().and_then(|&p| far(p)) else {
        return false;
    };
    let b = far(a).unwrap_or(a);
    let along = (b - a).normalize_or_zero();
    all.iter().all(|&p| (p - a).cross(along).length() <= wide)
}

impl Pivot {
    /// The energy it holds (J).
    fn holds(&self) -> f64 {
        if self.stiff > 0.0 {
            0.5 * self.load.length_squared() / self.stiff
        } else {
            0.0
        }
    }

    /// What turns the corners round about, and what turns its body.
    fn one(
        &mut self,
        fan: &Fan,
        frames: &Frames,
        x: &[DVec3],
        mass: &[f64],
        most: f64,
        damping: f64,
        tally: &mut Tally,
    ) -> Push {
        debug_assert!(frames.by[self.point as usize] != FREE);
        let f = &frames.all[frames.parts[self.body as usize].frame as usize];
        // How the sheet turned is what comes nearest to how each corner round it went, seen from
        // the spot; every corner counts alike, however far off it is.
        let (mut all, mut went, mut ease) = (DMat3::ZERO, DVec3::ZERO, 0f64);
        for (&j, was) in fan.ring.iter().zip(&mut self.ring) {
            let r = from(x, self.point, j);
            let near = 1.0 / r.length_squared();
            all += spread(r) * near;
            went += was.cross(r) * near;
            ease = ease.max(near / mass[j as usize]);
            *was = r;
        }
        let turned = f.turn * self.turn.conjugate();
        self.turn = f.turn;
        let turned = turned.xyz() * (2.0 * turned.w);
        // The least of a matrix's three is at least four times their product over the square of
        // their sum: how easily the corners are turned the way they resist least.
        let least = 4.0 * all.determinant() / (2.0 * fan.ring.len() as f64).powi(2);
        let stiff = if least > 1e-6 {
            let ease = ease / least + 1.0 / f.stubborn();
            fan.stiff.min(SHARE * most / ease)
        } else {
            0.0
        };
        // What it holds stays when it gets softer, and it does not get stiffer for a little.
        if stiff < self.stiff || stiff > 1.2 * self.stiff {
            if self.stiff > 0.0 {
                self.load *= (stiff / self.stiff).sqrt();
            }
            self.stiff = stiff;
        }
        if stiff == 0.0 {
            (self.load, self.drag) = (DVec3::ZERO, DVec3::ZERO);
            return Push::default();
        }
        let back = all.inverse();
        let own = f.stands.transpose() * (turned - back * went);
        let mut load = self.load - own * self.stiff;
        let size = load.length();
        if size > fan.most {
            load *= fan.most / size;
            tally.plastic += fan.most * (size - fan.most) / self.stiff;
        }
        let drag = (load - self.load) * damping;
        tally.damped -= 0.5 * (drag + self.drag).dot(own);
        (self.load, self.drag) = (load, drag);
        tally.elastic += self.holds();
        let push = f.stands * (load + drag);
        Push {
            force: DVec3::ZERO,
            turns: [back * -push, push],
        }
    }
}
