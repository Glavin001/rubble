//! Rigid things: an engine, a wheel, the cross-section of a member at one of its stations.
//!
//! A frame carries points: of its own surface, which contact sees, and of the sheets joined to
//! it. A push on a carried point moves the whole frame, and every other point with it.
//!
//! Everything's place in a frame is kept as where it was when the model was made (`home`), so a
//! frame can come apart into several and each keeps its own.

use crate::model::Model;
use glam::{DMat3, DQuat, DVec3};

/// Carried by no frame.
pub const FREE: u32 = u32::MAX;

#[derive(Clone, Debug)]
pub struct Frame {
    /// Centre of mass now, and when the model was made.
    pub x: DVec3,
    pub home: DVec3,
    /// How it has turned since.
    pub turn: DQuat,
    pub v: DVec3,
    pub spin: DVec3,
    pub mass: f64,
    /// 1/mass; 0 if it keeps its motion whatever pushes it.
    pub inv: f64,
    /// Angular momentum about its centre.
    pub whirl: DVec3,
    /// How it stands, as a matrix.
    pub stands: DMat3,
    /// Its own inertia about its centre before it turned; that and what the step needs added;
    /// and the inverse of that.
    own: DMat3,
    inertia: DMat3,
    inverse: DMat3,
    /// How it stands in the middle of the step, where its spin and pushes on it are reckoned.
    half: DMat3,
    /// Its velocity and spin a step ago.
    pub was: (DVec3, DVec3),
    whirled: DVec3,
    /// Changes not yet passed on to its points.
    late: (DVec3, DVec3),
    /// What pulls on it this step besides its points (N, N m).
    pub force: DVec3,
    pub torque: DVec3,
    pub points: Vec<u32>,
}

/// A share of a frame's mass: how much, where, and its inertia about there.
#[derive(Clone, Copy, Debug)]
pub struct Mass {
    pub kg: f64,
    pub at: DVec3,
    pub inertia: DMat3,
}

impl Mass {
    pub fn point(kg: f64, at: DVec3) -> Self {
        Mass {
            kg,
            at,
            inertia: DMat3::ZERO,
        }
    }
    /// Several as one.
    pub fn sum(all: &[Mass]) -> Mass {
        let kg: f64 = all.iter().map(|m| m.kg).sum();
        let at = all.iter().fold(DVec3::ZERO, |s, m| s + m.at * m.kg) / kg.max(1e-300);
        let inertia = all.iter().fold(DMat3::ZERO, |s, m| {
            let r = m.at - at;
            s + m.inertia + spread(r) * m.kg
        });
        Mass { kg, at, inertia }
    }
}

/// The inertia of a kilogram at `r`.
pub fn spread(r: DVec3) -> DMat3 {
    let l = DMat3::from_diagonal(DVec3::splat(r.length_squared()));
    l - DMat3::from_cols(r * r.x, r * r.y, r * r.z)
}

/// Which frame carries each point, and the frames.
#[derive(Clone, Debug, Default)]
pub struct Frames {
    pub all: Vec<Frame>,
    /// Each point's frame, or [`FREE`]; where it was in the model; and its place from the
    /// frame's centre now.
    pub on: Vec<u32>,
    pub home: Vec<DVec3>,
    pub arm: Vec<DVec3>,
    dirty: Vec<u32>,
}

impl Frames {
    /// The model's bodies with the points tied to them; `more` is mass besides their own.
    pub fn new(m: &Model, mass: &[f64], more: &[Vec<Mass>]) -> Self {
        let home: Vec<DVec3> = m.points.iter().map(|&p| p.into()).collect();
        let mut s = Frames {
            on: vec![FREE; home.len()],
            arm: vec![DVec3::ZERO; home.len()],
            home,
            ..Default::default()
        };
        let mut shares: Vec<Vec<Mass>> = m
            .bodies
            .iter()
            .zip(more)
            .map(|(b, more)| {
                let [xx, yy, zz, xy, yz, zx] = b.inertia;
                let inertia =
                    DMat3::from_cols_array_2d(&[[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]]);
                let own = Mass {
                    kg: b.mass,
                    at: b.at.into(),
                    inertia,
                };
                std::iter::once(own).chain(more.iter().copied()).collect()
            })
            .collect();
        for t in &m.ties {
            let i = t.point as usize;
            assert!(s.on[i] == FREE, "point {i} is tied to two bodies");
            s.on[i] = t.body;
            shares[t.body as usize].push(Mass::point(mass[i], s.home[i]));
        }
        for (b, shares) in m.bodies.iter().zip(&shares) {
            let mut all = Mass::sum(shares);
            if all.kg <= 0.0 {
                assert!(b.fixed, "a body that can move has no mass");
                all.at = b.at.into();
            }
            let spin: DVec3 = b.spin.into();
            let v = DVec3::from(b.velocity) + spin.cross(all.at - DVec3::from(b.at));
            s.all.push(Frame::new(all, v, spin, b.fixed));
        }
        for (i, &f) in s.on.iter().enumerate() {
            if f != FREE {
                s.all[f as usize].points.push(i as u32);
            }
        }
        s.swing();
        s
    }

    /// Make each frame harder to turn by `more` (kg m²) than it is by itself: before the first
    /// step they keep their spin, later their angular momentum.
    pub fn weigh_down(&mut self, more: &[f64], started: bool) {
        for (f, &more) in self.all.iter_mut().zip(more) {
            if f.inv > 0.0 && f.own != DMat3::ZERO {
                f.weigh(more);
                if started {
                    f.spin = f.answer(f.whirl);
                } else {
                    f.whirl = f.stand() * f.spin;
                }
            }
        }
    }

    /// Get ready for a step's forces: how every frame stands, every carried point's place from
    /// its frame's centre, and nothing pulling yet.
    pub fn ready(&mut self) {
        self.swing();
        for f in &mut self.all {
            (f.force, f.torque) = (DVec3::ZERO, DVec3::ZERO);
        }
    }

    fn swing(&mut self) {
        for f in &mut self.all {
            f.stands = DMat3::from_quat(f.turn);
            for &i in &f.points {
                self.arm[i as usize] = f.stands * (self.home[i as usize] - f.home);
            }
        }
    }

    /// Whether anything can push point `i` about.
    pub fn movable(&self, i: u32, inv: &[f64]) -> bool {
        match self.on[i as usize] {
            FREE => inv[i as usize] > 0.0,
            f => self.all[f as usize].inv > 0.0,
        }
    }
    /// A number for what a push on point `i` moves: the point itself, or its frame.
    pub fn owner(&self, i: u32) -> u32 {
        match self.on[i as usize] {
            FREE => i,
            f => self.on.len() as u32 + f,
        }
    }

    /// Start a step ([`Frames::ready`] and the forces come first): take the forces of `dt` on the frames (their own and `pull` on their
    /// points), and give each point the even motion that ends where its frame will have
    /// carried it.
    pub fn begin(
        &mut self,
        x: &[DVec3],
        v: &mut [DVec3],
        was: &mut [DVec3],
        gravity: DVec3,
        dt: f64,
        pull: impl Fn(usize) -> DVec3,
    ) {
        for f in &mut self.all {
            f.was = (f.v, f.spin);
            f.whirled = f.whirl;
            let (mut force, mut torque) = (f.force, f.torque);
            for &i in &f.points {
                let i = i as usize;
                was[i] = f.v + f.spin.cross(self.arm[i]);
                let p = pull(i);
                force += p;
                torque += self.arm[i].cross(p);
            }
            if f.inv > 0.0 {
                f.v += (force * f.inv + gravity) * dt;
                f.whirl += torque * dt;
                f.wander(dt);
            }
            if f.points.is_empty() {
                continue;
            }
            let ahead = DMat3::from_quat(turned(f.turn, f.spin, dt));
            let to = f.x + f.v * dt;
            for &i in &f.points {
                let i = i as usize;
                v[i] = (to + ahead * (self.home[i] - f.home) - x[i]) / dt;
            }
        }
    }

    /// Give frame `f` momentum and angular momentum; its points hear of it at the next
    /// [`Movers::spread`].
    fn shove(&mut self, f: u32, j: DVec3, l: DVec3) {
        let g = &mut self.all[f as usize];
        if g.inv == 0.0 {
            return;
        }
        if g.late == (DVec3::ZERO, DVec3::ZERO) {
            self.dirty.push(f);
        }
        g.whirl += l;
        g.late.0 += j * g.inv;
        g.late.1 += g.answer(l);
    }

    /// The frames have moved for `dt`.
    pub fn moved(&mut self, dt: f64) {
        for f in &mut self.all {
            f.x += f.v * dt;
            f.turn = turned(f.turn, f.spin, dt);
        }
    }

    /// End a step: each point's own velocity, as its frame has it.
    pub fn finish(&self, v: &mut [DVec3]) {
        for f in &self.all {
            for &i in &f.points {
                v[i as usize] = f.v + f.spin.cross(self.arm[i as usize]);
            }
        }
    }

    pub fn kinetic(&self) -> f64 {
        let own = self.all.iter().filter(|f| f.inv > 0.0);
        own.map(|f| 0.5 * (f.mass * f.v.length_squared() + f.spin.dot(f.whirl)))
            .sum()
    }
    /// For the books: the energy of motion as the step's middle has it, the work that changed
    /// the frames' motion over the last step, and how much of it their own forces did.
    pub fn change(&self, dt: f64) -> [f64; 3] {
        self.all.iter().fold([0.0; 3], |[k, w, m], f| {
            let ((v0, s0), (v1, s1)) = (f.was, (f.v, f.spin));
            let m = m + 0.5 * dt * (f.force.dot(v0 + v1) + f.torque.dot(s0 + s1));
            if f.inv == 0.0 {
                return [k, w, m];
            }
            let push = (v1 - v0) * f.mass;
            let twist = f.whirl - f.whirled;
            [
                k + 0.5 * (f.mass * v0.dot(v1) + s0.dot(f.whirl)),
                w + 0.5 * (push.dot(v0 + v1) + twist.dot(s0 + s1)),
                m,
            ]
        })
    }
    /// Momentum and angular momentum about the world's origin.
    pub fn momentum(&self) -> (DVec3, DVec3) {
        let own = self.all.iter().filter(|f| f.inv > 0.0);
        own.fold((DVec3::ZERO, DVec3::ZERO), |(p, l), f| {
            let k = f.v * f.mass;
            (p + k, l + f.x.cross(k) + f.whirl)
        })
    }
}

impl Frame {
    fn new(m: Mass, v: DVec3, spin: DVec3, fixed: bool) -> Self {
        let mut f = Frame {
            x: m.at,
            home: m.at,
            turn: DQuat::IDENTITY,
            v,
            spin,
            mass: m.kg,
            inv: if fixed { 0.0 } else { 1.0 / m.kg },
            whirl: DVec3::ZERO,
            stands: DMat3::IDENTITY,
            own: DMat3::ZERO,
            inertia: DMat3::ZERO,
            inverse: DMat3::ZERO,
            half: DMat3::IDENTITY,
            was: (v, spin),
            whirled: DVec3::ZERO,
            late: Default::default(),
            force: DVec3::ZERO,
            torque: DVec3::ZERO,
            points: Vec::new(),
        };
        let i = m.inertia;
        let trace = i.x_axis.x + i.y_axis.y + i.z_axis.z;
        if !fixed && trace > 0.0 {
            // Points in a line have no inertia about it. A millionth of the rest cannot be felt.
            let i = i + DMat3::from_diagonal(DVec3::splat(1e-6 * trace));
            f.own = i;
            f.weigh(0.0);
            f.whirl = i * spin;
        }
        f
    }
    /// Its own inertia, and `more` about every axis.
    fn weigh(&mut self, more: f64) {
        self.inertia = self.own + DMat3::from_diagonal(DVec3::splat(more));
        self.inverse = self.inertia.inverse();
        self.half = self.stands;
    }
    /// The spin an angular momentum `l` gives it.
    #[inline(always)]
    fn answer(&self, l: DVec3) -> DVec3 {
        let h = &self.half;
        let own = DVec3::new(h.x_axis.dot(l), h.y_axis.dot(l), h.z_axis.dot(l));
        *h * (self.inverse * own)
    }
    /// Its inertia as it stands.
    fn stand(&self) -> DMat3 {
        self.half * self.inertia * self.half.transpose()
    }
    /// Its own inertia about its centre before it turned.
    pub fn rest_inertia(&self) -> DMat3 {
        self.own
    }
    /// Spin as it will on average for the next `dt`. A spinning thing's axis wanders, so with
    /// its inertia as it stands half way: found in two rounds.
    fn wander(&mut self, dt: f64) {
        for _ in 0..2 {
            self.half = DMat3::from_quat(turned(self.turn, self.spin, 0.5 * dt));
            self.spin = self.answer(self.whirl);
        }
    }
}

/// `turn` after spinning at `w` for `dt`.
fn turned(turn: DQuat, w: DVec3, dt: f64) -> DQuat {
    let half = w * (0.5 * dt);
    let s = half.length_squared();
    if s > 0.01 {
        return (DQuat::from_scaled_axis(w * dt) * turn).normalize();
    }
    // The series of sine and cosine, to the last bit for so small a turn.
    let sin = 1.0 - s / 6.0 * (1.0 - s / 20.0 * (1.0 - s / 42.0 * (1.0 - s / 72.0)));
    let cos =
        1.0 - s / 2.0 * (1.0 - s / 12.0 * (1.0 - s / 30.0 * (1.0 - s / 56.0 * (1.0 - s / 90.0))));
    let v = half * sin;
    let q = DQuat::from_xyzw(v.x, v.y, v.z, cos) * turn;
    // Already of length 1 but for rounding.
    q * (1.5 - 0.5 * q.length_squared())
}

/// Momentum and angular momentum given to up to four points or their frames, all of it summing
/// to a pure twist.
#[derive(Clone, Copy, Debug, Default)]
pub struct Couple([(u32, DVec3, DVec3); 4]);

impl Couple {
    /// The work it did, given every free point's velocity before and after.
    pub fn work(&self, was: &[DVec3], v: &[DVec3], frames: &Frames) -> f64 {
        let each = |&(i, j, l): &(u32, DVec3, DVec3)| match frames.on[i as usize] {
            FREE => 0.5 * j.dot(was[i as usize] + v[i as usize]),
            f => {
                let f = &frames.all[f as usize];
                0.5 * (j.dot(f.was.0 + f.v) + l.dot(f.was.1 + f.spin))
            }
        };
        self.0.iter().map(each).sum()
    }
}

/// Everything that moves, and how it answers a push at points: free ones by themselves, carried
/// ones by their frame.
pub struct Movers<'a> {
    pub v: &'a mut [DVec3],
    pub inv: &'a [f64],
    pub frames: &'a mut Frames,
}

impl Movers<'_> {
    #[inline]
    fn velocity(&self, i: usize) -> DVec3 {
        match self.frames.on[i] {
            FREE => self.v[i],
            f => {
                let (dv, dw) = self.frames.all[f as usize].late;
                self.v[i] + dv + dw.cross(self.frames.arm[i])
            }
        }
    }
    /// How fast A's nearest point leaves B's: Σ wᵢ vᵢ.
    #[inline]
    pub fn relative(&self, at: &[u32; 4], w: &[f64; 4]) -> DVec3 {
        (0..4).fold(DVec3::ZERO, |a, c| a + self.velocity(at[c] as usize) * w[c])
    }
    /// The part of that across `n`.
    #[inline]
    pub fn across(&self, at: &[u32; 4], w: &[f64; 4], n: DVec3) -> DVec3 {
        let u = self.relative(at, w);
        u - n * u.dot(n)
    }
    /// Push A by the impulse `j` and B by −`j` at their nearest points.
    #[inline]
    pub fn give(&mut self, at: &[u32; 4], w: &[f64; 4], j: DVec3, log: &mut [DVec3]) {
        for c in 0..4 {
            let i = at[c] as usize;
            let j = j * w[c];
            log[i] += j;
            match self.frames.on[i] {
                FREE => self.v[i] += j * self.inv[i],
                f => {
                    let r = self.frames.arm[i];
                    self.frames.shove(f, j, r.cross(j));
                }
            }
        }
    }
    /// How far a unit push along `n` at point `i` alone moves it: 1/kg.
    pub fn give_way(&self, i: u32, n: DVec3) -> f64 {
        match self.frames.on[i as usize] {
            FREE => self.inv[i as usize],
            f => {
                let f = &self.frames.all[f as usize];
                let a = self.frames.arm[i as usize].cross(n);
                f.inv + a.dot(f.answer(a))
            }
        }
    }
    /// What a pair weighs along `n` (kg); 0 if nothing can move it.
    pub fn weigh(&self, at: &[u32; 4], w: &[f64; 4], n: DVec3) -> f64 {
        let on = at.map(|i| self.frames.on[i as usize]);
        let mut s = 0.0;
        for c in 0..4 {
            let f = on[c];
            if f == FREE {
                s += w[c] * w[c] * self.inv[at[c] as usize];
            } else if !on[..c].contains(&f) {
                // All its points at once.
                let (mut line, mut turn) = (0.0, DVec3::ZERO);
                for d in (c..4).filter(|&d| on[d] == f) {
                    line += w[d];
                    turn += self.frames.arm[at[d] as usize] * w[d];
                }
                let (f, a) = (&self.frames.all[f as usize], turn.cross(n));
                s += line * line * f.inv + a.dot(f.answer(a));
            }
        }
        if s > 0.0 {
            1.0 / s
        } else {
            0.0
        }
    }
    /// A push between points that are not in line with it, or across a gap, also turns what it
    /// pushes: `lost` of angular momentum appears from nowhere. Take it back by turning
    /// everything the pair's points belong to as one. Nothing to do where one side cannot move:
    /// the ground takes it.
    pub fn untwist(&mut self, at: &[u32; 4], x: &[DVec3], lost: DVec3) -> Option<Couple> {
        let own = at.map(|i| self.frames.owner(i));
        let mut parts = [None; 4];
        for c in 0..4 {
            if own[..c].contains(&own[c]) {
                continue;
            }
            let part = match self.frames.on[at[c] as usize] {
                FREE => Mass::point(1.0 / self.inv[at[c] as usize], x[at[c] as usize]),
                f => {
                    let f = &self.frames.all[f as usize];
                    Mass {
                        kg: 1.0 / f.inv,
                        at: f.x,
                        inertia: f.stand(),
                    }
                }
            };
            if !part.kg.is_finite() {
                return None;
            }
            parts[c] = Some(part);
        }
        let all = Mass::sum(&parts.iter().flatten().copied().collect::<Vec<_>>());
        let spin = all.inertia.inverse() * -lost;
        if !spin.is_finite() {
            return None;
        }
        let mut couple = Couple::default();
        for c in 0..4 {
            let Some(p) = parts[c] else { continue };
            let (j, l) = (spin.cross(p.at - all.at) * p.kg, p.inertia * spin);
            couple.0[c] = (at[c], j, l);
            match self.frames.on[at[c] as usize] {
                FREE => self.v[at[c] as usize] += j / p.kg,
                f => self.frames.shove(f, j, l),
            }
        }
        Some(couple)
    }
    /// Pass the frames' changes on to all their points.
    pub fn spread(&mut self) {
        let fs = &mut *self.frames;
        for k in fs.dirty.drain(..) {
            let f = &mut fs.all[k as usize];
            let (dv, dw) = std::mem::take(&mut f.late);
            f.v += dv;
            f.spin += dw;
            for &i in &f.points {
                self.v[i as usize] += dv + dw.cross(fs.arm[i as usize]);
            }
        }
    }
}
