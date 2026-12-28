//! Rigid things: an engine, a wheel, the cross-section of a member at one of its stations.
//!
//! A frame carries points: of its own surface, which contact sees, and of the sheets joined to
//! it. A push on a carried point moves the whole frame, and every other point with it.
//!
//! Bodies welded together move as one frame. Everything's place in a frame is kept as where it
//! was when the model was made (`home`), so a frame can come apart into several and each keeps
//! its own.

use crate::crew::{Crew, Split};
use crate::model::Model;
use crate::tumble::Tumble;
use glam::{DMat3, DQuat, DVec3};
use std::collections::BTreeMap;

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
    /// How it stands, as a matrix, where the step's pushes meet it.
    pub stands: DMat3,
    /// Its own inertia about its centre before it turned; that and what the step needs added;
    /// and the inverse of that.
    own: DMat3,
    inertia: DMat3,
    inverse: DMat3,
    free: Tumble,
    /// How it will have turned in so long (s), while nothing pushes it.
    next: (DQuat, f64),
    /// For how long yet the way its points go leads to where it will have carried them (s).
    aim: f64,
    /// Its velocity and spin a step ago.
    pub was: (DVec3, DVec3),
    whirled: DVec3,
    /// What everything but contact gave it since (N s, N m s).
    kick: (DVec3, DVec3),
    /// The energy it turns with (J), as it stood at the last of the step's pushes.
    whirls: f64,
    /// It hangs on nothing.
    pub loose: bool,
    /// What its bodies' members and mounts do to it this step (N, N m).
    force: DVec3,
    torque: DVec3,
    /// The model's bodies in it, and the points it carries.
    pub bodies: Vec<u32>,
    pub points: Vec<u32>,
}

/// One of the model's bodies, in the frame that moves it.
#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub frame: u32,
    /// Its own mass and its members' halves, where they were in the model.
    pub mass: Mass,
    pub(crate) fixed: bool,
    /// Its own, with the points tied to it for good.
    pub firm: Mass,
    /// Those points alone.
    pub sheet: Mass,
    /// Made harder to turn by this, for the step to carry its members (kg m²).
    pub extra: f64,
    /// What its members and mounts do to it this step, about its frame's centre (N, N m).
    pub force: DVec3,
    pub torque: DVec3,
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
        // Smaller than a micrometre it is a point, and what is left is rounding.
        let size = inertia.x_axis.x + inertia.y_axis.y + inertia.z_axis.z;
        let inertia = if size > 1e-12 * kg {
            inertia
        } else {
            DMat3::ZERO
        };
        Mass { kg, at, inertia }
    }
}

/// These numbers in groups: those of a pair are in one.
pub fn groups(
    all: impl Iterator<Item = u32>,
    pairs: impl Iterator<Item = [u32; 2]>,
) -> Vec<Vec<u32>> {
    let mut root: BTreeMap<u32, u32> = all.map(|i| (i, i)).collect();
    fn top(root: &BTreeMap<u32, u32>, mut i: u32) -> u32 {
        while root[&i] != i {
            i = root[&i];
        }
        i
    }
    for [a, b] in pairs {
        let (a, b) = (top(&root, a), top(&root, b));
        root.insert(a.max(b), a.min(b));
    }
    let mut groups: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for &i in root.keys() {
        groups.entry(top(&root, i)).or_default().push(i);
    }
    groups.into_values().collect()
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
    /// The model's bodies.
    pub parts: Vec<Part>,
    /// Each point's frame, or [`FREE`]; where it was in the model; and its place from the
    /// frame's centre now.
    pub on: Vec<u32>,
    pub home: Vec<DVec3>,
    pub arm: Vec<DVec3>,
    /// The same as a step that had to be split began.
    first: Vec<DVec3>,
    stood: Vec<DMat3>,
    /// The body each point is tied to, or [`FREE`], and its mass.
    pub by: Vec<u32>,
    kg: Vec<f64>,
    /// What contact sees of each frame.
    pub motion: Vec<Motion>,
}

/// What contact needs of a frame, close together: how it moves, and answers pushes, where the
/// step's pushes meet it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Motion {
    pub v: DVec3,
    pub spin: DVec3,
    pub inv: f64,
    pub ease: Ease,
    /// The angular momentum it was given and has not yet passed on, and whether it was given any.
    pub gain: DVec3,
    pub hit: bool,
    /// Its points do not know yet how it moves now.
    pub ahead: bool,
}

impl Motion {
    /// Change its velocity and spin, for that much angular momentum.
    #[inline(always)]
    pub fn change(&mut self, dv: DVec3, dw: DVec3, l: DVec3) {
        if self.inv > 0.0 {
            self.v += dv;
            self.spin += dw;
            self.gain += l;
            self.hit = true;
        }
    }
}

/// The inverse of an inertia as a frame stands: the spin a moment gives (xx, yy, zz, yz, zx, xy).
#[derive(Clone, Copy, Debug, Default)]
pub struct Ease(pub [f64; 6]);

impl Ease {
    /// Row and column of each number.
    pub const ORDER: [[usize; 2]; 6] = [[0, 0], [1, 1], [2, 2], [1, 2], [2, 0], [0, 1]];
    fn new(m: &DMat3) -> Self {
        let [x, y, z] = [m.x_axis, m.y_axis, m.z_axis];
        Ease([x.x, y.y, z.z, y.z, x.z, x.y])
    }
    #[inline(always)]
    pub fn of(&self, l: DVec3) -> DVec3 {
        let [xx, yy, zz, yz, zx, xy] = self.0;
        DVec3::new(
            xx * l.x + xy * l.y + zx * l.z,
            xy * l.x + yy * l.y + yz * l.z,
            zx * l.x + yz * l.y + zz * l.z,
        )
    }
}

/// Frames that one core takes at a time. A point is carried by one frame, so no other piece has
/// it.
const PIECE: usize = 8;

impl Frames {
    /// The model's bodies, those welded together as one, with the points tied to them; `more` is
    /// mass besides their own.
    pub fn new(m: &Model, mass: &[f64], more: &[Vec<Mass>]) -> Self {
        let home: Vec<DVec3> = m.points.iter().map(|&p| p.into()).collect();
        let mut s = Frames {
            on: vec![FREE; home.len()],
            by: vec![FREE; home.len()],
            arm: vec![DVec3::ZERO; home.len()],
            kg: mass.to_vec(),
            home,
            ..Default::default()
        };
        for (b, more) in m.bodies.iter().zip(more) {
            let [xx, yy, zz, xy, yz, zx] = b.inertia;
            let own = Mass {
                kg: b.mass,
                at: b.at.into(),
                inertia: DMat3::from_cols_array_2d(&[[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]]),
            };
            let all: Vec<Mass> = std::iter::once(own).chain(more.iter().copied()).collect();
            let mut mass = Mass::sum(&all);
            if mass.kg <= 0.0 {
                mass.at = b.at.into();
            }
            s.parts.push(Part {
                frame: 0,
                mass,
                firm: mass,
                sheet: Mass::point(0.0, mass.at),
                fixed: b.fixed,
                extra: 0.0,
                force: DVec3::ZERO,
                torque: DVec3::ZERO,
            });
        }
        for t in &m.ties {
            let i = t.point as usize;
            assert!(s.by[i] == FREE, "point {i} is tied to two bodies");
            s.by[i] = t.body;
            if t.hold.is_none() {
                let p = &mut s.parts[t.body as usize];
                let point = Mass::point(s.kg[i], s.home[i]);
                p.firm = Mass::sum(&[p.firm, point]);
                p.sheet = Mass::sum(&[p.sheet, point]);
            }
        }
        let pairs = m.welds.iter().map(|w| w.bodies);
        for bodies in groups(0..m.bodies.len() as u32, pairs) {
            let on = |i: &u32| bodies.contains(&s.by[*i as usize]);
            let points: Vec<u32> = (0..s.by.len() as u32).filter(on).collect();
            let all = s.gather(&bodies, &points);
            assert!(
                all.kg > 0.0 || s.holds_still(&bodies),
                "nothing gives bodies {bodies:?} any mass, and they can move"
            );
            // Bodies that start with different motions share it out.
            let own = |&b: &u32| {
                let (b, kg) = (&m.bodies[b as usize], s.parts[b as usize].mass.kg);
                let spin = DVec3::from(b.spin);
                let v = DVec3::from(b.velocity) + spin.cross(all.at - DVec3::from(b.at));
                (if b.fixed { 1e300 } else { kg.max(1e-300) }, v, spin)
            };
            let each: Vec<_> = bodies.iter().map(own).collect();
            let top = each.iter().fold(0.0, |a: f64, e| a.max(e.0));
            let whole: f64 = each.iter().map(|e| e.0 / top).sum();
            let mean = |of: fn(&(f64, DVec3, DVec3)) -> DVec3| {
                each.iter()
                    .fold(DVec3::ZERO, |a, e| a + of(e) * (e.0 / top / whole))
            };
            let (v, spin) = (mean(|e| e.1), mean(|e| e.2));
            s.add(
                Frame::new(all, v, spin, s.holds_still(&bodies)),
                bodies,
                points,
            );
        }
        s.swing(&Crew::default());
        s
    }

    /// The mass of some bodies and points together, where they were in the model.
    fn gather(&self, bodies: &[u32], points: &[u32]) -> Mass {
        let bodies = bodies.iter().map(|&b| self.parts[b as usize].mass);
        let points = points
            .iter()
            .map(|&i| Mass::point(self.kg[i as usize], self.home[i as usize]));
        let all: Vec<Mass> = bodies.chain(points).collect();
        let mut sum = Mass::sum(&all);
        if sum.kg <= 0.0 {
            sum.at = all[0].at;
        }
        sum
    }
    fn holds_still(&self, bodies: &[u32]) -> bool {
        bodies.iter().any(|&b| self.parts[b as usize].fixed)
    }
    /// Put in a frame of these bodies and points.
    fn add(&mut self, mut f: Frame, bodies: Vec<u32>, points: Vec<u32>) {
        let id = self.all.len() as u32;
        self.claim(id, &bodies, &points);
        (f.bodies, f.points) = (bodies, points);
        self.all.push(f);
    }
    fn claim(&mut self, id: u32, bodies: &[u32], points: &[u32]) {
        bodies
            .iter()
            .for_each(|&b| self.parts[b as usize].frame = id);
        points.iter().for_each(|&i| self.on[i as usize] = id);
    }

    /// Take frame `f` apart, into these groups of its bodies, each with the points tied to it;
    /// points tied to none of them (`by` is [`FREE`]) go free, with their velocity in `v`. All
    /// of it moves on as it did, so momentum, spin and energy stay what they were. Adds the points
    /// that `f` does not carry any more to `left_it`.
    pub fn split(&mut self, f: u32, into: Vec<Vec<u32>>, v: &mut [DVec3], left_it: &mut Vec<u32>) {
        let mut old = self.all[f as usize].clone();
        old.swing();
        let r = old.stands;
        let carried = |home: DVec3| old.v + old.spin.cross(r * (home - old.home));
        for &i in &old.points {
            if self.by[i as usize] == FREE {
                self.on[i as usize] = FREE;
                v[i as usize] = carried(self.home[i as usize]);
                left_it.push(i);
            }
        }
        // What the pieces and the freed points have of the old one's angular momentum.
        let mut left = old.whirl;
        let mut take = |at: DVec3, kg: f64, own: DVec3| {
            let d = r * (at - old.home);
            left -= d.cross(old.spin.cross(d)) * kg + own;
        };
        for &i in old.points.iter().filter(|&&i| self.on[i as usize] == FREE) {
            take(self.home[i as usize], self.kg[i as usize], DVec3::ZERO);
        }
        let mut made = Vec::new();
        for bodies in into {
            let on = |i: &&u32| bodies.contains(&self.by[**i as usize]);
            let points: Vec<u32> = old.points.iter().filter(on).copied().collect();
            let all = self.gather(&bodies, &points);
            let still = self.holds_still(&bodies);
            let mut g = Frame::new(all, carried(all.at), old.spin, still);
            g.x = old.x + r * (all.at - old.home);
            (g.turn, g.stands) = (old.turn, r);
            let extra = bodies.iter().map(|&b| self.parts[b as usize].extra).sum();
            if g.own != DMat3::ZERO {
                g.weigh(extra);
                g.whirl = g.stand() * g.spin;
            }
            take(all.at, all.kg, g.whirl);
            made.push((g, bodies, points));
        }
        // What rounding and what the step needed added leave over goes to the heaviest.
        if let Some((g, ..)) = made
            .iter_mut()
            .filter(|_| old.inv > 0.0)
            .max_by(|a, b| a.0.mass.total_cmp(&b.0.mass))
        {
            g.whirl += left;
            g.spin = g.answer(g.whirl);
        }
        for (k, (mut g, bodies, points)) in made.into_iter().enumerate() {
            (g.was, g.whirled) = ((g.v, g.spin), g.whirl);
            g.swing();
            for &i in &points {
                self.arm[i as usize] = g.stands * (self.home[i as usize] - g.home);
            }
            if k == 0 {
                self.claim(f, &bodies, &points);
                (g.bodies, g.points) = (bodies, points);
                self.all[f as usize] = g;
            } else {
                left_it.extend_from_slice(&points);
                self.add(g, bodies, points);
            }
        }
    }

    /// A new point takes `kg` of point `i` and is carried as that is; they are put `by` so far
    /// from where that was, which leaves their common centre there.
    pub fn share(&mut self, i: u32, kg: f64, by: [DVec3; 2]) {
        let (i, new) = (i as usize, self.on.len() as u32);
        let f = self.on[i];
        let back = match self.all.get(f as usize) {
            Some(f) => f.stands.transpose(),
            None => DMat3::ZERO,
        };
        self.on.push(f);
        self.by.push(self.by[i]);
        self.kg.push(kg);
        self.kg[i] -= kg;
        self.home.push(self.home[i] + back * by[1]);
        self.home[i] += back * by[0];
        self.arm.push(self.arm[i] + by[1]);
        self.arm[i] += by[0];
        if let Some(f) = self.all.get_mut(f as usize) {
            f.points.push(new);
        }
    }
    /// The points tied to a body for good are these now.
    pub fn retie(&mut self, body: u32, points: &[u32]) {
        let point = |&i: &u32| Mass::point(self.kg[i as usize], self.home[i as usize]);
        let all: Vec<Mass> = points.iter().map(point).collect();
        let p = &mut self.parts[body as usize];
        p.sheet = if all.is_empty() {
            Mass::point(0.0, p.mass.at)
        } else {
            Mass::sum(&all)
        };
        p.firm = Mass::sum(&[p.mass, p.sheet]);
    }

    /// Before the first step: make each body harder to turn by `more` (kg m²) than it is by itself.
    pub fn weigh_down(&mut self, more: &[f64]) {
        for (p, &more) in self.parts.iter_mut().zip(more) {
            p.extra = more;
        }
        for f in &mut self.all {
            if f.inv > 0.0 && f.own != DMat3::ZERO {
                let parts = &self.parts;
                f.weigh(f.bodies.iter().map(|&b| parts[b as usize].extra).sum());
                f.whirl = f.stand() * f.spin;
            }
        }
    }

    /// Push body `b` with `force`, and turn it by `torque` about its frame's centre.
    #[inline(always)]
    pub fn push(&mut self, b: u32, force: DVec3, torque: DVec3) {
        let p = &mut self.parts[b as usize];
        p.force += force;
        p.torque += torque;
    }

    /// Get ready for a step's forces: how every frame stands, and every carried point's place from
    /// its frame's centre.
    pub fn swing(&mut self, crew: &Crew) {
        let (home, arm) = (&self.home, Split::new(&mut self.arm));
        crew.chunks(&mut self.all, PIECE, |_, some| {
            for f in some {
                f.swing();
                for &i in &f.points {
                    let i = i as usize;
                    unsafe { *arm.at(i) = f.stands * (home[i] - f.home) };
                }
            }
        });
    }

    /// Whether point `i` is on a rigid piece that hangs on nothing.
    pub fn loose(&self, i: u32) -> bool {
        let f = self.on[i as usize];
        f != FREE && self.all[f as usize].loose
    }

    /// Whether anything can push point `i` about.
    pub fn movable(&self, i: u32, inv: &[f64]) -> bool {
        match self.on[i as usize] {
            FREE => inv[i as usize] > 0.0,
            f => self.all[f as usize].inv > 0.0,
        }
    }
    /// Whether anything can push the thing with number `who` about.
    pub fn gives(&self, who: u32, inv: &[f64]) -> bool {
        let one = inv.get(who as usize);
        *one.unwrap_or_else(|| &self.all[who as usize - inv.len()].inv) > 0.0
    }
    /// A number for what a push on point `i` moves: the point itself, or its frame.
    pub fn owner(&self, i: u32) -> u32 {
        match self.on[i as usize] {
            FREE => i,
            f => self.on.len() as u32 + f,
        }
    }

    /// Start a step ([`Frames::swing`] and the forces come first): take the forces of `dt` on the
    /// frames (their own and `pull` on their points), and give each point the even motion that
    /// ends where its frame will have carried it.
    pub fn begin(
        &mut self,
        x: &[DVec3],
        v: &mut [DVec3],
        was: &mut [DVec3],
        gravity: DVec3,
        [push, dt]: [f64; 2],
        pull: impl Fn(usize) -> DVec3 + Sync,
        crew: &Crew,
    ) {
        self.motion.resize(self.all.len(), Motion::default());
        let (arm, home, parts) = (&self.arm, &self.home, &self.parts);
        let (v, was) = (Split::new(v), Split::new(was));
        let motion = Split::new(&mut self.motion);
        let one = |(k, f): (usize, &mut Frame)| {
            f.was = (f.v, f.spin);
            f.whirled = f.whirl;
            (f.force, f.torque) = (DVec3::ZERO, DVec3::ZERO);
            for &b in &f.bodies {
                let p = &parts[b as usize];
                f.force += p.force;
                f.torque += p.torque;
            }
            let (mut force, mut torque) = (f.force, f.torque);
            for &i in &f.points {
                let i = i as usize;
                unsafe { *was.at(i) = f.v + f.spin.cross(arm[i]) };
                let p = pull(i);
                force += p;
                torque += arm[i].cross(p);
            }
            if f.inv > 0.0 {
                f.kick = ((force + gravity * f.mass) * push, torque * push);
                f.v += f.kick.0 * f.inv;
                f.whirl += f.kick.1;
                f.spin = f.answer(f.whirl);
            }
            f.next.1 = 0.0;
            if f.points.is_empty() {
                return;
            }
            unsafe { *motion.at(k) = f.motion() };
            f.lead(x, home, &v, dt);
        };
        crew.chunks(&mut self.all, PIECE, |k, some| {
            (k * PIECE..).zip(some).for_each(one)
        });
    }

    /// The frames have moved for `dt`.
    pub fn moved(&mut self, dt: f64, crew: &Crew) {
        let one = |f: &mut Frame| {
            f.x += f.v * dt;
            f.ahead(dt);
            f.turn = f.next.0;
            f.next.1 = 0.0;
            f.aim -= dt;
        };
        crew.chunks(&mut self.all, PIECE, |_, some| {
            some.iter_mut().for_each(one)
        });
    }

    /// Take a shorter way of `dt` before the next look: the points of these frames alone, for all
    /// others go on along theirs.
    pub fn shorten(&mut self, who: &[u32], x: &[DVec3], v: &mut [DVec3], dt: f64) {
        let v = Split::new(v);
        for &f in who {
            self.all[f as usize].lead(x, &self.home, &v, dt);
        }
    }

    /// Go on with `left` of a step after moving for part of it: the points of a frame whose even
    /// way ends before that go another, to where it will have carried them.
    pub fn resume(&mut self, x: &[DVec3], v: &mut [DVec3], left: f64, crew: &Crew) {
        if self.first.is_empty() {
            self.first.clone_from(&self.arm);
            self.stood = self.all.iter().map(|f| f.stands).collect();
        }
        let (home, arm, v) = (&self.home, Split::new(&mut self.arm), Split::new(v));
        let motion = Split::new(&mut self.motion);
        let one = |(k, f): (usize, &mut Frame)| {
            f.swing();
            unsafe { *motion.at(k) = f.motion() };
            for &i in &f.points {
                let i = i as usize;
                unsafe { *arm.at(i) = f.stands * (home[i] - f.home) };
            }
            if f.aim < left {
                f.lead(x, home, &v, left);
            }
        };
        crew.chunks(&mut self.all, PIECE, |k, some| {
            let all = (k * PIECE..).zip(some);
            all.filter(|(_, f)| !f.points.is_empty()).for_each(one)
        });
    }

    /// End a step: each point's own velocity, as its frame has it where the step's forces met it.
    pub fn finish(&mut self, v: &mut [DVec3], crew: &Crew) {
        let turning = |f: &Frame| 0.5 * f.spin.dot(f.whirl);
        self.all.iter_mut().for_each(|f| f.whirls = turning(f));
        if !self.first.is_empty() {
            self.arm = std::mem::take(&mut self.first);
            for (f, stood) in self.all.iter_mut().zip(self.stood.drain(..)) {
                f.stands = stood;
                f.reckon();
            }
        }
        let (arm, v) = (&self.arm, Split::new(v));
        crew.chunks(&mut self.all, PIECE, |_, some| {
            for f in some {
                for &i in &f.points {
                    unsafe { *v.at(i as usize) = f.v + f.spin.cross(arm[i as usize]) };
                }
            }
        });
    }

    pub fn kinetic(&self) -> f64 {
        let own = self.all.iter().filter(|f| f.inv > 0.0);
        own.map(|f| 0.5 * (f.mass * f.v.length_squared() + f.spin.dot(f.whirl)))
            .sum()
    }
    /// For the books: the energy of motion after contact and half of what else pushed, the work
    /// that changed the frames' motion over the last step, how much of it their own forces did,
    /// and what contact took besides: its work is reckoned from how they stood at first, and one
    /// that spins fast had turned by when some of it was done.
    pub fn change(&self, dt: f64) -> [f64; 4] {
        self.all.iter().fold([0.0; 4], |[k, w, m, t], f| {
            let ((v0, s0), (v1, s1)) = (f.was, (f.v, f.spin));
            let m = m + 0.5 * dt * (f.force.dot(v0 + v1) + f.torque.dot(s0 + s1));
            if f.inv == 0.0 {
                return [k, w, m, t];
            }
            let push = (v1 - v0) * f.mass;
            let twist = f.whirl - f.whirled;
            let own = 0.5 * (f.kick.0.dot(v1) + f.kick.1.dot(s1));
            [
                k + 0.5 * f.mass * v1.length_squared() + f.whirls - own,
                w + 0.5 * (push.dot(v0 + v1) + twist.dot(s0 + s1)),
                m,
                t + 0.5 * s1.dot(f.whirl) - f.whirls,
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

/// A body is at least this hard to turn about any axis, as a share of all three together.
///
/// Points in a line have no inertia about it, and what hangs on them could spin as it liked. A
/// thousandth of the rest cannot be felt. It must not be far less: a step swings the line by an
/// angle, and half the square of that is by how much the push that swung it has missed being
/// square to the line. That is up to some 10⁻⁴, and turns it about the line. With a millionth, a
/// piece of 5·10⁻¹¹ kg m² got to 14 million rad/s so, and took 500 kJ from nowhere.
const SLIM: f64 = 1e-3;

/// No more than the least of the three inertias of `i`, which are `trace` together.
fn least(i: &DMat3, trace: f64) -> f64 {
    4.0 * i.determinant() / (trace * trace)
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
            free: Tumble::default(),
            next: (DQuat::IDENTITY, 0.0),
            aim: 0.0,
            was: (v, spin),
            whirled: DVec3::ZERO,
            kick: (DVec3::ZERO, DVec3::ZERO),
            whirls: 0.0,
            loose: false,
            force: DVec3::ZERO,
            torque: DVec3::ZERO,
            bodies: Vec::new(),
            points: Vec::new(),
        };
        let i = m.inertia;
        let trace = i.x_axis.x + i.y_axis.y + i.z_axis.z;
        if !fixed && trace > 0.0 {
            let i = i + DMat3::from_diagonal(
                DVec3::splat(SLIM * trace - least(&i, trace)).max(DVec3::ZERO),
            );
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
        self.free = Tumble::new(self.inertia);
    }
    /// The spin an angular momentum `l` gives it.
    #[inline(always)]
    pub(crate) fn answer(&self, l: DVec3) -> DVec3 {
        self.standing(&self.stands, l)
    }
    /// The same if it stood like this.
    #[inline(always)]
    fn standing(&self, r: &DMat3, l: DVec3) -> DVec3 {
        let own = DVec3::new(r.x_axis.dot(l), r.y_axis.dot(l), r.z_axis.dot(l));
        *r * (self.inverse * own)
    }
    /// Its inertia as it stands.
    pub(crate) fn stand(&self) -> DMat3 {
        self.stands * self.inertia * self.stands.transpose()
    }
    /// How hard it is to turn, about whatever axis that is easiest (kg m²); 0 if it cannot be.
    pub(crate) fn stubborn(&self) -> f64 {
        let i = &self.inverse;
        let ease = i.x_axis.x + i.y_axis.y + i.z_axis.z;
        if self.inv > 0.0 && ease > 0.0 {
            1.0 / ease
        } else {
            0.0
        }
    }
    /// Reckon the step's pushes where it is now.
    fn swing(&mut self) {
        self.stands = DMat3::from_quat(self.turn);
        self.reckon();
    }
    /// Its spin, from its angular momentum and how it stands.
    fn reckon(&mut self) {
        if self.inv > 0.0 {
            self.spin = self.answer(self.whirl);
        }
    }
    /// What contact sees of it.
    fn motion(&self) -> Motion {
        Motion {
            v: self.v,
            spin: self.spin,
            inv: self.inv,
            ease: Ease::new(&(self.stands * self.inverse * self.stands.transpose())),
            gain: DVec3::ZERO,
            hit: false,
            ahead: false,
        }
    }
    /// Contact changed its motion: where it will have turned must be found again.
    pub(crate) fn gained(&mut self, m: &Motion) {
        (self.v, self.spin) = (m.v, m.spin);
        self.whirl += m.gain;
        self.next.1 = 0.0;
    }
    /// Give each of its points, now at `x`, the even motion that ends in `dt` just where it will
    /// have carried it if nothing pushes it any more.
    pub(crate) fn lead(&mut self, x: &[DVec3], home: &[DVec3], v: &Split<DVec3>, dt: f64) {
        self.aim = dt;
        let way = self.way(dt);
        for &i in &self.points {
            // No point is carried by two frames.
            unsafe { *v.at(i as usize) = way.of(i, x, home) };
        }
    }
    /// The way it goes for `dt` if nothing pushes it any more.
    pub(crate) fn way(&mut self, dt: f64) -> Way {
        Way {
            to: self.x + self.v * dt,
            ahead: self.ahead(dt),
            home: self.home,
            dt,
        }
    }
    /// How it will stand in `dt` if nothing pushes it any more.
    fn ahead(&mut self, dt: f64) -> DMat3 {
        if self.next.1 != dt {
            let to = if self.inv > 0.0 {
                self.free.after(self.turn, self.whirl, dt)
            } else {
                turned(self.turn, self.spin, dt)
            };
            self.next = (to, dt);
        }
        DMat3::from_quat(self.next.0)
    }
}

/// Where a frame goes, and how it will stand there.
pub(crate) struct Way {
    to: DVec3,
    ahead: DMat3,
    home: DVec3,
    dt: f64,
}

impl Way {
    /// The even motion that takes its point `i` there.
    #[inline(always)]
    pub(crate) fn of(&self, i: u32, x: &[DVec3], home: &[DVec3]) -> DVec3 {
        let i = i as usize;
        (self.to + self.ahead * (home[i] - self.home) - x[i]) / self.dt
    }
}

/// `turn` after spinning at `w` for `dt`.
fn turned(turn: DQuat, w: DVec3, dt: f64) -> DQuat {
    (DQuat::from_scaled_axis(w * dt) * turn).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two weights and nothing else, on a line that leans every way. What swings the line is square
    /// to it but for a step's error, 10⁻⁴: that must not set it spinning about itself.
    #[test]
    fn what_is_in_a_line_spins_about_it_no_faster_than_it_swings() {
        let line = DVec3::new(0.48, 0.6, 0.64);
        let ends = [0.5, -0.5].map(|s| Mass::point(1e-3, s * 0.1 * line));
        let f = Frame::new(Mass::sum(&ends), DVec3::ZERO, DVec3::ZERO, false);
        let across = line.any_orthonormal_vector();
        let hard = 1e-3 * 0.1 * 0.1 / 2.0;
        let spin = f.answer(100.0 * hard * (across + 1e-4 * line));
        let (about, swing) = (spin.dot(line), spin.dot(across));
        println!("swings at {swing:.2} rad/s, spins about itself at {about:.3}");
        assert!((swing - 100.0).abs() < 0.2, "{swing}");
        assert!(about < 0.1 * swing, "{about}");
    }

    /// A body with some breadth keeps the inertia it has.
    #[test]
    fn what_is_broad_enough_is_as_hard_to_turn_as_it_is() {
        for broad in [0.02, 0.5, 1.0] {
            let size = DVec3::new(broad, 1.0, 1.0);
            let turn = DMat3::from_quat(DQuat::from_euler(glam::EulerRot::XYZ, 0.3, -1.1, 0.7));
            let m = Mass {
                kg: 2.0,
                at: DVec3::ONE,
                inertia: turn * DMat3::from_diagonal(size) * turn.transpose(),
            };
            assert_eq!(
                Frame::new(m, DVec3::ZERO, DVec3::ZERO, false).own,
                m.inertia
            );
        }
    }
}
