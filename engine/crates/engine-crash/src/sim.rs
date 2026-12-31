//! One simulation: its state and its step.
//!
//! Explicit leapfrog. Positions and velocities are 64-bit; the elements read positions as
//! whole numbers ([`Grid`]) and do the rest in 32-bit.

use crate::air::Air;
use crate::beam::{Beam, Beams};
use crate::between::Pushes;
use crate::clock::{Clock, Stage};
use crate::contact::{Contact, Settled};
use crate::crease::Creases;
use crate::crew::{Crew, Split};
use crate::fold::{self, Ways};
use crate::frame::{Frames, FREE};
use crate::gather::Gather;
use crate::joint::{Joints, Points};
use crate::ledger::Ledger;
use crate::material::Material;
use crate::model::{Model, Tri, SKIN};
use crate::mount::{self, Held};
use crate::movers::Movers;
use crate::pane::{Lost, Panes};
use crate::pivot::Pivots;
use crate::sheet::{self, Block, Seed, Tally};
use crate::simd::{to_grid, Grid, L, SPAN};
use crate::tear::{gathers, Tears};
use crate::web;
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

pub struct Sim {
    pub x: Vec<DVec3>,
    pub v: Vec<DVec3>,
    pub mass: Vec<f64>,
    /// 1/mass; 0 for a point that keeps its velocity whatever pushes it (a wall, a press) and
    /// for one that a frame carries.
    pub inv: Vec<f64>,
    pub tris: Vec<Tri>,
    pub materials: Vec<Material>,
    pub gravity: DVec3,
    /// How dense the air is that loose pieces fly in (kg/m³): 1.2 on earth, nothing unless set.
    pub air: f64,
    /// How strongly metal damps its own ringing: the fraction of critical damping at the
    /// highest pitch the step can carry, falling in proportion to pitch (at 16,000 steps a
    /// second 0.05 is 1 % at 1 kHz and 0.1 % at 100 Hz, about what welded steel does).
    pub damping: f64,
    /// Steps taken, and time (s).
    pub steps: u64,
    pub time: f64,
    pub ledger: Ledger,
    /// What metal let go of because the step changed (J), which counts as plastic.
    pub eased: f64,
    pub blocks: Vec<Block>,
    /// The triangles solved as metal, eight to a block: see [`metal`].
    pub(crate) metal: Vec<u32>,
    pub creases: Creases,
    pub panes: Panes,
    /// What fell to dice in this step.
    lost: Option<Lost>,
    pub tears: Tears,
    pub frames: Frames,
    pub beams: Beams,
    pub joints: Joints,
    pub mounts: Vec<Held>,
    pub webs: Vec<web::Held>,
    pub pivots: Pivots,
    between: Pushes,
    winds: Air,
    pub contact: Contact,
    /// The cores that work on it. How many makes no difference to the result.
    pub crew: Crew,
    pub(crate) grid: Vec<Grid>,
    /// The step the triangles' stiffness suits.
    fitted: f64,
    /// How long the last step was (s); 0 before the first.
    last: f64,
    /// What the sheets and creases push on each point (N), in all and as each piece of the work
    /// adds it up; and the torques the triangles ask of the creases.
    pub(crate) force: Vec<[f32; 4]>,
    pub(crate) pushes: [Gather; 2],
    turns: Vec<[f32; L]>,
    tallies: Vec<Tally>,
    sums: Vec<[f64; 3]>,
    pub(crate) was: Vec<DVec3>,
    /// Where the points were each time contact split the last step: between these they moved
    /// evenly.
    pub bends: Vec<Vec<DVec3>>,
    /// How fast each point moved over all of that step, if it was split.
    pub(crate) went: Vec<DVec3>,
    /// Where the time went.
    pub clock: Clock,
}

impl Sim {
    pub fn new(m: &Model) -> Self {
        let x: Vec<DVec3> = m.points.iter().map(|&p| p.into()).collect();
        let n = x.len();
        let mut mass = vec![0.0; n];
        for t in m.tris.iter().filter(|t| t.material != SKIN) {
            let [a, b, c] = t.v.map(|i| x[i as usize]);
            let kg = 0.5
                * (b - a).cross(c - a).length()
                * t.thick
                * m.materials[t.material as usize].density;
            t.v.iter().for_each(|&i| mass[i as usize] += kg / 3.0);
        }
        m.lumps.iter().for_each(|&(i, kg)| mass[i as usize] += kg);
        let mut inv: Vec<f64> = mass
            .iter()
            .map(|&m| if m > 0.0 { 1.0 / m } else { 0.0 })
            .collect();
        m.fixed.iter().for_each(|&i| inv[i as usize] = 0.0);
        let grid = x.iter().map(|&p| to_grid(p)).collect::<Vec<_>>();
        let (beams, more) = Beams::new(m);
        let frames = Frames::new(m, &mass, &more);
        let metal = metal(&m.tris, |i| frames.movable(i, &inv));
        m.ties.iter().for_each(|t| inv[t.point as usize] = 0.0);
        let (mut creases, seeds) = mesh(m, &metal, &x, &grid);
        let contact = Contact::new(m, &frames);
        let blocks: Vec<Block> = seeds
            .chunks(L)
            .map(|c| Block::new(c, &m.points, &m.materials))
            .collect();
        let edges: Vec<u32> = blocks.iter().flat_map(Block::edges).collect();
        creases.asked(edges.iter().copied());
        let mut s = Sim {
            crew: Crew::default(),
            pushes: gathers(n, &blocks, &creases),
            turns: vec![[0.0; L]; edges.len() / L + 1],
            tallies: Vec::new(),
            sums: Vec::new(),
            v: m.velocity.iter().map(|&p| p.into()).collect(),
            was: vec![DVec3::ZERO; n],
            bends: Vec::new(),
            went: Vec::new(),
            clock: Clock::default(),
            force: vec![[0.0; 4]; n],
            damping: 0.05,
            x,
            mass,
            inv,
            tris: m.tris.clone(),
            materials: m.materials.clone(),
            gravity: DVec3::ZERO,
            air: 0.0,
            steps: 0,
            time: 0.0,
            ledger: Ledger::default(),
            blocks,
            panes: Panes::new(&m.tris, &m.materials, &metal),
            lost: None,
            tears: Tears::default(),
            metal,
            creases,
            joints: Joints::new(m, &frames, beams.all.iter().map(Beam::brace).collect()),
            mounts: mount::all(m, &frames),
            webs: web::all(m),
            pivots: Pivots::new(m),
            between: Pushes::default(),
            winds: Air::new(m, &frames),
            frames,
            beams,
            contact,
            grid,
            eased: 0.0,
            fitted: 0.0,
            last: 0.0,
        };
        s.tears = s.whole();
        s.portion();

        s.frames.finish(&mut s.v, &s.crew);
        s.start();
        s
    }
    /// The books as the run starts.
    fn start(&mut self) {
        self.ledger.kinetic = self.kinetic();
        self.ledger.elastic = self.mounts.iter().map(|m| m.holds()).sum();
        self.ledger.start = self.ledger.kinetic + self.ledger.elastic;
    }

    /// The sheets' force on a point (N), as of the last step.
    pub fn sheet_force(&self, i: u32) -> DVec3 {
        wide(self.force[i as usize])
    }

    pub fn kinetic(&self) -> f64 {
        (0..self.x.len())
            .filter(|&i| self.inv[i] > 0.0)
            .map(|i| 0.5 * self.mass[i] * self.v[i].length_squared())
            .sum::<f64>()
            + self.frames.kinetic()
    }
    /// The points of every triangle now: a tear gives some of them others.
    pub fn faces(&self) -> Vec<[u32; 3]> {
        self.tris.iter().map(|t| t.v).collect()
    }
    /// Momentum, and angular momentum about the world's origin, of everything that can move.
    pub fn momentum(&self) -> (DVec3, DVec3) {
        (0..self.x.len()).filter(|&i| self.inv[i] > 0.0).fold(
            self.frames.momentum(),
            |(p, l), i| {
                let k = self.v[i] * self.mass[i];
                (p + k, l + self.x[i].cross(k))
            },
        )
    }

    /// The longest step (s) that carries every triangle at its metal's true stiffness.
    pub fn stable_step(&self) -> f64 {
        let top = self
            .blocks
            .iter()
            .flat_map(|b| b.stiffest().0)
            .fold(0.0f32, f32::max);
        RING / (top as f64).max(self.beams.stiffest(&self.frames)).sqrt()
    }

    /// Plastic strain of every triangle, at its most strained depth; for a member's skin, that of
    /// its length's most strained strip.
    pub fn strain(&self) -> Vec<f32> {
        let mut r = vec![0.0; self.tris.len()];
        let strain = self.blocks.iter().flat_map(|b| b.strain().0);
        for (&k, s) in self.metal.iter().zip(strain) {
            r[k as usize] = s;
        }
        let lengths: BTreeMap<[u32; 2], f32> = self
            .beams
            .all
            .iter()
            .map(|b| (b.ends, b.strain().into_iter().fold(0.0, f32::max)))
            .collect();
        for (t, r) in self.tris.iter().zip(&mut r) {
            if t.material == SKIN {
                // Its corners may be on both halves of a member.
                let on = t.v.map(|i| self.frames.by[i as usize]);
                let of = |i: usize, j: usize| lengths.get(&[on[i].min(on[j]), on[i].max(on[j])]);
                let all = [of(0, 1), of(1, 2), of(2, 0)];
                *r = all.into_iter().flatten().copied().fold(0.0, f32::max);
            }
        }
        r
    }

    /// Metal made to stretch more softly for the step to carry it: its share of the sheets'
    /// mass, the most any was softened by, and the most any was in bending.
    pub fn softened(&self) -> (f64, f64, f64) {
        let (mut all, mut soft, mut most, mut bend) = (0.0, 0.0, 1.0f32, 1.0f32);
        for b in &self.blocks {
            let [s, t] = b.softer();
            for i in 0..L {
                all += b.vol.0[i] as f64;
                soft += if s.0[i] > 1.001 {
                    b.vol.0[i] as f64
                } else {
                    0.0
                };
                most = most.max(s.0[i]);
                bend = bend.max(t.0[i]);
            }
        }
        (soft / all, most as f64, bend as f64)
    }

    /// Fit everything's stiffness to a step before one of another length than the last; the first
    /// step does it. The first time settles what a member's stations weigh when they turn, and so
    /// the energy and spin the run starts with: that must be for the shortest step to come.
    ///
    /// A run may go on with a longer or a shorter step whenever it likes: metal, mounts and
    /// surfaces that press hold what they held.
    pub fn fit(&mut self, dt: f64) {
        if self.fitted != dt {
            let started = self.fitted > 0.0;
            self.fitted = dt;
            let mut let_go = 0.0;
            if started {
                self.place();
                self.creases.measure(&self.grid, &self.crew);
                self.frames.swing(&self.crew);
            }
            let (sharp, angle) = (&self.creases.sharp, &self.creases.angle);
            for b in &mut self.blocks {
                if started {
                    let_go += b.refit(&self.grid, angle, sharp, most(dt));
                } else {
                    b.fit(sharp, most(dt));
                }
            }
            let_go += self.fit_members(dt, started);
            if !started {
                self.start();
            }
            self.ledger.plastic += let_go;
            self.eased += let_go;
        }
        // What tore is lighter in places.
        if std::mem::take(&mut self.tears.loosened) {
            self.frames.swing(&self.crew);
            self.ledger.plastic += self.fit_members(dt, true);
        }
    }
    /// The same for the triangles that a tear made narrower, once they have flowed as far as the
    /// step drew them: until then they are strained further than metal holds, and to let go of
    /// that would make heat that nothing paid for.
    fn fit_torn(&mut self, dt: f64, t: &mut Tally) {
        let (sharp, angle) = (&self.creases.sharp, &self.creases.angle);
        for b in std::mem::take(&mut self.tears.unfit) {
            let let_go = self.blocks[b as usize].refit(&self.grid, angle, sharp, most(dt));
            t.plastic += let_go;
            t.elastic -= let_go;
        }
    }
    /// The same for members, webs and mounts. The energy they let go of (J).
    fn fit_members(&mut self, dt: f64, started: bool) -> f64 {
        let most = most(dt) as f64;
        let taken = web::shares(&self.webs, self.frames.parts.len());
        let let_go = (self.beams).fit(&mut self.frames, most, &taken, started);
        web::fit(&mut self.webs, &self.frames, most);
        let mut members = vec![false; self.frames.parts.len()];
        let beams = self.beams.all.iter().map(|b| b.ends);
        let webs = self.webs.iter().map(|w| w.bodies);
        (beams.chain(webs).flatten()).for_each(|b| members[b as usize] = true);
        mount::fit(&mut self.mounts, &self.frames, &members, &self.mass, dt);
        let_go
    }

    fn place(&mut self) {
        let x = &self.x;
        self.crew.chunks(&mut self.grid, POINTS, |k, some| {
            let all = some.iter_mut().zip(&x[k * POINTS..]);
            all.for_each(|(g, &x)| *g = to_grid(x));
        });
    }

    /// The metal's forces at the positions now.
    fn metal(&mut self, dt: f64) -> Tally {
        self.place();
        self.creases.measure(&self.grid, &self.crew);
        self.fit(dt);
        let mut t = self.sheets(dt);
        self.fit_torn(dt, &mut t);
        self.clock.lap(Stage::Sheets);
        self.frames.swing(&self.crew);
        let b = self.beams.forces(
            &mut self.frames,
            &self.materials,
            dt,
            self.damping,
            &self.crew,
        );
        self.clock.lap(Stage::Beams);
        let (c, broke) = mount::forces(
            &mut self.mounts,
            &mut self.frames,
            &self.x,
            &mut self.force,
            [dt, self.damping],
            &mut self.between,
            &self.crew,
        );
        let d = web::forces(
            &mut self.webs,
            &mut self.frames,
            [dt, self.damping],
            &mut self.between,
            &self.crew,
        );
        self.pivots.due |= broke;
        let due = std::mem::take(&mut self.pivots.due);
        if due {
            let beams = self.beams.all.iter().map(|b| b.ends);
            let joined = beams.chain(self.webs.iter().map(|w| w.bodies));
            t.plastic += (self.pivots).find(&mut self.frames, &self.x, &self.mounts, joined);
        }
        let e = self.pivots.forces(
            &mut self.frames,
            &self.x,
            &self.mass,
            &mut self.force,
            [most(dt) as f64, self.damping],
            &mut self.between,
            &self.crew,
        );
        self.clock.lap(Stage::Mounts);
        t.add(&b);
        t.add(&c);
        t.add(&d);
        t.add(&e);
        if due {
            self.winds.sort(&self.frames);
        }
        if self.air > 0.0 {
            t.add(&self.winds.push(&mut self.frames, self.air, dt));
        }
        t
    }

    /// The metal's forces for a step of `dt`, from the middle of the last one.
    fn forces(&mut self, dt: f64) -> Tally {
        let last = self.last;
        if self.fitted == dt || last == 0.0 {
            return self.metal(dt);
        }
        // The last one ends by the metal as it was, and only then is it another: what moved until
        // now paid for the forces that it met.
        let first = self.metal(self.fitted);
        let force = self.force.clone();
        let parts = self.frames.parts.iter().map(|p| [p.force, p.torque]);
        let parts: Vec<_> = parts.collect();
        let mut t = self.metal(dt);
        t.plastic += first.plastic;
        t.damped += first.damped;
        let by = last / (last + dt);
        for (now, then) in self.force.iter_mut().zip(force) {
            (0..4).for_each(|k| now[k] += (then[k] - now[k]) * by as f32);
        }
        for (p, [force, torque]) in self.frames.parts.iter_mut().zip(parts) {
            p.force = p.force.lerp(force, by);
            p.torque = p.torque.lerp(torque, by);
        }
        t
    }

    /// What the sheets push their points with.
    fn sheets(&mut self, dt: f64) -> Tally {
        let by = self.damping as f32;
        let went = if self.went.is_empty() {
            &self.v
        } else {
            &self.went
        };
        self.tallies
            .resize(self.blocks.len().div_ceil(BLOCKS), Tally::default());
        let [to, creased] = &mut self.pushes;
        let mut rows = std::mem::take(&mut to.rows);
        let (push, turn) = (Split::new(&mut rows), Split::new(&mut self.turns));
        let tally = Split::new(&mut self.tallies);
        self.crew.chunks(&mut self.blocks, BLOCKS, |k, blocks| {
            let own = 3 * k * BLOCKS..3 * (k * BLOCKS + blocks.len());
            // Each piece has places of its own.
            let (push, turn, tally) =
                unsafe { (push.range(to.own(k)), turn.range(own.clone()), tally.at(k)) };
            push.fill([0.0; 4]);
            *tally = sheet::forces(
                blocks,
                &self.materials,
                &self.grid,
                went,
                &self.creases.angle,
                &self.creases.sharp,
                &to.at[own],
                push,
                turn,
                dt as f32,
                most(dt),
                by,
            );
        });
        to.rows = rows;
        let mut all = Tally::default();
        self.tallies.iter().for_each(|t| all.add(t));
        let turns = self.turns.as_flattened();
        all.damped += self.creases.push(turns, creased, by, &self.crew);
        self.glass(&mut all);
        self.crew.chunks(&mut self.force, POINTS, |k, some| {
            some.fill([0.0; 4]);
            self.pushes.iter().for_each(|p| p.sum(k * POINTS, some));
        });
        all
    }

    /// Panes break under what they carry now. One that falls to dice leaves what was joined to it
    /// at an edge with a free one.
    fn glass(&mut self, tally: &mut Tally) {
        let (panes, blocks) = (&mut self.panes, &mut self.blocks);
        panes.look(blocks, &self.materials, self.time, tally);
        let Some(lost) = panes.lost(&self.tris) else {
            return;
        };
        let (cut, free) = (self.creases.cut(&lost.faces), self.creases.free_slot());
        for b in blocks {
            for (c, i) in (0..3).flat_map(|c| (0..L).map(move |i| (c, i))) {
                if let Some(&fold) = cut.get(&b.edge[c][i]) {
                    b.let_go(i, c, fold, free);
                }
            }
        }
        self.lost.get_or_insert_default().add(lost);
    }

    /// Advance by `dt`.
    pub fn step(&mut self, dt: f64) {
        self.step_with(dt, |_, _| {});
    }

    /// Advance by `dt`; `drive` may set the new velocity of points before contact sees them (a
    /// press, a clamp). Its work counts as put in from outside.
    pub fn step_with(&mut self, dt: f64, drive: impl FnOnce(&[DVec3], &mut [DVec3])) {
        self.clock.start();
        let tally = self.forces(dt);
        // Speeds are those half way between places, so a force acts from the middle of the last
        // step to the middle of this one.
        let last = std::mem::replace(&mut self.last, dt);
        let push = 0.5 * (dt + if last > 0.0 { last } else { dt });
        let was = Split::new(&mut self.was);
        self.crew.chunks(&mut self.v, POINTS, |k, some| {
            let own = k * POINTS..k * POINTS + some.len();
            unsafe { was.range(own) }.copy_from_slice(some);
            for (i, v) in (k * POINTS..).zip(some) {
                if self.inv[i] > 0.0 {
                    *v += (wide(self.force[i]) * self.inv[i] + self.gravity) * push;
                }
            }
        });
        let pull = |i: usize| wide(self.force[i]);
        let (v, was) = (&mut self.v, &mut self.was);
        self.frames
            .begin(&self.x, v, was, self.gravity, [push, dt], pull, &self.crew);
        drive(&self.x, &mut self.v);
        self.clock.lap(Stage::Move);
        let clock = &mut self.clock;
        let mut movers = Movers {
            v: &mut self.v,
            inv: &self.inv,
            frames: &mut self.frames,
        };
        self.contact
            .press(&self.x, &self.was, &mut movers, dt, clock, &self.crew);
        self.bends.clear();
        self.went.clear();
        // Everything goes a straight way for as long as that crosses nothing: the whole step,
        // unless something turns so fast that its real way, a curve, is another. How far off a
        // straight way is falls as the square of how long it is. All else goes on along its own.
        let (mut left, mut go, mut tries) = (dt, dt, 0);
        while left > 0.0 {
            let mut movers = Movers {
                v: &mut self.v,
                inv: &self.inv,
                frames: &mut self.frames,
            };
            let clock = &mut self.clock;
            let safe = self
                .contact
                .stop(&self.x, &mut movers, [go, left], clock, &self.crew);
            if safe < 1.0 {
                go *= 0.9 * safe.sqrt();
                let who = self.contact.caught(&self.frames);
                self.frames.shorten(&who, &self.x, &mut self.v, go);
            } else {
                left -= go;
                if left > 0.0 && self.went.is_empty() {
                    self.went.resize(self.x.len(), DVec3::ZERO);
                }
                let (v, split) = (&self.v, !self.went.is_empty());
                let went = Split::new(&mut self.went);
                self.crew.chunks(&mut self.x, POINTS, |k, some| {
                    let own = k * POINTS..k * POINTS + some.len();
                    let v = &v[own.clone()];
                    some.iter_mut().zip(v).for_each(|(x, &v)| *x += v * go);
                    if split {
                        let went = unsafe { went.range(own) };
                        let all = went.iter_mut().zip(v);
                        all.for_each(|(w, &v)| *w += v * (go / dt));
                    }
                });
                self.frames.moved(go, &self.crew);
                self.contact.moved();
                go = left;
                if left > 0.0 {
                    self.bends.push(self.x.clone());
                    self.frames.resume(&self.x, &mut self.v, go, &self.crew);
                }
                self.clock.lap(Stage::Move);
            }
            if left > 0.0 {
                tries += 1;
                assert!(
                    tries < 1000,
                    "contact cannot get through step {} ({:.3} ms)",
                    self.steps,
                    self.time * 1e3
                );
            }
        }
        self.frames.finish(&mut self.v, &self.crew);
        let met = self
            .contact
            .settle(&self.was, &self.v, &self.inv, &self.frames, &self.crew);
        self.clock.lap(Stage::Settle);
        self.account(push, tally, met);
        self.clock.lap(Stage::Account);
        self.tear(push);
        self.clock.lap(Stage::Joints);
        self.steps += 1;
        self.time += dt;
    }

    /// Let go what its load has drawn open.
    fn tear(&mut self, dt: f64) {
        if let Some(lost) = self.lost.take() {
            let held = |i: &&u32| self.frames.on[**i as usize] != FREE;
            self.joints.loose.extend(lost.points.iter().filter(held));
            self.contact.shatter(lost);
        }
        let (force, contact) = (&self.force, &self.contact);
        let points = Points {
            pull: &|i| wide(force[i]),
            given: &|i| contact.given[i],
            mass: &self.mass,
        };
        (self.joints).feel(&self.frames, &points, self.gravity, dt, &self.crew);
        self.rip();
        if self.joints.is_due() {
            let changed = self.joints.part(&mut self.frames, &mut self.v, &self.crew);
            for i in changed.iter().map(|&i| i as usize) {
                if self.frames.on[i] == FREE {
                    self.inv[i] = 1.0 / self.mass[i];
                }
            }
            self.contact.parted(&self.frames, &changed);
            self.pivots.due = true;
        }
    }

    fn account(&mut self, dt: f64, tally: Tally, met: Settled) {
        let n = self.x.len();
        self.sums.resize(n.div_ceil(POINTS), [0.0; 3]);
        self.crew.chunks(&mut self.sums, 1, |k, sum| {
            let [mut kinetic, mut metal, mut change] = [0.0; 3];
            for i in k * POINTS..((k + 1) * POINTS).min(n) {
                let (a, b) = (self.was[i], self.v[i]);
                let mean = (a + b) * 0.5;
                metal += wide(self.force[i]).dot(mean) * dt;
                if self.inv[i] > 0.0 {
                    kinetic += 0.5 * self.mass[i] * a.dot(b);
                    change += self.mass[i] * (b - a).dot(mean);
                    // That is the motion half way through what the metal did, which is what its
                    // own energy goes with. Contact's work is counted in full, so the motion is
                    // that after it.
                    kinetic += 0.5 * self.contact.given[i].dot(b);
                }
            }
            sum[0] = [kinetic, metal, change];
        });
        let all = |c: usize| self.sums.iter().map(|s| s[c]).sum::<f64>();
        let [mut kinetic, mut metal, mut change] = [0, 1, 2].map(all);
        let [still, more, own, turned] = self.frames.change(dt);
        kinetic += still;
        change += more;
        metal += own;
        // Rubbing and denting took more by that, or less. Were it less than nothing, contact made it.
        let took = met.dented - met.rubbed;
        let more = if took > 0.0 {
            (turned / took).max(-1.0)
        } else {
            0.0
        };
        let [rubbed, dented] = [-met.rubbed, met.dented].map(|e| e * more);
        let l = &mut self.ledger;
        l.kinetic = kinetic;
        l.metal_work += metal;
        l.pressed = met.held;
        l.push_work += met.pushed + rubbed - turned;
        l.damping += tally.damped;
        l.friction += rubbed - met.rubbed;
        l.dented += met.dented + dented;
        l.contact = -l.push_work - l.pressed - l.dented;
        // Whatever else changed the motion came from outside: gravity, clamps, moving walls.
        l.outside += change - metal - met.pushed - met.rubbed;
        l.elastic = tally.elastic;
        l.plastic += tally.plastic;
    }
}

/// Points, and blocks of triangles, that one core takes at a time.
const POINTS: usize = 512;
pub(crate) const BLOCKS: usize = 16;
/// Angle a triangle may ring through in a step. Leapfrog carries 2, less what the damping and
/// the contact springs need.
pub(crate) const RING: f64 = 1.7;
/// The squared frequency that is, for a step (1/s²).
fn most(dt: f64) -> f32 {
    (RING / dt).powi(2) as f32
}
fn wide(f: [f32; 4]) -> DVec3 {
    DVec3::new(f[0] as f64, f[1] as f64, f[2] as f64)
}

/// The triangles that can bend or stretch: those with a point that can move, and those joined
/// to them along an edge, which is how a clamp holds a sheet's slope.
fn metal(tris: &[Tri], movable: impl Fn(u32) -> bool) -> Vec<u32> {
    let free = |t: &Tri| t.material != SKIN && t.v.iter().any(|&i| movable(i));
    let edges =
        |t: &Tri| [(0, 1), (1, 2), (2, 0)].map(|(a, b)| (t.v[a].min(t.v[b]), t.v[a].max(t.v[b])));
    let held: BTreeSet<(u32, u32)> = tris.iter().filter(|t| free(t)).flat_map(edges).collect();
    (0..tris.len() as u32)
        .filter(|&k| {
            let t = &tris[k as usize];
            free(t) || t.material != SKIN && edges(t).iter().any(|e| held.contains(e))
        })
        .collect()
}

/// The creases between triangles, and each triangle's edges among them.
///
/// Where more than two sheets meet on an edge, the two that run on most nearly flat share a
/// crease and each other one is hinged to the first.
fn mesh(m: &Model, metal: &[u32], x: &[DVec3], grid: &[Grid]) -> (Creases, Vec<Seed>) {
    let tris: Vec<Tri> = metal.iter().map(|&k| m.tris[k as usize]).collect();
    let tris = &tris[..];
    for t in tris {
        let p = t.v.map(|i| x[i as usize]);
        let size = (0..3).map(|c| (p[c] - p[(c + 1) % 3]).abs().max_element());
        assert!(
            size.fold(0.0, f64::max) < 0.5 * SPAN,
            "a triangle of {} is over {} m long: cut it up",
            m.parts.get(t.part as usize).map_or("a sheet", |p| p),
            0.5 * SPAN
        );
    }
    let at = |i: u32| x[i as usize];
    // Edge (low, high) → the triangles on it, as (triangle, opposite corner).
    let mut on: BTreeMap<[u32; 2], Vec<(usize, usize)>> = BTreeMap::new();
    for (k, t) in tris.iter().enumerate() {
        for c in 0..3 {
            let (a, b) = (t.v[(c + 1) % 3], t.v[(c + 2) % 3]);
            on.entry([a.min(b), a.max(b)]).or_default().push((k, c));
        }
    }
    let mut edges: Vec<[u32; 4]> = Vec::new();
    let mut slot = vec![[(u32::MAX, false); 3]; tris.len()];
    for ([a, b], mut who) in on {
        if who.len() < 2 {
            continue;
        }
        let e = (at(b) - at(a)).normalize_or_zero();
        let away = |(k, c): (usize, usize)| {
            let u = at(tris[k].v[c]) - at(a);
            (u - e * u.dot(e)).normalize_or_zero()
        };
        let mut best = (0, 1, f64::MAX);
        for i in 0..who.len() {
            for j in i + 1..who.len() {
                let d = away(who[i]).dot(away(who[j]));
                if d < best.2 {
                    best = (i, j, d);
                }
            }
        }
        let (first, second) = (who[best.0], who[best.1]);
        who.retain(|w| *w != first && *w != second);
        for (n, &w) in std::iter::once(&second).chain(&who).enumerate() {
            let (c, d) = (tris[first.0].v[first.1], tris[w.0].v[w.1]);
            let id = edges.len() as u32;
            edges.push([a, b, c, d]);
            // The angle opens to e×(c − a) at c's side and (d − a)×e at d's.
            let next = |(k, c): (usize, usize)| tris[k].v[(c + 1) % 3];
            if n == 0 {
                slot[first.0][first.1] = (id, next(first) != a);
            }
            slot[w.0][w.1] = (id, next(w) != b);
        }
    }
    let creases = Creases::new(&edges, grid);
    let free = creases.free_slot();
    let mut laws = fold::laws(tris, x, &m.materials);
    if m.resolved {
        laws.iter_mut().for_each(|(_, l)| *l = Ways::NEVER);
    }
    let seeds = tris
        .iter()
        .zip(&slot)
        .zip(laws)
        .map(|((t, s), (width, law))| Seed {
            v: t.v,
            edge: s.map(|(e, _)| if e == u32::MAX { free } else { e }),
            back: s.map(|(_, b)| b),
            thick: t.thick,
            law,
            width,
            material: t.material,
        })
        .collect();
    (creases, seeds)
}

#[cfg(test)]
mod steps;
