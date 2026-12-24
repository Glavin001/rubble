//! One simulation: its state and its step.
//!
//! Explicit leapfrog. Positions and velocities are 64-bit; the elements read positions as
//! whole numbers ([`Grid`]) and do the rest in 32-bit.

use crate::contact::Contact;
use crate::crease::Creases;
use crate::fold::{self, Law};
use crate::ledger::Ledger;
use crate::material::Material;
use crate::model::{Model, Tri};
use crate::sheet::{self, Block, Seed, Tally};
use crate::simd::{to_grid, Grid, L};
use glam::DVec3;
use std::collections::BTreeMap;

pub struct Sim {
    pub x: Vec<DVec3>,
    pub v: Vec<DVec3>,
    pub mass: Vec<f64>,
    /// 1/mass; 0 for a point that keeps its velocity whatever pushes it: a wall, a press.
    pub inv: Vec<f64>,
    pub tris: Vec<Tri>,
    pub materials: Vec<Material>,
    pub gravity: DVec3,
    /// How strongly metal damps its own ringing: the fraction of critical damping at the
    /// highest pitch the step can carry, falling in proportion to pitch (at 16,000 steps a
    /// second 0.05 is 1 % at 1 kHz and 0.1 % at 100 Hz, about what welded steel does).
    pub damping: f64,
    /// Steps taken, and time (s).
    pub steps: u64,
    pub time: f64,
    pub ledger: Ledger,
    pub blocks: Vec<Block>,
    pub creases: Creases,
    pub contact: Contact,
    grid: Vec<Grid>,
    /// The step the triangles' stiffness suits.
    fitted: f64,
    force: Vec<[f32; 4]>,
    /// The sheets' forces a step ago.
    before: Vec<[f32; 4]>,
    was: Vec<DVec3>,
    /// Where the points were each time contact split the last step: between these they moved
    /// evenly.
    pub bends: Vec<Vec<DVec3>>,
}

impl Sim {
    pub fn new(m: &Model) -> Self {
        let x: Vec<DVec3> = m.points.iter().map(|&p| p.into()).collect();
        let n = x.len();
        let mut mass = vec![0.0; n];
        for t in &m.tris {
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
        let (creases, seeds) = mesh(m, &x, &grid);
        let contact = Contact::new(&m.tris, n);
        let blocks = seeds
            .chunks(L)
            .map(|c| Block::new(c, &m.points, &m.materials))
            .collect();
        let mut s = Sim {
            v: m.velocity.iter().map(|&p| p.into()).collect(),
            was: vec![DVec3::ZERO; n],
            bends: Vec::new(),
            force: vec![[0.0; 4]; n],
            before: vec![[0.0; 4]; n],
            damping: 0.05,
            x,
            mass,
            inv,
            tris: m.tris.clone(),
            materials: m.materials.clone(),
            gravity: DVec3::ZERO,
            steps: 0,
            time: 0.0,
            ledger: Ledger::default(),
            blocks,
            creases,
            contact,
            grid,
            fitted: 0.0,
        };
        s.ledger.kinetic = s.kinetic();
        s.ledger.start = s.ledger.kinetic;
        s
    }

    /// The sheets' force on a point (N), as of the last step.
    pub fn sheet_force(&self, i: u32) -> DVec3 {
        wide(self.force[i as usize])
    }

    pub fn kinetic(&self) -> f64 {
        (0..self.x.len())
            .filter(|&i| self.inv[i] > 0.0)
            .map(|i| 0.5 * self.mass[i] * self.v[i].length_squared())
            .sum()
    }
    /// Momentum, and angular momentum about the world's origin, of everything that can move.
    pub fn momentum(&self) -> (DVec3, DVec3) {
        (0..self.x.len()).filter(|&i| self.inv[i] > 0.0).fold(
            (DVec3::ZERO, DVec3::ZERO),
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
        RING / (top as f64).sqrt()
    }

    /// Plastic strain of every triangle, at its most strained depth.
    pub fn strain(&self) -> Vec<f32> {
        let mut r: Vec<f32> = self.blocks.iter().flat_map(|b| b.strain().0).collect();
        r.truncate(self.tris.len());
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

    /// Fit every triangle's stiffness to a step before the first one of its length.
    fn fit(&mut self, dt: f64) {
        if self.fitted != dt {
            self.fitted = dt;
            let sharp = &self.creases.sharp;
            self.blocks.iter_mut().for_each(|b| b.fit(sharp, most(dt)));
        }
    }

    fn place(&mut self) {
        self.grid
            .iter_mut()
            .zip(&self.x)
            .for_each(|(g, &x)| *g = to_grid(x));
    }

    /// The sheets' forces at the positions now.
    fn sheets(&mut self, dt: f64) -> Tally {
        self.place();
        self.creases.measure(&self.grid);
        self.fit(dt);
        std::mem::swap(&mut self.force, &mut self.before);
        self.force.fill([0.0; 4]);
        let t = sheet::forces(
            &mut self.blocks,
            &self.materials,
            &self.grid,
            &self.creases.angle,
            &self.creases.sharp,
            &mut self.force,
            &mut self.creases.torque,
            dt as f32,
            most(dt),
        );
        self.creases.push(&mut self.force);
        t
    }

    /// Advance by `dt`.
    pub fn step(&mut self, dt: f64) {
        self.step_with(dt, |_, _| {});
    }

    /// Advance by `dt`; `drive` may set the new velocity of points before contact sees them (a
    /// press, a clamp). Its work counts as put in from outside.
    pub fn step_with(&mut self, dt: f64, drive: impl FnOnce(&[DVec3], &mut [DVec3])) {
        let tally = self.sheets(dt);
        self.was.copy_from_slice(&self.v);
        for i in 0..self.v.len() {
            if self.inv[i] > 0.0 {
                let pull = wide(self.force[i]) + self.drag(i);
                self.v[i] += (pull * self.inv[i] + self.gravity) * dt;
            }
        }
        drive(&self.x, &mut self.v);
        self.contact
            .press(&self.x, &self.grid, &self.was, &mut self.v, &self.inv, dt);
        self.contact.look(&self.x, &self.grid, &self.v, dt);
        self.bends.clear();
        let mut left = dt;
        while left > 0.0 {
            let safe = self
                .contact
                .stop(&self.x, &self.grid, &mut self.v, &self.inv, left);
            let go = if safe < 1.0 { safe * left } else { left };
            for (x, &v) in self.x.iter_mut().zip(&self.v) {
                *x += v * go;
            }
            self.contact.moved(&self.v, go);
            left -= go;
            if left > 0.0 {
                self.bends.push(self.x.clone());
                self.place();
                self.contact.look(&self.x, &self.grid, &self.v, left);
            }
        }
        self.ledger.pressed = self.contact.settle(&self.was, &self.v, &self.inv);
        self.account(dt, tally);
        self.steps += 1;
        self.time += dt;
    }

    /// The metal's damping on a point: in proportion to how fast its force is changing, which
    /// damps a vibration in proportion to its pitch and leaves a steady push alone.
    #[inline(always)]
    fn drag(&self, i: usize) -> DVec3 {
        (wide(self.force[i]) - wide(self.before[i])) * self.damping
    }

    fn account(&mut self, dt: f64, tally: Tally) {
        let (mut kinetic, mut sheet, mut drag, mut push, mut rub, mut change) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..self.x.len() {
            let (a, b) = (self.was[i], self.v[i]);
            let mean = (a + b) * 0.5;
            let work = [
                wide(self.force[i]) * dt,
                self.drag(i) * dt,
                self.contact.push[i],
                self.contact.rub[i],
            ]
            .map(|j| j.dot(mean));
            sheet += work[0];
            drag += work[1];
            push += work[2];
            rub += work[3];
            if self.inv[i] > 0.0 {
                kinetic += 0.5 * self.mass[i] * a.dot(b);
                change += self.mass[i] * (b - a).dot(mean);
            }
        }
        let l = &mut self.ledger;
        l.kinetic = kinetic;
        l.sheet_work += sheet;
        l.push_work += push;
        l.damping -= drag;
        l.friction -= rub;
        l.contact = -l.push_work - l.pressed;
        // Whatever else changed the motion came from outside: gravity, clamps, moving walls.
        l.outside += change - sheet - drag - push - rub;
        l.elastic = tally.elastic;
        l.plastic += tally.plastic;
    }
}

/// Angle a triangle may ring through in a step. Leapfrog carries 2, less what the damping and
/// the contact springs need.
const RING: f64 = 1.7;
/// The squared frequency that is, for a step (1/s²).
fn most(dt: f64) -> f32 {
    (RING / dt).powi(2) as f32
}
fn wide(f: [f32; 4]) -> DVec3 {
    DVec3::new(f[0] as f64, f[1] as f64, f[2] as f64)
}

/// The creases between triangles, and each triangle's edges among them.
///
/// Where more than two sheets meet on an edge, the two that run on most nearly flat share a
/// crease and each other one is hinged to the first.
fn mesh(m: &Model, x: &[DVec3], grid: &[Grid]) -> (Creases, Vec<Seed>) {
    let tris = &m.tris[..];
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
        laws.iter_mut().for_each(|(_, l)| *l = Law::NEVER);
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
