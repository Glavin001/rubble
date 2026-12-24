//! One simulation: its state and its step.
//!
//! Explicit leapfrog. Positions and velocities are 64-bit; the elements read positions as
//! whole numbers ([`Grid`]) and do the rest in 32-bit.

use crate::crease::Creases;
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
    /// 1/mass; 0 for a point that never moves.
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
    grid: Vec<Grid>,
    force: Vec<[f32; 4]>,
    /// The sheets' forces a step ago.
    before: Vec<[f32; 4]>,
    was: Vec<DVec3>,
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
        let (creases, seeds) = mesh(&m.tris, &x, &grid);
        let blocks = seeds
            .chunks(L)
            .map(|c| Block::new(c, &m.points, &m.materials))
            .collect();
        let mut s = Sim {
            v: m.velocity.iter().map(|&p| p.into()).collect(),
            was: vec![DVec3::ZERO; n],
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
            grid,
        };
        for i in 0..n {
            if s.inv[i] == 0.0 {
                s.v[i] = DVec3::ZERO;
            }
        }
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

    /// The longest step (s) the sheets are stable at: each is bounded by its stiffest triangle.
    pub fn stable_step(&self) -> f64 {
        let top = self
            .blocks
            .iter()
            .flat_map(|b| b.stiffest(&self.materials).0)
            .fold(0.0f32, f32::max);
        2.0 / (top as f64).sqrt()
    }

    /// The sheets' forces at the positions now.
    fn sheets(&mut self, dt: f64) -> Tally {
        self.grid
            .iter_mut()
            .zip(&self.x)
            .for_each(|(g, &x)| *g = to_grid(x));
        self.creases.measure(&self.grid);
        std::mem::swap(&mut self.force, &mut self.before);
        self.force.fill([0.0; 4]);
        let t = sheet::forces(
            &mut self.blocks,
            &self.materials,
            &self.grid,
            &self.creases.angle,
            &mut self.force,
            &mut self.creases.torque,
            dt as f32,
        );
        self.creases.push(&mut self.force);
        t
    }

    /// Advance by `dt`.
    pub fn step(&mut self, dt: f64) {
        self.step_with(dt, |_, _| {});
    }

    /// Advance by `dt`; `drive` may set the new velocity of points before they move (a press, a
    /// clamp). Its work counts as put in from outside.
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
        self.account(dt, tally);
        for (x, &v) in self.x.iter_mut().zip(&self.v) {
            *x += v * dt;
        }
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
        let (mut kinetic, mut sheet, mut drag, mut change) = (0.0, 0.0, 0.0, 0.0);
        for i in (0..self.x.len()).filter(|&i| self.inv[i] > 0.0) {
            let (a, b) = (self.was[i], self.v[i]);
            kinetic += 0.5 * self.mass[i] * a.dot(b);
            sheet += wide(self.force[i]).dot(a + b) * 0.5 * dt;
            drag += self.drag(i).dot(a + b) * 0.5 * dt;
            change += 0.5 * self.mass[i] * (b - a).dot(a + b);
        }
        let l = &mut self.ledger;
        l.kinetic = kinetic;
        l.sheet_work += sheet;
        l.damping -= drag;
        l.outside += change - sheet - drag;
        l.elastic = tally.elastic;
        l.plastic += tally.plastic;
    }
}

fn wide(f: [f32; 4]) -> DVec3 {
    DVec3::new(f[0] as f64, f[1] as f64, f[2] as f64)
}

/// The creases between triangles, and each triangle's edges among them.
///
/// Where more than two sheets meet on an edge, the two that run on most nearly flat share a
/// crease and each other one is hinged to the first.
fn mesh(tris: &[Tri], x: &[DVec3], grid: &[Grid]) -> (Creases, Vec<Seed>) {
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
    let seeds = tris
        .iter()
        .zip(&slot)
        .map(|(t, s)| Seed {
            v: t.v,
            edge: s.map(|(e, _)| if e == u32::MAX { free } else { e }),
            back: s.map(|(_, b)| b),
            thick: t.thick,
            material: t.material,
        })
        .collect();
    (creases, seeds)
}
