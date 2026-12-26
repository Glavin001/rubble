//! The fold angle at every edge two triangles share, and the force its torque makes.

use crate::crew::{Crew, Split};
use crate::gather::Gather;
use crate::pane::{face, Face};
use crate::simd::{atan2, Grid, Wide, F8, L, V3};
use crate::wide;
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

/// Eight edges a–b, with the far corners c and d of the two triangles.
#[derive(Clone, Debug)]
pub(crate) struct Block {
    v: [[u32; L]; 4],
    /// ∇θ at c and d, and where each stands along the edge (0 at a, 1 at b).
    grad: [[F8; 3]; 2],
    along: [F8; 2],
    /// The angle at rest, and now (unwrapped past ±π).
    rest: F8,
    now: F8,
    /// Where the torques its two triangles ask of it are.
    asked: [[u32; L]; 2],
    /// How far it turned this step, and the torque and the damping's torque a step ago.
    turned: F8,
    held: F8,
    drag: F8,
}

#[derive(Clone, Debug, Default)]
pub struct Creases {
    blocks: Vec<Block>,
    /// θ − rest, per edge; the last slot is the free edges' (always 0).
    pub angle: Vec<f32>,
    /// How sharply each edge's angle answers its corners: 1/altitude² of its two triangles
    /// added (1/m²).
    pub sharp: Vec<f32>,
    count: usize,
    /// A place among the torques asked for that holds none.
    none: u32,
    heat: Vec<f64>,
}

impl Creases {
    /// Edges as (a, b, c, d): c left of a→b seen from the side the angle opens to.
    pub fn new(edges: &[[u32; 4]], x: &[Grid]) -> Self {
        let slots = edges.len().div_ceil(L) * L + 1;
        let mut s = Creases {
            blocks: Vec::new(),
            angle: vec![0.0; slots],
            sharp: vec![0.0; slots],
            count: edges.len(),
            none: 0,
            heat: Vec::new(),
        };
        for group in edges.chunks(L) {
            // Empty lanes repeat the first edge; no triangle asks them for torque.
            let mut b = Block {
                v: [[0; L]; 4],
                grad: [[F8::ZERO; 3]; 2],
                along: [F8::ZERO; 2],
                rest: F8::ZERO,
                now: F8::ZERO,
                asked: [[0; L]; 2],
                turned: F8::ZERO,
                held: F8::ZERO,
                drag: F8::ZERO,
            };
            for i in 0..L {
                let e = group.get(i).unwrap_or(&group[0]);
                for c in 0..4 {
                    b.v[c][i] = e[c];
                }
            }
            s.blocks.push(b);
        }
        let alone = Crew::default();
        s.measure(x, &alone);
        for b in &mut s.blocks {
            b.rest = b.now;
            b.turned = F8::ZERO;
        }
        s.measure(x, &alone);
        s
    }
    /// The slot a triangle's free edge points at.
    pub fn free_slot(&self) -> u32 {
        self.angle.len() as u32 - 1
    }
    pub fn len(&self) -> usize {
        self.count
    }
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    /// The triangles ask these edges for torque, in order; a place after them all holds none.
    pub fn asked(&mut self, edges: impl ExactSizeIterator<Item = u32> + Clone) {
        let none = edges.len() as u32;
        self.none = none;
        self.blocks
            .iter_mut()
            .for_each(|b| b.asked = [[none; L]; 2]);
        for (k, e) in edges.enumerate().filter(|e| (e.1 as usize) < self.count) {
            let [a, b] = &mut self.blocks[e as usize / L].asked;
            let to = if a[e as usize % L] == none { a } else { b };
            assert!(to[e as usize % L] == none, "an edge has two triangles");
            to[e as usize % L] = k as u32;
        }
    }
    /// These triangles are gone: which edges had one, and what each was folded by. They ask for
    /// nothing any more.
    pub fn cut(&mut self, gone: &BTreeSet<Face>) -> BTreeMap<u32, f32> {
        let mut cut = BTreeMap::new();
        for e in 0..self.count {
            let (b, i) = (&mut self.blocks[e / L], e % L);
            let [p, q, r, s] = b.v.map(|v| v[i]);
            if gone.contains(&face([p, q, r])) || gone.contains(&face([p, q, s])) {
                b.asked.iter_mut().for_each(|a| a[i] = self.none);
                cut.insert(e as u32, self.angle[e]);
            }
        }
        cut
    }
    /// The sheet parts along this edge: its two triangles ask it for nothing any more. What it was
    /// folded by.
    pub fn open(&mut self, e: u32) -> f32 {
        let (b, i) = (&mut self.blocks[e as usize / L], e as usize % L);
        b.asked.iter_mut().for_each(|a| a[i] = self.none);
        self.angle[e as usize]
    }
    /// What an edge had of point `i` it has of point `j` now.
    pub fn rename(&mut self, e: u32, i: u32, j: u32) {
        let (b, l) = (&mut self.blocks[e as usize / L], e as usize % L);
        let all = b.v.iter_mut().map(|v| &mut v[l]);
        all.filter(|v| **v == i).for_each(|v| *v = j);
    }
    /// Its points are put from where they `were` to where they `are`: that does not fold it.
    pub fn shift(&mut self, e: u32, were: impl Fn(u32) -> DVec3, are: impl Fn(u32) -> DVec3) {
        let (b, i) = (&mut self.blocks[e as usize / L], e as usize % L);
        let v = b.v.map(|v| v[i]);
        let by = between(v.map(are)) - between(v.map(were));
        let turn = std::f64::consts::TAU;
        let by = (by - turn * (by / turn).round()) as f32;
        b.rest.0[i] += by;
        b.now.0[i] += by;
    }
    /// The points the edges push on, four eights to an eight of edges, and how many eights each
    /// piece of [`Creases::push`] pushes on.
    pub fn points(&self) -> impl Iterator<Item = [u32; L]> + '_ {
        self.blocks.iter().flat_map(|b| b.v)
    }
    pub fn pieces(&self) -> impl Iterator<Item = usize> + '_ {
        self.blocks.chunks(PIECE).map(|b| 4 * b.len())
    }
    /// The fold angles from positions.
    pub fn measure(&mut self, x: &[Grid], crew: &Crew) {
        let (angle, sharp) = (Split::new(&mut self.angle), Split::new(&mut self.sharp));
        crew.chunks(&mut self.blocks, PIECE, |k, b| {
            let own = k * PIECE * L..(k * PIECE + b.len()) * L;
            // Each edge has places of its own.
            let (angle, sharp) = unsafe { (angle.range(own.clone()), sharp.range(own)) };
            measure(b, x, angle, sharp);
        });
    }
    /// Turn the `torques` the triangles ask for into pushes, with the metal's damping: `by` of
    /// how much each torque changed. Returns the heat it made since the last step (J).
    pub fn push(&mut self, torques: &[f32], to: &mut Gather, by: f32, crew: &Crew) -> f64 {
        let mut rows = std::mem::take(&mut to.rows);
        let own = Split::new(&mut rows);
        self.heat.resize(self.blocks.len().div_ceil(PIECE), 0.0);
        let heat = Split::new(&mut self.heat);
        crew.chunks(&mut self.blocks, PIECE, |k, b| {
            // Each piece has rows of its own.
            let rows = unsafe { own.range(to.own(k)) };
            rows.fill([0.0; 4]);
            unsafe { *heat.at(k) = push(b, torques, &to.at[k * PIECE * 4..], rows, by) };
        });
        to.rows = rows;
        self.heat.iter().sum()
    }
}

/// The angle at an edge a–b between the triangles that c and d are the far corners of.
fn between([a, b, c, d]: [DVec3; 4]) -> f64 {
    let e = b - a;
    let (n1, n2) = (e.cross(c - a), (d - a).cross(e));
    (-n1.cross(n2).dot(e) / e.length()).atan2(n1.dot(n2))
}

/// Eights of edges that one core takes at a time.
const PIECE: usize = 48;

wide!(fn measure = measure_all(blocks: &mut [Block], x: &[Grid], angle: &mut [f32], sharp: &mut [f32]));
wide!(fn push = push_all(blocks: &mut [Block], torques: &[f32], at: &[[u32; L]], to: &mut [[f32; 4]], by: f32) -> f64);

#[inline(always)]
fn measure_all<W: Wide>(blocks: &mut [Block], x: &[Grid], angle: &mut [f32], sharp: &mut [f32]) {
    for ((b, out), sharp) in blocks
        .iter_mut()
        .zip(angle.chunks_exact_mut(L))
        .zip(sharp.chunks_exact_mut(L))
    {
        let e = W::between(x, &b.v[0], &b.v[1]);
        let u = W::between(x, &b.v[0], &b.v[2]);
        let w = W::between(x, &b.v[0], &b.v[3]);
        let (n1, n2) = (e.cross(u), w.cross(e));
        let l2 = e.dot(e).max(W::all(1e-20));
        let l = l2.sqrt();
        // |n| is the triangle's altitude times l: ∇θ = n̂/altitude.
        let (s1, s2) = (
            l / n1.dot(n1).max(W::all(1e-24)),
            l / n2.dot(n2).max(W::all(1e-24)),
        );
        n1.scale(s1).store(&mut b.grad[0]);
        n2.scale(s2).store(&mut b.grad[1]);
        sharp.copy_from_slice(&(l * s1 + l * s2).lanes());
        (u.dot(e) / l2).store(&mut b.along[0]);
        (w.dot(e) / l2).store(&mut b.along[1]);
        let sin = -n1.cross(n2).dot(e) / l;
        let was = W::load(&b.now);
        let (turn, half) = (W::all(std::f32::consts::TAU), W::all(std::f32::consts::PI));
        let d = atan2(sin, n1.dot(n2)) - was;
        let d = W::pick(d.gt(half), d - turn, d);
        let d = W::pick((-half).gt(d), d + turn, d);
        let now = was + d;
        now.store(&mut b.now);
        d.store(&mut b.turned);
        out.copy_from_slice(&(now - W::load(&b.rest)).lanes());
    }
}

#[inline(always)]
fn push_all<W: Wide>(
    blocks: &mut [Block],
    torques: &[f32],
    at: &[[u32; L]],
    to: &mut [[f32; 4]],
    by: f32,
) -> f64 {
    let mut heat = 0.0;
    for (b, at) in blocks.iter_mut().zip(at.chunks_exact(4)) {
        let t = W::gather(torques, &b.asked[0]) + W::gather(torques, &b.asked[1]);
        let drag = (t - W::load(&b.held)) * by;
        heat += 0.5 * ((drag + W::load(&b.drag)) * W::load(&b.turned)).sum() as f64;
        t.store(&mut b.held);
        drag.store(&mut b.drag);
        let k = -(t + drag);
        let (c, d) = (V3::load(&b.grad[0]).scale(k), V3::load(&b.grad[1]).scale(k));
        let at_b = -(c.scale(W::load(&b.along[0])) + d.scale(W::load(&b.along[1])));
        W::scatter_add(-(c + d + at_b), to, &at[0]);
        W::scatter_add(at_b, to, &at[1]);
        W::scatter_add(c, to, &at[2]);
        W::scatter_add(d, to, &at[3]);
    }
    heat
}
