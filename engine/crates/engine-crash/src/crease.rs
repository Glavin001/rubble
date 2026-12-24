//! The fold angle at every edge two triangles share, and the force its torque makes.

use crate::simd::{atan2, Grid, Wide, F8, L, V3};
use crate::wide;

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
    /// The torque the triangles ask of each edge.
    pub torque: Vec<f32>,
    /// How sharply each edge's angle answers its corners: 1/altitude² of its two triangles
    /// added (1/m²).
    pub sharp: Vec<f32>,
    count: usize,
}

impl Creases {
    /// Edges as (a, b, c, d): c left of a→b seen from the side the angle opens to.
    pub fn new(edges: &[[u32; 4]], x: &[Grid]) -> Self {
        let slots = edges.len().div_ceil(L) * L + 1;
        let mut s = Creases {
            blocks: Vec::new(),
            angle: vec![0.0; slots],
            torque: vec![0.0; slots],
            sharp: vec![0.0; slots],
            count: edges.len(),
        };
        for group in edges.chunks(L) {
            // Empty lanes repeat the first edge; no triangle asks them for torque.
            let mut b = Block {
                v: [[0; L]; 4],
                grad: [[F8::ZERO; 3]; 2],
                along: [F8::ZERO; 2],
                rest: F8::ZERO,
                now: F8::ZERO,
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
        s.measure(x);
        for b in &mut s.blocks {
            b.rest = b.now;
            b.turned = F8::ZERO;
        }
        s.measure(x);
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
    /// The fold angles from positions, and clear the torques.
    pub fn measure(&mut self, x: &[Grid]) {
        measure(&mut self.blocks, x, &mut self.angle, &mut self.sharp);
        self.torque.fill(0.0);
    }
    /// Turn the torques into forces, with the metal's damping: `by` of how much each torque
    /// changed. Returns the heat it made since the last step (J).
    pub fn push(&mut self, f: &mut [[f32; 4]], by: f32) -> f64 {
        push(&mut self.blocks, &self.torque, f, by)
    }
}

wide!(fn measure = measure_all(blocks: &mut [Block], x: &[Grid], angle: &mut [f32], sharp: &mut [f32]));
wide!(fn push = push_all(blocks: &mut [Block], torque: &[f32], f: &mut [[f32; 4]], by: f32) -> f64);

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
fn push_all<W: Wide>(blocks: &mut [Block], torque: &[f32], f: &mut [[f32; 4]], by: f32) -> f64 {
    let mut heat = 0.0;
    for (b, t) in blocks.iter_mut().zip(torque.chunks_exact(L)) {
        let t = W::load(&F8(std::array::from_fn(|i| t[i])));
        let drag = (t - W::load(&b.held)) * by;
        heat += 0.5 * ((drag + W::load(&b.drag)) * W::load(&b.turned)).sum() as f64;
        t.store(&mut b.held);
        drag.store(&mut b.drag);
        let k = -(t + drag);
        let (c, d) = (V3::load(&b.grad[0]).scale(k), V3::load(&b.grad[1]).scale(k));
        let at_b = -(c.scale(W::load(&b.along[0])) + d.scale(W::load(&b.along[1])));
        W::scatter_add(-(c + d + at_b), f, &b.v[0]);
        W::scatter_add(at_b, f, &b.v[1]);
        W::scatter_add(c, f, &b.v[2]);
        W::scatter_add(d, f, &b.v[3]);
    }
    heat
}
