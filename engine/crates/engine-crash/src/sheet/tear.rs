//! What a tear asks of a triangle, and does to it: see [`crate::tear`].

use super::flow::{self, curl};
use super::{Block, WEIGHT, ZETA};
use crate::material::{Flow, SPRINGY};
use crate::simd::{Plain, Wide, F8, L};
use glam::{DMat2, DVec2, DVec3};

/// Two edges from a triangle's first corner.
type Edges = [DVec3; 2];

/// A lane of a matrix in rows.
fn lane(q: &[F8; 4], i: usize) -> DMat2 {
    let q = q.each_ref().map(|q| q.0[i] as f64);
    DMat2::from_cols(DVec2::new(q[0], q[2]), DVec2::new(q[1], q[3]))
}
fn store(q: &mut [F8; 4], i: usize, m: DMat2) {
    let all = [m.x_axis.x, m.y_axis.x, m.x_axis.y, m.y_axis.y];
    q.iter_mut().zip(all).for_each(|(q, v)| q.0[i] = v as f32);
}
/// The products of two edges (11, 22, 12).
fn products(e: &Edges) -> [f64; 3] {
    [e[0].dot(e[0]), e[1].dot(e[1]), e[0].dot(e[1])]
}

impl Block {
    /// The inverse of the shape each lane has at rest.
    pub fn at_rest(&self) -> [F8; 4] {
        self.q
    }

    /// The density of lane `i` (kg/m³).
    pub fn metal(&self, i: usize) -> f64 {
        1.0 / self.light.0[i] as f64
    }

    /// How far the metal of each lane has flowed in all, whichever way (true strain), the mean through
    /// its thickness. That is never less than what it is drawn by.
    pub fn flowed(&self) -> F8 {
        let mut all = F8::ZERO;
        for (d, w) in self.depth.iter().zip(WEIGHT) {
            (0..L).for_each(|i| all.0[i] += d.sum.0[i] * w);
        }
        all
    }

    /// What folds inside lane `i` have taken of its length (true strain, less than nothing where they
    /// have), by the axes in which its two edges were `made` when its shape at rest had the inverse
    /// `first`.
    pub fn folded(&self, i: usize, first: &[F8; 4], made: &DMat2) -> DMat2 {
        let first = lane(first, i);
        let f = lane(&self.q, i).inverse() * first;
        // The turn in it, and from the axes of its shape at rest to those.
        let turn = root(&(f * f.transpose())).inverse() * f * (*made * first).inverse();
        turn.transpose() * self.gone(i) * turn
    }

    /// How far the metal of lane `i` is drawn since its shape at rest had the inverse `first`: the
    /// true strain the way it is drawn the most, and that across. What is folded inside it only
    /// looks shorter.
    pub fn drawn(&self, i: usize, first: &[F8; 4]) -> [f64; 2] {
        // From the shape then to the shape now.
        let f = lane(&self.q, i).inverse() * lane(first, i);
        let e = log(&(f * f.transpose())) - self.gone(i);
        let (x, y) = (e.x_axis.x, e.y_axis.y);
        let (mid, r) = (0.5 * (x + y), (0.5 * (x - y)).hypot(e.y_axis.x));
        [mid + r, mid - r]
    }
    /// What folds have taken, by the axes of its shape at rest now.
    fn gone(&self, i: usize) -> DMat2 {
        let [x, y, xy] = self.tucks.gone.map(|g| g.0[i] as f64);
        DMat2::from_cols(DVec2::new(x, xy), DVec2::new(xy, y))
    }

    /// Whether lane `i`, softened for the step, still bears all that its metal does, which yields
    /// like `flow`.
    pub fn bears_all(&self, i: usize, flow: &Flow) -> bool {
        let yields = self.depth.iter().zip(WEIGHT);
        let yields: f32 = yields.map(|(d, w)| flow.at(d.sum.0[i]).0 * w).sum();
        let yields = yields * flow.rate_factor(self.rate.0[i]);
        self.c.0[i] * self.firm.0[i] * SPRINGY >= yields
    }

    /// What stretching pulls each corner of lane `i` with, whose edges are these (N).
    pub fn pulls(&self, i: usize, e: &Edges) -> [DVec3; 3] {
        let s = self.along(i, &lane(&self.q, i));
        let (b, c) = (-(e[0] * s[0] + e[1] * s[2]), -(e[0] * s[2] + e[1] * s[1]));
        [-(b + c), b, c]
    }
    /// The pull along its edges (11, 22, 12; N/m), were its shape at rest that of `q`.
    fn along(&self, i: usize, q: &DMat2) -> [f64; 3] {
        let n = self.tucks.last.map(|s| s.0[i] as f64);
        let s = DMat2::from_cols(DVec2::new(n[0], n[2]), DVec2::new(n[2], n[1]));
        let s = *q * s * q.transpose() * self.push.0[i] as f64;
        [s.x_axis.x, s.y_axis.y, s.y_axis.x]
    }

    /// Corners of lane `i` are put elsewhere, which takes its edges from `was` to `now`, and its
    /// edges are folded by `fold`. It goes on holding just what it held, and so its shape at rest
    /// goes along; that it had at `first` too, for no metal is drawn by this.
    pub fn reshape(
        &mut self,
        i: usize,
        [was, now]: [&Edges; 2],
        fold: [f32; 3],
        first: &mut [F8; 4],
    ) {
        let q = lane(&self.q, i);
        // Where its two axes at rest are now.
        let axis = |v: DVec2| was[0] * v.x + was[1] * v.y;
        let to = [axis(q.x_axis), axis(q.y_axis)];
        // What makes the same of the new edges, as nearly as their plane has it, and then exactly
        // as long and as square to each other.
        let [xx, yy, xy] = products(now);
        let back = DMat2::from_cols(DVec2::new(xx, xy), DVec2::new(xy, yy)).inverse();
        let on = |v: DVec3| back * DVec2::new(now[0].dot(v), now[1].dot(v));
        let near = DMat2::from_cols(on(to[0]), on(to[1]));
        let gram = |[a, b]: [DVec3; 2]| {
            DMat2::from_cols(
                DVec2::new(a.dot(a), a.dot(b)),
                DVec2::new(a.dot(b), b.dot(b)),
            )
        };
        let axis = |v: DVec2| now[0] * v.x + now[1] * v.y;
        let got = gram([axis(near.x_axis), axis(near.y_axis)]);
        let new = near * root(&got).inverse() * root(&gram(to));

        let bends = |b: &Block| {
            let load = |v: &F8| Plain::load(v);
            let k = curl(
                &b.q.each_ref().map(load),
                &b.h.each_ref().map(load),
                &fold.map(Plain::all),
            );
            k.map(|k| k.lanes()[i] * b.half.0[i])
        };
        let (old, pull) = (bends(self), self.along(i, &q));
        store(&mut self.q, i, new);
        // The altitudes and the thickness of this lane alone.
        let mut all = self.clone();
        flow::measure::<Plain>(&mut all);
        (0..3).for_each(|c| self.h[c].0[i] = all.h[c].0[i]);
        self.half.0[i] = all.half.0[i];
        let new_bends = bends(self);
        for (d, zeta) in self.depth.iter_mut().zip(ZETA) {
            for c in 0..3 {
                d.ep[c].0[i] += zeta * (new_bends[c] - old[c]);
            }
        }
        // It did not move by this, so it does not ring for it.
        let (edges, new_pull) = ([products(was), products(now)], self.along(i, &new));
        for c in 0..3 {
            self.ring.edges[c].0[i] += (edges[1][c] - edges[0][c]) as f32;
            self.ring.pull[c].0[i] += (new_pull[c] - pull[c]) as f32;
        }
        store(first, i, new * q.inverse() * lane(first, i));
    }
}

/// The true strain of what is stretched so that squared lengths go by `c`: half its logarithm.
pub fn log(c: &DMat2) -> DMat2 {
    let (mid, dif, off) = (
        0.5 * (c.x_axis.x + c.y_axis.y),
        0.5 * (c.x_axis.x - c.y_axis.y),
        c.y_axis.x,
    );
    let r = dif.hypot(off);
    let logs = [mid + r, (c.determinant() / (mid + r)).max(1e-300)].map(|v| 0.5 * v.ln());
    let (sum, half) = (0.5 * (logs[0] + logs[1]), 0.5 * (logs[0] - logs[1]));
    // The logarithm of a stretch has its ways.
    let (cos, sin) = if r > 0.0 {
        (dif / r, off / r)
    } else {
        (1.0, 0.0)
    };
    DMat2::from_cols(
        DVec2::new(sum + half * cos, half * sin),
        DVec2::new(half * sin, sum - half * cos),
    )
}

/// The square root of a symmetric matrix with none below nothing.
fn root(m: &DMat2) -> DMat2 {
    let det = m.determinant().max(0.0).sqrt();
    let trace = (m.x_axis.x + m.y_axis.y + 2.0 * det).sqrt();
    (*m + DMat2::from_diagonal(DVec2::splat(det))) * (1.0 / trace)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fold::Ways;
    use crate::material::Material;
    use crate::sheet::Seed;

    fn block(x: &[[f64; 3]; 3]) -> Block {
        let seed = Seed {
            v: [0, 1, 2],
            edge: [0; 3],
            back: [false; 3],
            thick: 1e-3,
            law: Ways::NEVER,
            width: 0.1,
            material: 0,
        };
        Block::new(&[seed], x, &[Material::mild()])
    }
    fn edges(x: &[[f64; 3]; 3]) -> Edges {
        [1, 2].map(|c| DVec3::from(x[c]) - DVec3::from(x[0]))
    }

    /// A triangle that is drawn out and turned about has gone just as far, whichever way its axes
    /// lie.
    #[test]
    fn how_far_it_is_drawn_is_what_it_is_drawn_by() {
        let x = [[0.0, 0.0, 0.0], [0.1, 0.02, 0.0], [0.03, 0.12, 0.0]];
        let mut b = block(&x);
        let first = b.at_rest();
        let (e1, e2, way) = (0.4f64, -0.15f64, DVec2::from_angle(0.7));
        let across = way.perp();
        let far = |p: [f64; 3]| {
            let p = DVec2::new(p[0], p[1]);
            let p = way * p.dot(way) * e1.exp() + across * p.dot(across) * e2.exp();
            [p.x, p.y, 0.0]
        };
        b.q = block(&x.map(far)).q;
        let [a, c] = b.drawn(0, &first);
        assert!((a - e1).abs() < 1e-5 && (c - e2).abs() < 1e-5, "{a} {c}");
    }

    /// Drawing back a corner changes neither its strain nor what it holds.
    #[test]
    fn drawing_back_a_corner_strains_nothing() {
        let mut x = [[0.0, 0.0, 0.0], [0.1, 0.02, 0.0], [0.03, 0.12, 0.01]];
        let mut b = block(&x);
        let mut first = b.at_rest();
        x[1][0] += 1e-4;
        let was = edges(&x);
        let strain = |b: &Block, e: &Edges| {
            let q = lane(&b.q, 0);
            let c = products(e);
            let c = DMat2::from_cols(DVec2::new(c[0], c[2]), DVec2::new(c[2], c[1]));
            q.transpose() * c * q
        };
        let (old, drawn) = (strain(&b, &was), b.drawn(0, &first));
        x[0] = [2e-3, 1e-3, 0.0];
        let now = edges(&x);
        b.reshape(0, [&was, &now], [0.0; 3], &mut first);
        let new = strain(&b, &now);
        assert!((new - old).abs().x_axis.max_element() < 1e-6, "{old} {new}");
        assert!((new - old).abs().y_axis.max_element() < 1e-6, "{old} {new}");
        let again = b.drawn(0, &first);
        assert!((0..2).all(|c| (again[c] - drawn[c]).abs() < 1e-6));
    }
}
