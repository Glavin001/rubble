//! Sheet metal: triangles with a real gauge.
//!
//! **Stretch.** A triangle's in-plane state is its three edge products C = [eₐ·e_b]. Each
//! triangle keeps the shape it would spring back to (its plastic rest shape, as the inverse
//! `q`), so the elastic strain is ½(qᵀCq − 1) and stays small however far the metal has
//! flowed. The forces are σ-weighted edge vectors: equal, opposite and along the edges, so
//! momentum and angular momentum are exact whatever the stress.
//!
//! **Bending.** Curvature comes from the fold angles θ at the three edges ([`crate::crease`]):
//! b = Σ θᵢ hᵢ ∇Nᵢ⊗∇Nᵢ, exact for a cylinder on a regular mesh, and with the same plastic work
//! as a hinge line when a coarse mesh folds at an edge.
//!
//! **Yield.** The stress is followed at four depths through the thickness (Gauss points), each
//! with its own plastic strain, so stretching and bending share one yield and a bent sheet
//! springs back by the right amount. Plane-stress J2 flow with the material's own hardening
//! and rate curve, returned to the yield surface exactly.

use crate::material::Material;
use crate::simd::{Grid, Wide, F8, L};
use crate::wide;

/// Depths through the thickness: Gauss points, as a fraction of the half thickness, and weights.
pub const DEPTHS: usize = 4;
const ZETA: [f32; DEPTHS] = [-0.861_136_3, -0.339_981_04, 0.339_981_04, 0.861_136_3];
const WEIGHT: [f32; DEPTHS] = [0.173_927_42, 0.326_072_58, 0.326_072_58, 0.173_927_42];

/// Eight triangles.
#[derive(Clone, Debug)]
pub struct Block {
    pub v: [[u32; L]; 3],
    /// The edge opposite each corner (its slot in [`crate::crease::Creases`]).
    pub edge: [[u32; L]; 3],
    /// Inverse of the plastic rest shape, row major: (e₁ e₂)·q is the elastic deformation.
    q: [F8; 4],
    /// The rest shape's three altitudes (m), negative where the edge's angle opens to the
    /// triangle's back.
    h: [F8; 3],
    /// Volume of metal (m³): plastic flow keeps it.
    pub vol: F8,
    /// Half the thickness now (m).
    pub half: F8,
    /// E/(1 − ν²), ν, G.
    c: F8,
    nu: F8,
    g: F8,
    depth: [Depth; DEPTHS],
    /// Smoothed plastic strain rate (1/s).
    rate: F8,
    material: [u16; L],
    /// Lanes holding a triangle; the rest have no stiffness and point at corner 0.
    pub used: u8,
}

/// One depth's plastic state: strain past the rest shape's own (11, 22, 2·12), the strain
/// accumulated, and the yield stress and hardening slope there.
#[derive(Clone, Copy, Debug)]
struct Depth {
    ep: [F8; 3],
    sum: F8,
    yield_pa: F8,
    slope: F8,
}

/// What a triangle is built from.
#[derive(Clone, Copy, Debug)]
pub struct Seed {
    pub v: [u32; 3],
    pub edge: [u32; 3],
    /// Edges whose angle opens to the triangle's back.
    pub back: [bool; 3],
    pub thick: f64,
    pub material: u16,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Tally {
    /// Energy held elastically (J).
    pub elastic: f64,
    /// Energy turned to heat by plastic flow this step (J).
    pub plastic: f64,
}

impl Block {
    pub fn new(seeds: &[Seed], x: &[[f64; 3]], materials: &[Material]) -> Self {
        assert!(!seeds.is_empty() && seeds.len() <= L);
        let zero = F8::ZERO;
        let one = F8::all(1.0);
        let depth = Depth {
            ep: [zero; 3],
            sum: zero,
            yield_pa: F8::all(f32::MAX),
            slope: zero,
        };
        let mut b = Block {
            v: [[seeds[0].v[0]; L]; 3],
            edge: [[seeds[0].edge[0]; L]; 3],
            q: [one, zero, zero, one],
            h: [one; 3],
            vol: zero,
            half: zero,
            c: zero,
            nu: zero,
            g: zero,
            depth: [depth; DEPTHS],
            rate: zero,
            material: [0; L],
            used: 0,
        };
        for (i, s) in seeds.iter().enumerate() {
            let p = s.v.map(|k| glam::DVec3::from(x[k as usize]));
            let (e1, e2) = (p[1] - p[0], p[2] - p[0]);
            // The rest shape laid flat: e₁ along x.
            let r11 = e1.length();
            let r12 = e1.dot(e2) / r11;
            let r22 = (e2.length_squared() - r12 * r12).sqrt();
            let area = 0.5 * r11 * r22;
            assert!(area > 0.0, "a triangle with no area: corners {:?}", s.v);
            let m = &materials[s.material as usize];
            for c in 0..3 {
                b.v[c][i] = s.v[c];
                b.edge[c][i] = s.edge[c];
                b.h[c].0[i] = if s.back[c] { -1.0 } else { 1.0 };
            }
            for (q, v) in
                b.q.iter_mut()
                    .zip([1.0 / r11, -r12 / (r11 * r22), 0.0, 1.0 / r22])
            {
                q.0[i] = v as f32;
            }
            b.vol.0[i] = (area * s.thick) as f32;
            b.half.0[i] = (0.5 * s.thick) as f32;
            b.c.0[i] = (m.e / (1.0 - m.nu * m.nu)) as f32;
            b.nu.0[i] = m.nu as f32;
            b.g.0[i] = (0.5 * m.e / (1.0 + m.nu)) as f32;
            let (y, slope) = m.flow.at(0.0);
            for d in &mut b.depth {
                d.yield_pa.0[i] = y;
                d.slope.0[i] = slope;
            }
            b.material[i] = s.material;
            b.used |= 1 << i;
        }
        b.reshape(0xff);
        b
    }

    /// Altitudes of the rest shape, after it changed.
    fn reshape(&mut self, lanes: u8) {
        for i in (0..L).filter(|i| lanes >> i & 1 == 1) {
            let q = self.q.map(|v| v.0[i]);
            let det = q[0] * q[3] - q[1] * q[2];
            let r = [q[3] / det, -q[1] / det, -q[2] / det, q[0] / det];
            // Rest edges are r's columns; twice the area is 1/det.
            let l = |a: f32, b: f32| (a * a + b * b).sqrt().max(1e-12);
            let two = 1.0 / det.abs();
            for (h, l) in
                self.h
                    .iter_mut()
                    .zip([l(r[1] - r[0], r[3] - r[2]), l(r[1], r[3]), l(r[0], r[2])])
            {
                h.0[i] = (two / l).copysign(h.0[i]);
            }
            self.half.0[i] = self.vol.0[i] / two;
        }
    }

    /// The largest squared frequency (1/s²) each lane can ring at on its own: with the
    /// triangle's own mass in thirds at its corners no assembled mesh rings faster.
    pub fn stiffest(&self, materials: &[Material]) -> F8 {
        let mut r = F8::ZERO;
        for i in (0..L).filter(|i| self.used >> i & 1 == 1) {
            let q = self.q.map(|v| v.0[i] as f64);
            let c2 = self.c.0[i] as f64 / materials[self.material[i] as usize].density;
            let nu = self.nu.0[i] as f64;
            // ∇N₁, ∇N₂ are q's rows; ∇N₀ is minus their sum.
            let (a, b) = ([q[0], q[1]], [q[2], q[3]]);
            let o = [-a[0] - b[0], -a[1] - b[1]];
            let m = |k: usize, l: usize| a[k] * a[l] + b[k] * b[l] + o[k] * o[l];
            let (xx, yy, xy) = (m(0, 0), m(1, 1), m(0, 1));
            // The top eigenvalue of B·Bᵀ·D, by powers: B strains from motions, D stresses.
            let mut e = [1.0, 1.0, 0.1];
            let mut top = 0.0;
            for _ in 0..40 {
                let s = [e[0] + nu * e[1], e[1] + nu * e[0], 0.5 * (1.0 - nu) * e[2]];
                let n = [
                    xx * s[0] + xy * s[2],
                    yy * s[1] + xy * s[2],
                    xy * (s[0] + s[1]) + (xx + yy) * s[2],
                ];
                top = n.iter().fold(0.0, |a: f64, v| a.max(v.abs()));
                e = n.map(|v| v / top);
            }
            // Bending rings at about t² times that again.
            let t = 2.0 * self.half.0[i] as f64;
            r.0[i] = (3.0 * c2 * top * (1.0 + t * t * top)) as f32;
        }
        r
    }

    /// Accumulated plastic strain at the most strained depth.
    pub fn strain(&self) -> F8 {
        F8(std::array::from_fn(|i| {
            self.depth.iter().map(|d| d.sum.0[i]).fold(0.0, f32::max)
        }))
    }

    /// Scale the elastic moduli of a lane (a measurement: what a softer metal would do).
    pub fn soften(&mut self, lane: usize, by: f32) {
        self.c.0[lane] /= by;
        self.g.0[lane] /= by;
    }
}

wide!(
    /// Add every triangle's forces to `f` and its bending torques to `torque`, flowing where
    /// the metal yields over the step `dt` that ends here.
    fn forces = all(
        blocks: &mut [Block],
        materials: &[Material],
        x: &[Grid],
        angle: &[f32],
        f: &mut [[f32; 4]],
        torque: &mut [f32],
        dt: f32,
    ) -> Tally
);

#[inline(always)]
fn all<W: Wide>(
    blocks: &mut [Block],
    materials: &[Material],
    x: &[Grid],
    angle: &[f32],
    f: &mut [[f32; 4]],
    torque: &mut [f32],
    dt: f32,
) -> Tally {
    let mut tally = Tally::default();
    for b in blocks {
        one::<W>(b, materials, x, angle, f, torque, dt, &mut tally);
    }
    tally
}

/// qᵀ·s·q of a symmetric s (11, 22, 12), as (11, 22, 12).
#[inline(always)]
fn pull_back<W: Wide>(q: &[W; 4], s: [W; 3]) -> [W; 3] {
    let a = [
        s[0] * q[0] + s[2] * q[2],
        s[0] * q[1] + s[2] * q[3],
        s[2] * q[0] + s[1] * q[2],
        s[2] * q[1] + s[1] * q[3],
    ];
    [
        q[0] * a[0] + q[2] * a[2],
        q[1] * a[1] + q[3] * a[3],
        q[0] * a[1] + q[2] * a[3],
    ]
}

/// q·s·qᵀ of a symmetric s (11, 22, 12), as (11, 22, 12), times `by`.
#[inline(always)]
fn push_forward<W: Wide>(q: &[W; 4], s: [W; 3], by: W) -> [W; 3] {
    let a = [
        q[0] * s[0] + q[1] * s[2],
        q[0] * s[2] + q[1] * s[1],
        q[2] * s[0] + q[3] * s[2],
        q[2] * s[2] + q[3] * s[1],
    ];
    [
        (a[0] * q[0] + a[1] * q[1]) * by,
        (a[2] * q[2] + a[3] * q[3]) * by,
        (a[0] * q[2] + a[1] * q[3]) * by,
    ]
}

/// The squared yield measure of a plane stress, from its sum, difference and shear.
#[inline(always)]
fn mises2<W: Wide>(sum: W, dif: W, shear: W) -> W {
    sum * sum * 0.25 + (dif * dif * 0.25 + shear * shear) * 3.0
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn one<W: Wide>(
    b: &mut Block,
    materials: &[Material],
    x: &[Grid],
    angle: &[f32],
    f: &mut [[f32; 4]],
    torque: &mut [f32],
    dt: f32,
    tally: &mut Tally,
) {
    let (e1, e2) = (
        W::between(x, &b.v[0], &b.v[1]),
        W::between(x, &b.v[0], &b.v[2]),
    );
    let q = [
        W::load(&b.q[0]),
        W::load(&b.q[1]),
        W::load(&b.q[2]),
        W::load(&b.q[3]),
    ];
    let h = [W::load(&b.h[0]), W::load(&b.h[1]), W::load(&b.h[2])];
    let ce = pull_back(&q, [e1.dot(e1), e2.dot(e2), e1.dot(e2)]);
    let em = [(ce[0] - 1.0) * 0.5, (ce[1] - 1.0) * 0.5, ce[2]];
    let k0 = W::gather(angle, &b.edge[0]) * h[0];
    let k1 = W::gather(angle, &b.edge[1]) * h[1];
    let k2 = W::gather(angle, &b.edge[2]) * h[2];
    let k = pull_back(&q, [k0 + k1, k0 + k2, k0]);
    let k = [k[0], k[1], k[2] + k[2]];

    let (c, nu, g) = (W::load(&b.c), W::load(&b.nu), W::load(&b.g));
    let (half, vol) = (W::load(&b.half), W::load(&b.vol));
    let zero = W::zero();
    let one = W::all(1.0);
    let (mut n, mut m, mut mean) = ([zero; 3], [zero; 3], [zero; 3]);
    let (mut held, mut lost, mut flowed) = (zero, zero, zero);
    for (d, (zeta, w)) in b.depth.iter_mut().zip(ZETA.into_iter().zip(WEIGHT)) {
        let z = half * zeta;
        let ep = [W::load(&d.ep[0]), W::load(&d.ep[1]), W::load(&d.ep[2])];
        let mut el = [
            em[0] + z * k[0] - ep[0],
            em[1] + z * k[1] - ep[1],
            em[2] + z * k[2] - ep[2],
        ];
        let mut s = [
            c * (el[0] + nu * el[1]),
            c * (el[1] + nu * el[0]),
            g * el[2],
        ];
        let (sum, dif) = (s[0] + s[1], s[0] - s[1]);
        let q2 = mises2(sum, dif, s[2]);
        let limit = W::load(&d.yield_pa);
        let over = q2.gt(limit * limit);
        if W::any(over) {
            // Return to the surface: with t = Δp/σ the two parts shrink by 1 + a t and
            // 1 + b t, and σ(t)·(1 − slope·t) must equal the yield stress.
            let slope = W::load(&d.slope);
            let (a, bb) = (c * (nu + 1.0) * 0.5, g * 3.0);
            let (pp, ss) = (sum * sum * 0.25, (dif * dif * 0.25 + s[2] * s[2]) * 3.0);
            let q0 = q2.sqrt().max(one);
            let mut t = (q0 - limit) / ((bb + slope) * q0);
            for _ in 0..3 {
                let (fa, fb) = (one / (a * t + one), one / (bb * t + one));
                let (u, v) = (pp * fa * fa, ss * fb * fb);
                let q = (u + v).sqrt().max(one);
                let hard = one - slope * t;
                let r = q * hard - limit;
                let fall = (u * a * fa + v * bb * fb) / q * hard + q * slope;
                t = (t + r / fall).max(zero);
            }
            let t = W::pick(over, t, zero);
            let (fa, fb) = (one / (a * t + one), one / (bb * t + one));
            let (sum, dif) = (sum * fa, dif * fb);
            s = [(sum + dif) * 0.5, (sum - dif) * 0.5, s[2] * fb];
            // Flow: ∂σ/∂s times Δp = t·σ.
            let dp = [
                (s[0] - s[1] * 0.5) * t,
                (s[1] - s[0] * 0.5) * t,
                s[2] * t * 3.0,
            ];
            let dsum = mises2(sum, dif, s[2]).sqrt() * t;
            for c in 0..3 {
                (ep[c] + dp[c]).store(&mut d.ep[c]);
                el[c] = el[c] - dp[c];
                mean[c] = mean[c] + dp[c] * w;
            }
            (W::load(&d.sum) + dsum).store(&mut d.sum);
            (limit + slope * dsum).store(&mut d.yield_pa);
            flowed = flowed + dsum * w;
            lost = lost + (s[0] * dp[0] + s[1] * dp[1] + s[2] * dp[2]) * w;
        }
        held = held + (s[0] * el[0] + s[1] * el[1] + s[2] * el[2]) * (0.5 * w);
        for c in 0..3 {
            n[c] = n[c] + s[c] * w;
            m[c] = m[c] + s[c] * z * w;
        }
    }
    tally.elastic += (held * vol).sum() as f64;

    let s = push_forward(&q, n, vol);
    let t = push_forward(&q, m, vol);
    let f1 = -(e1.scale(s[0]) + e2.scale(s[2]));
    let f2 = -(e1.scale(s[2]) + e2.scale(s[1]));
    W::scatter_add(-(f1 + f2), f, &b.v[0]);
    W::scatter_add(f1, f, &b.v[1]);
    W::scatter_add(f2, f, &b.v[2]);
    let turn = [(t[0] + t[1] + t[2] + t[2]) * h[0], t[0] * h[1], t[1] * h[2]];
    for (edge, turn) in b.edge.iter().zip(turn) {
        let turn = turn.lanes();
        for i in 0..L {
            torque[edge[i] as usize] += turn[i];
        }
    }

    if W::any(flowed.gt(zero)) {
        tally.plastic += (lost * vol).sum() as f64;
        // The depths' common strain moves into the rest shape: q ← q·(1 + Δ)⁻¹.
        let (a, d, o) = (mean[0] + 1.0, mean[1] + 1.0, mean[2] * 0.5);
        let det = one / (a * d - o * o);
        let new = [
            (q[0] * d - q[1] * o) * det,
            (q[1] * a - q[0] * o) * det,
            (q[2] * d - q[3] * o) * det,
            (q[3] * a - q[2] * o) * det,
        ];
        (0..4).for_each(|c| new[c].store(&mut b.q[c]));
        for depth in &mut b.depth {
            for c in 0..3 {
                (W::load(&depth.ep[c]) - mean[c]).store(&mut depth.ep[c]);
            }
        }
    }
    let flowed = flowed.lanes();
    if flowed != [0.0; L] || b.rate != F8::ZERO {
        harden(b, materials, &flowed, dt);
    }
}

/// After metal flowed: its new yield stress and rest altitudes.
fn harden(b: &mut Block, materials: &[Material], flowed: &[f32; L], dt: f32) {
    let mut lanes = 0;
    for i in 0..L {
        if flowed[i] <= 0.0 && b.rate.0[i] <= 0.0 {
            continue;
        }
        if flowed[i] > 0.0 {
            lanes |= 1 << i;
        }
        let flow = &materials[b.material[i] as usize].flow;
        // The rate acts over about 20 µs, so that a wave's front does not switch it on and off.
        let mix = (dt / 20e-6).min(1.0);
        b.rate.0[i] += (flowed[i] / dt - b.rate.0[i]) * mix;
        if b.rate.0[i] < 1e-3 {
            b.rate.0[i] = 0.0;
        }
        let lift = flow.rate_factor(b.rate.0[i]);
        for depth in &mut b.depth {
            let (y, slope) = flow.at(depth.sum.0[i]);
            depth.yield_pa.0[i] = y * lift;
            depth.slope.0[i] = slope * lift;
        }
    }
    b.reshape(lanes);
}
