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
//!
//! **What the step cannot carry.** Stretching waves cross a triangle far faster than bending
//! ones. Where a step is too long for them the triangle's stretching alone is made softer, by
//! `soft`, the least that will do. Its bending stiffness, its yield stress and the shape it
//! flows to are the metal's own: only the small elastic stretch before yield is larger. With
//! ê = ε̄/soft the mean strain at the true stiffness, the depths' stresses are C(ê + ε̃), so the
//! flow is worked out as if nothing were softened and its mean part then counts `soft` times.

use crate::fold::{self, Ways};
use crate::material::{Material, SPRINGY};
use crate::simd::{Grid, Plain, Wide, F8, L, SPAN, V3};
use crate::wide;
use glam::DVec3;

mod brittle;
mod flow;
mod refit;
pub(crate) mod tear;
use flow::{curl, drawn, redraw, ring, Before};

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
    /// The volume it pushes with: that, or half in its last step before it falls to dice.
    push: F8,
    /// Half the thickness now (m).
    pub half: F8,
    /// E/(1 − ν²) as the metal has it, and as used: lower only where a triangle is crushed so
    /// small that the step cannot carry its bending.
    true_c: F8,
    c: F8,
    /// How much softer than `c` it stretches, and 1 over that.
    soft: F8,
    firm: F8,
    /// The metal it may count on at each corner, over the third of its own that is there
    /// ([`crate::portion`]).
    pub(crate) portion: F8,
    /// ν; 1/density.
    nu: F8,
    light: F8,
    depth: [Depth; DEPTHS],
    tucks: Tucks,
    ring: Ringing,
    /// Smoothed plastic strain rate (1/s).
    rate: F8,
    material: [u16; L],
    /// Lanes holding a triangle; the rest have no stiffness and point at corner 0.
    pub used: u8,
    /// Those that have cracked, and are held by the layer in them.
    cracked: u8,
}

/// One depth's plastic state: strain past the rest shape's own (11, 22, 2·12), the strain
/// accumulated, the yield stress and hardening slope there, and the stress a step ago (Pa).
#[derive(Clone, Copy, Debug)]
struct Depth {
    ep: [F8; 3],
    last: [F8; 3],
    sum: F8,
    yield_pa: F8,
    slope: F8,
}

/// A triangle flowing that is drawn out this far (m) is torn through and pulls no more. Nothing
/// starts half as long, and positions further apart than twice this cannot be told.
///
/// Metal does not tear yet where it should, long before: this only keeps the sums right.
const LONGEST: f32 = 0.5 * SPAN as f32;

/// What stands for no stress or stiffness where something is divided by it (Pa). A sliver crushed
/// thinner and thinner keeps less than a pascal, and it has to be reckoned with as it is.
const NOTHING: f32 = 1e-15;

/// The folds hidden inside each triangle ([`crate::fold`]).
#[derive(Clone, Copy, Debug)]
struct Tucks {
    /// The stresses they take when slow (Pa), the mean of all ways and what goes with the cosine
    /// and the sine of twice the angle from the first edge; and the least of any way.
    peak: [F8; 3],
    mean: [F8; 3],
    least: [F8; 2],
    /// The least stress any more folding could take now.
    ease: F8,
    /// The shortening in them (logarithmic: 11, 22, 12), and the share of the area left showing.
    gone: [F8; 3],
    shown: F8,
    /// The mean stress a step ago (Pa).
    last: [F8; 3],
    /// Strain rate in the folds for a shortening of 1 a second, and how much stronger the metal
    /// in them is for its rate now.
    pace: F8,
    rate: F8,
    lift: F8,
}

/// The metal's damping of its own ringing: a stress in proportion to how fast the stress is
/// changing, so a vibration fades in proportion to its pitch and a steady load feels nothing.
/// Along the triangle's edges (11, 22, 12), where it can neither push nor turn the whole.
#[derive(Clone, Copy, Debug)]
struct Ringing {
    /// The edges' dot products (m²), the pull along them, and the damping's pull (N/m) a step
    /// ago.
    edges: [F8; 3],
    pull: [F8; 3],
    drag: [F8; 3],
}

impl Ringing {
    /// The damping's pull now, and twice the heat it made since the last step (J).
    #[inline(always)]
    fn damp<W: Wide>(&mut self, edges: [W; 3], pull: [W; 3], by: f32) -> ([W; 3], W) {
        let mut heat = W::zero();
        let drag: [W; 3] = std::array::from_fn(|c| (pull[c] - W::load(&self.pull[c])) * by);
        for c in 0..3 {
            let moved = (edges[c] - W::load(&self.edges[c])) * if c == 2 { 1.0 } else { 0.5 };
            heat = heat + (drag[c] + W::load(&self.drag[c])) * moved;
            edges[c].store(&mut self.edges[c]);
            pull[c].store(&mut self.pull[c]);
            drag[c].store(&mut self.drag[c]);
        }
        (drag, heat)
    }
}

/// What a triangle is built from.
#[derive(Clone, Copy, Debug)]
pub struct Seed {
    pub v: [u32; 3],
    pub edge: [u32; 3],
    /// Edges whose angle opens to the triangle's back.
    pub back: [bool; 3],
    pub thick: f64,
    /// Folding inside it, and the width of its wall (m).
    pub law: Ways,
    pub width: f64,
    pub material: u16,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Tally {
    /// Energy held elastically (J).
    pub elastic: f64,
    /// Energy turned to heat by plastic flow this step, and by the metal's damping (J).
    pub plastic: f64,
    pub damped: f64,
}

impl Tally {
    pub fn add(&mut self, other: &Tally) {
        self.elastic += other.elastic;
        self.plastic += other.plastic;
        self.damped += other.damped;
    }
}

impl Block {
    pub fn new(seeds: &[Seed], x: &[[f64; 3]], materials: &[Material]) -> Self {
        assert!(!seeds.is_empty() && seeds.len() <= L);
        let zero = F8::ZERO;
        let one = F8::all(1.0);
        let depth = Depth {
            ep: [zero; 3],
            last: [zero; 3],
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
            push: zero,
            half: zero,
            true_c: zero,
            c: zero,
            soft: one,
            firm: one,
            portion: one,
            nu: zero,
            light: zero,
            depth: [depth; DEPTHS],
            tucks: Tucks {
                peak: [F8::all(f32::MAX), zero, zero],
                mean: [F8::all(f32::MAX), zero, zero],
                least: [F8::all(f32::MAX); 2],
                ease: F8::all(f32::MAX),
                gone: [zero; 3],
                shown: one,
                last: [zero; 3],
                pace: zero,
                rate: zero,
                lift: one,
            },
            ring: Ringing {
                edges: [zero; 3],
                pull: [zero; 3],
                drag: [zero; 3],
            },
            rate: zero,
            material: [0; L],
            used: 0,
            cracked: 0,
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
            for (e, v) in
                b.ring
                    .edges
                    .iter_mut()
                    .zip([e1.length_squared(), e2.length_squared(), e1.dot(e2)])
            {
                e.0[i] = v as f32;
            }
            b.vol.0[i] = (area * s.thick) as f32;
            b.half.0[i] = (0.5 * s.thick) as f32;
            b.true_c.0[i] = (m.e / (1.0 - m.nu * m.nu)) as f32;
            b.nu.0[i] = m.nu as f32;
            b.light.0[i] = (1.0 / m.density) as f32;
            let cell = (2.0 * area).sqrt();
            for k in 0..3 {
                b.tucks.peak[k].0[i] = s.law.peak[k] as f32;
                b.tucks.mean[k].0[i] = s.law.mean[k] as f32;
            }
            let least = s.law.least();
            b.tucks.ease.0[i] = least.peak as f32;
            b.tucks.least[0].0[i] = least.peak as f32;
            b.tucks.least[1].0[i] = least.mean as f32;
            b.tucks.pace.0[i] = (fold::RATE * cell / s.width) as f32;
            let (y, slope) = m.flow.at(0.0);
            for d in &mut b.depth {
                d.yield_pa.0[i] = y;
                d.slope.0[i] = slope;
            }
            b.material[i] = s.material;
            b.used |= 1 << i;
        }
        b.c = b.true_c;
        b.push = b.vol;
        flow::fit(&mut b, F8::ZERO, f32::MAX);
        b
    }

    /// The largest squared frequency (1/s²) each lane can ring at on its own, with its portion of
    /// the metal at its corners: no assembled mesh rings faster.
    pub fn stiffest(&self) -> F8 {
        let mut r = F8::ZERO;
        let (stretch, bend) = ring::<Plain>(self);
        let (one, portion) = (Plain::all(1.0), Plain::load(&self.portion));
        let all = one / portion + bend / portion.min(one);
        (stretch * all * Plain::load(&self.true_c)).store(&mut r);
        r
    }

    /// Soften what a step cannot carry (see [`forces`]).
    pub fn fit(&mut self, sharp: &[f32], most: f32) {
        let mut at = F8::ZERO;
        sharpest::<Plain>(self, sharp).store(&mut at);
        flow::fit(self, at, most);
    }

    /// The same once it is strained, at the positions and folds now: what it holds stays. The
    /// energy that rounding let go of (J).
    pub fn refit(&mut self, x: &[Grid], angle: &[f32], sharp: &[f32], most: f32) -> f64 {
        let edges = [1, 2].map(|k| Plain::between(x, &self.v[0], &self.v[k]));
        let fold = self.edge.each_ref().map(|e| Plain::gather(angle, e));
        let at = sharpest::<Plain>(self, sharp);
        let let_go = refit::refit(self, edges, &fold, at, most);
        (let_go * Plain::load(&self.vol)).sum() as f64
    }

    /// Its corners.
    pub fn corners(&self) -> [[u32; L]; 3] {
        self.v
    }
    /// Its edges, one after the other; an empty lane has none.
    pub fn edges(&self) -> impl Iterator<Item = u32> + Clone + '_ {
        let used = |k: usize| self.used >> (k % L) & 1 == 1;
        let all = self.edge.as_flattened().iter().enumerate();
        all.map(move |(k, &e)| if used(k) { e } else { u32::MAX })
    }

    /// How much softer than its metal each lane is made for the step to carry it (1 is not):
    /// in stretching, and in bending.
    pub fn softer(&self) -> [F8; 2] {
        let used = |i: usize, v: f32| if self.used >> i & 1 == 1 { v } else { 1.0 };
        let bend = |i: usize| self.true_c.0[i] / self.c.0[i];
        [
            F8(std::array::from_fn(|i| used(i, self.soft.0[i] * bend(i)))),
            F8(std::array::from_fn(|i| used(i, bend(i)))),
        ]
    }

    /// Accumulated plastic strain at the most strained depth.
    pub fn strain(&self) -> F8 {
        F8(std::array::from_fn(|i| {
            self.depth.iter().map(|d| d.sum.0[i]).fold(0.0, f32::max)
        }))
    }
}

/// The sharpest of each triangle's three creases (1/m²): a crushed neighbour makes it ring
/// faster than its own shape would.
#[inline(always)]
fn sharpest<W: Wide>(b: &Block, sharp: &[f32]) -> W {
    W::gather(sharp, &b.edge[0])
        .max(W::gather(sharp, &b.edge[1]))
        .max(W::gather(sharp, &b.edge[2]))
}

wide!(
    /// Add every triangle's forces to the rows `at` of `push`, and say its bending torques on its
    /// edges' creases (N m), both three to a block, flowing where the metal yields over the step `dt` that ends here, in which the points moved
    /// at `v`. Triangles crushed too small for the step (faster than `most`, 1/s²) are softened to
    /// what it can carry.
    fn forces = all(
        blocks: &mut [Block],
        materials: &[Material],
        x: &[Grid],
        v: &[DVec3],
        angle: &[f32],
        sharp: &[f32],
        at: &[[u32; L]],
        push: &mut [[f32; 4]],
        turn: &mut [[f32; L]],
        dt: f32,
        most: f32,
        damping: f32,
    ) -> Tally
);

#[inline(always)]
fn all<W: Wide>(
    blocks: &mut [Block],
    materials: &[Material],
    x: &[Grid],
    v: &[DVec3],
    angle: &[f32],
    sharp: &[f32],
    at: &[[u32; L]],
    push: &mut [[f32; 4]],
    turn: &mut [[f32; L]],
    dt: f32,
    most: f32,
    damping: f32,
) -> Tally {
    let mut tally = Tally::default();
    let asks = at.chunks_exact(3).zip(turn.chunks_exact_mut(3));
    for (b, (at, turn)) in blocks.iter_mut().zip(asks) {
        one::<W>(
            b, materials, x, v, angle, sharp, at, push, turn, dt, most, damping, &mut tally,
        );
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

/// The squared stretches (11, 22, 12) of the shape at rest that has the inverse `q`, for the
/// edges as they are.
///
/// Drawn first and multiplied after: a sliver half a metre long and a hair wide would lose its
/// width in the rounding of its edges' own products, and what was left ran wild.
#[inline(always)]
fn squared<W: Wide>(q: &[W; 4], e1: V3<W>, e2: V3<W>) -> [W; 3] {
    let a = e1.scale(q[0]) + e2.scale(q[2]);
    let b = e1.scale(q[1]) + e2.scale(q[3]);
    [a.dot(a), b.dot(b), a.dot(b)]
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

/// How far the triangles fold inside themselves (11, 22, 2·12, at the true stiffness, as the
/// depths see it) under the mean strain with this sum, difference, shear and radius (stresses
/// over `c`).
#[inline(always)]
fn tuck<W: Wide>(b: &mut Tucks, c: W, nu: W, soft: W, [sum, dif, shear, radius]: [W; 4]) -> [W; 3] {
    let (zero, one) = (W::zero(), W::all(1.0));
    let r = radius.max(W::all(1e-20));
    let (cos, sin) = (dif / r, shear / r);
    let lift = W::load(&b.lift);
    // The strength along the greater principal stress and along the lesser, square to it.
    let (p, m) = (&b.peak, &b.mean);
    let (mid_p, dif_p) = (W::load(&p[0]), W::load(&p[1]) * cos + W::load(&p[2]) * sin);
    let (mid_m, dif_m) = (W::load(&m[0]), W::load(&m[1]) * cos + W::load(&m[2]) * sin);
    let mean = [mid_m + dif_m, mid_m - dif_m];
    let peak = [(mid_p + dif_p).max(mean[0]), (mid_p - dif_p).max(mean[1])];
    let was = [
        W::load(&b.gone[0]),
        W::load(&b.gone[1]),
        W::load(&b.gone[2]),
    ];
    let mid = (was[0] + was[1]) * 0.5;
    let dev = (was[0] - was[1]) * 0.5 * cos + was[2] * sin;
    // Along the greater principal stress, then the lesser: how far it folds, or unfolds.
    let a = along(sum + radius, -(mid + dev), peak[0], mean[0], lift / c, soft);
    let b2 = along(sum - radius, dev - mid, peak[1], mean[1], lift / c, soft);
    // Giving way one way moves the stress across by ν: where both give, they share it.
    let both = W::pick(a.abs().min(b2.abs()).gt(zero), nu, zero);
    let k = one / (one - both * both);
    let (a, b2) = ((a - both * b2) * k, (b2 - both * a) * k);
    let (mid, dev) = ((a + b2) * 0.5, (a - b2) * 0.5);
    let by = [mid + dev * cos, mid - dev * cos, dev * sin * 2.0];
    let real = [by[0] * soft, by[1] * soft, by[2] * soft * 0.5];
    let now = [was[0] + real[0], was[1] + real[1], was[2] + real[2]];
    for i in 0..3 {
        now[i].store(&mut b.gone[i]);
    }
    let [.., area] = drawn(real);
    let shown = W::load(&b.shown);
    (shown + shown * area).store(&mut b.shown);
    // Next time, the most folded way through it gives first.
    let d = (now[0] - now[1]) * 0.5;
    let most = (d * d + now[2] * now[2]).sqrt() - (now[0] + now[1]) * 0.5;
    let least = [W::load(&b.least[0]), W::load(&b.least[1])];
    fold::stress(least[0], least[1], most.max(zero)).store(&mut b.ease);
    by
}

/// How far folds already `gone` this way give under the principal stress `s` (over the
/// stiffness): pushed, until they are packed; pulled, until they are straight.
#[inline(always)]
fn along<W: Wide>(s: W, gone: W, peak: W, mean: W, lift: W, soft: W) -> W {
    let zero = W::zero();
    let gone = gone.max(zero);
    let past = (s.abs() - fold::stress(peak, mean, gone) * lift).max(zero);
    let pulled = s.gt(zero);
    let room = W::pick(pulled, gone, W::all(fold::FULL) - gone).max(zero) / soft;
    let by = past.min(room);
    W::pick(pulled, by, -by)
}

/// The squared yield measure of a plane stress, from its sum, difference and shear.
#[inline(always)]
fn mises2<W: Wide>(sum: W, dif: W, shear: W) -> W {
    sum * sum * 0.25 + (dif * dif * 0.25 + shear * shear) * 3.0
}

/// Lanes whose squared stretches (11, 22, 12) are far outside what any triangle springs by
/// ([`SPRINGY`]).
#[inline(always)]
fn far<W: Wide>(c: [W; 3]) -> W {
    let (mid, dif) = ((c[0] + c[1]) * 0.5, (c[0] - c[1]) * 0.5);
    let r = (dif * dif + c[2] * c[2]).sqrt();
    (r + (mid - 1.4).abs()).gt(W::all(1.15))
}

#[inline(always)]
fn one<W: Wide>(
    b: &mut Block,
    materials: &[Material],
    x: &[Grid],
    v: &[DVec3],
    angle: &[f32],
    sharp: &[f32],
    at: &[[u32; L]],
    push: &mut [[f32; 4]],
    torque: &mut [[f32; L]],
    dt: f32,
    most: f32,
    damping: f32,
    tally: &mut Tally,
) {
    let (e1, e2) = (
        W::between(x, &b.v[0], &b.v[1]),
        W::between(x, &b.v[0], &b.v[2]),
    );
    let mut q = b.q.each_ref().map(|q| W::load(q));
    let edges = [e1.dot(e1), e2.dot(e2), e1.dot(e2)];
    let fold = [
        W::gather(angle, &b.edge[0]),
        W::gather(angle, &b.edge[1]),
        W::gather(angle, &b.edge[2]),
    ];
    let mut ce = squared(&q, e1, e2);
    // One torn through has no stiffness left, and nothing to flow for.
    let whole = W::load(&b.c).gt(W::zero());
    let who = W::bits(far(ce)) & W::bits(whole) & b.used as u32;
    if who != 0 {
        let out = |v: [W; 3]| {
            let mut to = [F8::ZERO; 3];
            (0..3).for_each(|i| v[i].store(&mut to[i]));
            to
        };
        let lanes = [e1, e2].map(|e| out([e.x, e.y, e.z]));
        let far = |i: usize| {
            let e = lanes.map(|e| DVec3::from(e.map(|c| c.0[i] as f64)));
            let [a, to1, to2] = b.v.map(|p| v[p[i] as usize]);
            (e, [to1, to2].map(|to| (to - a) * dt as f64))
        };
        let edges = std::array::from_fn(far);
        let [sharp, ..] = out([sharpest(b, sharp), W::zero(), W::zero()]);
        let far = flow::Far {
            who,
            edges,
            fold: out(fold),
            sharp,
            materials,
            dt,
            most,
        };
        tally.plastic += flow::far(b, &far);
        q = b.q.each_ref().map(|q| W::load(q));
        ce = squared(&q, e1, e2);
    }
    let h = b.h.each_ref().map(|h| W::load(h));
    let (soft, firm) = (W::load(&b.soft), W::load(&b.firm));
    let mut em = [
        (ce[0] - 1.0) * 0.5 * firm,
        (ce[1] - 1.0) * 0.5 * firm,
        ce[2] * firm,
    ];
    let k = curl(&q, &h, &fold);

    let (c, nu) = (W::load(&b.c), W::load(&b.nu));
    let g = c * (W::all(1.0) - nu) * 0.5;
    let most_pa = c * firm * SPRINGY;
    let (half, vol) = (W::load(&b.half), W::load(&b.vol));
    let zero = W::zero();
    let one = W::all(1.0);
    // Folding inside the triangle, where the mean stress is more than that takes.
    let (sum, dif) = (
        (em[0] + em[1]) * (nu + 1.0) * 0.5,
        (em[0] - em[1]) * (one - nu) * 0.5,
    );
    let shear = em[2] * (one - nu) * 0.5;
    let radius = (dif * dif + shear * shear).sqrt();
    let mut hid = [zero; 3];
    let folds = W::any(((sum.abs() + radius) * c).gt(W::load(&b.tucks.ease)));
    if folds {
        hid = tuck(&mut b.tucks, c, nu, soft, [sum, dif, shear, radius]);
        for c in 0..3 {
            em[c] = em[c] - hid[c];
        }
    }
    let (mut n, mut m, mut mean, mut me) = ([zero; 3], [zero; 3], [zero; 3], [zero; 3]);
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
        let yields = W::load(&d.yield_pa);
        let limit = yields.min(most_pa);
        let over = q2.gt(limit * limit);
        if W::any(over) {
            // Return to the surface: with t = Δp/σ the two parts shrink by 1 + a t and
            // 1 + b t, and σ(t)·(1 − slope·t) must equal the yield stress.
            let slope = W::pick(yields.gt(limit), zero, W::load(&d.slope));
            let (a, bb) = (c * (nu + 1.0) * 0.5, g * 3.0);
            let (pp, ss) = (sum * sum * 0.25, (dif * dif * 0.25 + s[2] * s[2]) * 3.0);
            let q0 = q2.sqrt().max(W::all(NOTHING));
            let mut t = (q0 - limit) / ((bb + slope) * q0);
            for _ in 0..3 {
                let (fa, fb) = (one / (a * t + one), one / (bb * t + one));
                let (u, v) = (pp * fa * fa, ss * fb * fb);
                let q = (u + v).sqrt().max(W::all(NOTHING));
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
            // What it takes from the motion is the mean of its pull before and after, times how
            // far it gives. At the stress after alone, heat was made of nothing whenever a stress
            // rose to the yield or turned along it: a 250th of all heat in a hard crash.
            let mean = |c: usize| (W::load(&d.last[c]) + s[c]) * 0.5;
            lost = lost + (mean(0) * dp[0] + mean(1) * dp[1] + mean(2) * dp[2]) * w;
        }
        (0..3).for_each(|c| s[c].store(&mut d.last[c]));
        held = held + (s[0] * el[0] + s[1] * el[1] + s[2] * el[2]) * (0.5 * w);
        for c in 0..3 {
            n[c] = n[c] + s[c] * w;
            m[c] = m[c] + s[c] * z * w;
            me[c] = me[c] + el[c] * w;
        }
    }
    // The mean strain is `soft` times what the depths were given, and so are its energies.
    let stretched = (n[0] * me[0] + n[1] * me[1] + n[2] * me[2]) * 0.5;
    let bent = held - stretched;
    let stretched = stretched * soft;
    tally.elastic += ((stretched + bent) * vol).sum() as f64;

    let push_by = W::load(&b.push);
    let s = push_forward(&q, n, push_by);
    let (drag, heat) = b.ring.damp(edges, s, damping);
    tally.damped += 0.5 * heat.sum() as f64;
    let s = [s[0] + drag[0], s[1] + drag[1], s[2] + drag[2]];
    let t = push_forward(&q, m, push_by);
    let f1 = -(e1.scale(s[0]) + e2.scale(s[2]));
    let f2 = -(e1.scale(s[2]) + e2.scale(s[1]));
    W::scatter_add(-(f1 + f2), push, &at[0]);
    W::scatter_add(f1, push, &at[1]);
    W::scatter_add(f2, push, &at[2]);
    let turn = [(t[0] + t[1] + t[2] + t[2]) * h[0], t[0] * h[1], t[1] * h[2]];
    (0..3).for_each(|c| torque[c] = turn[c].lanes());

    let mut was = Before {
        fold,
        curl: k,
        half,
        strain: [me[0] * soft, me[1] * soft, me[2] * soft * 0.5],
        stretched,
        bent,
    };
    if folds || W::any(flowed.gt(zero)) {
        let half_way = |c: usize| (W::load(&b.tucks.last[c]) + n[c]) * 0.5;
        let all = |c: usize| mean[c] * (soft - one) + hid[c] * soft;
        let common = half_way(0) * all(0) + half_way(1) * all(1) + half_way(2) * all(2);
        tally.plastic += ((lost + common) * vol).sum() as f64;
        // The depths' common strain moves into the rest shape.
        let by = drawn([
            (mean[0] + hid[0]) * soft,
            (mean[1] + hid[1]) * soft,
            (mean[2] + hid[2]) * soft * 0.5,
        ]);
        let (new, left) = redraw(by, &q, was.strain);
        (0..4).for_each(|c| new[c].store(&mut b.q[c]));
        was.strain = left;
        for depth in &mut b.depth {
            for c in 0..3 {
                (W::load(&depth.ep[c]) - mean[c]).store(&mut depth.ep[c]);
            }
        }
    }
    (0..3).for_each(|c| n[c].store(&mut b.tucks.last[c]));
    // How far each depth has flowed in all, the common part counted in full.
    let more = [
        mean[0] * (soft - one),
        mean[1] * (soft - one),
        mean[2] * (soft - one),
    ];
    let more = ((more[0] * more[0] + more[1] * more[1] + more[0] * more[1]) * 4.0
        + more[2] * more[2])
        .sqrt()
        * 0.577_350_26;
    if W::any(more.gt(zero)) {
        for d in &mut b.depth {
            (W::load(&d.sum) + more).store(&mut d.sum);
        }
    }
    let flowed = (flowed + more).lanes();
    if folds || b.tucks.rate != F8::ZERO {
        let mut by = F8::ZERO;
        ((hid[0].abs() + hid[1].abs()) * soft).store(&mut by);
        flow::hasten(b, materials, &by.0, dt);
    }
    if folds || flowed != [0.0; L] || b.rate != F8::ZERO {
        flow::harden(b, materials, &flowed, dt);
        let sharp = sharpest(b, sharp);
        let loose = (flow::settle(b, &was, sharp, most) * vol).sum() as f64;
        tally.plastic += loose;
        tally.elastic -= loose;
        let long = edges[0].max(edges[1]).gt(W::all(LONGEST * LONGEST));
        if W::any(long) {
            let held = ((stretched + bent) * vol).lanes();
            let held = flow::sever(b, W::bits(long) & b.used as u32, &held);
            tally.plastic += held - loose.min(held);
            tally.elastic -= held - loose.min(held);
        }
    }
}
