//! How a triangle's shape at rest follows its metal when that flows or folds, and what stiffness
//! the step can carry there.
//!
//! The stiffness a triangle gets is the metal's, or less where it was crushed too small. When it
//! falls, the strain stays and the triangle holds less; when it rises again the *stress* stays,
//! so it springs less far, and holds less again. Either way what it lets go is heat, and none
//! comes back from nowhere.

use super::{pull_back, Block, NOTHING, WEIGHT, ZETA};
use crate::material::{Material, SMOOTH, SPRINGY};
use crate::simd::{Plain, Wide, F8, L};
use glam::{DVec2, DVec3};

/// The stretch whose Green strain `d` (11, 22, 12) is, √(1 + 2d), and its determinant, less those
/// of no stretch: 11, 22, 12 and the determinant. However far a triangle flows in a step, its rest
/// shape goes just as far.
///
/// A step's flow may be a hundred-thousandth, and beside a 1 its last digits are lost, always more
/// to one side: over 25,000 steps that made a hundredth of all heat from nothing.
#[inline(always)]
pub(super) fn drawn<W: Wide>(d: [W; 3]) -> [W; 4] {
    let one = W::all(1.0);
    let least = W::all(0.05 - 1.0);
    let (a, b) = ((d[0] + d[0]).max(least), (d[1] + d[1]).max(least));
    let o = d[2] + d[2];
    // What √(1 + x) is more than 1.
    let root = |x: W| x / (one + (one + x).sqrt());
    let area = a + b + a * b;
    let det = root((area - o * o).max((one + area) * 0.02 - one));
    // The sum of its two ways less 2.
    let sum = root((a + b + det + det) * 0.25) * 2.0;
    let by = one / (sum + W::all(2.0));
    [(a + det - sum) * by, (b + det - sum) * by, o * by, det]
}

/// `q`·u⁻¹ and u⁻¹·e·u⁻¹ (11, 22, 12): the shape at rest, and the strain left, once a triangle
/// at rest is drawn by `u`, given as [`drawn`] has it.
#[inline(always)]
pub(super) fn redraw<W: Wide>(u: [W; 4], q: &[W; 4], e: [W; 3]) -> ([W; 4], [W; 3]) {
    let one = W::all(1.0);
    let by = one / (one + u[3]);
    let (a, d, o) = ((u[1] - u[3]) * by, (u[0] - u[3]) * by, -u[2] * by);
    let q = [
        q[0] + (q[0] * a + q[1] * o),
        q[1] + (q[0] * o + q[1] * d),
        q[2] + (q[2] * a + q[3] * o),
        q[3] + (q[2] * o + q[3] * d),
    ];
    let (a, d) = (a + one, d + one);
    let (x, y) = (
        [a * e[0] + o * e[2], a * e[2] + o * e[1]],
        [o * e[0] + d * e[2], o * e[2] + d * e[1]],
    );
    let e = [
        x[0] * a + x[1] * o,
        y[0] * o + y[1] * d,
        x[0] * o + x[1] * d,
    ];
    (q, e)
}

/// What a sheet strained by `e` (11, 22, 12) holds, over its stiffness.
#[inline(always)]
pub(super) fn holds<W: Wide>(nu: W, e: [W; 3]) -> W {
    let one = W::all(1.0);
    let (sum, dif) = (e[0] + e[1], e[0] - e[1]);
    ((nu + one) * sum * sum + (one - nu) * (dif * dif + e[2] * e[2] * 4.0)) * 0.25
}

/// Curvature (11, 22, 2·12) of the rest shape from its edges' fold angles.
#[inline(always)]
pub(super) fn curl<W: Wide>(q: &[W; 4], h: &[W; 3], fold: &[W; 3]) -> [W; 3] {
    let (a, b, c) = (fold[0] * h[0], fold[1] * h[1], fold[2] * h[2]);
    let k = pull_back(q, [a + b, a + c, a]);
    [k[0], k[1], k[2] + k[2]]
}

/// Squared frequency per unit of stiffness, with a third of its own metal at each corner: for
/// stretching, exact (the top eigenvalue of B·Bᵀ·D, B giving strains from motions and D stresses),
/// and bending's as a share of that.
#[inline(always)]
pub(super) fn ring<W: Wide>(b: &Block) -> (W, W) {
    let q = b.q.each_ref().map(|q| W::load(q));
    // ∇N₁, ∇N₂ are q's rows; ∇N₀ is minus their sum.
    let (ox, oy) = (q[0] + q[2], q[1] + q[3]);
    let xx = q[0] * q[0] + q[2] * q[2] + ox * ox;
    let yy = q[1] * q[1] + q[3] * q[3] + oy * oy;
    let xy = q[0] * q[1] + q[2] * q[3] + ox * oy;
    let (sum, nu) = (xx + yy, W::load(&b.nu));
    let det = xx * yy - xy * xy;
    let top = (sum
        + (sum * sum - det * (W::all(1.0) - nu * nu) * 4.0)
            .max(W::zero())
            .sqrt())
        * 0.5;
    let t = W::load(&b.half) + W::load(&b.half);
    (W::load(&b.light) * top * 3.0, t * t * top)
}

/// Altitudes and thickness of the shape at rest.
#[inline(always)]
pub(super) fn measure<W: Wide>(b: &mut Block) {
    let q = b.q.each_ref().map(|q| W::load(q));
    // The rest edges are the columns of q⁻¹; twice the area is 1/det.
    let det = (q[0] * q[3] - q[1] * q[2]).abs();
    let (r1x, r1y, r2x, r2y) = (q[3], q[2], q[1], q[0]);
    let one = W::all(1.0);
    // An edge is √(x² + y²)/det long, and its altitude 1/√(x² + y²), with the sign it was given.
    let (sx, sy) = (r1x + r2x, r1y + r2y);
    let h = [
        one / (sx * sx + sy * sy).sqrt(),
        one / (r2x * r2x + r2y * r2y).sqrt(),
        one / (r1x * r1x + r1y * r1y).sqrt(),
    ];
    for c in 0..3 {
        let was = W::load(&b.h[c]);
        W::pick(W::zero().gt(was), -h[c], h[c]).store(&mut b.h[c]);
    }
    // Squashed to a needle it is thicker than wide, and bends no more like a plate than one as
    // thick as it is wide.
    let wide = h[0].min(h[1]).min(h[2]) * 0.5;
    let half = W::load(&b.vol) * det * W::load(&b.tucks.shown);
    half.min(wide).store(&mut b.half);
}

/// The most stiffness a step can carry whose limit is `most` (1/s²), in bending and in stretching
/// (Pa); `sharp`: its sharpest crease (1/m²).
#[inline(always)]
pub(super) fn room<W: Wide>(b: &Block, sharp: W, most: f32) -> [W; 2] {
    let (stretch, bend) = ring::<W>(b);
    let t = W::load(&b.half) * 2.0;
    let bend = bend.max(t * t * sharp);
    let portion = W::load(&b.portion);
    let own = W::all(most) / stretch.max(W::all(1e-30));
    let room = own * portion;
    // Bending has what it needs up to half of the room, stretching the rest: next to a crushed
    // neighbour bending may be left with less than stretching. It moves other points too, so it
    // only counts on what the triangle brought.
    let most = W::load(&b.true_c);
    let c = most.min(own * portion.min(W::all(1.0)) * 0.5 / bend.max(W::all(1e-30)));
    [c, most.min(room - c * bend)]
}

#[inline(always)]
pub(super) fn keep<W: Wide>(b: &mut Block, c: W, stretch: W) {
    let one = W::all(1.0);
    // An empty lane has none of either.
    let firm = W::pick(c.gt(W::zero()), stretch / c.max(W::all(NOTHING)), one);
    c.store(&mut b.c);
    firm.store(&mut b.firm);
    (one / firm).store(&mut b.soft);
}

/// Give each lane, as it is, the stiffness the step can carry.
pub(super) fn fit(b: &mut Block, sharp: F8, most: f32) {
    measure::<Plain>(b);
    let [c, s] = room(b, Plain::load(&sharp), most);
    keep(b, c, s);
}

/// How lanes stood before their shape at rest changed.
pub(super) struct Before<W> {
    /// The folds at their edges, and their curvature and half thickness by the shape then.
    pub fold: [W; 3],
    pub curl: [W; 3],
    pub half: W,
    /// The mean strain left to spring (11, 22, 12), as the new shape has it; what each m³ holds
    /// by it, and by bending.
    pub strain: [W; 3],
    pub stretched: W,
    pub bent: W,
}

/// Lanes' shape at rest, `b.q`, is new: their altitudes, thickness and stiffness, and what each
/// m³ of them let go for it.
#[inline(always)]
pub(super) fn settle<W: Wide>(b: &mut Block, was: &Before<W>, sharp: W, most: f32) -> W {
    let one = W::all(1.0);
    measure::<W>(b);
    let c0 = W::load(&b.c).max(W::all(NOTHING));
    let s0 = c0 * W::load(&b.firm);
    let [c, s] = room(b, sharp, most);
    // Rising by less than it is worth it stays as it was.
    let rise = |new: W, old: W| W::pick(new.gt(old * 1.05), new, new.min(old));
    let (c, s) = (rise(c, c0), rise(s, s0));
    keep(b, c, s);
    let (more_c, more_s) = ((c / c0).max(one), (s / s0).max(one));
    let nu = W::load(&b.nu);
    let mut strain = was.strain;
    if W::any(more_s.gt(one)) {
        // The same stress strains it less: its shape at rest goes the rest of the way.
        let by = one - one / more_s;
        let q = b.q.each_ref().map(|q| W::load(q));
        let left = strain.map(|e| e * (one - by));
        let (q, left) = redraw(drawn(strain.map(|e| e * by)), &q, left);
        (0..4).for_each(|i| q[i].store(&mut b.q[i]));
        strain = left;
        measure::<W>(b);
    }
    // The same folds on the new shape are another curvature. The metal did not spring by the
    // difference: it has flowed.
    let q = b.q.each_ref().map(|q| W::load(q));
    let h = b.h.each_ref().map(|h| W::load(h));
    let now = curl(&q, &h, &was.fold);
    let (half, by) = (W::load(&b.half), one - one / more_c);
    for (d, zeta) in b.depth.iter_mut().zip(ZETA) {
        for i in 0..3 {
            let (old, ep) = (was.half * was.curl[i] * zeta, W::load(&d.ep[i]));
            let ep = ep + half * now[i] * zeta - old + (old - ep) * by;
            ep.store(&mut d.ep[i]);
        }
    }
    let kept = (c / c0).min(one / more_c);
    was.stretched - s * holds(nu, strain) + was.bent * (one - kept)
}

/// After metal folded: how fast, and how much stronger that makes it.
pub(super) fn hasten(b: &mut Block, materials: &[Material], by: &[f32; L], dt: f32) {
    let mix = (dt / SMOOTH).min(1.0);
    let t = &mut b.tucks;
    for i in 0..L {
        let rate = t.rate.0[i] + (by[i] / dt * t.pace.0[i] - t.rate.0[i]) * mix;
        t.rate.0[i] = if rate < 1e-3 { 0.0 } else { rate };
        t.lift.0[i] = materials[b.material[i] as usize].flow.rate_factor(rate);
    }
}

/// After metal flowed: its new yield stress.
pub(super) fn harden(b: &mut Block, materials: &[Material], flowed: &[f32; L], dt: f32) {
    for i in 0..L {
        if flowed[i] > 0.0 || b.rate.0[i] > 0.0 {
            harden_one(b, materials, i, flowed[i], dt);
        }
    }
}

fn harden_one(b: &mut Block, materials: &[Material], i: usize, flowed: f32, dt: f32) {
    let flow = &materials[b.material[i] as usize].flow;
    let mix = (dt / SMOOTH).min(1.0);
    b.rate.0[i] += (flowed / dt - b.rate.0[i]) * mix;
    if b.rate.0[i] < 1e-3 {
        b.rate.0[i] = 0.0;
    }
    let lift = flow.rate_factor(b.rate.0[i]);
    let film = b.film(materials, i);
    for depth in &mut b.depth {
        let (y, slope) = film.map_or_else(|| flow.at(depth.sum.0[i]), |y| (y, 0.0));
        depth.yield_pa.0[i] = y * lift;
        depth.slope.0[i] = slope * lift;
    }
}

/// Lanes (bits of `who`) that were drawn or squashed in one step much further than they spring.
pub(super) struct Far<'a> {
    pub who: u32,
    /// Their two edges now, and how far those moved.
    pub edges: [([DVec3; 2], [DVec3; 2]); L],
    pub fold: [F8; 3],
    pub sharp: F8,
    pub materials: &'a [Material],
    pub dt: f32,
    pub most: f32,
}

/// Something fast did that to small ones, and Green strain is no measure for it. By logarithmic
/// strain, let them flow until they spring no more than their strength; the step then goes on
/// from there. Returns the heat it makes (J).
#[cold]
pub(super) fn far(b: &mut Block, f: &Far) -> f64 {
    let all = |v: &[F8; 3]| v.each_ref().map(Plain::load);
    let (q, h) = (b.q.each_ref().map(Plain::load), all(&b.h));
    let (fold, half, was) = (all(&f.fold), b.half, b.clone());
    let bends = curl(&q, &h, &fold);
    let (mut strain, mut bent) = ([F8::ZERO; 3], F8::ZERO);
    let mine = || (0..L).filter(|i| f.who >> i & 1 == 1);
    for i in mine() {
        let one = Lane::of(b, i);
        let (e, flowed) = one.flow(b, i, &f.edges[i].0);
        (0..3).for_each(|c| strain[c].0[i] = e[c] as f32);
        b.depth.iter_mut().for_each(|d| d.sum.0[i] += flowed as f32);
        harden_one(b, f.materials, i, flowed as f32, f.dt);
        // Bending springs no further than its strength either.
        let c = b.c.0[i];
        for (d, (zeta, w)) in b.depth.iter().zip(ZETA.into_iter().zip(WEIGHT)) {
            let e: [f32; 3] =
                std::array::from_fn(|c| half.0[i] * zeta * bends[c].lanes()[i] - d.ep[c].0[i]);
            let e = holds_one(one.nu, [e[0] as f64, e[1] as f64, e[2] as f64 * 0.5]) as f32;
            let top = d.yield_pa.0[i].min(one.stiff as f32 * SPRINGY);
            bent.0[i] += w * (c * e).min(0.5 * top * top / c.max(NOTHING));
        }
    }
    let before = Before {
        fold,
        curl: bends,
        half: Plain::load(&half),
        strain: all(&strain),
        stretched: Plain::zero(),
        bent: Plain::load(&bent),
    };
    // The others stay as they are.
    let mut same = b.clone();
    let lost = settle(b, &before, Plain::load(&f.sharp), f.most).lanes();
    for (new, old) in settled(b).into_iter().zip(settled(&mut same)) {
        for i in (0..L).filter(|i| f.who >> i & 1 == 0) {
            new.0[i] = old.0[i];
        }
    }
    let mut heat = 0.0;
    for i in mine() {
        let (done, pull) = work(&was, b, f, i);
        heat += (lost[i] as f64 + done) * b.vol.0[i] as f64;
        (0..3).for_each(|c| b.tucks.last[c].0[i] = pull[c] as f32);
    }
    heat
}

/// What moving lane `i` did to each m³ of it, and what that held by stretching before. A step's
/// work is by the pull before it over half the way and the pull after it over the other half,
/// and both pull along the edges as those are then: far apart, if they went far. Also the pull
/// after it.
fn work(was: &Block, now: &Block, f: &Far, i: usize) -> (f64, [f64; 3]) {
    let at = |v: &[F8; 3]| v.each_ref().map(|v| v.0[i] as f64);
    let dot = |s: [f64; 3], e: [f64; 3]| s[0] * e[0] + s[1] * e[1] + 2.0 * s[2] * e[2];
    let (new, moved) = &f.edges[i];
    let old = [new[0] - moved[0], new[1] - moved[1]];
    // What the edges `at` make of the way they moved, at rest `q`.
    let way = |q: &[f64; 4], at: &[DVec3; 2]| {
        let ([a, b], [c, d]) = (across(q, at), across(q, moved));
        [a.dot(c), b.dot(d), 0.5 * (a.dot(d) + b.dot(c))]
    };
    let shape = |b: &Block| b.q.each_ref().map(|q| q.0[i] as f64);
    let before = at(&was.tucks.last);
    let held = 0.5 * dot(before, Lane::of(was, i).strain(before));
    let [a, b] = across(&shape(now), new);
    let after = [
        0.5 * (a.dot(a) - 1.0),
        0.5 * (b.dot(b) - 1.0),
        0.5 * a.dot(b),
    ];
    let after = Lane::of(now, i).pull(after);
    let first = dot(before, way(&shape(was), &old));
    let second = dot(after, way(&shape(now), new));
    (held + 0.5 * (first + second), after)
}

/// What the shape at rest with the inverse `q` has become with the edges `e`: where its two axes
/// went.
fn across(q: &[f64; 4], e: &[DVec3; 2]) -> [DVec3; 2] {
    [0, 1].map(|c| e[0] * q[c] + e[1] * q[c + 2])
}

/// Lanes (bits of `who`) are torn through. Returns what they held (J).
#[cold]
pub(super) fn sever(b: &mut Block, who: u32, held: &[f32; L]) -> f64 {
    let mut sum = 0.0;
    for i in (0..L).filter(|i| who >> i & 1 == 1) {
        (b.true_c.0[i], b.c.0[i]) = (0.0, 0.0);
        (b.firm.0[i], b.soft.0[i]) = (1.0, 1.0);
        (0..3).for_each(|c| b.tucks.last[c].0[i] = 0.0);
        sum += held[i] as f64;
    }
    sum
}

/// What [`settle`] changes.
fn settled(b: &mut Block) -> Vec<&mut F8> {
    let Block {
        q,
        h,
        half,
        c,
        soft,
        firm,
        depth,
        ..
    } = b;
    let depths = depth.iter_mut().flat_map(|d| &mut d.ep);
    q.iter_mut()
        .chain(h)
        .chain([half, c, soft, firm])
        .chain(depths)
        .collect()
}

/// One triangle's stretching, in full.
struct Lane {
    nu: f64,
    /// Its stiffness, and the most stress it takes (Pa).
    stiff: f64,
    limit: f64,
}

fn holds_one(nu: f64, e: [f64; 3]) -> f64 {
    let (sum, dif) = (e[0] + e[1], e[0] - e[1]);
    0.25 * ((1.0 + nu) * sum * sum + (1.0 - nu) * (dif * dif + 4.0 * e[2] * e[2]))
}

impl Lane {
    fn of(b: &Block, i: usize) -> Lane {
        let stiff = (b.c.0[i] * b.firm.0[i]) as f64;
        let depths = b.depth.iter().zip(WEIGHT);
        let yields: f64 = depths.map(|(d, w)| (d.yield_pa.0[i] * w) as f64).sum();
        Lane {
            nu: b.nu.0[i] as f64,
            stiff,
            limit: yields.min(stiff * SPRINGY as f64),
        }
    }
    /// Stress (11, 22, 12) for strain, and strain for stress.
    fn pull(&self, e: [f64; 3]) -> [f64; 3] {
        let (k, nu) = (self.stiff, self.nu);
        [
            k * (e[0] + nu * e[1]),
            k * (e[1] + nu * e[0]),
            k * (1.0 - nu) * e[2],
        ]
    }
    fn strain(&self, s: [f64; 3]) -> [f64; 3] {
        let (k, nu) = (self.stiff * (1.0 - self.nu * self.nu), self.nu);
        [
            (s[0] - nu * s[1]) / k,
            (s[1] - nu * s[0]) / k,
            s[2] * (1.0 + nu) / k,
        ]
    }

    /// Let lane `i` of `b`, whose edges now are this long, flow: its new shape at rest. Returns
    /// the strain it then springs by, and how far it flowed.
    fn flow(&self, b: &mut Block, i: usize, edges: &[DVec3; 2]) -> ([f64; 3], f64) {
        let q = b.q.each_ref().map(|q| q.0[i] as f64);
        let [a, b2] = across(&q, edges);
        let now = [a.dot(a), b2.dot(b2), a.dot(b2)];
        // The squared stretches along its two axes, and where those are.
        let (mean, dif) = (0.5 * (now[0] + now[1]), 0.5 * (now[0] - now[1]));
        let r = dif.hypot(now[2]);
        let turn = 0.5 * now[2].atan2(dif);
        let axes = [DVec2::from_angle(turn), DVec2::from_angle(turn).perp()];
        let squared = [mean + r, (mean - r).max(1e-6 * mean)];
        let long = squared.map(|s| 0.5 * s.max(1e-12).ln());
        // Back to its strength: both parts of the stress shrink as metal's flow has it.
        let s = self.pull([long[0], long[1], 0.0]);
        let (sum, dif) = (s[0] + s[1], s[0] - s[1]);
        let after = |t: f64| {
            let (a, b) = (
                sum / (1.0 + 0.5 * (1.0 + self.nu) * t),
                dif / (1.0 + 1.5 * (1.0 - self.nu) * t),
            );
            (
                [0.5 * (a + b), 0.5 * (a - b)],
                (0.25 * a * a + 0.75 * b * b).sqrt(),
            )
        };
        let (mut lo, mut hi) = (0.0, 1.0);
        if after(0.0).1 > self.limit {
            while after(hi).1 > self.limit {
                hi *= 2.0;
            }
            for _ in 0..50 {
                let mid = 0.5 * (lo + hi);
                if after(mid).1 > self.limit {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
        } else {
            hi = 0.0;
        }
        let s = after(hi).0;
        let [e1, e2, _] = self.strain([s[0], s[1], 0.0]);
        let e = [e1, e2];
        let gone = [long[0] - e[0], long[1] - e[1]];
        // Things along the two axes, back in the triangle's own.
        let out = |v: [f64; 2]| {
            let [a, b] = axes;
            [
                v[0] * a.x * a.x + v[1] * b.x * b.x,
                v[0] * a.y * a.y + v[1] * b.y * b.y,
                v[0] * a.x * a.y + v[1] * b.x * b.y,
            ]
        };
        let by = out(gone.map(|g| (-g).exp()));
        let new = [
            q[0] * by[0] + q[1] * by[2],
            q[0] * by[2] + q[1] * by[1],
            q[2] * by[0] + q[3] * by[2],
            q[2] * by[2] + q[3] * by[1],
        ];
        (0..4).for_each(|c| b.q[c].0[i] = new[c] as f32);
        let left = out(e.map(|e| 0.5 * ((2.0 * e).exp() - 1.0)));
        let far = (gone[0] * gone[0] + gone[1] * gone[1] + gone[0] * gone[1]) * 4.0 / 3.0;
        (left, far.sqrt())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{squared, Seed};
    use super::*;
    use crate::simd::V3;

    /// A step may carry more of a triangle's stiffness once it is drawn larger. Its stress stays,
    /// so it springs less far and holds less, and what is booked as heat is just that. It was
    /// booked as if it sprang as far as before: a door pushed in lost 1.2 % of the work done on it.
    #[test]
    fn what_a_triangle_lets_go_as_it_stiffens_is_booked() {
        let steel = [Material::mild()];
        let seed = Seed {
            v: [0, 1, 2],
            edge: [0; 3],
            back: [false; 3],
            thick: 1e-3,
            law: crate::fold::Ways::NEVER,
            width: 0.1,
            material: 0,
        };
        let x = [[0.0; 3], [0.1, 0.0, 0.0], [0.03, 0.09, 0.0]];
        let mut b = Block::new(&[seed], &x, &steel);
        let load = |b: &Block| b.q.each_ref().map(Plain::load);
        let stiff = |b: &Block| b.c.0[0] * b.firm.0[0];
        // At first a step can carry a hundredth of it, then `more` of that.
        let whole = ring::<Plain>(&b).0.lanes()[0] * b.true_c.0[0];
        for more in [1.0f32, 1.03, 1.3, 3.0] {
            fit(&mut b, F8::ZERO, 0.01 * whole);
            let e = [0.003f32, -0.001, 0.0012].map(Plain::all);
            let (q, s0) = (load(&b), stiff(&b));
            // Its edges as they are, strained so from the shape at rest.
            let mut u = drawn(e);
            u[..2].iter_mut().for_each(|u| *u = *u + Plain::all(1.0));
            let det = q[0] * q[3] - q[1] * q[2];
            let rest = [[q[3], -q[1]], [-q[2], q[0]]].map(|r| r.map(|v| v / det));
            let edge = |c: usize| V3 {
                x: u[0] * rest[0][c] + u[2] * rest[1][c],
                y: u[2] * rest[0][c] + u[1] * rest[1][c],
                z: Plain::zero(),
            };
            let (e1, e2) = (edge(0), edge(1));
            let holds_now = |b: &Block| {
                let c = squared(&load(b), e1, e2);
                let half = Plain::all(0.5);
                let e = [
                    (c[0] - Plain::all(1.0)) * half,
                    (c[1] - Plain::all(1.0)) * half,
                    c[2] * half,
                ];
                holds(Plain::load(&b.nu), e).lanes()[0] * stiff(b)
            };
            let held = holds_now(&b);
            let was = Before {
                fold: [Plain::zero(); 3],
                curl: [Plain::zero(); 3],
                half: Plain::load(&b.half),
                strain: e,
                stretched: holds(Plain::load(&b.nu), e) * Plain::all(s0),
                bent: Plain::zero(),
            };
            let heat = settle(&mut b, &was, Plain::zero(), 0.01 * whole * more).lanes()[0];
            let let_go = held - holds_now(&b);
            println!("{more}: held {held:.0}, let go {let_go:.0}, booked {heat:.0} J/m³");
            assert!(
                (heat - let_go).abs() < 2e-3 * held,
                "{more}: {heat} for {let_go}"
            );
            // The same stress, `rose` times as stiff: 1/`rose` of it is left.
            let rose = stiff(&b) / s0;
            let left = (held - let_go) / held;
            assert!(
                (left * rose - 1.0).abs() < 0.02,
                "{more}: {left} of it left"
            );
        }
    }
}
