//! How far a sheet has been drawn, and how far it may be.
//!
//! A triangle too small for the step is softened until the step can carry it, and one far too small
//! is then weaker than its metal ([`crate::sheet`]). In a sheet that is drawn it gives way like a
//! hole, while what is round it hardly gives at all. Its metal would have borne its share, and as
//! it hardens the sheet would have been drawn evenly. So what such a triangle is drawn says nothing
//! of its metal, and how far the sheet round it is, with it, is what counts.

use crate::material::Material;
use crate::sheet::Block;
use crate::sim::Sim;
use crate::simd::{F8, L};
use glam::{DMat2, DQuat, DVec2, DVec3};
use std::collections::BTreeSet;

/// What a neck is drawn out by before it parts, as a share of the gauge.
pub(super) const NECK: f64 = 0.54;

/// What tells when eight triangles tear.
#[derive(Clone, Copy, Debug)]
pub(super) struct Limit {
    /// The inverse of their shape at rest as they were made, and half their gauge then (m).
    pub first: [F8; 4],
    pub half: F8,
    /// How far they may be drawn before they neck, kept from narrowing, and what the neck adds.
    pub most: F8,
    neck: F8,
    /// None can be drawn so far while it is thicker than this (half, m).
    pub thin: F8,
}

impl Limit {
    pub fn new(b: &Block, necks: impl Fn(usize) -> Option<f64>) -> Limit {
        let mut l = Limit {
            first: b.at_rest(),
            half: b.half,
            most: F8::all(f32::MAX),
            neck: F8::ZERO,
            thin: F8::ZERO,
        };
        for i in (0..L).filter(|i| b.used >> i & 1 == 1) {
            let Some(n) = necks(i) else { continue };
            // As long as the square that it is half of.
            let long = (2.0 * l.area(b, i)).sqrt();
            l.neck.0[i] = (NECK * 2.0 * l.half.0[i] as f64 / long) as f32;
            l.most.0[i] = n as f32;
            l.thin.0[i] = l.half.0[i] * (-l.most.0[i]).exp();
        }
        l
    }
    /// The area lane `i` was made with (m²).
    fn area(&self, b: &Block, i: usize) -> f64 {
        0.5 * (b.vol.0[i] / self.half.0[i]) as f64
    }
    /// Whether lane `i` of `b` by itself is drawn too far.
    pub fn is_past(&self, b: &Block, i: usize) -> bool {
        necks_by(b.drawn(i, &self.first), self.neck.0[i] as f64)[0] > self.most.0[i] as f64
    }
}

/// How far metal has been drawn before it necked, for what makes it neck, and what one neck takes
/// of that: of its true strains the way it is drawn the most and across, and what a neck adds.
fn necks_by([most, across]: [f64; 2], neck: f64) -> [f64; 2] {
    // The more it narrows the less a neck thins it.
    let neck = neck * (1.0 + across.min(0.0) / most.max(1e-9)).max(0.0);
    [most - (0.5 * across).max(-across) - neck, neck]
}

impl Sim {
    /// How far triangle `l` of the metal has been drawn before it necked, and what one neck takes.
    pub(super) fn drawn(&self, l: u32) -> [f64; 2] {
        let (b, i) = (&self.blocks[l as usize / L], l as usize % L);
        let limit = &self.tears.limits[l as usize / L];
        let steel = self.tris[self.metal[l as usize] as usize].material;
        if b.bears_all(i, &self.materials[steel as usize].flow) {
            return necks_by(b.drawn(i, &limit.first), limit.neck.0[i] as f64);
        }
        let all = self.corners(l).map(|k| self.fan(k).collect::<Vec<_>>());
        let (round, area) = self.drawn_round(all.into_iter().flatten().collect());
        necks_by(round, NECK * 2.0 * limit.half.0[i] as f64 / area.sqrt())
    }
    /// How far a piece of sheet is drawn as a whole, the way it is the most and across (true
    /// strain), and its area as it was made (m²). The mean of what its triangles are turned into:
    /// that is told by its outline, whatever moved inside. It is laid flat for that.
    fn drawn_round(&self, all: BTreeSet<u32>) -> ([f64; 2], f64) {
        // Panes are not drawn.
        let metal = |l: &u32| self.tears.limits[*l as usize / L].thin.0[*l as usize % L] > 0.0;
        let edges = |l: u32| {
            [
                self.sides(l, |k| self.tears.made[k as usize]),
                self.sides(l, |k| self.x[k as usize]),
            ]
        };
        let all: Vec<_> = all.into_iter().filter(metal).map(edges).collect();
        let area = |e: &[DVec3; 2]| 0.5 * e[0].cross(e[1]).length();
        let whole: f64 = all.iter().map(|[was, _]| area(was)).sum();
        // The plane that it lay in and that it lies in now, by what was there.
        let flat = [0, 1].map(|k| {
            let up = |e: &[[DVec3; 2]; 2]| area(&e[0]) * e[k][0].cross(e[k][1]).normalize_or_zero();
            all.iter().map(up).sum::<DVec3>().normalize_or(DVec3::Z)
        });
        let mean = all.iter().fold(DMat2::ZERO, |sum, e| {
            let [was, now] = [0, 1].map(|k| laid(&e[k], flat[k]));
            sum + now * was.inverse() * (area(&e[0]) / whole)
        });
        // Its squared stretches.
        let c = mean.transpose() * mean;
        let (mid, dif) = (
            0.5 * (c.x_axis.x + c.y_axis.y),
            0.5 * (c.x_axis.x - c.y_axis.y),
        );
        let most = mid + dif.hypot(c.y_axis.x);
        let both = [most, c.determinant() / most];
        (both.map(|v| 0.5 * v.max(1e-300).ln()), whole)
    }
    /// It has necked, and does not again before it is drawn as much further as that takes.
    pub(super) fn necked(&mut self, l: u32) {
        let (n, i) = (l as usize / L, l as usize % L);
        if self.tears.limits[n].thin.0[i] > 0.0 {
            let [now, neck] = self.drawn(l).map(|v| v as f32);
            let limit = &mut self.tears.limits[n];
            limit.most.0[i] = limit.most.0[i].max(now) + neck;
            limit.thin.0[i] = limit.half.0[i] * (-limit.most.0[i]).exp();
        }
    }
}

/// The edges of a triangle turned into the plane across `up`, the shortest way.
fn laid(e: &[DVec3; 2], up: DVec3) -> DMat2 {
    let (x, y) = up.any_orthonormal_pair();
    let turn = DQuat::from_rotation_arc(e[0].cross(e[1]).normalize_or(up), up);
    let to = |e: DVec3| DVec2::new((turn * e).dot(x), (turn * e).dot(y));
    DMat2::from_cols(to(e[0]), to(e[1]))
}

/// The limits of all the metal.
pub(super) fn all(
    blocks: &[Block],
    materials: &[Material],
    of: impl Fn(usize) -> u16,
) -> Vec<Limit> {
    let one = |(n, b)| Limit::new(b, |i| materials[of(n * L + i) as usize].necks);
    (0..).zip(blocks).map(one).collect()
}
