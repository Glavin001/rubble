//! Folds too small for the mesh to show.
//!
//! Thin metal pressed in its plane carries its full load only until it buckles; then it folds,
//! at a few per cent of its yield stress, until the folds pack solid. A mesh whose cells are
//! longer than a fold cannot do that and would be far too strong. So a cell may also shorten by
//! folding inside itself, at the work real folds take:
//!
//! - **How hard.** Abramowicz and Jones: a wall of width c and gauge t between two corners
//!   folds at a mean stress M = σ₀·3.265 (t/c)^⅔, with folds of half-length H = 0.99 c^⅔ t^⅓.
//!   A third of the work is in hinge lines right across the wall and goes as 1/H. Two thirds are
//!   where the corners roll, within H of them, and go as √H (Wierzbicki and Abramowicz's three
//!   terms, equal at the best H). A cell of length h has room only for folds of half-length βH,
//!   β = h/2H, so its folds take M/3β, and near a corner (⅔)√β M·(c/2)/βH more. Hidden folds get
//!   dearer as cells shrink, and a fine mesh folds by itself.
//! - **Which wall.** c/2 is how far the wall reaches from its corners. So a flange with one free
//!   edge counts as half a wall, and a sheet without corners has only its hinge lines.
//! - **How it falls.** Three hinge lines folding a strip push back as 1/sin α of the fold's
//!   angle: as 1/√(f(2 − f)) once a share f of the length is gone.
//! - **Where it starts.** At the load a buckled plate still carries: Winter's effective width,
//!   strips along the corners at yield while the middle gives way.
//! - **Where it ends.** At f = 0.73 the folds are packed and the metal is solid again.
//!
//! Folded metal pulled straight unfolds at the same work.

use crate::material::Material;
use crate::model::Tri;
use crate::simd::Wide;
use glam::{DVec2, DVec3};
use std::collections::BTreeMap;

/// The share of its length a fold gives up before it is packed solid (Abramowicz 1983).
pub const PACKED: f64 = 0.73;

/// The stresses of one wall's hidden folds (Pa); infinite where the material never yields.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Law {
    /// Where folding starts.
    pub peak: f64,
    /// The mean until the folds are packed.
    pub mean: f64,
}

/// Half the length of a fold in a wall `c` wide and `t` thick (m).
pub fn half(c: f64, t: f64) -> f64 {
    0.99 * c.powf(2.0 / 3.0) * t.cbrt()
}

impl Law {
    /// Never folds.
    pub const NEVER: Law = Law {
        peak: f64::MAX,
        mean: f64::MAX,
    };

    /// The law of a cell `h` long in a wall `t` thick that is `c` wide between corners, for metal
    /// at the distances `near` from them.
    pub fn new(m: &Material, t: f64, c: f64, h: f64, near: &[f64]) -> Law {
        let y = m.flow.at(0.0).0 as f64;
        if y >= f32::MAX as f64 {
            return Law::NEVER;
        }
        let w = Works::new(m, t, c, h);
        let within =
            |reach: f64| near.iter().filter(|&&d| d < reach).count() as f64 / near.len() as f64;
        let mean = w.hinge + w.corner * within(w.rolling);
        let peak = y * within(w.strip);
        // Where buckling does not come before yield the wall squashes: no hidden fold is easier.
        Law {
            peak: peak.max(mean),
            mean,
        }
    }

    /// The law of a wall `c` wide and `t` thick pressed across, from one corner to the other. It
    /// is a strut then: it bows out at a strut's load and folds in one roof as wide as itself,
    /// and no corner has to roll.
    pub fn across(m: &Material, t: f64, c: f64) -> Law {
        let y = m.flow.at(0.0).0 as f64;
        let mean = ROOF * m.folding() * t / c;
        let plate = std::f64::consts::PI.powi(2) * m.e / (12.0 * (1.0 - m.nu * m.nu));
        let bow = HELD * plate * (t / c).powi(2);
        Law {
            peak: bow.min(y).max(mean),
            mean,
        }
    }
}

/// What the folds of a cell cost (Pa), and how near a corner that is so (m).
struct Works {
    hinge: f64,
    corner: f64,
    rolling: f64,
    /// The strip along a corner that is at yield when the rest of the wall has buckled.
    strip: f64,
}
impl Works {
    fn new(m: &Material, t: f64, c: f64, h: f64) -> Works {
        let half = half(c, t);
        let beta = (0.5 * h / half).min(1.0);
        let best = m.folding() * 3.265 * (t / c).powf(2.0 / 3.0);
        let rolling = (beta * half).min(0.5 * c);
        Works {
            hinge: best / (3.0 * beta),
            corner: best * 2.0 / 3.0 * beta.sqrt() * 0.5 * c / rolling,
            rolling,
            strip: 0.5 * c * effective(m, t, c),
        }
    }
}

/// The stresses of a triangle's hidden folds whichever way it is pressed (Pa): the mean of all
/// ways, and how much more it is along its first edge and half way from there to its second side
/// (the parts that go with the cosine and the sine of twice the angle).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ways {
    pub peak: [f64; 3],
    pub mean: [f64; 3],
}
impl Ways {
    /// Never folds.
    pub const NEVER: Ways = Ways {
        peak: [f64::MAX, 0.0, 0.0],
        mean: [f64::MAX, 0.0, 0.0],
    };

    /// As [`Law::new`], for metal at distances `near` from corners that run the way each says
    /// (in the triangle's own axes; nothing without a corner).
    ///
    /// Pressed along its corners a wall is held up by them; pressed across it is
    /// [`Law::across`]'s.
    pub fn new(m: &Material, t: f64, c: f64, h: f64, near: &[(f64, DVec2)]) -> Ways {
        let y = m.flow.at(0.0).0 as f64;
        if y >= f32::MAX as f64 {
            return Ways::NEVER;
        }
        let w = Works::new(m, t, c, h);
        let Law {
            peak: bow,
            mean: roof,
        } = Law::across(m, t, h.min(c));
        let (mut peak, mut mean) = ([0.0; 3], [roof, 0.0, 0.0]);
        for &(d, way) in near {
            let to = way.normalize_or_zero();
            let part = [
                0.5 * to.length_squared(),
                0.5 * (to.x * to.x - to.y * to.y),
                to.x * to.y,
            ];
            let corner = if d < w.rolling { w.corner } else { 0.0 };
            let strip = if d < w.strip { y } else { 0.0 };
            let n = near.len() as f64;
            for k in 0..3 {
                mean[k] += part[k] * (w.hinge - roof + corner) / n;
                peak[k] += part[k] * (strip + if k == 0 { bow } else { -bow }) / n;
            }
        }
        Ways { peak, mean }
    }
    /// Pressed this way (in the triangle's own axes): where it starts, and its mean.
    pub fn along(&self, way: DVec2) -> Law {
        let n = way.normalize();
        let (cos, sin) = (n.x * n.x - n.y * n.y, 2.0 * n.x * n.y);
        let at = |v: [f64; 3]| v[0] + v[1] * cos + v[2] * sin;
        let mean = at(self.mean);
        Law {
            peak: at(self.peak).max(mean),
            mean,
        }
    }
    /// The easiest way through it: where it starts, and its mean.
    pub fn least(&self) -> Law {
        let low = |v: [f64; 3]| v[0] - v[1].hypot(v[2]);
        let mean = low(self.mean);
        Law {
            peak: low(self.peak).max(mean),
            mean,
        }
    }
}

/// Hinge lines right across a strip that folds in one roof as long as itself: a mean stress of
/// this times σ₀t over the length. It is Abramowicz and Jones's hinge term, 3.265 · 0.99 · 2 / 3.
/// (Four hinges' angles of acos(1 − PACKED) at (2/√3)·σ₀t²/4 over PACKED of the length: 2.05.)
const ROOF: f64 = 2.155;
/// A strut held at its ends by two others as stiff that bend with it, as in a square frame:
/// (u/π)² with tan(u/2) = −u/2.
const HELD: f64 = 1.668;

/// The share of a buckled wall that still carries load when its edges yield (Winter; AISI S100,
/// EN 1993-1-5).
fn effective(m: &Material, t: f64, c: f64) -> f64 {
    let buckle = std::f64::consts::PI.powi(2) * m.e / (3.0 * (1.0 - m.nu * m.nu)) * (t / c).powi(2);
    let slender = (m.flow.at(0.0).0 as f64 / buckle).sqrt();
    if slender <= 0.673 {
        // Right to the middle, and a hair over.
        1.001
    } else {
        (1.0 - 0.22 / slender) / slender
    }
}

/// ∫₀^PACKED of (f(2 − f))^−½ is acos(1 − PACKED): the curve's mean over the stroke is 1.
const SHAPE: f32 = 0.562_66;

/// The share of the length gone, from the (logarithmic) shortening `s` ≥ 0. Within 1 %.
#[inline(always)]
pub(crate) fn share<W: Wide>(s: W) -> W {
    let s2 = s * s * (1.0 / 12.0);
    s / (s2 + s * 0.5 + 1.0)
}

/// The stress of [`Law::across`] over the wall's own section, once a share `f` of its width is
/// gone.
pub(crate) fn roof(l: &Law, f: f64) -> f64 {
    let f = f.max(1e-9);
    l.peak.min(l.mean * SHAPE as f64 / (f * (2.0 - f)).sqrt())
}

/// The stress a wall folds at once it has shortened by `s` ≥ 0 (logarithmic). The formulas are
/// forces over the wall's own section; the folded metal stands in 1 − f of its length, so its
/// section is 1/(1 − f) times that and its stress 1 − f of it.
#[inline(always)]
pub(crate) fn stress<W: Wide>(peak: W, mean: W, s: W) -> W {
    let f = share(s);
    peak.min(mean * SHAPE / (f * (-f + 2.0)).max(W::all(1e-9)).sqrt()) * (-f + 1.0)
}

/// The stress of a member's wall that has shortened by `gone` in folds (logarithmic), when the
/// fold at work has closed by `at`. Once that one is packed the next begin, one after another,
/// and what counts is their mean.
#[inline(always)]
pub(crate) fn in_turn<W: Wide>(peak: W, mean: W, gone: W, at: W) -> W {
    let f = share(at);
    let one = mean * SHAPE / (f * (-f + 2.0)).max(W::all(1e-9)).sqrt();
    let now = W::pick(at.gt(W::all(FULL)), mean, one);
    peak.min(now) * (-share(gone) + 1.0)
}

/// Strain rate in the folds of a wall c wide crushed at v: 0.33 v/c (Abramowicz and Jones 1984).
pub(crate) const RATE: f64 = 0.33;

/// Shortening (logarithmic) at which the folds are packed.
pub(crate) const FULL: f32 = 1.309_333;

/// Where two sheets meet at more than this they hold each other straight: a corner.
const CORNER: f64 = 20.0;
/// How wide a sheet without corners counts as (m).
const OPEN: f64 = 1e3;
/// Points a side at which a triangle's distance from the corners is looked up.
const LOOK: usize = 6;

/// Each triangle's place in its wall: the wall's width between corners and the triangle's law.
pub fn laws(tris: &[Tri], x: &[DVec3], materials: &[Material]) -> Vec<(f64, Ways)> {
    let normal = |t: &Tri| {
        let [a, b, c] = t.v.map(|i| x[i as usize]);
        (b - a).cross(c - a)
    };
    let mut on: BTreeMap<[u32; 2], Vec<usize>> = BTreeMap::new();
    for (k, t) in tris.iter().enumerate() {
        for c in 0..3 {
            let (a, b) = (t.v[c], t.v[(c + 1) % 3]);
            on.entry([a.min(b), a.max(b)]).or_default().push(k);
        }
    }
    // Triangles joined across smooth edges make a wall; the other shared edges are its corners.
    let mut next = vec![Vec::new(); tris.len()];
    let mut corners = vec![Vec::new(); tris.len()];
    for (e, who) in on.iter().filter(|(_, w)| w.len() > 1) {
        let (a, b) = (
            normal(&tris[who[0]]).normalize(),
            normal(&tris[who[1]]).normalize(),
        );
        if who.len() == 2 && a.dot(b).abs() > CORNER.to_radians().cos() {
            next[who[0]].push(who[1]);
            next[who[1]].push(who[0]);
        } else {
            who.iter()
                .for_each(|&t| corners[t].push(e.map(|i| x[i as usize])));
        }
    }
    let mut out = vec![(OPEN, Ways::NEVER); tris.len()];
    let mut seen = vec![false; tris.len()];
    for k in 0..tris.len() {
        if std::mem::replace(&mut seen[k], true) {
            continue;
        }
        let mut wall = vec![k];
        let mut at = 0;
        while at < wall.len() {
            for &n in &next[wall[at]] {
                if !std::mem::replace(&mut seen[n], true) {
                    wall.push(n);
                }
            }
            at += 1;
        }
        let edges: Vec<[DVec3; 2]> = wall
            .iter()
            .flat_map(|&t| corners[t].iter().copied())
            .collect();
        let near = |p: DVec3| {
            edges
                .iter()
                .map(|&[a, b]| from_edge(p, a, b))
                .fold(0.5 * OPEN, f64::min)
        };
        let spots = |t: usize| {
            let [a, b, c] = tris[t].v.map(|i| x[i as usize]);
            (0..LOOK).flat_map(move |i| {
                (0..LOOK - i).map(move |j| {
                    let (u, v) = (
                        (i as f64 + 1.0 / 3.0) / LOOK as f64,
                        (j as f64 + 1.0 / 3.0) / LOOK as f64,
                    );
                    a + (b - a) * u + (c - a) * v
                })
            })
        };
        // The farthest any of it is from a corner: at a point, or half way along an edge.
        let far = wall
            .iter()
            .flat_map(|&t| {
                let p = tris[t].v.map(|i| x[i as usize]);
                [
                    p[0],
                    p[1],
                    p[2],
                    (p[0] + p[1]) * 0.5,
                    (p[1] + p[2]) * 0.5,
                    (p[2] + p[0]) * 0.5,
                ]
            })
            .map(near)
            .fold(0.0, f64::max);
        for &t in &wall {
            let [a, b, c] = tris[t].v.map(|i| x[i as usize]);
            let e1 = (b - a).normalize();
            let e2 = (c - a).reject_from_normalized(e1).normalize();
            let spots: Vec<(f64, DVec2)> = spots(t)
                .map(|p| {
                    let first = (0.5 * OPEN, DVec3::ZERO);
                    let (d, way) = edges.iter().fold(first, |best, &[a, b]| {
                        let d = from_edge(p, a, b);
                        if d < best.0 {
                            (d, b - a)
                        } else {
                            best
                        }
                    });
                    (d, DVec2::new(way.dot(e1), way.dot(e2)))
                })
                .collect();
            let cell = normal(&tris[t]).length().sqrt();
            let m = &materials[tris[t].material as usize];
            out[t] = (
                2.0 * far,
                Ways::new(m, tris[t].thick, 2.0 * far, cell, &spots),
            );
        }
    }
    out
}

/// Distance of `p` from the edge `a`–`b`.
fn from_edge(p: DVec3, a: DVec3, b: DVec3) -> f64 {
    let (d, r) = (b - a, p - a);
    (r - d * (r.dot(d) / d.length_squared()).clamp(0.0, 1.0)).length()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::Plain;

    /// The curve gives back Abramowicz and Jones's mean force and the fold's own work.
    #[test]
    fn a_fold_costs_its_mean_stress() {
        let m = Material::mild();
        let (t, c) = (1.2e-3, 0.06);
        let across: Vec<f64> = (0..1000).map(|i| (i as f64 + 0.5) * 5e-4 * c).collect();
        let l = Law::new(&m, t, c, 1.0, &across);
        let force = 4.0 * c * t * l.mean;
        assert!((force / (13.06 * m.folding() * t.powf(5.0 / 3.0) * c.cbrt()) - 1.0).abs() < 2e-3);
        let n = 20_000;
        let work: f64 = (0..n)
            .map(|i| (i as f64 + 0.5) / n as f64 * PACKED)
            // Work in a metre of wall: stress times the metal's volume, over a logarithmic strain.
            .map(|f| {
                stress(
                    Plain::all(1e12),
                    Plain::all(l.mean as f32),
                    Plain::all(-(1.0 - f as f32).ln()),
                )
                .lanes()[0] as f64
                    / (1.0 - f)
            })
            .sum::<f64>()
            / n as f64;
        assert!((work / l.mean - 1.0).abs() < 0.02, "{work} {}", l.mean);
        // Smaller cells fold harder.
        let finer = Law::new(&m, t, c, 0.01, &across);
        assert!(finer.mean > 1.4 * l.mean && finer.mean < 1.5 * l.mean);
    }

    /// However a tube is meshed, its walls are as wide as its sides and add up to one force; a
    /// flat sheet has only its hinge lines.
    #[test]
    fn walls_know_their_corners() {
        let steel = Material::mild();
        let (c, t) = (0.3, 1.2e-3);
        for n in [1, 3, 4] {
            let mut m = crate::Model::default();
            let (mat, part) = (m.material(steel.clone()), m.part("tube"));
            m.square_tube([0.0; 3], c, 0.8, n, 12, t, mat, part);
            let x: Vec<DVec3> = m.points.iter().map(|&p| p.into()).collect();
            let laws = laws(&m.tris, &x, &m.materials);
            assert!(laws.iter().all(|(w, _)| (w - c).abs() < 1e-3));
            let cell = (c / n as f64 * 0.8 / 12.0).sqrt();
            let across: Vec<f64> = (0..1000).map(|i| (i as f64 + 0.5) * 5e-4 * c).collect();
            let whole = Law::new(&steel, t, c, cell, &across).mean;
            let along = |t: &Tri| {
                let [a, b, c] = t.v.map(|i| x[i as usize]);
                let e1 = (b - a).normalize();
                let e2 = (c - a).reject_from_normalized(e1).normalize();
                DVec2::new(e1.z, e2.z)
            };
            let each = m.tris.iter().zip(&laws);
            let mean = each.map(|(t, (_, l))| l.along(along(t)).mean).sum::<f64>();
            let mean = mean / laws.len() as f64;
            assert!((mean / whole - 1.0).abs() < 0.12, "{n}: {mean} {whole}");
        }
        let mut m = crate::Model::default();
        let (mat, part) = (m.material(steel.clone()), m.part("sheet"));
        m.sheet(
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            5,
            5,
            1e-3,
            mat,
            part,
        );
        let x: Vec<DVec3> = m.points.iter().map(|&p| p.into()).collect();
        let hinge = 2.155 * steel.folding() * 1e-3 / 0.2;
        for (_, l) in laws(&m.tris, &x, &m.materials) {
            assert!((l.mean[0] / hinge - 1.0).abs() < 0.02, "{l:?} {hinge}");
        }
    }
}
