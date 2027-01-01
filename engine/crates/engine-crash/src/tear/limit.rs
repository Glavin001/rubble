//! How far a sheet has been drawn, and how far it may be.
//!
//! A triangle too small for the step is softened until the step can carry it, and one far too small
//! is then weaker than its metal ([`crate::sheet`]). In a sheet that is drawn it gives way like a
//! hole, while what is round it hardly gives at all. Its metal would have borne its share, and as
//! it hardens the sheet would have been drawn evenly. So what such a triangle is drawn says nothing
//! of its metal, and how far the sheet round it is, with it, is what counts.
//!
//! Nor does it say how far it is pressed together across that. A sheet is thin: it bends out into
//! folds long before its metal flows that way, and then hangs as strips that narrow freely (Wagner's
//! diagonal tension, 1929). One that is weaker than its metal gives instead and stays flat. So across
//! it counts for no more than what a strip narrows by and what the sheet stands before it bends out.
//! Where it bears all, as in the corners of a tube's folds, its metal does flow so, and then it does not
//! neck.

use crate::material::Material;
use crate::sheet::{tear::log, Block};
use crate::sim::Sim;
use crate::simd::{F8, L};
use glam::{DMat2, DQuat, DVec2, DVec3};
use std::collections::BTreeSet;

/// What a neck is drawn out by before it parts, as a share of the gauge.
pub(super) const NECK: f64 = 0.54;

/// What a flat piece of sheet may be pressed together before it bends out, for the square of its gauge
/// over its width: held at its sides, π²/(3(1 − ν²)).
const BENDS: f64 = 3.6;

/// What draws a sheet further past its limit in a step is no more than so many times what its metal
/// flows then.
const QUICK: f32 = 2.0;
/// A triangle that did not tear for its surroundings is looked at again once its metal has flowed by
/// this much more.
const LATER: f32 = 5e-3;

/// What tells when eight triangles tear.
#[derive(Clone, Copy, Debug)]
pub(super) struct Limit {
    /// The inverse of their shape at rest as they were made, and half their gauge then (m).
    pub first: [F8; 4],
    pub half: F8,
    /// How far they may be drawn before they neck, kept from narrowing, and what the neck adds.
    pub most: F8,
    neck: F8,
    /// None can be drawn so far before its metal has flowed by this.
    pub next: F8,
}

impl Limit {
    fn new(b: &Block, necks: impl Fn(usize) -> Option<f64>) -> Limit {
        let mut l = Limit {
            first: b.at_rest(),
            half: b.half,
            most: F8::all(f32::MAX),
            neck: F8::ZERO,
            next: F8::all(f32::MAX),
        };
        for i in (0..L).filter(|i| b.used >> i & 1 == 1) {
            let Some(n) = necks(i) else { continue };
            (l.most.0[i], l.next.0[i]) = (n as f32, n as f32 / QUICK);
            // As long as the square that it is half of.
            let long = (2.0 * l.area(b, i)).sqrt();
            l.neck.0[i] = (NECK * 2.0 * l.half.0[i] as f64 / long) as f32;
        }
        l
    }
    /// The area lane `i` was made with (m²).
    fn area(&self, b: &Block, i: usize) -> f64 {
        0.5 * (b.vol.0[i] / self.half.0[i]) as f64
    }
    /// Whether lane `i` is metal that necks.
    fn is_metal(&self, i: usize) -> bool {
        self.most.0[i] < f32::MAX
    }
    /// Lane `i` is asked at the next step's end whatever it does until then.
    pub fn ask(&mut self, i: usize) {
        if self.is_metal(i) {
            self.next.0[i] = 0.0;
        }
    }
    /// Lane `i` goes as a shred: whatever parts round it, it is not asked again.
    fn goes(&mut self, i: usize) {
        (self.most.0[i], self.next.0[i]) = (f32::MAX, f32::MAX);
    }
    /// The gauge of lane `i` over how long it is.
    fn gauge(&self, i: usize) -> f64 {
        self.neck.0[i] as f64 / NECK
    }
    /// How far lane `i` of `b` by itself has been drawn, and what one neck takes.
    fn drawn(&self, b: &Block, i: usize) -> [f64; 2] {
        necks_by(b.drawn(i, &self.first), self.neck.0[i] as f64)
    }
    /// Lane `i` of `b`, whose metal has flowed by `flowed`, is not drawn too far: when to ask again.
    /// By itself it cannot be before it has flowed some more; what is round it may be soon.
    pub fn wait(&mut self, b: &Block, i: usize, flowed: f32, bears: bool) {
        // By then it may be weaker than its metal.
        let drawn = hung(b.drawn(i, &self.first), self.gauge(i));
        let left = self.most.0[i] - necks_by(drawn, self.neck.0[i] as f64)[0] as f32;
        let wait = if bears && left > 0.0 {
            left / QUICK
        } else {
            LATER
        };
        self.next.0[i] = flowed + wait;
    }
}

/// How far metal is drawn, the way it is the most and across, in a sheet of this gauge for its width
/// that looks drawn by `[most, across]`: what it is pressed together more than that is folds.
fn hung([most, across]: [f64; 2], gauge: f64) -> [f64; 2] {
    let least = -0.5 * most.max(0.0) - BENDS * gauge * gauge;
    [most, across.max(least)]
}

/// How far metal has been drawn before it necked, for what makes it neck, and what one neck takes
/// of that: of its true strains the way it is drawn the most and across, and what a neck adds.
fn necks_by([most, across]: [f64; 2], neck: f64) -> [f64; 2] {
    // The more it narrows the less a neck thins it.
    let neck = neck * (1.0 + across.min(0.0) / most.max(1e-9)).max(0.0);
    [most - (0.5 * across).max(-across) - neck, neck]
}

impl Sim {
    /// Whether a triangle is of something that necks and tears.
    pub fn is_metal(&self, tri: usize) -> bool {
        let of = self.materials.get(self.tris[tri].material as usize);
        of.is_some_and(|m| m.necks.is_some())
    }

    /// How far triangle `l` of the metal has been drawn before it necked, and what one neck takes.
    pub(super) fn drawn(&self, l: u32) -> [f64; 2] {
        let (b, i) = (&self.blocks[l as usize / L], l as usize % L);
        let limit = &self.tears.limits[l as usize / L];
        if self.bears_all(l) {
            return limit.drawn(b, i);
        }
        let all = self.corners(l).map(|k| self.fan(k).collect::<Vec<_>>());
        let (round, area) = self.drawn_round(all.into_iter().flatten().collect());
        let gauge = 2.0 * limit.half.0[i] as f64 / area.sqrt();
        necks_by(hung(round, limit.gauge(i)), NECK * gauge)
    }
    /// Whether triangle `l` of the metal, softened for the step, still bears all that its metal does.
    pub(super) fn bears_all(&self, l: u32) -> bool {
        let steel = self.tris[self.metal[l as usize] as usize].material;
        self.blocks[l as usize / L].bears_all(l as usize % L, &self.materials[steel as usize].flow)
    }
    /// How far a piece of sheet is drawn as a whole, the way it is the most and across (true
    /// strain), and its area as it was made (m²): the mean of what its triangles are, each in its own
    /// plane and by the axes of where it was made. So it does not matter how the sheet is crumpled
    /// now. What it was made in is laid flat for that.
    fn drawn_round(&self, all: BTreeSet<u32>) -> ([f64; 2], f64) {
        // Panes are not drawn.
        let metal = |l: &u32| self.tears.limits[*l as usize / L].is_metal(*l as usize % L);
        let made = |l: u32| (l, self.sides(l, |k| self.tears.made[k as usize]));
        let all: Vec<_> = all.into_iter().filter(metal).map(made).collect();
        let twice = |e: &[DVec3; 2]| e[0].cross(e[1]);
        let whole: f64 = all.iter().map(|(_, e)| twice(e).length()).sum();
        let up = all.iter().map(|(_, e)| twice(e)).sum::<DVec3>();
        let up = up.normalize_or(DVec3::Z);
        let mean = all.iter().fold(DMat2::ZERO, |sum, (l, e)| {
            let (b, i, made) = (*l as usize / L, *l as usize % L, laid(e, up));
            // The products of its edges now, by what they were.
            let now = self.sides(*l, |k| self.x[k as usize]);
            let [xx, yy, xy] = [now[0].dot(now[0]), now[1].dot(now[1]), now[0].dot(now[1])];
            let (now, back) = (
                DMat2::from_cols(DVec2::new(xx, xy), DVec2::new(xy, yy)),
                made.inverse(),
            );
            let drawn = log(&(back.transpose() * now * back))
                - self.blocks[b].folded(i, &self.tears.limits[b].first, &made);
            sum + drawn * (twice(e).length() / whole)
        });
        let (x, y) = (mean.x_axis.x, mean.y_axis.y);
        let (mid, far) = (0.5 * (x + y), (0.5 * (x - y)).hypot(mean.y_axis.x));
        ([mid + far, mid - far], 0.5 * whole)
    }
    /// It has necked, and does not again before it is drawn as much further as that takes.
    pub(super) fn necked(&mut self, l: u32) {
        let (n, i) = (l as usize / L, l as usize % L);
        if self.tears.limits[n].is_metal(i) {
            let [now, neck] = self.drawn(l).map(|v| v as f32);
            let flowed = self.blocks[n].flowed().0[i];
            let limit = &mut self.tears.limits[n];
            limit.most.0[i] = limit.most.0[i].max(now) + neck;
            limit.next.0[i] = flowed + (limit.most.0[i] - now) / QUICK;
        }
    }
    /// How much further triangle `l` has been drawn than it bears. One that is alone has had a neck
    /// along each of its edges at most, however far it was drawn while others held it.
    pub(super) fn past(&self, l: u32) -> f64 {
        let (n, i) = (l as usize / L, l as usize % L);
        let ([now, neck], most) = (self.drawn(l), self.tears.limits[n].most.0[i] as f64);
        if now > most || now < 0.0 || !self.is_alone(l) {
            return now - most;
        }
        let steel = self.tris[self.metal[l as usize] as usize].material;
        let necks = self.materials[steel as usize].necks;
        now - most.min(necks.map_or(f64::MAX, |n| n + 3.0 * neck))
    }
    /// Whether no other triangle has an edge of this one.
    fn is_alone(&self, l: u32) -> bool {
        let corners = self.corners(l);
        corners.iter().all(|&k| {
            let mut edges = self.spokes(k).into_iter();
            edges.all(|(o, on)| !corners.contains(&o) || on.len() == 1)
        })
    }
    /// Triangle `l` is drawn too far and nothing can part there now. One that hangs together with no
    /// other parts within itself: it is a shred ([`crate::pane`]). Any other may yet, once its metal
    /// has flowed more.
    pub(super) fn stays(&mut self, l: u32) {
        let (n, i) = (l as usize / L, l as usize % L);
        let next = &mut self.tears.limits[n].next.0[i];
        *next = self.blocks[n].flowed().0[i];
        if self.is_alone(l) {
            self.tears.limits[n].goes(i);
            let tri = self.metal[l as usize];
            (self.panes).shred([n as u32, i as u32, tri], &mut self.blocks[n], self.time);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Pressed together as much as it is drawn, a thin sheet hangs like a strip that narrows freely, and
    /// a block as thick as it is wide is what it looks. Pressed no more than a strip narrows by
    /// itself, both are.
    #[test]
    fn a_thin_sheet_cannot_be_pressed_together() {
        let [_, across] = hung([0.4, -0.4], 0.01);
        assert!((across + 0.2).abs() < 1e-3, "{across}");
        assert_eq!(hung([0.4, -0.4], 1.0), [0.4, -0.4]);
        for across in [-0.2, -0.1, 0.0, 0.3] {
            assert_eq!(hung([0.4, across], 0.01), [0.4, across]);
        }
    }
    /// A shred that something parts beside in the same step goes once. Twice would count what it
    /// held out of nothing.
    #[test]
    fn a_shred_goes_once() {
        use crate::{
            material::Material,
            model::{Model, Tri},
        };
        let mut m = Model::default();
        let (material, part) = (m.material(Material::mild()), m.part("all"));
        let v = [[0.0; 3], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]].map(|p| m.point(p));
        let thick = 1e-3;
        m.tris.push(Tri {
            v,
            thick,
            material,
            part,
        });
        let mut s = Sim::new(&m);
        s.stays(0);
        s.tears.limits[0].ask(0);
        assert_eq!(s.tears.limits[0].next.0[0], f32::MAX);
        s.step(1e-5);
        assert!(s.panes.fell(0) && s.ledger.gap() == 0.0, "{:?}", s.ledger);
    }
}
