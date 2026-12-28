//! The webs between the two halves of a member's section ([`crate::tube`]): what a sill or a
//! pillar has to fold to be pressed flat.
//!
//! Each station of such a member is two rigid bodies, one for each half, and a web joins an edge
//! of one to an edge of the other. Pressed from edge to edge it bows out and folds in one roof
//! ([`Law::across`]) until that is packed solid. Drawn out it yields, slid along the member it
//! shears, and leaned over sideways it has only a hinge line at each edge. Together these share
//! one limit, Σ (load / most)² = 1, and it gives along that as metal flows.
//!
//! The forces are the slopes of an energy in where the first body's edge is, seen from the
//! second, put on both at that one place: momentum and spin are exact.

use crate::between::{Push, Pushes};
use crate::crew::Crew;
use crate::fold::{self, Law, PACKED};
use crate::frame::Frames;
use crate::material::{Flow, SMOOTH};
use crate::model::Model;
use crate::sheet::Tally;
use glam::{DMat3, DVec3};

#[derive(Clone, Debug)]
pub struct Held {
    pub bodies: [u32; 2],
    /// Its edges on the first body and on the second, and the member's way, in the model.
    home: [DVec3; 2],
    along: DVec3,
    /// From edge to edge when made (m), its section along the member (m²), and what the metal
    /// yields at (Pa).
    width: f64,
    area: f64,
    limit: f64,
    law: Law,
    /// What it holds slid along the member, and what its two hinge lines do between them, times
    /// the width they are apart (N, N m).
    slide: f64,
    hinge: f64,
    flow: Flow,
    stiff: f64,
    /// From its second edge to its first, at rest and as it was, in the second body's axes.
    rest: DVec3,
    now: DVec3,
    load: DVec3,
    drag: DVec3,
    /// Smoothed strain rate in its folds (1/s).
    rate: f32,
}

/// The share of the squared frequency that a step can carry, that webs may have.
pub(crate) const SHARE: f64 = 1.0 / 3.0;
/// Rounds in which its yielding may settle, and what it may be off by.
const TRIES: usize = 12;
const NEAR: f64 = 1e-6;

pub fn all(m: &Model) -> Vec<Held> {
    let each = m.webs.iter().map(|w| {
        let metal = &m.materials[w.material as usize];
        let home = w.at.map(DVec3::from);
        let width = home[0].distance(home[1]);
        let gauge = w.thick / w.sheets;
        let area = w.thick * w.length;
        let limit = metal.flow.at(0.0).0 as f64;
        // A thin web buckles in shear and goes on as a net of ties (EN 1993-1-5, 5.3).
        let shears = limit / 3f64.sqrt();
        let plate = std::f64::consts::PI.powi(2) * metal.e / (12.0 * (1.0 - metal.nu.powi(2)));
        let slender = (shears / (5.34 * plate * (gauge / width).powi(2))).sqrt();
        // A hinge line holds (2/√3) σ₀ t²/4 for each metre of it, and there are two.
        let hinge = metal.folding() / 3f64.sqrt() * gauge * area;
        Held {
            bodies: w.bodies,
            home,
            along: DVec3::from(w.along).normalize(),
            width,
            area,
            limit,
            law: Law::across(metal, gauge, width),
            slide: shears * area * (0.83 / slender).min(1.0),
            hinge,
            flow: metal.flow.clone(),
            stiff: 0.0,
            rest: home[0] - home[1],
            now: home[0] - home[1],
            load: DVec3::ZERO,
            drag: DVec3::ZERO,
            rate: 0.0,
        }
    });
    each.collect()
}

/// What webs take of each body's [`SHARE`].
pub fn shares(all: &[Held], bodies: usize) -> Vec<f64> {
    let mut share = vec![0.0; bodies];
    all.iter()
        .flat_map(|h| h.bodies)
        .for_each(|b| share[b as usize] = SHARE);
    share
}

/// Make every web as stiff as a step of squared frequency `most` (1/s²) can carry. That is some
/// tenths of a millimetre at the load it folds at, and its metal would be stiffer yet.
pub fn fit(all: &mut [Held], frames: &Frames, most: f64) {
    let mut n = vec![0.0; frames.parts.len()];
    all.iter()
        .flat_map(|h| h.bodies)
        .for_each(|b| n[b as usize] += 1.0);
    for h in all {
        // How far a push on its edge moves a body there, each way.
        let give = |b: u32| {
            let p = &frames.parts[b as usize];
            if p.fixed {
                return DMat3::ZERO;
            }
            let i = p.firm.inertia;
            let line = 1e-6 * (i.x_axis.x + i.y_axis.y + i.z_axis.z) + p.extra;
            let i = (i + DMat3::from_diagonal(DVec3::splat(line))).inverse();
            let r = h.home[0] - p.firm.at;
            let cross = DMat3::from_cols(r.cross(DVec3::X), r.cross(DVec3::Y), r.cross(DVec3::Z));
            let swing = cross.transpose() * i * cross;
            let swing = if swing.is_finite() {
                swing
            } else {
                DMat3::ZERO
            };
            (swing + DMat3::from_diagonal(DVec3::splat(1.0 / p.firm.kg))) * n[b as usize]
        };
        let give = give(h.bodies[0]) + give(h.bodies[1]);
        // No way of pushing moves it more than the largest row.
        let row = |r: DVec3| r.abs().element_sum();
        let give = row(give.x_axis).max(row(give.y_axis)).max(row(give.z_axis));
        let new = if give > 0.0 { SHARE * most / give } else { 0.0 };
        // What it holds stays.
        if h.stiff > 0.0 && new > 0.0 {
            let less = (new / h.stiff).sqrt();
            h.rest = h.now - (h.now - h.rest) / less;
            h.load *= less;
        }
        h.stiff = new;
    }
}

/// Add every web's push to its two bodies.
pub fn forces(
    all: &mut [Held],
    frames: &mut Frames,
    [dt, damping]: [f64; 2],
    pushes: &mut Pushes,
    crew: &Crew,
) -> Tally {
    let still = &*frames;
    let tally = pushes.of(all, crew, |h, tally| h.one(still, dt, damping, tally));
    for (h, p) in all.iter().zip(pushes.each()) {
        frames.push(h.bodies[0], -p.force, p.turns[0]);
        frames.push(h.bodies[1], p.force, p.turns[1]);
    }
    tally
}

impl Held {
    /// The share of its width that is gone in its fold.
    pub fn folded(&self) -> f64 {
        self.gone(self.rest.reject_from_normalized(self.along).length())
    }
    fn gone(&self, wide: f64) -> f64 {
        1.0 - wide / self.width
    }
    /// What it holds with its edges `wide` apart, for metal `lift` times as strong as when slow:
    /// pressed, drawn out, and leaned over (N).
    fn holds(&self, wide: f64, lift: f64) -> [f64; 3] {
        let gone = self.gone(wide);
        let solid = self.limit * lift * self.area;
        let press = if gone < PACKED {
            fold::roof(&self.law, gone) * lift * self.area
        } else {
            // Packed metal gets no smaller: pressed thinner it spreads, and holds more.
            solid * (1.0 - PACKED) * self.width / wide
        };
        // A fold opens at the load it closed at.
        let draw = if gone > 1e-3 { press } else { solid };
        [press, draw, self.hinge * lift / wide]
    }

    /// What it pushes its second body with.
    fn one(&mut self, frames: &Frames, dt: f64, damping: f64, tally: &mut Tally) -> Push {
        let [fa, fb] = self
            .bodies
            .map(|b| &frames.all[frames.parts[b as usize].frame as usize]);
        let edge = fa.x + fa.stands * (self.home[0] - fa.home);
        let now = fb.stands.transpose() * (edge - fb.x) - (self.home[1] - fb.home);
        let lift = self.flow.rate_factor(self.rate) as f64;
        let least = 0.01 * self.width;
        let (mut rest, mut load) = (self.rest, (now - self.rest) * self.stiff);
        for _ in 0..TRIES {
            // Across the web as it lies now, along the member, and sideways.
            let flat = rest.reject_from_normalized(self.along);
            let wide = flat.length().max(least);
            let across = flat / wide;
            let side = self.along.cross(across);
            let [press, draw, lean] = self.holds(wide, lift);
            let push = load.dot(across);
            let most = if push < 0.0 { press } else { draw };
            let [a, b, c] = [
                push / most,
                load.dot(self.along) / (self.slide * lift),
                load.dot(side) / lean,
            ];
            let over = (a * a + b * b + c * c).sqrt();
            if over <= 1.0 + NEAR {
                break;
            }
            // Out along the limit's normal.
            let way =
                across * (a / most) + self.along * (b / self.slide / lift) + side * (c / lean);
            rest += way * ((over - 1.0) * over / (way.length_squared() * self.stiff));
            load = (now - rest) * self.stiff;
        }
        let gave = rest - self.rest;
        if gave != DVec3::ZERO || self.rate > 0.0 {
            tally.plastic += 0.5 * (load + self.load).dot(gave);
            let per_s = fold::RATE * gave.length() / self.width / dt;
            let mix = (dt as f32 / SMOOTH).min(1.0);
            self.rate += (per_s as f32 - self.rate) * mix;
            self.rate = if self.rate < 1e-3 { 0.0 } else { self.rate };
        }
        if self.stiff > 0.0 {
            tally.elastic += 0.5 * load.length_squared() / self.stiff;
        }
        let drag = (load - self.load) * damping;
        tally.damped += 0.5 * (drag + self.drag).dot(now - self.now);
        (self.rest, self.now, self.load, self.drag) = (rest, now, load, drag);
        let push = fb.stands * (load + drag);
        Push {
            force: push,
            turns: [(edge - fa.x).cross(-push), (edge - fb.x).cross(push)],
        }
    }
}
