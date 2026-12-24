//! Members joined to members.

use super::build::{across, Build};
use super::holds::fastener;
use super::net::key;
use super::parts::{Join, Part, Shape};
use engine_crash::model::{Spot, Weld};
use engine_vehiclegen::kit::{join::JoinKind, Material as Kit};
use glam::DVec3;
use std::collections::BTreeMap;

/// The Kit's spacing of spot welds (m).
const PITCH: f64 = 0.045;

impl Build<'_> {
    /// Two rigid parts, station to station: each to one of the other's only, or a run of welds
    /// would make both as one solid.
    pub(super) fn weld(&mut self, j: &Join) {
        let [a, b] = j.parts;
        let mut pairs: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        let near = |s: &Self, p: DVec3| (s.nearest(a, p), s.nearest(b, p));
        for &p in &j.points {
            *pairs.entry(near(self, p)).or_default() += 1;
        }
        let mut all: Vec<_> = pairs.into_iter().collect();
        all.sort_by_key(|&(who, n)| (std::cmp::Reverse(n), who));
        let mut kept: Vec<(u32, u32)> = Vec::new();
        for (who, _) in all {
            if kept.iter().all(|k| k.0 != who.0 && k.1 != who.1) {
                kept.push(who);
            }
        }
        let mut spots = vec![Vec::new(); kept.len()];
        for &p in &j.points {
            let who = near(self, p);
            let to = |k: &(u32, u32)| (k.0 != who.0) as u32 + (k.1 != who.1) as u32;
            let k = (0..kept.len()).min_by_key(|&k| to(&kept[k])).unwrap();
            let parts = [&self.of.parts[a], &self.of.parts[b]];
            let normal = across(&parts[0].mesh, &parts[1].mesh, p);
            spots[k].push(fastener(j.kind, p, normal, parts[0], parts[1]));
        }
        for (k, spots) in kept.into_iter().zip(spots) {
            self.fasten([k.0, k.1], j.kind == JoinKind::Bolt, spots);
        }
    }

    /// Holds two bodies together, all round the smaller of them.
    ///
    /// The Kit gives a joint's fasteners where two parts' surfaces touch, and two members drawn as
    /// plain boxes touch at an edge or a corner: that would hold them like a hinge. In a body the
    /// smaller is welded to the other all round, a weld every [`PITCH`], and a bolted one has a
    /// flange with a bolt at each corner. Lamps and trim hold by tabs at their corners, no
    /// stronger in all than the Kit has them.
    pub(super) fn fasten(&mut self, bodies: [u32; 2], bolted: bool, given: Vec<Spot>) {
        self.linked.insert(key(bodies[0], bodies[1]));
        let spots = self.all_round(bodies, bolted, &given).unwrap_or(given);
        self.m.welds.push(Weld { bodies, spots });
    }
    fn all_round(&self, bodies: [u32; 2], bolted: bool, given: &[Spot]) -> Option<Vec<Spot>> {
        let part = bodies.map(|b| self.part_of(b));
        let ring = |c: usize| {
            let k = part[c]?;
            let Shape::Rod(r) = &self.of.parts[k].shape else {
                return None;
            };
            Some(r.ring((bodies[c] - self.first[k]?) as usize))
        };
        let round = |r: &[DVec3]| -> f64 {
            let next = |i: usize| r[(i + 1) % r.len()];
            (0..r.len()).map(|i| r[i].distance(next(i))).sum()
        };
        let ring = [ring(0), ring(1)].into_iter().flatten();
        let ring = ring.min_by(|a, b| round(a).total_cmp(&round(b)))?;
        let long = round(&ring);
        let of = |k: &usize| &self.of.parts[*k];
        let soft = |p: &Part| matches!(p.material, Kit::Glass | Kit::Plastic);
        let (n, share) = if part
            .iter()
            .flatten()
            .map(of)
            .any(|p| matches!(p.shape, Shape::Block))
        {
            return None;
        } else if part.iter().flatten().map(of).any(soft) {
            (4, given.len() as f64 / 4.0)
        } else if bolted {
            (4, 1.0)
        } else {
            ((long / PITCH).round() as usize, 1.0)
        };
        if given.len() >= n {
            return None;
        }
        // Its outline there, moved along it to where they touch. What is flat has no way along.
        let middle = |s: &[DVec3]| s.iter().sum::<DVec3>() / s.len() as f64;
        let touch: Vec<DVec3> = given.iter().map(|s| s.at.into()).collect();
        let along = (ring[1] - ring[0]).cross(ring[ring.len() / 2] - ring[0]);
        let along = along.normalize_or_zero();
        let shift = (middle(&touch) - middle(&ring)).dot(along) * along;
        let spot = |k: usize| {
            let (mut left, mut i) = (long * k as f64 / n as f64, 0);
            let side = |i: usize| ring[(i + 1) % ring.len()] - ring[i];
            while left > side(i).length() {
                left -= side(i).length();
                i += 1;
            }
            let p = ring[i] + side(i).normalize_or_zero() * left + shift;
            Spot {
                at: p.to_array(),
                pull: given[0].pull * share,
                shear: given[0].shear * share,
                ..given[0]
            }
        };
        Some((0..n).map(spot).collect())
    }
}
