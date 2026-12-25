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
/// How far outside a member's corner a bolt of its flange stands (m): room for an M10's washer
/// and its edge.
const FLANGE: f64 = 0.025;
/// Two fasteners hold like a hinge, and one like a pin.
const FEW: usize = 3;

impl Build<'_> {
    /// Two rigid parts, station to station: each to one of the other's only, or a run of welds
    /// would make both as one solid.
    pub(super) fn weld(&mut self, j: &Join) {
        let [a, b] = j.parts;
        let mut pairs: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        let near = |s: &Self, p: DVec3| (s.station(a, p), s.station(b, p));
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
            self.fasten([k.0, k.1], j.kind, spots);
        }
    }

    /// Holds two bodies together, all round the smaller of them.
    ///
    /// The Kit gives a joint's fasteners where two parts' surfaces touch, and two members drawn as
    /// plain boxes touch at an edge or a corner: that would hold them like a hinge. In a body the
    /// smaller laps over the other by about its own depth and is welded to it on every side, a
    /// weld every [`PITCH`] each way, so that bending it draws the welds sideways. A bolted one
    /// has a flange with a bolt off each corner. Lamps and trim hold by tabs at their own corners,
    /// no stronger in all than the Kit has them.
    pub(super) fn fasten(&mut self, bodies: [u32; 2], kind: JoinKind, given: Vec<Spot>) {
        let all = self.all_round(bodies, kind, &given);
        let spots = all.unwrap_or_else(|| given.iter().map(|&s| (s, s.at.into())).collect());
        for (bodies, spots) in self.shared(bodies, spots) {
            self.linked.insert(key(bodies[0], bodies[1]));
            self.m.welds.push(Weld { bodies, spots });
        }
    }
    /// Fasteners between two stations, by which of their halves they hold together: the ones
    /// nearest to where the two touch there. A few that are nearest to others go with the many, or two members that
    /// meet outer half to outer and inner to inner would be one solid there.
    fn shared(&self, bodies: [u32; 2], spots: Vec<(Spot, DVec3)>) -> Vec<([u32; 2], Vec<Spot>)> {
        let mut by: BTreeMap<[u32; 2], Vec<Spot>> = BTreeMap::new();
        for (s, at) in spots {
            let who = bodies.map(|b| self.half(b, at));
            by.entry(who).or_default().push(s);
        }
        let worth = |k: &[u32; 2]| (by[k].len(), std::cmp::Reverse(*k));
        let best = |of: &dyn Fn(&&[u32; 2]) -> bool| {
            *by.keys().filter(of).max_by_key(|k| worth(k)).unwrap()
        };
        let first = |k: &[u32; 2]| (0..2).any(|i| best(&|o| o[i] == k[i]) == *k);
        let (kept, rest): (Vec<_>, Vec<_>) = by.keys().copied().partition(first);
        let to = |k: &[u32; 2]| {
            let near = kept.iter().filter(|o| o[0] == k[0] || o[1] == k[1]);
            *near
                .max_by_key(|k| worth(k))
                .expect("the best of a half is kept")
        };
        let moves: Vec<_> = rest.iter().map(|k| (*k, to(k))).collect();
        for (from, to) in moves {
            let more = by.remove(&from).unwrap();
            by.get_mut(&to).unwrap().extend(more);
        }
        gather(&mut by);
        by.into_iter().collect()
    }
    /// Whether a body is an end of a member.
    fn ends(&self, body: u32) -> bool {
        let on = self
            .part_of(body)
            .and_then(|k| Some((&self.of.parts[k].shape, self.first[k]?)));
        let Some((Shape::Rod(r), first)) = on else {
            return false;
        };
        let k = (body - first) as usize / r.bodies();
        k == 0 || k + 1 == r.knots.len()
    }
    /// The outline of a body's part across the way to the other: its section there, or for a
    /// small piece the box round it.
    fn outline(&self, body: u32, other: u32) -> Option<Vec<DVec3>> {
        let k = self.part_of(body)?;
        let p = &self.of.parts[k];
        let at = |b: u32| DVec3::from(self.m.bodies[b as usize].at);
        let first = self.first[k]?;
        match &p.shape {
            // Drawn to a point at its end, its section is that of the station before.
            Shape::Rod(r) => {
                let k = (body - first) as usize / r.bodies();
                let ends = k.saturating_sub(1)..(k + 2).min(r.knots.len());
                let ring = ends
                    .map(|i| r.ring(i))
                    .max_by(|a, b| round(a).total_cmp(&round(b)))?;
                let off = r.point(r.knots[k]) - middle(&ring);
                Some(ring.into_iter().map(|p| p + off).collect())
            }
            Shape::Stub => {
                let along = (at(other) - at(body)).try_normalize()?;
                let flat = |q: &DVec3| (*q - at(body)).reject_from_normalized(along);
                let far = p.mesh.x.iter().map(flat);
                let u = far.max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()));
                let u = u?.try_normalize()?;
                let v = along.cross(u);
                let reach = |w: DVec3| {
                    let all = p.mesh.x.iter().map(|q| flat(q).dot(w));
                    all.fold((f64::MAX, f64::MIN), |r, d| (r.0.min(d), r.1.max(d)))
                };
                let ((a, b), (c, d)) = (reach(u), reach(v));
                let corner = |(i, j): (f64, f64)| at(body) + u * i + v * j;
                Some([(a, c), (b, c), (b, d), (a, d)].map(corner).to_vec())
            }
            _ => None,
        }
    }
    /// The fasteners all round a joint, each with the place next to it where the two touch.
    fn all_round(
        &self,
        bodies: [u32; 2],
        kind: JoinKind,
        given: &[Spot],
    ) -> Option<Vec<(Spot, DVec3)>> {
        let part = bodies.map(|b| self.part_of(b).map(|k| &self.of.parts[k]));
        let any = |is: &dyn Fn(&Part) -> bool| part.iter().flatten().any(|p| is(p));
        if any(&|p| matches!(p.shape, Shape::Block)) {
            return None;
        }
        let glued = kind == JoinKind::Bond;
        let soft = any(&|p| matches!(p.material, Kit::Glass | Kit::Plastic)) && !glued;
        let [a, b] = bodies;
        let ring = [self.outline(a, b), self.outline(b, a)];
        // A member that ends at another's side is welded there by its own outline.
        let (ring, ends) = match (self.ends(a), self.ends(b), ring) {
            (true, false, [Some(a), Some(_)]) => (a, true),
            (false, true, [Some(_), Some(b)]) => (b, true),
            (.., both) => {
                let size = |r: &Vec<DVec3>| if soft { -round(r) } else { round(r) };
                let both = both.into_iter().flatten();
                (both.min_by(|a, b| size(a).total_cmp(&size(b)))?, false)
            }
        };
        // Its outline there, moved along it to where they touch. What is flat has no way along.
        let touch: Vec<DVec3> = given.iter().map(|s| s.at.into()).collect();
        let along = (ring[1] - ring[0]).cross(ring[ring.len() / 2] - ring[0]);
        let along = along.normalize_or_zero();
        let shift = if ends {
            0.0
        } else {
            (middle(&touch) - middle(&ring)).dot(along)
        };
        let shift = shift * along;
        let spot = |at: DVec3, normal: DVec3, share: f64| Spot {
            at: (at + shift).to_array(),
            normal: normal
                .try_normalize()
                .map_or(given[0].normal, |n| n.to_array()),
            pull: given[0].pull * share,
            shear: given[0].shear * share,
            ..given[0]
        };
        if soft || kind == JoinKind::Bolt {
            let share = if soft { given.len() as f64 / 4.0 } else { 1.0 };
            let out = if soft { 0.0 } else { FLANGE };
            let n = ring.len();
            let corner = |k: usize| {
                let p = ring[k * n / 4];
                p + (p - middle(&ring)).normalize_or_zero() * out
            };
            return Some(
                (0..4.min(n))
                    .map(|k| (spot(corner(k), along, share), corner(k) + shift))
                    .collect(),
            );
        }
        let long = round(&ring);
        // No joint of a body hangs on one weld, or on two like a hinge.
        let n = (long / PITCH).round().max(3.0) as usize;
        let deep = long / 4.0;
        let rows = if glued {
            1
        } else {
            1 + (deep / PITCH).round() as usize
        };
        let mut spots = Vec::new();
        for k in 0..n {
            let (mut left, mut i) = (long * (k as f64 + 0.5) / n as f64, 0);
            let side = |i: usize| ring[(i + 1) % ring.len()] - ring[i];
            while left > side(i).length() {
                left -= side(i).length();
                i += 1;
            }
            let at = ring[i] + side(i).normalize_or_zero() * left;
            for row in 0..rows {
                let off = (row as f64 - 0.5 * (rows - 1) as f64) * PITCH;
                let one = spot(at + along * off, along.cross(side(i)), 1.0);
                spots.push((one, at + shift));
            }
        }
        (spots.len() > given.len()).then_some(spots)
    }
}

/// A pair held by fewer than [`FEW`] gives them to the pair with a body in common that has the
/// fewest: of a joint's few fasteners to each half none is to carry all that the halves bring.
fn gather<T>(by: &mut BTreeMap<[u32; 2], Vec<T>>) {
    loop {
        let few = by.iter().filter(|(_, s)| s.len() < FEW);
        let mut few: Vec<(usize, [u32; 2])> = few.map(|(k, s)| (s.len(), *k)).collect();
        few.sort();
        let next = few.into_iter().find_map(|(_, k)| {
            let near = by
                .iter()
                .filter(|(o, _)| **o != k && (o[0] == k[0] || o[1] == k[1]));
            near.min_by_key(|(o, s)| (s.len(), **o))
                .map(|(o, _)| (k, *o))
        });
        let Some((from, to)) = next else {
            return;
        };
        let more = by.remove(&from).unwrap();
        by.get_mut(&to).unwrap().extend(more);
    }
}

fn middle(s: &[DVec3]) -> DVec3 {
    s.iter().sum::<DVec3>() / s.len() as f64
}
/// How far it is round an outline.
fn round(r: &[DVec3]) -> f64 {
    let next = |i: usize| r[(i + 1) % r.len()];
    (0..r.len()).map(|i| r[i].distance(next(i))).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_hangs_on_two() {
        let mut by: BTreeMap<[u32; 2], Vec<u8>> = BTreeMap::new();
        for (k, n) in [([1, 3], 6), ([1, 4], 2), ([2, 4], 2), ([7, 8], 1)] {
            by.insert(k, vec![0; n]);
        }
        gather(&mut by);
        let left: Vec<_> = by.iter().map(|(k, s)| (*k, s.len())).collect();
        // The two pairs of two become one of four; what stands alone has nowhere to go.
        assert_eq!(left, [([1, 3], 6), ([2, 4], 4), ([7, 8], 1)]);
    }
}
