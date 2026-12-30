//! CPU reference for material that used to belong to a torn triangle.
//!
//! An edge breaks at its material midpoint. An incident face has six equal
//! material sectors (corner, midpoint, centroid). Split a midpoint only
//! across a failed edge, and the centroid only when two or more edges have
//! failed. This is a resolution assumption, not a prediction of crack shape.
//! Each released point follows two connected surviving edges and sends impulses back
//! to those same nodes. No new point masses and no ghost links.
//!
//! [TornProbe] carries released sectors through an isolated first strike in
//! the CPU world. General multi-contact CCD still requires coupled rows.

mod flight;
pub(crate) use flight::Flight;
pub use flight::{SectorStrike, TornProbe, TrussStrike};

use crate::explicit_beams::{ExplicitBeams, Node, NODE_IMMOVABLE};
use glam::DVec3 as V;
use std::collections::BTreeMap;

type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone, Copy, Debug)]
struct Point {
    ids: [u32; 3],
    w: [f64; 3],
    // Offset normal to an intact local triangle in the release pose.
    h: f64,
    // The edges used as frame axes must remain connected.
    arms: Option<[u32; 2]>,
}

fn pos(s: &ExplicitBeams, i: u32) -> V {
    s.nodes[i as usize].pos.as_dvec3()
}

fn coords([a, b, c]: [V; 3], p: V) -> Result<([f64; 3], f64)> {
    let (u, v) = (b - a, c - a);
    let n = u.cross(v);
    let q = n.length_squared();
    if !q.is_finite() || q <= 1e-12 * u.length_squared() * v.length_squared() {
        return Err("degenerate lip frame");
    }
    let x = (p - a).cross(v).dot(n) / q;
    let y = u.cross(p - a).dot(n) / q;
    Ok(([1. - x - y, x, y], (p - a).dot(n) / q.sqrt()))
}

impl Point {
    fn linear(ids: [u32; 3], w: [f64; 3]) -> Self {
        Self {
            ids,
            w,
            h: 0.,
            arms: None,
        }
    }

    fn release(s: &ExplicitBeams, root: u32, p: V) -> Result<Self> {
        // Only actual triangle-breaking material edges can carry the lip.
        // A hinge, retaining clip or aerodynamic pseudo-beam is not an arm.
        let mut neighbours = BTreeMap::new();
        let mut blocked = Vec::new();
        for list in &s.tri_breaks {
            for &k in &list[..3] {
                if k == u32::MAX {
                    continue;
                }
                let b = &s.beams[k as usize];
                let other = if b.a == root {
                    b.b
                } else if b.b == root {
                    b.a
                } else {
                    continue;
                };
                if b.broken {
                    blocked.push(other);
                } else {
                    neighbours.insert(other, k);
                }
            }
        }
        for other in &blocked {
            neighbours.remove(other);
        }
        let a = pos(s, root);
        let mut best = 0.;
        let mut frame = None;
        for (&i, &u) in &neighbours {
            for (&j, &v) in neighbours.range(..i) {
                let area = (pos(s, i) - a).cross(pos(s, j) - a).length_squared();
                if area > best {
                    best = area;
                    frame = Some(([root, i, j], [u, v]));
                }
            }
        }
        // At a straight clamped edge the one-ring can become collinear.
        // Search one edge further, still connected by two intact sheet
        // members. Never use the opposite endpoint of a broken root edge.
        if frame.is_none() {
            for list in &s.tri_breaks {
                for &k in &list[..3] {
                    if k == u32::MAX {
                        continue;
                    }
                    let b = &s.beams[k as usize];
                    if b.broken {
                        continue;
                    }
                    for (i, j) in [(b.a, b.b), (b.b, b.a)] {
                        if let Some(&u) = neighbours.get(&i) {
                            if blocked.contains(&j) {
                                continue;
                            }
                            let area = (pos(s, i) - a).cross(pos(s, j) - a).length_squared();
                            if area > best {
                                best = area;
                                frame = Some(([root, i, j], [u, k]));
                            }
                        }
                    }
                }
            }
        }
        let (ids, arms) = frame.ok_or("no independent surviving sheet arms at lip")?;
        let (w, h) = coords(ids.map(|i| pos(s, i)), p)?;
        Ok(Self {
            ids,
            w,
            h,
            arms: Some(arms),
        })
    }

    fn stale(self, s: &ExplicitBeams) -> bool {
        self.arms
            .is_some_and(|arms| arms.iter().any(|&k| s.beams[k as usize].broken))
    }

    fn position(self, s: &ExplicitBeams) -> Result<V> {
        self.mapped(self.ids.map(|i| pos(s, i)))
    }
    fn mapped(self, [a, b, c]: [V; 3]) -> Result<V> {
        let mut p = a * self.w[0] + b * self.w[1] + c * self.w[2];
        if self.arms.is_some() {
            let n = (b - a)
                .cross(c - a)
                .try_normalize()
                .ok_or("collapsed lip support")?;
            p += self.h * n;
        }
        if !p.is_finite() {
            return Err("non-finite patch position");
        }
        Ok(p)
    }

    // Transpose of the position Jacobian, including change of the unit
    // normal. Omitting the normal term silently loses off-plane torque.
    fn scatter(self, s: &ExplicitBeams, impulse: V) -> [V; 3] {
        self.scatter_at(self.ids.map(|i| pos(s, i)), impulse)
    }
    fn scatter_at(self, [a, b, c]: [V; 3], impulse: V) -> [V; 3] {
        let mut g = self.w.map(|w| w * impulse);
        if self.h != 0. {
            let (u, v) = (b - a, c - a);
            let area = u.cross(v);
            let n = area.normalize();
            let t = (self.h / area.length()) * (impulse - n * n.dot(impulse));
            g[1] += v.cross(t);
            g[2] += t.cross(u);
            g[0] = impulse - g[1] - g[2];
        }
        g
    }
}

/// A face-local reference. Sector 2*i and 2*i+1 belong to corner i.
/// Keep this object across failures. Call update after each fracture pass.
#[derive(Clone, Debug)]
pub struct TornPatch {
    face: usize,
    nodes: [u32; 3],
    cut: [bool; 3],
    sectors: [[Point; 3]; 6],
}

#[derive(Debug)]
pub struct Impact {
    pub sector: usize,
    pub time_s: f64,
    pub impulse_ns: f64,
    pub work_j: f64,
}

impl TornPatch {
    /// Start from intact stock. One real sheet member must own each edge.
    pub fn new(s: &ExplicitBeams, face: usize) -> Result<Self> {
        let nodes = s.triangles.get(face).ok_or("missing sheet face")?.nodes;
        if s.tri_anti_only(face)
            || s.tri_torn(face)
            || nodes.iter().any(|&i| s.is_retired(i as usize))
        {
            return Err("expected live collision face");
        }
        let links = s.tri_breaks.get(face).ok_or("no material edges")?;
        if links[3] != u32::MAX {
            return Err("cannot split by group alone");
        }
        for i in 0..3 {
            let b = s
                .beams
                .get(links[i] as usize)
                .ok_or("missing material edge")?;
            let edge = [nodes[i], nodes[(i + 1) % 3]];
            if !edge.contains(&b.a) || !edge.contains(&b.b) || b.a == b.b || b.broken {
                return Err("expected intact triangle sides");
            }
        }
        coords(nodes.map(|i| pos(s, i)), pos(s, nodes[0]))?;
        let sectors = std::array::from_fn(|i| {
            let a = i / 2;
            let b = (a + if i % 2 == 0 { 1 } else { 2 }) % 3;
            let mut w = [0.; 3];
            w[a] = 1.;
            let corner = Point::linear(nodes, w);
            w[a] = 0.5;
            w[b] = 0.5;
            [
                corner,
                Point::linear(nodes, w),
                Point::linear(nodes, [1. / 3.; 3]),
            ]
        });
        Ok(Self {
            face,
            nodes,
            sectors,
            cut: [false; 3],
        })
    }

    fn cuts(&self, s: &ExplicitBeams) -> [bool; 3] {
        std::array::from_fn(|i| s.beams[s.tri_breaks[self.face][i] as usize].broken)
    }

    /// Rebind at the *current* release pose so a second cut cannot snap a
    /// carried point back to the original, already split interpolation.
    pub fn update(&mut self, s: &ExplicitBeams) -> Result<()> {
        if s.triangles.get(self.face).map(|f| f.nodes) != Some(self.nodes) {
            return Err("patch no longer matches sheet");
        }
        let cut = self.cuts(s);
        let changed = cut != self.cut;
        if (0..3).any(|i| self.cut[i] && !cut[i]) {
            return Err("reattached edge");
        }
        let split = cut.iter().filter(|&&c| c).count() > 1;
        let mut next = self.sectors;
        for (i, points) in next.iter_mut().enumerate() {
            let a = i / 2;
            let edge = if i % 2 == 0 { a } else { (a + 2) % 3 };
            let root = self.nodes[a];
            if cut[edge] && (!self.cut[edge] || points[1].stale(s)) {
                points[1] = Point::release(s, root, points[1].position(s)?)?;
            }
            if split && (changed || points[2].stale(s)) {
                // Corners joined by a live edge must use one common centre.
                let id = if !cut[a] {
                    root.min(self.nodes[(a + 1) % 3])
                } else if !cut[(a + 2) % 3] {
                    root.min(self.nodes[(a + 2) % 3])
                } else {
                    root
                };
                points[2] = Point::release(s, id, points[2].position(s)?)?;
            }
        }
        self.sectors = next;
        self.cut = cut;
        Ok(())
    }

    /// One material surface for a viewer or physical contact. Winding agrees
    /// with the source triangle. Returning stale bindings is never allowed.
    pub fn triangles(&self, s: &ExplicitBeams) -> Result<[[V; 3]; 6]> {
        if s.triangles.get(self.face).map(|f| f.nodes) != Some(self.nodes) {
            return Err("patch no longer matches sheet");
        }
        if self.cut != self.cuts(s) || self.sectors.iter().flatten().any(|p| p.stale(s)) {
            return Err("update patch after fracture");
        }
        let mut triangles = [[V::ZERO; 3]; 6];
        for (i, t) in triangles.iter_mut().enumerate() {
            for (p, pt) in t.iter_mut().zip(self.sectors[i]) {
                *p = pt.position(s)?;
            }
            if i % 2 == 1 {
                t.swap(1, 2)
            }
        }
        Ok(triangles)
    }

    /// Material support IDs for the six sectors, including frame arms
    /// even where a rest-pose barycentric coefficient vanishes.
    pub fn supports(&self) -> [Vec<u32>; 6] {
        self.sectors.map(|pts| {
            let mut nodes = Vec::new();
            for p in pts {
                for (id, w) in p.ids.into_iter().zip(p.w) {
                    if (p.arms.is_some() || w != 0.) && !nodes.contains(&id) {
                        nodes.push(id)
                    }
                }
            }
            nodes
        })
    }

    /// Advance a free point to the first interior impact or the end of dt.
    /// The sheet must be instantaneously at rest. The caller owns any
    /// remaining time after impact. Coincident boundaries require a manifold.
    pub fn strike(
        &self,
        s: &mut ExplicitBeams,
        probe: &mut Node,
        dt: f64,
    ) -> Result<Option<Impact>> {
        if !(dt.is_finite() && dt > 0. && probe.mass.is_finite() && probe.mass > 0.)
            || probe.has(NODE_IMMOVABLE)
            || !probe.pos.is_finite()
            || !probe.vel.is_finite()
        {
            return Err("invalid free point");
        }
        for point in self.sectors.iter().flatten() {
            for (id, w) in point.ids.into_iter().zip(point.w) {
                if w == 0. && point.arms.is_none() {
                    continue;
                }
                let n = &s.nodes[id as usize];
                if n.vel != glam::Vec3::ZERO
                    || s.is_retired(id as usize)
                    || !(n.mass > 0. && n.mass.is_finite())
                {
                    return Err("expected live resting supports");
                }
            }
        }
        let (x, v) = (probe.pos.as_dvec3(), probe.vel.as_dvec3());
        let mut hit = None;
        let mut first = f64::INFINITY;
        for (i, t) in self.triangles(s)?.into_iter().enumerate() {
            let [a, b, c] = t;
            let normal = (b - a)
                .cross(c - a)
                .try_normalize()
                .ok_or("collapsed sector")?;
            let u = normal.dot(v);
            if u == 0. {
                continue;
            }
            let time = (a - x).dot(normal) / u;
            if !(0. ..=dt).contains(&time) || time > first {
                continue;
            }
            let (mut weights, _) = coords(t, x + v * time)?;
            if weights.iter().any(|&w| w < -1e-12) {
                continue;
            }
            if weights.iter().any(|&w| w <= 1e-12) || time == first {
                return Err("boundary contact requires manifold");
            }
            if i % 2 == 1 {
                weights.swap(1, 2)
            }
            first = time;
            hit = Some((i, weights, -normal * u.signum()));
        }
        let Some((i, w, n)) = hit else {
            probe.pos = (x + v * dt).as_vec3();
            return Ok(None);
        };
        let mut g = BTreeMap::<u32, V>::new();
        for (pt, w) in self.sectors[i].iter().zip(w) {
            for (id, gradient) in pt.ids.into_iter().zip(pt.scatter(s, w * n)) {
                if gradient != V::ZERO {
                    *g.entry(id).or_default() += gradient;
                }
            }
        }
        // Combine shared DOFs before computing J M^-1 J^T.
        let inv = |p: &Node| {
            if p.has(NODE_IMMOVABLE) {
                0.
            } else {
                1. / f64::from(p.mass)
            }
        };
        let denom = inv(probe)
            + g.iter()
                .map(|(&id, g)| inv(&s.nodes[id as usize]) * g.length_squared())
                .sum::<f64>();
        let closing = -n.dot(v);
        let j = closing / denom;
        if !j.is_finite() || j <= 0. {
            return Err("ill-conditioned impact");
        }
        probe.pos = (x + v * first).as_vec3();
        probe.vel = (v + n * (j * inv(probe))).as_vec3();
        for (id, g) in g {
            let node = &mut s.nodes[id as usize];
            node.vel = (-j * inv(node) * g).as_vec3();
        }
        Ok(Some(Impact {
            sector: i,
            time_s: first,
            impulse_ns: j,
            work_j: -0.5 * j * closing,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn offset_point_impulses_match_virtual_work_and_torque() {
        // A lip extends beyond its surviving triangle in both directions,
        // 375 mm above the local tangent plane. A force parallel to the
        // sheet therefore needs an out-of-plane reaction couple.
        let mut s = ExplicitBeams::empty(Default::default());
        for p in [V::ZERO, V::X, V::Y] {
            s.nodes.push(Node {
                pos: p.as_vec3(),
                vel: glam::Vec3::ZERO,
                mass: 1.,
                friction: 0.,
                flags: 0,
                force: glam::Vec3::ZERO,
            });
        }
        let pt = Point {
            ids: [0, 1, 2],
            w: [1.5, -0.25, -0.25],
            h: 0.375,
            arms: Some([0, 1]),
        };
        let impulse = V::new(2., -3., 4.);
        let g = pt.scatter(&s, impulse);
        assert_eq!(g.iter().copied().sum::<V>(), impulse);
        let torque = V::X.cross(g[1]) + V::Y.cross(g[2]);
        assert_eq!(torque, pt.position(&s).unwrap().cross(impulse));
        // Independent centred derivative, exact binary perturbation. Leading
        // error O(h²) from normalising an O(1) axis.
        let h = 1. / 8192.;
        for (i, force) in g.into_iter().enumerate() {
            let p = s.nodes[i].pos;
            for axis in [V::X, V::Y, V::Z] {
                s.nodes[i].pos = p + (axis * h).as_vec3();
                let plus = pt.position(&s).unwrap();
                s.nodes[i].pos = p - (axis * h).as_vec3();
                let minus = pt.position(&s).unwrap();
                s.nodes[i].pos = p;
                let numerical = (plus - minus).dot(impulse) / (2. * h);
                assert!((numerical - force.dot(axis)).abs() < 2e-8);
            }
        }
    }
}
