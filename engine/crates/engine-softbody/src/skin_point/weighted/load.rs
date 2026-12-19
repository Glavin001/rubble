//! A spring can turn a departing point back into the pane during a kick.
//! In that case the ordinary post-kick reflection can add centered work.
//! Test the symplectic (kick then full drift) response before dispatching
//! a split impact. Certify that this actually prevents the swept contact.
use super::*;

impl WeightedContact {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn loaded(
        &self,
        hit: &sweep::Hit,
        car: &ExplicitBeams,
        mass: f64,
        pos: &[DVec3],
        v: &[DVec3],
        pre: &[Vec<Vec3>],
        carrier: usize,
        (body, node): (usize, usize),
        panes: &[&WeightedContact],
    ) -> Option<(usize, DVec3, Vec<DVec3>)> {
        // The normal goes through the current point, so no artificial
        // torque even for an oblique approach to a moving triangle.
        // Tangential motion can cross a mesh edge before impact. Take
        // the closest orthogonal foot on the incident face or a neighbor.
        let incident = self.faces[hit.face];
        let (_, face, ids, normal, bary) = self
            .faces
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, f)| f.iter().any(|k| incident.contains(k)))
            .filter_map(|(face, ids)| {
                let [a, b, c] = ids.map(|k| {
                    let vertex = &self.vertices[k];
                    let [base, u, w] = vertex.basis(pos);
                    let t = u.normalize();
                    let n = u.cross(w).normalize();
                    let o = vertex.offset;
                    base + o.x * t + o.y * n.cross(t) + o.z * n
                });
                let n = (b - a).cross(c - a);
                let normal = n.normalize() * n.dot(hit.normal).signum();
                if !(a.dot(normal) < 0.) {
                    return None;
                }
                let bary =
                    [b.cross(c), c.cross(a), a.cross(b)].map(|w| w.dot(n) / n.length_squared());
                if !bary.iter().all(|w| w.is_finite() && *w >= 0.) {
                    return None;
                }
                Some((-a.dot(normal), face, ids, normal, bary))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))?;
        let mut row = vec![DVec3::ZERO; pos.len()];
        for (id, weight) in ids.into_iter().zip(bary) {
            let vertex = &self.vertices[id];
            vertex.scatter(vertex.basis(pos), -normal * weight, &mut row);
        }
        let mut inv = 1. / mass;
        let mut incoming = -normal.dot(pre[body][node].as_dvec3());
        let mut closing = 0.;
        for (k, &r) in row.iter().enumerate() {
            if r == DVec3::ZERO {
                continue;
            }
            inv += r.length_squared() / car.nodes[k].mass as f64;
            incoming -= r.dot(pre[carrier][k].as_dvec3());
            closing -= r.dot(v[k]);
        }
        // Only if the spring drives the point further into contact.
        // J=(incoming+closing)/inv gives zero centered impulse work.
        if !(closing > incoming && incoming + closing > 0.) {
            return None;
        }
        let j = (incoming + closing) / inv;
        let impulse = normal * j;
        let mut relative = v.to_vec();
        for (k, r) in row.iter_mut().enumerate() {
            if *r != DVec3::ZERO {
                *r *= j / car.nodes[k].mass as f64;
                relative[k] += *r;
            }
            relative[k] -= impulse / mass;
        }
        if panes
            .iter()
            .any(|p| p.first(pos, &relative, 0., STEP as f64).is_some())
        {
            return None;
        }
        Some((face, impulse, row))
    }
}
