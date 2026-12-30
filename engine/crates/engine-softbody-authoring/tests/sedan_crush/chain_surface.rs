//! Directed edges through live triangles on different cars, at the
//! *offset* collision positions. Snapshot check only, no continuous claim.
//! Include as a sibling module of chain.rs and evaluate live(&scene.vehicles)
//! each tick to remove the sparse recording's time and topology ambiguity.
use engine_softbody::explicit_beams::ExplicitBeams;
use engine_softbody::explicit_contact::contact_surface_positions;
use glam::{DVec3 as V, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub source: usize,
    pub edge: [usize; 2],
    pub target: usize,
    pub face: usize,
    pub nodes: [usize; 3],
    pub point: V,
    /// Shorter endpoint distance normal to the target plane, metres.
    /// A straddle measure, not a solid-body penetration depth.
    pub straddle: f64,
}

#[derive(Clone, Copy)]
struct Bounds(V, V);

impl Bounds {
    fn new(points: impl IntoIterator<Item = V>) -> Self {
        let mut b = Self(V::splat(f64::INFINITY), V::splat(f64::NEG_INFINITY));
        for p in points {
            b.0 = b.0.min(p);
            b.1 = b.1.max(p);
        }
        b
    }
    fn touches(self, b: Self) -> bool {
        self.0.cmple(b.1).all() && b.0.cmple(self.1).all()
    }
}

pub struct Skin {
    pub points: Vec<V>,
    faces: Vec<(Bounds, usize, [usize; 3])>,
    edges: Vec<(Bounds, [usize; 2])>,
    bounds: Bounds,
}
impl Skin {
    pub fn new(xyz: Vec<Vec3>, tris: impl IntoIterator<Item = (usize, [u32; 3])>) -> Self {
        let points: Vec<_> = xyz.iter().map(|p| p.as_dvec3()).collect();
        assert!(!points.is_empty() && points.iter().all(|p| p.is_finite()));
        let mut raw = Vec::new();
        let mut faces = Vec::new();
        for (id, tri) in tris {
            let nodes = tri.map(|k| k as usize);
            faces.push((Bounds::new(nodes.map(|i| points[i])), id, nodes));
            for i in 0..3 {
                let (a, b) = (nodes[i], nodes[(i + 1) % 3]);
                raw.push([a.min(b), a.max(b)]);
            }
        }
        raw.sort_unstable();
        raw.dedup();
        let edges = raw
            .into_iter()
            .map(|e| (Bounds::new(e.map(|i| points[i])), e))
            .collect();
        let bounds = Bounds::new(faces.iter().flat_map(|(b, _, _)| [b.0, b.1]));
        Self {
            points,
            faces,
            edges,
            bounds,
        }
    }
}

/// Evaluate every car, including torn pieces still carried in its body.
/// Use the published collision vertices and actual momentary face mask.
pub fn live(cars: &[ExplicitBeams]) -> Vec<Hit> {
    let skins: Vec<_> = cars
        .iter()
        .map(|car| {
            let xyz = contact_surface_positions(car)
                .into_iter()
                .map(|p| car.origin + p)
                .collect();
            Skin::new(
                xyz,
                car.triangles.iter().enumerate().filter_map(|(i, t)| {
                    (!car.tri_torn(i)
                        && !car.tri_anti_only(i)
                        && t.nodes.iter().all(|&j| !car.is_retired(j as usize)))
                    .then_some((i, t.nodes))
                }),
            )
        })
        .collect();
    measure(&skins)
}

// No depth or proximity threshold. Require opposite signs at the
// endpoints and a strictly interior crossing using signed tetrahedra.
// A contact on the rim, coplanar overlap or an endpoint touch is not a cut.
fn crossing([p, q]: [V; 2], [a, b, c]: [V; 3]) -> Option<(V, f64)> {
    let n = (b - a).cross(c - a);
    let (s, t) = (n.dot(p - a), n.dot(q - a));
    if s * t >= 0. {
        return None;
    }
    let side = |x: V, y: V| (q - p).dot((x - p).cross(y - p));
    let (u, v, w) = (side(a, b), side(b, c), side(c, a));
    if !(u.min(v).min(w) > 0. || u.max(v).max(w) < 0.) {
        return None;
    }
    Some((p.lerp(q, s / (s - t)), s.abs().min(t.abs()) / n.length()))
}

pub fn measure(skins: &[Skin]) -> Vec<Hit> {
    let mut hits = Vec::new();
    for (source, a) in skins.iter().enumerate() {
        for (target, b) in skins.iter().enumerate() {
            if source == target || !a.bounds.touches(b.bounds) {
                continue;
            }
            for &(bounds, edge) in &a.edges {
                if !bounds.touches(b.bounds) {
                    continue;
                }
                let segment = edge.map(|j| a.points[j]);
                for &(other, face, nodes) in &b.faces {
                    if !bounds.touches(other) {
                        continue;
                    }
                    if let Some((point, straddle)) = crossing(segment, nodes.map(|k| b.points[k])) {
                        hits.push(Hit {
                            source,
                            edge,
                            target,
                            face,
                            nodes,
                            point,
                            straddle,
                        });
                    }
                }
            }
        }
    }
    hits
}
