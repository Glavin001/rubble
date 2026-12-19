//! One continuous material chart across a pair of intact faces.
//! The edge AB and the opposite vertices C,D define a common thickness
//! direction normalize(AB × DC), the area-weighted sum of both face normals.
//! On AB a material point is (1-u)A+uB+h*n from either side, at all times.
use super::super::NormalRow;
use super::{sweep, ExplicitBeams, ProbeContact};
use glam::{DMat3, DVec3};

type Quad = [DVec3; 4];
const SIDES: [[usize; 3]; 2] = [[0, 1, 2], [1, 0, 3]];

#[derive(Clone, Debug)]
pub(super) struct Joint {
    pub ids: [usize; 4],
    faces: [usize; 2],
    rest: Quad,
}
fn area([a, b, c, d]: Quad) -> DVec3 {
    (b - a).cross(c - d)
}
fn basis(q: Quad, [a, b, c]: [usize; 3]) -> DMat3 {
    let m = DMat3::from_cols(q[b] - q[a], q[c] - q[a], area(q).normalize());
    assert!(
        m.determinant() > 0.,
        "folded carrier outside common material chart"
    );
    m
}

impl ProbeContact {
    /// Extend an isolated patch over an adjacent support. Both world-space
    /// rest triangles must be live and oppositely wound along the edge.
    /// This trial supports an intact joined pane only. Rebinding fragments
    /// without a discontinuity requires a separate fracture model.
    pub fn with_neighbor(mut self, bodies: &[ExplicitBeams], face: usize) -> Self {
        assert!(self.joined.is_none(), "one shared edge supported");
        let body = &bodies[self.carrier];
        let next = body.triangles[face].nodes.map(|i| i as usize);
        let mut left = self.ids;
        let k = left
            .iter()
            .position(|id| !next.contains(id))
            .expect("duplicate faces");
        left.rotate_left((k + 1) % 3);
        let [a, b, c] = left;
        let i = next
            .iter()
            .position(|&n| n == b)
            .expect("faces must share an edge");
        assert_eq!(
            next[(i + 1) % 3],
            a,
            "faces must share an oppositely wound edge"
        );
        let ids = [a, b, c, next[(i + 2) % 3]];
        let rest = ids.map(|i| (body.origin + body.nodes[i].pos).as_dvec3());
        let joint = Joint {
            ids,
            faces: [self.face, face],
            rest,
        };
        joint.check(body);
        for side in SIDES {
            basis(rest, side);
        }
        self.joined = Some(joint);
        self
    }
}

impl Joint {
    pub(super) fn check(&self, body: &ExplicitBeams) {
        for (side, t) in SIDES.into_iter().zip(self.faces) {
            let tri = body.triangles[t].nodes.map(|i| i as usize);
            let [a, b, c] = side.map(|j| self.ids[j]);
            assert!([[a, b, c], [b, c, a], [c, a, b]].contains(&tri));
            assert!(
                !body.tri_torn(t)
                    && !body.tri_anti_only(t)
                    && tri.iter().all(|&i| !body.is_retired(i)),
                "joined chart requires intact carriers"
            );
        }
    }
    pub(super) fn first(
        &self,
        facets: &[[DVec3; 3]],
        x: Quad,
        v: Quad,
        p: DVec3,
        vp: DVec3,
        duration: f64,
    ) -> Option<(f64, NormalRow<4>)> {
        let edge = |i: usize, j: usize| [x[i] - x[j], duration * (v[i] - v[j])];
        let director = sweep::cross(edge(1, 0), edge(2, 3));
        SIDES
            .into_iter()
            .filter_map(|side| {
                let rest = side.map(|i| self.rest[i]);
                let mat = basis(self.rest, side);
                let drift = sweep::Drift::new(
                    side.map(|i| x[i]),
                    side.map(|i| v[i]),
                    p,
                    vp,
                    duration,
                    Some(director),
                );
                drift.hit(rest, facets, mat, duration, |s, point, outward| {
                    let coords = mat.inverse() * (point - rest[0]);
                    let pose = [0, 1, 2, 3].map(|i| x[i] + s * duration * v[i]);
                    let r = row(pose, side, coords, outward.normalize())?;
                    (r.speed(vp, v) < 0.).then_some(r)
                })
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }
}

// Differentiate the normalized cross product once. The moment arm h
// applies even on the seam, and acts on both sides of the support.
fn row(q: Quad, side: [usize; 3], coords: DVec3, outward: DVec3) -> Option<NormalRow<4>> {
    let [u, v, h] = coords.to_array();
    let weights = [1. - u - v, u, v];
    if weights.iter().any(|&w| w < -32. * f64::EPSILON) {
        return None;
    }
    let n = area(q).normalize();
    let r = (outward - n * n.dot(outward)) * (h / area(q).length());
    let e = (q[2] - q[3]).cross(r);
    let f = r.cross(q[1] - q[0]);
    let mut reaction = [e, -e, -f, f];
    for (k, w) in side.into_iter().zip(weights) {
        reaction[k] -= w * outward
    }
    let point = q[side[0]] + basis(q, side) * coords;
    Some(NormalRow {
        point,
        outward,
        reaction,
    })
}

// At the midpoint of a ridge, the old normal prisms on the two
// faces both miss p. A unit impulse (0, 3/5, 4/5) applied 10 mm above
// the edge carries a 6 mm moment about AB. Only a vertical force pair
// of ±0.03 on the opposite corners 200 mm apart can balance it.
#[test]
fn shared_edge_force_couple_at_touch() {
    use glam::DVec3 as V;
    let rest = [
        -0.1 * V::X,
        0.1 * V::X,
        V::new(0., 0.1, -0.02),
        V::new(0., -0.1, -0.02),
    ];
    let p = 0.01 * V::Z;
    let n = V::new(0., 0.6, 0.8);
    let expected = [-0.5 * n, -0.5 * n, 0.03 * V::Z, -0.03 * V::Z];
    let joint = Joint {
        ids: [0, 1, 2, 3],
        faces: [0, 1],
        rest,
    };
    for side in SIDES {
        assert!(super::SkinPoint::bind(side.map(|i| rest[i]), p).is_none());
    }
    // One inclined visual facet spanning both faces.
    let facet = [
        V::new(-0.1, -0.1, 0.085),
        V::new(0.1, -0.1, 0.085),
        V::new(0., 0.1, -0.065),
    ];
    let vp = -5. * V::Z;
    for rate in [-20., 0., 20.] {
        let v = [V::ZERO, V::ZERO, rate * V::Z, -rate * V::Z];
        let t = 0.0002;
        let x = [0, 1, 2, 3].map(|i| rest[i] - t * v[i]);
        let (time, hit) = joint.first(&[facet], x, v, p - t * vp, vp, 0.0005).unwrap();
        assert!((time - t).abs() < 1e-12);
        assert!(hit.point.distance(p) < 1e-12 && hit.outward.distance(n) < 1e-12);
        let closing = 4. - 0.06 * rate;
        let j = hit
            .elastic_impulse(hit.speed(vp, v), 0.005, [0.1; 4])
            .unwrap();
        assert!((j - 2. * closing / (200. + 10. * (0.5 + 2. * 0.03 * 0.03))).abs() < 1e-12);
        let mut dp = n;
        let mut dl = p.cross(n);
        let delta = j * n / 0.005;
        let mut work = 0.0025 * delta.dot(2. * vp + delta);
        for i in 0..4 {
            assert!(hit.reaction[i].distance(expected[i]) < 1e-12);
            dp += hit.reaction[i];
            dl += rest[i].cross(hit.reaction[i]);
            let dv = j * hit.reaction[i] / 0.1;
            work += 0.05 * dv.dot(2. * v[i] + dv);
        }
        assert!(dp.length() < 1e-12 && dl.length() < 1e-12 && work.abs() < 1e-12);
    }
}

#[test]
fn both_sides_track_the_same_moving_ridge() {
    use glam::DVec3 as V;
    // Tilting, asymmetric, stretching, with non-axis-aligned motion.
    for step in 0..=100 {
        let t = f64::from(step) / 100.;
        let x = [
            V::new(-1., 0.1 * t, 0.),
            V::new(1. + 0.2 * t, 0., -0.2 * t),
            V::new(0.1, 1., t - 0.4),
            V::new(0., -1. - 0.1 * t, -0.25 * t),
        ];
        for i in 0..=16 {
            let u = f64::from(i) / 16.;
            let [l, r] = SIDES;
            let normal = V::new(0.12, -0.15, 1.).normalize();
            for h in [-0.02, 0., 0.05] {
                let a = row(x, l, V::new(u, 0., h), normal).unwrap();
                let b = row(x, r, V::new(1. - u, 0., h), normal).unwrap();
                assert!(a.point.distance(b.point) < 1e-12);
                for k in 0..4 {
                    assert!(a.reaction[k].distance(b.reaction[k]) < 1e-12)
                }
            }
        }
    }
}
