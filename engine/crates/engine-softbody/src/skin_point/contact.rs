//! First impact of an isolated point against an outward oriented, curved
//! patch. The rest facets are bounded by the normal prism of a carrier.
//! Intersect then clip the witness, avoiding a second tessellation.
//! The carrier can translate until first contact. The reaction can rotate
//! and deform it, so subsequent contact needs a coupled moving-patch solve.
use super::{frame, SkinPoint};
use crate::explicit_beams::{ExplicitBeams, NODE_CONTACTER, NODE_IMMOVABLE, STEP};
use glam::{DVec3, Vec3};

#[derive(Clone, Debug)]
pub struct ProbeContact {
    carrier: usize,
    face: usize,
    ids: [usize; 3],
    rest: [DVec3; 3],
    facets: Vec<[DVec3; 3]>,
    consumed: bool,
    impact: Option<(f64, f64)>,
}

impl ProbeContact {
    /// Register a single patch in world coordinates at rest. Supply
    /// consistently wound triangles. Only its outer side is active.
    /// For an isolated drop test with one free point and one carrier.
    pub fn new(
        bodies: &[ExplicitBeams],
        carrier: usize,
        face: usize,
        facets: Vec<[DVec3; 3]>,
    ) -> Self {
        let v = &bodies[carrier];
        let ids = v.triangles[face].nodes.map(|i| i as usize);
        let rest = ids.map(|i| (v.origin + v.nodes[i].pos).as_dvec3());
        assert!(frame(rest).is_some());
        assert!(!facets.is_empty() && facets.iter().flatten().all(|p| p.is_finite()));
        Self {
            carrier,
            face,
            ids,
            rest,
            facets,
            consumed: false,
            impact: None,
        }
    }

    /// Seconds within the impact step, normal impulse in N s.
    pub fn impact(&self) -> Option<(f64, f64)> {
        self.impact
    }

    fn first(&self, tip: DVec3, relative: DVec3) -> Option<(f64, SkinPoint, DVec3)> {
        let n = frame(self.rest)?.0;
        self.facets
            .iter()
            .filter_map(|&[a, b, c]| {
                let normal = (b - a).cross(c - a).try_normalize()?;
                let closing = -normal.dot(relative);
                if closing <= 0. || normal.dot(n) <= 0. {
                    return None;
                }
                let time = (tip - a).dot(normal) / closing;
                if !(0.0..=STEP as f64).contains(&time) {
                    return None;
                }
                let p = tip + time * relative;
                if ![(a, b), (b, c), (c, a)]
                    .into_iter()
                    .all(|(u, v)| (v - u).cross(p - u).dot(normal) >= 0.)
                {
                    return None;
                }
                Some((time, SkinPoint::bind(self.rest, p)?, normal))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }

    pub(crate) fn respond(
        &mut self,
        bodies: &[ExplicitBeams],
        x0: &[Vec<Vec3>],
        x1: &mut [Vec<Vec3>],
        vs: &mut [Vec<Vec3>],
    ) {
        if self.consumed {
            return;
        }
        let c = self.carrier;
        let v = &bodies[c];
        assert_eq!(v.triangles[self.face].nodes.map(|i| i as usize), self.ids);
        if v.tri_torn(self.face)
            || v.tri_anti_only(self.face)
            || self.ids.iter().any(|&i| v.is_retired(i))
        {
            self.consumed = true;
            return;
        }
        let mut points = bodies.iter().enumerate().filter(|(i, b)| {
            *i != c
                && b.nodes.len() == 1
                && b.beams.is_empty()
                && b.triangles.is_empty()
                && !b.is_retired(0)
                && b.nodes[0].has(NODE_CONTACTER)
        });
        let Some((probe, b)) = points.next() else {
            return;
        };
        assert!(
            points.next().is_none(),
            "multiple free points need a coupled solve"
        );
        assert!(
            !b.nodes[0].has(NODE_IMMOVABLE)
                && self.ids.iter().all(|&i| !v.nodes[i].has(NODE_IMMOVABLE))
        );
        let x = self.ids.map(|i| x0[c][i].as_dvec3());
        let velocity = self.ids.map(|i| vs[c][i].as_dvec3());
        let translation = x[0] - self.rest[0];
        assert!(
            (0..3).all(|i| velocity[i] == velocity[0]
                && (x[i] - self.rest[i] - translation).length() < 1e-6),
            "first impact supports translating carriers only: {velocity:?} {x:?} {:?}",
            self.rest
        );
        let tip = x0[probe][0].as_dvec3() - translation;
        let vp = vs[probe][0].as_dvec3();
        let Some((time, sample, normal)) = self.first(tip, vp - velocity[0]) else {
            return;
        };
        let row = sample.normal_row(x, normal).unwrap();
        let m = self.ids.map(|i| v.nodes[i].mass as f64);
        let mp = b.nodes[0].mass as f64;
        let j = row.elastic_impulse(row.speed(vp, velocity), mp, m).unwrap();
        let mut apply = |body: usize, i: usize, dv: DVec3| {
            vs[body][i] += dv.as_vec3();
            x1[body][i] += ((STEP as f64 - time) * dv).as_vec3();
        };
        apply(probe, 0, j * row.outward / mp);
        for k in 0..3 {
            apply(c, self.ids[k], j * row.reaction[k] / m[k]);
        }
        self.impact = Some((time, j));
        self.consumed = true;
    }
}

// The patch is larger than its owner. Test clipping, absence after owner
// fracture, orientation, two competing depths and translating support.
#[test]
fn live_owner_and_earliest_surface() {
    use crate::explicit_beams::{Node, Triangle};
    let node = |pos: Vec3| Node {
        pos,
        vel: Vec3::ZERO,
        force: Vec3::ZERO,
        mass: 1.,
        friction: 0.,
        flags: NODE_CONTACTER,
    };
    let mut support = ExplicitBeams::empty(Default::default());
    support.nodes = vec![node(Vec3::ZERO), node(Vec3::X), node(Vec3::Y)];
    support.triangles.push(Triangle {
        nodes: [0, 1, 2],
        wait: 0,
        idle: 0,
    });
    support.finish();
    let mut probe = ExplicitBeams::empty(Default::default());
    probe.nodes.push(node(Vec3::new(0.25, 0.25, 0.101)));
    probe.finish();
    let mut bodies = [probe, support];
    let patch = |z| [DVec3::ZERO, 2. * DVec3::X, 2. * DVec3::Y].map(|p| p + z * DVec3::Z);
    let [a, b, c] = patch(0.1005);
    let sensor = ProbeContact::new(&bodies, 1, 0, vec![patch(0.0995), [a, c, b], patch(0.1)]);
    let speed = -4. * DVec3::Z;
    assert!(sensor.first(DVec3::new(0.6, 0.6, 0.101), speed).is_none());
    assert!(sensor.first(DVec3::new(0.3, 0.3, 0.103), speed).is_none());
    let q = Vec3::new(0.5, -0.25, 0.125);
    let drift = Vec3::new(1., 2., 3.);
    let x = bodies
        .each_ref()
        .map(|v| v.nodes.iter().map(|n| n.pos + q).collect::<Vec<_>>());
    let vel = [vec![drift + speed.as_vec3()], vec![drift; 3]];
    let free = [0, 1].map(|i| {
        x[i].iter()
            .zip(&vel[i])
            .map(|(&p, &v)| p + v * STEP)
            .collect::<Vec<_>>()
    });
    for broken in [false, true] {
        bodies[1].tri_dead = vec![broken];
        let mut trial = sensor.clone();
        let (mut end, mut vs) = (free.clone(), vel.clone());
        trial.respond(&bodies, &x, &mut end, &mut vs);
        if broken {
            assert_eq!(trial.impact(), None);
            assert_eq!((end, vs), (free.clone(), vel.clone()));
        } else {
            // Normal barycentrics (1/2,1/4,1/4), four unit masses.
            let (t, j) = trial.impact().unwrap();
            assert!((t - 0.00025).abs() < 1e-7);
            assert!((j - 8. / 1.375).abs() < 1e-10);
            assert!((vs[0][0] - vel[0][0] - j as f32 * Vec3::Z).length() < 1e-6);
        }
    }
}
