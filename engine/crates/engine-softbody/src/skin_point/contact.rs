//! Successive impacts of isolated points against an outward oriented, curved
//! patch. Up to eight independent probes can strike together. The rest
//! facets are bounded by the normal prism of a carrier.
//! Intersect then clip the witness, avoiding a second tessellation.
//! The carrier may turn and stretch during drift. Sustained pressure
//! requires a separate solve.
mod joined;
mod sweep;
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
    events: Vec<(usize, f64, f64)>,
    joined: Option<joined::Joint>,
}

impl ProbeContact {
    /// Register a single patch in world coordinates at rest. Supply
    /// consistently wound triangles. Only its outer side is active.
    /// For an isolated drop test with free points and one carrier.
    /// Use zero-radius point particles for contact on the carrier plane.
    /// More than eight simultaneous contacts and sustained loads are unsupported.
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
            events: Vec::new(),
            joined: None,
        }
    }

    /// First event in the last drift, as seconds from start and N s.
    pub fn impact(&self) -> Option<(f64, f64)> {
        self.events.first().map(|&(_, t, j)| (t, j))
    }

    /// All isolated strikes in the last drift, in chronological order.
    /// The fields are point body index, seconds from start and N s.
    pub fn impacts(&self) -> &[(usize, f64, f64)] {
        &self.events
    }

    pub(crate) fn respond(
        &mut self,
        bodies: &[ExplicitBeams],
        x0: &[Vec<Vec3>],
        x1: &mut [Vec<Vec3>],
        vs: &mut [Vec<Vec3>],
    ) {
        self.events.clear();
        let c = self.carrier;
        let v = &bodies[c];
        assert_eq!(v.triangles[self.face].nodes.map(|i| i as usize), self.ids);
        if let Some(joint) = self.joined.as_ref() {
            joint.check(v);
            let first = |x, velocity, p, vp, t| joint.first(&self.facets, x, velocity, p, vp, t);
            solve(
                &mut self.events,
                self.carrier,
                joint.ids,
                bodies,
                x0,
                x1,
                vs,
                first,
            );
        } else if !v.tri_torn(self.face)
            && !v.tri_anti_only(self.face)
            && !self.ids.iter().any(|&i| v.is_retired(i))
        {
            let first = |x, velocity, p, vp, t| {
                sweep::first(self.rest, &self.facets, x, velocity, p, vp, t)
            };
            solve(
                &mut self.events,
                self.carrier,
                self.ids,
                bodies,
                x0,
                x1,
                vs,
                first,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve<const N: usize>(
    events: &mut Vec<(usize, f64, f64)>,
    c: usize,
    ids: [usize; N],
    bodies: &[ExplicitBeams],
    x0: &[Vec<Vec3>],
    x1: &mut [Vec<Vec3>],
    vs: &mut [Vec<Vec3>],
    first: impl Fn([DVec3; N], [DVec3; N], DVec3, DVec3, f64) -> Option<(f64, super::NormalRow<N>)>,
) {
    use crate::normal_system::{active, LIMIT};
    let v = &bodies[c];
    let mut points: Vec<_> = bodies
        .iter()
        .enumerate()
        .filter(|(i, b)| {
            *i != c
                && b.nodes.len() == 1
                && b.beams.is_empty()
                && b.triangles.is_empty()
                && !b.is_retired(0)
                && b.nodes[0].has(NODE_CONTACTER)
        })
        .map(|(i, b)| {
            assert!(!b.nodes[0].has(NODE_IMMOVABLE));
            (
                i,
                x0[i][0].as_dvec3(),
                vs[i][0].as_dvec3(),
                b.nodes[0].mass as f64,
            )
        })
        .collect();
    if points.is_empty() {
        return;
    }
    assert!(ids.iter().all(|&i| !v.nodes[i].has(NODE_IMMOVABLE)));
    let mut x = ids.map(|i| x0[c][i].as_dvec3());
    let mut velocity = ids.map(|i| vs[c][i].as_dvec3());
    let m = ids.map(|i| v.nodes[i].mass as f64);
    let mut elapsed = 0.;
    // A reaction changes the pose and speed seen by every remaining
    // point. Advance only to the earliest strike, then re-query the
    // unspent interval from that state. Never rewind a drift.
    while elapsed < STEP as f64 {
        let remaining = STEP as f64 - elapsed;
        let mut hits: Vec<_> = points
            .iter()
            .enumerate()
            .filter_map(|(k, &(_, tip, vp, _))| {
                first(x, velocity, tip, vp, remaining).map(|(dt, row)| (dt, k, row))
            })
            .collect();
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        let Some(&(dt, _, _)) = hits.first() else {
            break;
        };
        assert!(
            events.is_empty() || elapsed + dt > elapsed,
            "sustained skin contact"
        );
        // Only group roots indistinguishable at the precision of the sweep.
        // Later hits have to be swept again against the recoiling carrier.
        let count = hits.partition_point(|h| h.0 - dt <= 64. * f64::EPSILON * remaining);
        let group = &hits[..count];
        assert!(count <= LIMIT, "more than {LIMIT} simultaneous skin probes");
        let mut impulses = [0.; LIMIT];
        if let &[(_, k, row)] = group {
            let (_, _, vp, mp) = points[k];
            impulses[0] = row.elastic_impulse(row.speed(vp, velocity), mp, m).unwrap();
        } else {
            // Elastic reflection on the loaded normals. Distinct free probes
            // couple only through the shared carrier nodes. A contact that
            // opens under the others' impulses must never pull on its probe.
            let mut a = [[0.; LIMIT]; LIMIT];
            let mut rhs = [0.; LIMIT];
            for (i, &(_, k, row)) in group.iter().enumerate() {
                let (_, _, vp, mp) = points[k];
                rhs[i] = -2. * row.speed(vp, velocity);
                for (j, &(_, _, other)) in group[..=i].iter().enumerate() {
                    let shared = (0..N)
                        .map(|u| row.reaction[u].dot(other.reaction[u]) / m[u])
                        .sum::<f64>();
                    a[i][j] = shared + if i == j { 1. / mp } else { 0. };
                    a[j][i] = a[i][j];
                }
            }
            impulses = active(&a, &rhs[..count]).expect("uncertified skin reaction");
        }
        elapsed += dt;
        for (_, p, speed, _) in &mut points {
            *p += dt * *speed
        }
        let mut carrier_dv = [DVec3::ZERO; N];
        for (&(_, k, row), j) in group.iter().zip(impulses) {
            if j == 0. {
                continue;
            }
            let (probe, _, vp, mp) = &mut points[k];
            let dv = j * row.outward / *mp;
            *vp += dv;
            x1[*probe][0] += ((STEP as f64 - elapsed) * dv).as_vec3();
            for i in 0..N {
                carrier_dv[i] += j * row.reaction[i] / m[i];
            }
            events.push((*probe, elapsed, j));
        }
        for i in 0..N {
            x[i] += dt * velocity[i];
            velocity[i] += carrier_dv[i];
            x1[c][ids[i]] += ((STEP as f64 - elapsed) * carrier_dv[i]).as_vec3();
        }
    }
    if !events.is_empty() {
        for (i, _, vp, _) in points {
            vs[i][0] = vp.as_vec3();
        }
        for (i, speed) in ids.into_iter().zip(velocity) {
            vs[c][i] = speed.as_vec3();
        }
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
    let first = |p| {
        sweep::first(
            sensor.rest,
            &sensor.facets,
            sensor.rest,
            [DVec3::ZERO; 3],
            p,
            speed,
            STEP as f64,
        )
    };
    assert!(first(DVec3::new(0.6, 0.6, 0.101)).is_none());
    assert!(first(DVec3::new(0.3, 0.3, 0.103)).is_none());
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

#[cfg(test)]
mod moving;
