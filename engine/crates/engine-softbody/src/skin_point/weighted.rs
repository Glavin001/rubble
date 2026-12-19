//! Elastic point tap on a complete weighted flexbody. CPU experiment for
//! isolated, transverse strikes on intact material. The skin has no mass.
//! Account for the turning frame as well as the translation of each vertex.
mod sweep;
use crate::explicit_beams::{ExplicitBeams, NODE_CONTACTER, NODE_IMMOVABLE, STEP};
use glam::{DVec3, Vec3};

#[derive(Debug, Clone)]
pub struct WeightedVertex {
    weights: Vec<(usize, DVec3)>,
    offset: DVec3,
}

// Derivative of normalization (symmetric, hence also its transpose).
fn unit_rate(x: DVec3, dx: DVec3) -> DVec3 {
    let n = x.normalize();
    (dx - n * n.dot(dx)) / x.length()
}

impl WeightedVertex {
    /// Weights of position and its two material derivatives. Preserve
    /// partition of unity when promoting the exported coefficients to f64.
    pub fn new(mut weights: Vec<(usize, DVec3)>, offset: DVec3) -> Option<Self> {
        let correction = DVec3::X - weights.iter().map(|w| w.1).sum::<DVec3>();
        if !offset.is_finite() || !correction.is_finite() || correction.abs().max_element() > 1e-5 {
            return None;
        }
        weights.first_mut()?.1 += correction;
        Some(Self { weights, offset })
    }

    fn basis(&self, q: &[DVec3]) -> [DVec3; 3] {
        let base = q[self.weights[0].0];
        let mut frame = [base, DVec3::ZERO, DVec3::ZERO];
        for &(i, w) in &self.weights {
            for k in 0..3 {
                frame[k] += (q[i] - base) * w[k];
            }
        }
        frame
    }

    // Transpose of d(p + ox*t + oy*(w × t) + oz*w) / d(nodes).
    fn scatter(&self, [_, u, v]: [DVec3; 3], force: DVec3, row: &mut [DVec3]) {
        let t = u.normalize();
        let w = u.cross(v).normalize();
        let o = self.offset;
        let dt = force * o.x + force.cross(w) * o.y;
        let dw = force * o.z + t.cross(force) * o.y;
        let dc = unit_rate(u.cross(v), dw);
        let du = unit_rate(u, dt) + v.cross(dc);
        let dv = dc.cross(u);
        for &(i, weight) in &self.weights {
            row[i] += force * weight.x + du * weight.y + dv * weight.z;
        }
    }
}

/// A single elastic tap. Time is in seconds from the start of this step.
#[derive(Clone, Copy, Debug)]
pub struct Tap {
    pub time: f64,
    pub impulse: DVec3,
    pub face: usize,
}

#[derive(Clone, Debug)]
pub struct WeightedContact {
    vertices: Vec<WeightedVertex>,
    faces: Vec<[usize; 3]>,
    beams: Vec<usize>,
    events: Vec<(usize, Tap)>,
}

impl WeightedContact {
    /// The first body carries this surface. All other bodies are free points.
    /// Refuse partial data, loss of a support or a cracked carrier.
    pub fn new(
        vertices: Vec<WeightedVertex>,
        faces: Vec<[usize; 3]>,
        beams: Vec<usize>,
    ) -> Option<Self> {
        if faces.is_empty()
            || beams.is_empty()
            || faces.iter().flatten().any(|&i| i >= vertices.len())
        {
            return None;
        }
        Some(Self {
            vertices,
            faces,
            beams,
            events: Vec::new(),
        })
    }

    pub fn last_tap(&self) -> Option<Tap> {
        self.events.last().map(|&(_, tap)| tap)
    }

    /// Loaded contacts in the last drift, in time order with point body indices.
    pub fn impacts(&self) -> &[(usize, Tap)] {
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
        let [car, probes @ ..] = bodies else {
            panic!("missing skin carrier")
        };
        assert!(!probes.is_empty());
        for probe in probes {
            assert!(probe.nodes.len() == 1 && probe.beams.is_empty() && probe.triangles.is_empty());
            let tip = probe.nodes[0];
            assert!(
                tip.has(NODE_CONTACTER)
                    && !tip.has(NODE_IMMOVABLE)
                    && !probe.is_retired(0)
                    && tip.mass > 0.
            );
        }
        assert!(
            self.beams.iter().all(|&i| !car.beams[i].broken),
            "weighted tap requires an intact pane"
        );
        for v in &self.vertices {
            for &(i, _) in &v.weights {
                assert!(
                    !car.is_retired(i)
                        && !car.nodes[i].has(NODE_IMMOVABLE)
                        && car.nodes[i].mass > 0.
                );
            }
        }
        // Preserve sub-step recoil in f64. x1 already includes free drift.
        let promote = |q: &[Vec<Vec3>]| {
            q[..bodies.len()]
                .iter()
                .map(|b| b.iter().map(|p| p.as_dvec3()).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        let mut x = promote(x0);
        let mut v = promote(vs);
        let h = f64::from(STEP);
        let mut elapsed = 0.;
        let mut departing = vec![false; bodies.len()];
        while elapsed < h {
            // Every kick invalidates all outstanding times of impact.
            let mut hits = vec![];
            let mut dt = h - elapsed;
            // Offset cancellation can shift equivalent roots by more than
            // an ulp of time. Resolve roots to 1 ps (5 pm at 5 m/s),
            // well below one f32 ulp of the 0.5 ms step.
            const TIE: f64 = 1e-12;
            for point in 1..bodies.len() {
                let relative =
                    |q: &[Vec<DVec3>]| q[0].iter().map(|p| *p - q[point][0]).collect::<Vec<_>>();
                // Do not count roundoff on the just-resolved two-sided root
                // as a new incoming strike from the opposite side.
                let start = if departing[point] { TIE } else { 0. };
                if let Some(hit) = self.first(&relative(&x), &relative(&v), start, h - elapsed) {
                    dt = dt.min(hit.time);
                    hits.push((point, hit));
                }
            }
            hits.retain(|(_, hit)| hit.time <= dt + TIE);
            if hits.is_empty() {
                break;
            }
            assert!(
                elapsed == 0. || elapsed + dt > elapsed,
                "unresolved repeated tap"
            );
            elapsed += dt;
            for (body, speeds) in x.iter_mut().zip(&v) {
                for (p, speed) in body.iter_mut().zip(speeds) {
                    *p += dt * *speed;
                }
            }
            departing.fill(false);
            let rows: Vec<_> = hits
                .into_iter()
                .map(|(point, hit)| {
                    departing[point] = true;
                    // Sum vertex contributions before multiplying rows. Vertices
                    // and even separate hit triangles may share support nodes.
                    let mut row = vec![DVec3::ZERO; x[0].len()];
                    for (j, w) in self.faces[hit.face].into_iter().zip(hit.bary) {
                        let vertex = &self.vertices[j];
                        vertex.scatter(vertex.basis(&x[0]), -hit.normal * w, &mut row);
                    }
                    (point, hit, row)
                })
                .collect();
            let impulses = reactions(bodies, &v, &rows);
            let mut delta = vec![DVec3::ZERO; x[0].len()];
            let mut kick = |body: usize, i: usize, dv: DVec3| {
                v[body][i] += dv;
                vs[body][i] = v[body][i].as_vec3();
                x1[body][i] += (dv * (h - elapsed)).as_vec3();
            };
            for ((point, hit, row), j) in rows.into_iter().zip(impulses) {
                if j == 0. {
                    continue;
                }
                let impulse = hit.normal * j;
                kick(point, 0, impulse / bodies[point].nodes[0].mass as f64);
                for (total, r) in delta.iter_mut().zip(row) {
                    *total += r * j;
                }
                self.events.push((
                    point,
                    Tap {
                        time: elapsed,
                        impulse,
                        face: hit.face,
                    },
                ));
            }
            for (i, impulse) in delta.into_iter().enumerate() {
                if impulse != DVec3::ZERO {
                    kick(0, i, impulse / car.nodes[i].mass as f64);
                }
            }
        }
    }
}

// Elastic normal law on all simultaneous contacts. Each point contributes
// to one diagonal. Carrier motion couples every pair through J M^-1 Jᵀ.
fn reactions(
    bodies: &[ExplicitBeams],
    v: &[Vec<DVec3>],
    rows: &[(usize, sweep::Hit, Vec<DVec3>)],
) -> crate::normal_system::Vector {
    use crate::normal_system::{active, LIMIT};
    assert!(rows.len() <= LIMIT, "too many simultaneous weighted taps");
    let mut a = [[0.; LIMIT]; LIMIT];
    let mut rhs = [0.; LIMIT];
    for (i, (point, hit, row)) in rows.iter().enumerate() {
        a[i][i] = 1. / bodies[*point].nodes[0].mass as f64;
        let mut closing = -v[*point][0].dot(hit.normal);
        for (k, &r) in row.iter().enumerate() {
            if r == DVec3::ZERO {
                continue;
            }
            closing -= r.dot(v[0][k]);
            for j in 0..=i {
                a[i][j] += r.dot(rows[j].2[k]) / bodies[0].nodes[k].mass as f64;
                a[j][i] = a[i][j];
            }
        }
        assert!(closing > 0.);
        rhs[i] = 2. * closing;
    }
    active(&a, &rhs[..rows.len()]).expect("uncertified weighted tap reaction")
}

#[cfg(test)]
mod tests;
