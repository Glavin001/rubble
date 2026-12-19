//! Elastic point tap on a complete weighted flexbody. CPU experiment for
//! isolated, transverse strikes on intact material. The skin has no mass.
//! Account for the turning frame as well as the translation of each vertex.
mod aperture;
mod load;
mod publication;
mod sweep;
mod tempered;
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

    pub(super) fn basis(&self, q: &[DVec3]) -> [DVec3; 3] {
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
    /// Index of the contact point in the striking body.
    pub node: usize,
}

#[derive(Clone, Debug)]
pub struct WeightedContact {
    vertices: Vec<WeightedVertex>,
    faces: Vec<[usize; 3]>,
    beams: Vec<usize>,
    release: Option<f32>,
    shattered: bool,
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
            release: None,
            shattered: false,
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
        let mut events = std::mem::take(&mut self.events);
        events.clear();
        assert!(bodies.len() > 1 && bodies[1..].iter().all(free_point));
        assert!(
            self.intact(&bodies[0]),
            "weighted tap requires an intact pane"
        );
        solve(
            &[self],
            0,
            bodies,
            x0,
            x1,
            vs,
            None,
            None,
            &mut events,
            |_, _, _, _| false,
        );
        self.events = events;
    }

    pub(super) fn temper(&mut self, strain: f32) {
        self.release = Some(strain);
    }

    fn intact(&self, car: &ExplicitBeams) -> bool {
        !self.shattered && self.holds(&car.beams) && self.supported(car)
    }

    fn holds(&self, beams: &[crate::explicit_beams::Beam]) -> bool {
        self.beams.iter().all(|&i| {
            beams.get(i).is_some_and(|b| {
                !b.broken
                    && self.release.is_none_or(|limit| {
                        (b.rest - b.rest0).abs() / b.rest0.abs().max(1e-6) <= limit
                    })
            })
        })
    }

    fn supported(&self, car: &ExplicitBeams) -> bool {
        self.vertices.iter().all(|v| {
            v.weights.iter().all(|&(i, _)| {
                car.nodes
                    .get(i)
                    .is_some_and(|n| !car.is_retired(i) && !n.has(NODE_IMMOVABLE) && n.mass > 0.)
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    /// A single carrier and point contacts on particle or beam probes. Retire a fractured
    /// pane before the sweep. Ordinary frame contact remains active.
    pub(crate) fn imported(
        bodies: &[ExplicitBeams],
        x0: &[Vec<Vec3>],
        x1: &mut [Vec<Vec3>],
        vs: &mut [Vec<Vec3>],
        pre: &[Vec<Vec3>],
        offsets: &[Vec<Vec3>],
        events: &mut Vec<(usize, Tap)>,
        blocked: impl Fn((usize, usize), f64, &[Vec<Vec3>], &[Vec<Vec3>]) -> bool,
    ) {
        let Some(carrier) = bodies.iter().position(|b| !b.laminates.is_empty()) else {
            return;
        };
        let car = &bodies[carrier];
        // Multiple carriers would need joint earliest-hit selection.
        if bodies[carrier + 1..]
            .iter()
            .any(|b| !b.laminates.is_empty())
        {
            return;
        }
        let panes: Vec<_> = car
            .laminates
            .iter()
            .map(|p| p.as_ref())
            .filter(|p| p.intact(car))
            .collect();
        if panes.is_empty() {
            return;
        }
        // Material bindings reference physical nodes. Remove paint offsets
        // only from the sweep input, leaving the frame CCD coordinates intact.
        let mut nodes = x0[..bodies.len()].to_vec();
        for (body, shifts) in nodes.iter_mut().zip(offsets) {
            for (p, shift) in body.iter_mut().zip(shifts) {
                *p -= *shift;
            }
        }
        solve(
            &panes,
            carrier,
            bodies,
            &nodes,
            x1,
            vs,
            Some(offsets),
            Some(pre),
            events,
            blocked,
        );
    }
}

fn connected(b: &ExplicitBeams, i: usize) -> bool {
    b.beams
        .iter()
        .any(|beam| !beam.broken && (beam.a as usize == i || beam.b as usize == i))
}

fn free_point(b: &ExplicitBeams) -> bool {
    b.nodes.len() == 1
        && b.beams.is_empty()
        && b.triangles.is_empty()
        && b.nodes[0].has(NODE_CONTACTER)
        && !b.nodes[0].has(NODE_IMMOVABLE)
        && !b.is_retired(0)
        && b.nodes[0].mass > 0.
}

#[allow(clippy::too_many_arguments)]
fn solve(
    panes: &[&WeightedContact],
    carrier: usize,
    bodies: &[ExplicitBeams],
    x0: &[Vec<Vec3>],
    x1: &mut [Vec<Vec3>],
    vs: &mut [Vec<Vec3>],
    offsets: Option<&[Vec<Vec3>]>,
    pre: Option<&[Vec<Vec3>]>,
    events: &mut Vec<(usize, Tap)>,
    blocked: impl Fn((usize, usize), f64, &[Vec<Vec3>], &[Vec<Vec3>]) -> bool,
) {
    let car = &bodies[carrier];
    // Beam forces have already kicked the nodes. During this drift
    // each eligible point has its own inverse mass. A triangle shell
    // also needs edge contact and a joint solve, outside this adapter.
    let points: Vec<_> = bodies
        .iter()
        .enumerate()
        .filter(|(b, body)| *b != carrier && body.triangles.is_empty())
        .flat_map(|(b, body)| {
            body.nodes.iter().enumerate().filter_map(move |(i, n)| {
                (n.has(NODE_CONTACTER)
                    && !n.has(NODE_IMMOVABLE)
                    && !body.is_retired(i)
                    && n.mass > 0.)
                    .then_some((b, i))
            })
        })
        .collect();
    if points.is_empty() {
        return;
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
    let mut departing = vec![false; points.len()];
    while elapsed < h {
        // Every kick invalidates all outstanding times of impact.
        let mut hits = vec![];
        let mut dt = h - elapsed;
        // Offset cancellation can shift equivalent roots by more than
        // an ulp of time. Resolve roots to 1 ps (5 pm at 5 m/s),
        // well below one f32 ulp of the 0.5 ms step.
        const TIE: f64 = 1e-12;
        for (point, &(body, node)) in points.iter().enumerate() {
            let relative = |q: &[Vec<DVec3>]| {
                q[carrier]
                    .iter()
                    .map(|p| *p - q[body][node])
                    .collect::<Vec<_>>()
            };
            // Do not count roundoff on the just-resolved two-sided root
            // as a new incoming strike from the opposite side.
            let start = if departing[point] { TIE } else { 0. };
            let (pos, vel) = (relative(&x), relative(&v));
            if let Some((pane, hit)) = panes
                .iter()
                .filter_map(|pane| {
                    pane.first(&pos, &vel, start, h - elapsed)
                        .map(|hit| (pane, hit))
                })
                .min_by(|a, b| a.1.time.total_cmp(&b.1.time))
            {
                if blocked((body, node), h - elapsed - hit.time, x1, vs) {
                    continue;
                }
                dt = dt.min(hit.time);
                hits.push((point, pane, hit));
            }
        }
        hits.retain(|(_, _, hit)| hit.time <= dt + TIE);
        if hits.is_empty() {
            break;
        }
        assert!(
            elapsed == 0. || elapsed + dt > elapsed,
            "unresolved repeated tap"
        );
        if let (Some(pre), [(slot, pane, hit)]) = (pre, hits.as_slice()) {
            let (body, node) = points[*slot];
            let probe = &bodies[body];
            if elapsed == 0. && events.is_empty() && connected(probe, node) {
                let relative = |q: &[Vec<DVec3>]| {
                    q[carrier]
                        .iter()
                        .map(|p| *p - q[body][node])
                        .collect::<Vec<_>>()
                };
                let mass = probe.nodes[node].mass as f64;
                if let Some((face, impulse, recoil)) = pane.loaded(
                    hit,
                    car,
                    mass,
                    &relative(&x),
                    &relative(&v),
                    pre,
                    carrier,
                    (body, node),
                    panes,
                ) {
                    let mut kick = |b: usize, i: usize, dv: DVec3| {
                        v[b][i] += dv;
                        vs[b][i] = v[b][i].as_vec3();
                        x1[b][i] += (dv * h).as_vec3();
                    };
                    kick(body, node, impulse / mass);
                    for (i, dv) in recoil.into_iter().enumerate() {
                        if dv != DVec3::ZERO {
                            kick(carrier, i, dv);
                        }
                    }
                    events.push((
                        body,
                        Tap {
                            time: 0.,
                            impulse,
                            face,
                            node,
                        },
                    ));
                    continue;
                }
            }
        }
        elapsed += dt;
        for (body, speeds) in x.iter_mut().zip(&v) {
            for (p, speed) in body.iter_mut().zip(speeds) {
                *p += dt * *speed;
            }
        }
        departing.fill(false);
        let rows: Vec<_> = hits
            .into_iter()
            .map(|(point, pane, hit)| {
                departing[point] = true;
                // Sum vertex contributions before multiplying rows. Vertices
                // and even separate hit triangles may share support nodes.
                let mut row = vec![DVec3::ZERO; x[carrier].len()];
                for (j, w) in pane.faces[hit.face].into_iter().zip(hit.bary) {
                    let vertex = &pane.vertices[j];
                    vertex.scatter(vertex.basis(&x[carrier]), -hit.normal * w, &mut row);
                }
                (points[point], hit, row)
            })
            .collect();
        let impulses = reactions(carrier, bodies, &v, pre, events.is_empty(), &rows);
        let mut delta = vec![DVec3::ZERO; x[carrier].len()];
        let mut kick = |body: usize, i: usize, dv: DVec3| {
            v[body][i] += dv;
            vs[body][i] = v[body][i].as_vec3();
            // Evaluate flight to impact and subsequent recoil together.
            // Adding the recoil to a rounded full-step endpoint can leave
            // a near-end impact on the other side of a two-sided pane.
            let off = offsets.map_or(Vec3::ZERO, |o| o[body][i]);
            x1[body][i] = (x[body][i] + v[body][i] * (h - elapsed)).as_vec3() + off;
        };
        for (((point, node), hit, row), j) in rows.into_iter().zip(impulses) {
            if j == 0. {
                continue;
            }
            let impulse = hit.normal * j;
            kick(point, node, impulse / bodies[point].nodes[node].mass as f64);
            for (total, r) in delta.iter_mut().zip(row) {
                *total += r * j;
            }
            events.push((
                point,
                Tap {
                    time: elapsed,
                    impulse,
                    face: hit.face,
                    node,
                },
            ));
        }
        for (i, impulse) in delta.into_iter().enumerate() {
            if impulse != DVec3::ZERO {
                kick(carrier, i, impulse / car.nodes[i].mass as f64);
            }
        }
    }
}

// Elastic normal law on all simultaneous contacts. Each point contributes
// to one diagonal. Carrier motion couples every pair through J M^-1 Jᵀ.
fn reactions(
    carrier: usize,
    bodies: &[ExplicitBeams],
    v: &[Vec<DVec3>],
    pre: Option<&[Vec<Vec3>]>,
    first: bool,
    rows: &[((usize, usize), sweep::Hit, Vec<DVec3>)],
) -> crate::normal_system::Vector {
    use crate::normal_system::{active, LIMIT};
    assert!(rows.len() <= LIMIT, "too many simultaneous weighted taps");
    let mut a = [[0.; LIMIT]; LIMIT];
    let mut rhs = [0.; LIMIT];
    for (i, ((point, node), hit, row)) in rows.iter().enumerate() {
        a[i][i] = 1. / bodies[*point].nodes[*node].mass as f64;
        let mut closing = -v[*point][*node].dot(hit.normal);
        for (k, &r) in row.iter().enumerate() {
            if r == DVec3::ZERO {
                continue;
            }
            closing -= r.dot(v[carrier][k]);
            for j in 0..=i {
                a[i][j] += r.dot(rows[j].2[k]) / bodies[carrier].nodes[k].mass as f64;
                a[j][i] = a[i][j];
            }
        }
        assert!(closing > 0.);
        rhs[i] = 2. * closing;
        // A kick can increase closing speed on either side, including
        // a loaded pane struck by a free point. For the first impact,
        // centered work is J·(A J - incoming - closing)/2. Cap the
        // elastic target by the incoming speed on the same material row.
        // After a prior impulse the step's initial velocity is no longer
        // the incident velocity for a free point.
        if let Some(pre) = pre.filter(|_| first || connected(&bodies[*point], *node)) {
            let incoming = -pre[*point][*node].as_dvec3().dot(hit.normal)
                - row
                    .iter()
                    .zip(&pre[carrier])
                    .map(|(j, w)| j.dot(w.as_dvec3()))
                    .sum::<f64>();
            rhs[i] = closing + incoming.clamp(0., closing);
        }
    }
    let mut impulses = active(&a, &rhs[..rows.len()]).expect("uncertified weighted tap reaction");
    if let (true, Some(pre), [row]) = (first, pre, rows) {
        impulses[0] = publication::passive(impulses[0], carrier, bodies, v, pre, row);
    }
    impulses
}

#[cfg(test)]
mod tests;
