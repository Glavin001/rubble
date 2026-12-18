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
    last: Option<Tap>,
}

impl WeightedContact {
    /// The first body carries this surface. The second is a free point.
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
            last: None,
        })
    }

    pub fn last_tap(&self) -> Option<Tap> {
        self.last
    }

    pub(crate) fn respond(
        &mut self,
        bodies: &[ExplicitBeams],
        x0: &[Vec<Vec3>],
        x1: &mut [Vec<Vec3>],
        vs: &mut [Vec<Vec3>],
    ) {
        self.last = None;
        let [car, probe] = bodies else {
            panic!("weighted tap needs a carrier and one probe")
        };
        assert!(probe.nodes.len() == 1 && probe.beams.is_empty() && probe.triangles.is_empty());
        let tip = probe.nodes[0];
        assert!(
            tip.has(NODE_CONTACTER)
                && !tip.has(NODE_IMMOVABLE)
                && !probe.is_retired(0)
                && tip.mass > 0.
        );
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
        let relative = |q: &[Vec<Vec3>]| {
            q[0].iter()
                .map(|p| p.as_dvec3() - q[1][0].as_dvec3())
                .collect::<Vec<_>>()
        };
        let x = relative(x0);
        let v = relative(vs);
        let h = STEP as f64;
        let Some(hit) = self.first(&x, &v, h) else {
            return;
        };
        // Accumulate *before* squaring. Different vertices share supports.
        let mut row = vec![DVec3::ZERO; x.len()];
        for (j, w) in self.faces[hit.face].into_iter().zip(hit.bary) {
            let vertex = &self.vertices[j];
            let frame = vertex.basis(&x);
            let rate = vertex.basis(&v);
            vertex.scatter(
                std::array::from_fn(|k| frame[k] + rate[k] * hit.time),
                -hit.normal * w,
                &mut row,
            );
        }
        let mut inv = 1. / tip.mass as f64;
        let mut closing = 0.;
        for (i, &r) in row.iter().enumerate() {
            if r != DVec3::ZERO {
                inv += r.length_squared() / car.nodes[i].mass as f64;
                closing -= r.dot(v[i]);
            }
        }
        assert!(closing > 0. && inv.is_finite());
        let j = 2. * closing / inv;
        let impulse = hit.normal * j;
        let mut kick = |body: usize, i: usize, dv: DVec3| {
            vs[body][i] += dv.as_vec3();
            x1[body][i] += (dv * (h - hit.time)).as_vec3();
        };
        kick(1, 0, impulse / tip.mass as f64);
        for (i, &r) in row.iter().enumerate() {
            if r != DVec3::ZERO {
                kick(0, i, r * (j / car.nodes[i].mass as f64));
            }
        }
        self.last = Some(Tap {
            time: hit.time,
            impulse,
            face: hit.face,
        });
    }
}

#[cfg(test)]
mod tests;
