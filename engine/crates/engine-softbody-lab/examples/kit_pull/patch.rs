//! CPU fixture only. A patch carries a point even off the triangle plane.
//! A force there must include the couple from rotation of its unit normal.
use super::{ExplicitBeams, Patch, Probe};
use glam::{DMat3, DVec3, Vec3};

struct Triangle {
    ids: [usize; 3],
    support: [usize; 3],
    pos: [DVec3; 3],
    frame: DMat3,
    inv_area2: f64,
}

impl Triangle {
    fn read(p: &Patch, car: &ExplicitBeams) -> Result<Self, String> {
        if p.beams.iter().any(|&i| car.beams[i].broken) {
            return Err("torn seat patch".into());
        }
        // Vehicle coordinates avoid subtracting two large world positions.
        let pos = p.nodes.map(|i| car.nodes[i].pos.as_dvec3());
        let [a, b, c] = pos;
        let (u, v) = (b - a, c - a);
        let cross = u.cross(v);
        let area2 = cross.length();
        let longest2 = u
            .length_squared()
            .max(v.length_squared())
            .max((c - b).length_squared());
        // Same conditioning rule as the observation fixture, no remeshing.
        if !area2.is_finite() || area2 <= 0.15 * longest2 {
            return Err("collapsed or invalid seat patch".into());
        }
        Ok(Self {
            ids: p.nodes,
            support: p.beams,
            pos,
            frame: DMat3::from_cols(u, v, cross / area2),
            inv_area2: 1. / area2,
        })
    }

    fn point(&self, local: DVec3) -> DVec3 {
        self.pos[0] + self.frame * local
    }

    // x = a + u*s + v*t + h*n. With P = I - nn^T,
    // dn = P(du × v + u × dv) / |u × v|. Transpose this expression
    // against f so the nodal power equals f · dx/dt, including bending.
    fn transpose(&self, local: DVec3, f: DVec3) -> [DVec3; 3] {
        let (u, v, n) = (self.frame.x_axis, self.frame.y_axis, self.frame.z_axis);
        let g = (f - n * n.dot(f)) * (local.z * self.inv_area2);
        let b = f * local.x + v.cross(g);
        let c = f * local.y + g.cross(u);
        [f - b - c, b, c]
    }
}

// Fit both sides to the *same* world point in the spawned state. This
// eliminates artificial preload from f32 spawn translations and coordinates.
pub(super) fn coordinates(
    car: &ExplicitBeams,
    patches: [&Patch; 2],
    pivot: Vec3,
) -> Result<[DVec3; 2], String> {
    if patches[0]
        .nodes
        .iter()
        .any(|i| patches[1].nodes.contains(i))
    {
        return Err("seat patches must belong to independent nodes".into());
    }
    let anchor = pivot.as_dvec3() - car.origin.as_dvec3();
    let fit = |patch| -> Result<DVec3, String> {
        let tri = Triangle::read(patch, car)?;
        let offset = tri.frame.inverse() * (anchor - tri.pos[0]);
        offset
            .is_finite()
            .then_some(offset)
            .ok_or_else(|| "invalid seat reference".into())
    };
    Ok([fit(patches[0])?, fit(patches[1])?])
}

pub struct Pair {
    triangles: [Triangle; 2],
    local: [DVec3; 2],
    origin: DVec3,
}

impl Probe {
    pub fn arms(&self, site: usize) -> impl Iterator<Item = usize> + '_ {
        self.seats[site].links.iter().map(|&(i, _)| i)
    }

    pub fn support_broken(&self, car: &ExplicitBeams, site: usize) -> bool {
        let s = &self.seats[site];
        s.cover
            .beams
            .iter()
            .chain(&s.receiver.beams)
            .any(|&i| car.beams[i].broken)
    }

    /// Snapshot at step start. Index 0 bolt, 1 lamp bond 3, 2 lamp bond 5.
    pub fn points(&self, car: &ExplicitBeams, site: usize) -> Result<super::Pair, String> {
        let s = self.seats.get(site).ok_or("unknown peel site")?;
        if !car.origin.is_finite() {
            return Err("invalid vehicle origin".into());
        }
        Ok(Pair {
            triangles: [
                Triangle::read(&s.cover, car)?,
                Triangle::read(&s.receiver, car)?,
            ],
            local: s.material,
            origin: car.origin.as_dvec3(),
        })
    }
}

impl Pair {
    /// World axes, cover minus receiver. Origin cancels.
    pub fn gap(&self) -> DVec3 {
        self.triangles[0].point(self.local[0]) - self.triangles[1].point(self.local[1])
    }

    /// World node positions, three cover nodes followed by three receiver nodes.
    pub fn positions(&self) -> [(usize, DVec3); 6] {
        std::array::from_fn(|i| {
            let t = &self.triangles[i / 3];
            (t.ids[i % 3], t.pos[i % 3] + self.origin)
        })
    }

    /// J^T dir in the same order. Positive dir acts on the cover.
    pub fn weights(&self, dir: DVec3) -> [(usize, DVec3); 6] {
        let a = self.triangles[0].transpose(self.local[0], dir);
        let b = self.triangles[1].transpose(self.local[1], -dir);
        std::array::from_fn(|i| {
            let id = self.triangles[i / 3].ids[i % 3];
            (id, if i < 3 { a[i] } else { b[i - 3] })
        })
    }

    pub fn relative_velocity(&self, car: &ExplicitBeams) -> DVec3 {
        DVec3::from_array([DVec3::X, DVec3::Y, DVec3::Z].map(|axis| {
            self.weights(axis)
                .into_iter()
                .map(|(i, w)| w.dot(car.nodes[i].vel.as_dvec3()))
                .sum()
        }))
    }

    /// Tension pulls the seats together. The caller supplies a constitutive
    /// law and step budget. Never partially scatter, even on invalid data.
    pub fn apply(&self, car: &mut ExplicitBeams, tension_n: f64) -> Result<(), String> {
        if !tension_n.is_finite() || tension_n < 0. {
            return Err("expected finite nonnegative seat tension".into());
        }
        for t in &self.triangles {
            if t.support.iter().any(|&i| car.beams[i].broken)
                || t.ids.map(|i| car.nodes[i].pos.as_dvec3()) != t.pos
            {
                return Err("torn or stale seat patch".into());
            }
        }
        if tension_n == 0. {
            return Ok(());
        }
        if !self.relative_velocity(car).is_finite() {
            return Err("invalid seat velocity".into());
        }
        let dir = self
            .gap()
            .try_normalize()
            .ok_or("no tension direction at zero gap")?;
        let forces = self
            .weights(-dir * tension_n)
            .map(|(i, f)| (i, (car.nodes[i].force.as_dvec3() + f).as_vec3()));
        if forces.iter().any(|(_, f)| !f.is_finite()) {
            return Err("invalid seat reaction".into());
        }
        for (i, force) in forces {
            car.nodes[i].force = force;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "patch_tests.rs"]
mod tests;
