//! First moments of the overlapping material at a released bearing.
//! Each box carries four nonnegative linear weights (1 ± u)/4, (1 ± v)/4
//! on its two transverse coordinates in [-1,1]. They sum to one, so a
//! uniform axial press recovers the original stiffness. Tracking each
//! weighted volume separately resolves roll without a mesh of contact cells.
use super::*;

#[derive(Clone, Debug)]
pub(super) struct Footprint {
    normal_axis: [usize; 2],
    initial: [[f64; 4]; 2],
}

impl Budget {
    pub(in super::super) fn capture(
        &mut self,
        a: &OBox,
        b: &OBox,
        overlap: &Polytope,
        normal: Vec3,
    ) {
        let Some(props) = overlap.mass_properties() else {
            return;
        };
        if self.area <= 0.
            || a.hull.is_some()
            || b.hull.is_some()
            || a.parts.is_some()
            || b.parts.is_some()
        {
            return;
        }
        let normal_axis = [a, b].map(|body| {
            (0..3)
                .max_by(|&i, &j| {
                    let n = body.rotation.transpose() * normal;
                    n[i].abs().total_cmp(&n[j].abs())
                })
                .unwrap()
        });
        let initial = std::array::from_fn(|i| {
            let body = [a, b][i];
            gradients(body, normal_axis[i])
                .map(|g| props.volume * (1. + g.dot(props.centroid - body.center)))
        });
        self.footprint = Some(Footprint {
            normal_axis,
            initial,
        });
    }
}

fn gradients(b: &OBox, axis: usize) -> [Vec3; 4] {
    let dir = |i: usize| b.rotation.col(i) / b.half[i];
    let x = dir((axis + 1) % 3);
    let y = dir((axis + 2) % 3);
    [x, -x, y, -y]
}

impl Footprint {
    /// Relative motion of B with A held fixed differentiates A's weights
    /// only on the moving faces of B. Swap roles for B's weights. Opposite
    /// wrenches must be expressed about the same point before averaging.
    pub(super) fn pressure(
        &self,
        a: &OBox,
        b: &OBox,
        overlap: &Polytope,
        props: &crate::polytope::MassProperties,
        k: f64,
        limit: f64,
        q: f64,
    ) -> Option<(f64, Vec3, Vec3)> {
        let mut energy = 0.;
        let (mut force, mut moment) = (Vec3::ZERO, Vec3::ZERO);
        let p = props.centroid;
        for (i, body, owner, sign) in [(0, a, OWNER_B, 1.), (1, b, OWNER_A, -1.)] {
            let mut slope = Vec3::ZERO;
            let mut mean = 0.;
            for (g, initial) in gradients(body, self.normal_axis[i])
                .into_iter()
                .zip(self.initial[i])
            {
                let weight = 1. + g.dot(p - body.center);
                // Never store energy by introducing a new field at handover.
                let excess = (props.volume * weight - limit.max(initial)).max(0.);
                let pressure = k * excess / 8.;
                energy += 0.5 * pressure * excess;
                mean += pressure * weight;
                slope += g * pressure;
            }
            if mean == 0. {
                continue;
            }
            for face in overlap.faces().filter(|f| f.owner == owner) {
                // Three edge midpoints integrate a quadratic on each fan
                // triangle exactly. Evaluate in centroid coordinates.
                let x = face.vertices;
                for j in 2..x.len() {
                    let [u, v, w] = [x[0], x[j - 1], x[j]].map(|x| x - p);
                    let df = face.normal * (sign * (v - u).cross(w - u).norm() / 6.);
                    for r in [(u + v) * 0.5, (v + w) * 0.5, (w + u) * 0.5] {
                        let f = df * (mean + slope.dot(r));
                        force += f;
                        moment += r.cross(f);
                    }
                }
            }
        }
        // Retain the global floor even for oversized inherited impressions.
        (energy > 0.5 * k * q.max(0.).powi(2) && force.norm2() > 0.)
            .then_some((energy, force, moment))
    }
}
