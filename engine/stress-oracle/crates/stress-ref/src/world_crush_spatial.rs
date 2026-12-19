//! First moments of the overlapping material at a released bearing.
//! Each box carries four nonnegative linear weights (1 ± u)/4, (1 ± v)/4
//! on its two transverse coordinates in [-1,1]. They sum to one, so a
//! uniform axial press recovers the original stiffness. Tracking each
//! weighted volume separately resolves roll without a mesh of contact cells.
use super::*;

#[derive(Clone, Debug)]
pub(super) struct Footprint {
    normal_axis: [usize; 2],
    positive: [bool; 2],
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
            positive: std::array::from_fn(|i| {
                [a, b][i]
                    .rotation
                    .col(normal_axis[i])
                    .dot(b.center - a.center)
                    > 0.
            }),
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

/// Three edge midpoints integrate both weighted pressure moments and
/// swept first moments exactly (quadratic on each boundary triangle).
fn surface(
    overlap: &Polytope,
    owner: Owner,
    sign: f64,
    p: Vec3,
    mut visit: impl FnMut(Vec3, Vec3),
) {
    for face in overlap.faces().filter(|f| f.owner == owner) {
        let x = face.vertices;
        for j in 2..x.len() {
            let [u, v, w] = [x[0], x[j - 1], x[j]].map(|x| x - p);
            let df = face.normal * (sign * (v - u).cross(w - u).norm() / 6.);
            for r in [(u + v) * 0.5, (v + w) * 0.5, (w + u) * 0.5] {
                visit(r, df);
            }
        }
    }
}

impl Footprint {
    /// The vector area of the moving boundary is the gradient of
    /// overlap volume. Its negative points from A to B. Require the
    /// same signed dominant normal on *both* boxes, in their material
    /// frames. No transfer to a reverse face or a different side.
    pub(super) fn same_faces(&self, a: &OBox, b: &OBox) -> bool {
        let overlap = polytope_of(a, OWNER_A).intersect(&polytope_of(b, OWNER_B));
        let normal = overlap
            .faces()
            .filter(|f| f.owner == OWNER_B)
            .fold(Vec3::ZERO, |sum, f| {
                sum - f.normal * crate::polytope::polygon_area_centroid(f.vertices).0
            });
        [a, b].into_iter().enumerate().all(|(i, body)| {
            let local = body.rotation.transpose() * normal;
            let k = self.normal_axis[i];
            (local[k] > 0.) == self.positive[i]
                && (0..3).all(|j| j == k || local[k].abs() > local[j].abs())
        })
    }

    /// At the current pose the increment of a material-weighted volume
    /// is its weight at the centroid times dV plus g dot the swept first
    /// moment about that point. Only the opposite body's faces move in
    /// the material frame. Use their relative twist, including rotation.
    pub(super) fn onset(
        &self,
        boxes: [&OBox; 2],
        overlap: &Polytope,
        props: &crate::polytope::MassProperties,
        limit: f64,
        dx: Vec3,
        rotation: Vec3,
    ) -> f64 {
        let mut fraction = 0_f64;
        let p = props.centroid;
        for (i, owner, sign) in [(0, OWNER_B, 1.), (1, OWNER_A, -1.)] {
            let mut volume = 0.;
            let mut moment = Vec3::ZERO;
            surface(overlap, owner, sign, p, |r, df| {
                let dv = df.dot(dx + rotation.cross(r));
                volume += dv;
                moment += r * dv;
            });
            for (g, initial) in gradients(boxes[i], self.normal_axis[i])
                .into_iter()
                .zip(self.initial[i])
            {
                let weight = 1. + g.dot(p - boxes[i].center);
                let gap = limit.max(initial) - props.volume * weight;
                let swept = weight * volume + g.dot(moment);
                if gap >= 0. && swept > gap {
                    fraction = fraction.max(1. - gap / swept);
                }
            }
        }
        fraction
    }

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
            surface(overlap, owner, sign, p, |r, df| {
                let f = df * (mean + slope.dot(r));
                force += f;
                moment += r.cross(f);
            });
        }
        // Retain the global floor even for oversized inherited impressions.
        (energy > 0.5 * k * q.max(0.).powi(2) && force.norm2() > 0.)
            .then_some((energy, force, moment))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parallel blocks, fraction r of their width still in contact.
    /// The occupied interval's mean |u| is 1-r, so the first region
    /// seats at x = stroke / [r (2-r)], before mean volume (stroke/r).
    #[test]
    fn first_loaded_region_sets_bearing_onset() {
        let stroke = 0.001;
        let dt = 1e-5;
        let speed = 2.;
        let half = Vec3::splat(0.1);
        let area = 4. * half.x * half.y;
        let a = OBox {
            center: -Vec3::Z * half.z,
            half,
            rotation: Mat3::IDENTITY,
            hull: None,
            parts: None,
        };
        for r in [0.5, 0.75] {
            for sign in [-1., 1.] {
                for (closing, delay) in
                    [(speed, 0.25), (speed, 0.75), (speed, 1.25), (-speed, 0.25)]
                {
                    let x = stroke / (r * (2. - r)) - speed * dt * delay;
                    let b = OBox {
                        center: Vec3::new(sign * 2. * half.x * (1. - r), 0., half.z - x),
                        ..a.clone()
                    };
                    let overlap = polytope_of(&a, OWNER_A).intersect(&polytope_of(&b, OWNER_B));
                    let mut budget = Budget::new(area, 0.);
                    let relative = |_| (-Vec3::Z * closing, Vec3::ZERO);
                    assert!(budget
                        .onset([&a, &b], &overlap, stroke, dt, relative)
                        .is_none());
                    budget.capture(&a, &b, &overlap, Vec3::Z);
                    let onset = budget.onset([&a, &b], &overlap, stroke, dt, relative);
                    if delay > 1. || closing < 0. {
                        assert!(onset.is_none());
                    } else {
                        let (_, fraction) = onset.expect("spatial edge seats during this step");
                        assert!((fraction - (1. - delay)).abs() < 1e-10);
                    }
                }
            }
        }
    }

    /// Rotate at constant total volume about the overlap centroid. The
    /// half-width footprint spans [-h/2, h/2], so the approaching edge
    /// gains mean weighted depth omega * E[x²] / h = omega h / 12.
    /// Side-face flux integrates to zero by symmetry about the mid-plane.
    #[test]
    fn rocking_seats_an_edge_before_mean_closure() {
        let (h, stroke, dt, speed) = (0.1, 0.001, 1e-5, 2.);
        let a = OBox {
            center: -Vec3::Z * h,
            half: Vec3::splat(h),
            rotation: Mat3::IDENTITY,
            hull: None,
            parts: None,
        };
        for delay in [0.25, 0.75, 1.25] {
            let x = (2. * stroke - delay * speed * dt * h / 12.) / 1.5;
            let b = OBox {
                center: Vec3::new(h, 0., h - x),
                ..a.clone()
            };
            let overlap = polytope_of(&a, OWNER_A).intersect(&polytope_of(&b, OWNER_B));
            let mut budget = Budget::new(4. * h * h, 0.);
            budget.capture(&a, &b, &overlap, Vec3::Z);
            for sign in [-1., 1.] {
                let result = budget.onset([&a, &b], &overlap, stroke, dt, |_| {
                    (Vec3::ZERO, Vec3::Y * (sign * speed))
                });
                if delay > 1. {
                    assert!(result.is_none());
                } else {
                    let (_, fraction) = result.unwrap();
                    assert!(
                        (fraction - (1. - delay)).abs() < 1e-9,
                        "{fraction} against {delay}"
                    );
                }
            }
        }
    }
}
