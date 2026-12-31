//! Kinematics of a material sample on a curved skin carried by a single
//! triangle. Each sample can have a different signed height over that
//! face. A shared node normal or a constant shell thickness cannot express
//! that curvature. The point has no mass or degrees of freedom of its own.
//!
//! CPU reference only. [ProbeContact] exercises successive impacts against a
//! finite authored patch. Other callers supply the actual surface witness,
//! check support ownership after fracture and handle time of impact.
mod contact;
mod weighted;
mod laminate;
pub use laminate::{Binding, Laminate};
pub use weighted::{Tap, WeightedContact, WeightedVertex};
pub use contact::ProbeContact;
use glam::DVec3;

#[derive(Debug, Clone, Copy)]
pub struct SkinPoint {
    weights: [f64; 3],
    height: f64,
}

/// Unit impulse on the exterior probe and corresponding nodal reactions.
/// The same row gives relative normal velocity by virtual work.
#[derive(Clone, Copy, Debug)]
pub struct NormalRow<const N: usize = 3> {
    pub point: DVec3,
    pub outward: DVec3,
    pub reaction: [DVec3; N],
}

fn frame(x: [DVec3; 3]) -> Option<(DVec3, [DVec3; 3])> {
    let [a, b, c] = x;
    let cross = (b - a).cross(c - a);
    let edges = [c - b, a - c, b - a];
    let area = cross.length();
    let longest = edges
        .map(|e| e.length_squared())
        .into_iter()
        .fold(0., f64::max);
    if !area.is_finite() || area <= f64::EPSILON.sqrt() * longest {
        return None;
    }
    let n = cross / area;
    Some((n, edges.map(|edge| n.cross(edge) / area)))
}

impl SkinPoint {
    /// Attach to a rest face if the orthogonal projection is inside it.
    pub fn bind(x: [DVec3; 3], point: DVec3) -> Option<Self> {
        let (n, grad) = frame(x)?;
        let p = point - x[0];
        let (b, c) = (p.dot(grad[1]), p.dot(grad[2]));
        let weights = [1. - b - c, b, c];
        let height = p.dot(n);
        (height.is_finite()
            && weights
                .iter()
                .all(|w| (-32. * f64::EPSILON..=1. + 32. * f64::EPSILON).contains(w)))
        .then_some(Self { weights, height })
    }

    /// Instantaneous normal response at the transported contact point.
    /// `outward` is the actual skin normal in the current pose.
    pub fn normal_row(self, x: [DVec3; 3], outward: DVec3) -> Option<NormalRow> {
        let (n, grad) = frame(x)?;
        let outward = outward.try_normalize()?;
        let point = x[0]
            + (x[1] - x[0]) * self.weights[1]
            + (x[2] - x[0]) * self.weights[2]
            + self.height * n;
        // Differentiate n · (x_i - x_0) = 0 and n · n = 1.
        // dn/dt = -Σ grad(w_i) (n · v_i). Transpose the point velocity
        // map. The second term is essential for an eccentric oblique hit.
        let reaction =
            [0, 1, 2].map(|i| -self.weights[i] * outward + self.height * grad[i].dot(outward) * n);
        (point.is_finite() && reaction.iter().all(|x| x.is_finite())).then_some(NormalRow {
            point,
            outward,
            reaction,
        })
    }
}

impl<const N: usize> NormalRow<N> {
    pub fn speed(self, probe: DVec3, nodes: [DVec3; N]) -> f64 {
        self.outward.dot(probe)
            + self
                .reaction
                .into_iter()
                .zip(nodes)
                .map(|(r, v)| r.dot(v))
                .sum::<f64>()
    }

    /// Magnitude for a single frictionless elastic impact at touch.
    /// Zero if opening. Multiply all four row coefficients by this scalar.
    /// Multiple interacting contacts require a coupled solve.
    pub fn elastic_impulse(self, speed: f64, probe_mass: f64, masses: [f64; N]) -> Option<f64> {
        if !speed.is_finite()
            || !masses
                .into_iter()
                .chain([probe_mass])
                .all(|m| m > 0. && m.is_finite())
        {
            return None;
        }
        let inv = 1. / probe_mass
            + self
                .reaction
                .into_iter()
                .zip(masses)
                .map(|(r, m)| r.length_squared() / m)
                .sum::<f64>();
        let j = (-2. * speed).max(0.) / inv;
        (inv > 0. && inv.is_finite() && j.is_finite()).then_some(j)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const BASE: [DVec3; 3] = [DVec3::ZERO, DVec3::X, DVec3::Y];

    #[test]
    fn projection_and_flat_limit() {
        let p = SkinPoint::bind(BASE, DVec3::new(0.25, 0.5, 0.)).unwrap();
        let r = p.normal_row(BASE, DVec3::Z).unwrap();
        assert_eq!(
            r.reaction,
            [-0.25 * DVec3::Z, -0.25 * DVec3::Z, -0.5 * DVec3::Z]
        );
        assert_eq!(r.elastic_impulse(-11., 1., [1.; 3]), Some(16.));
        assert_eq!(r.elastic_impulse(3., 1., [1.; 3]), Some(0.));
        assert!(r.elastic_impulse(-1., 0., [1.; 3]).is_none());
        assert!(p.normal_row(BASE, DVec3::ZERO).is_none());
        assert!(p.normal_row([DVec3::X; 3], DVec3::Z).is_none());
        assert!(SkinPoint::bind(BASE, DVec3::ONE).is_none());
    }

    #[test]
    fn oblique_transfer_matches_motion_and_conserves_moment() {
        let p = SkinPoint::bind(BASE, DVec3::new(0.2, 0.3, 0.07)).unwrap();
        let x = [DVec3::Y, DVec3::new(0.5, 0.4, 0.1), DVec3::Z];
        let v = [DVec3::X, DVec3::Y, -DVec3::Z];
        let r = p.normal_row(x, DVec3::ONE).unwrap();
        let at = |h: f64| {
            p.normal_row([0, 1, 2].map(|i| x[i] + v[i] * h), r.outward)
                .unwrap()
                .point
        };
        let h = 1e-5;
        let dv = (at(h) - at(-h)) / (2. * h);
        assert!((r.speed(DVec3::ZERO, v) + dv.dot(r.outward)).abs() < 1e-9);
        assert!((r.outward + r.reaction.into_iter().sum::<DVec3>()).length() < 1e-13);
        let moment = r.point.cross(r.outward)
            + x.into_iter()
                .zip(r.reaction)
                .map(|(x, f)| x.cross(f))
                .sum::<DVec3>();
        assert!(moment.length() < 1e-13);
    }
}
