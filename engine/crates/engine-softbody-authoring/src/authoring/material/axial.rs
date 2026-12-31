//! Geometry-derived axial coupons. These use the full modulus, unlike the
//! effective vehicle grades. See engine/docs/lab-materials.md for how to
//! choose knots and why a short steel coupon must remain gripped.
use engine_softbody::explicit_beams::{
    Beam, ExplicitKind, ExplicitType, Node, NODE_IMMOVABLE, NODE_NO_GROUND, STEP,
};

use glam::Vec3;

/// Rectangular stock, in SI units. Density here is volumetric.
#[derive(Clone, Copy, Debug)]
pub struct Stock {
    pub width_m: f32,
    pub thickness_m: f32,
    pub density_kg_m3: f32,
}

/// Two fixed grips, or a free coupon carrying half its mass on each end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ends {
    Prescribed,
    Free,
}

pub struct Coupon {
    pub area_m2: f32,
    pub mass_kg: f32,
    pub stiffness_n_m: f32,
    /// Strict upper bound for two free ends in isolation, undamped.
    pub free_step_limit_s: f32,
    pub nodes: [Node; 2],
    pub beams: Vec<Beam>,
}

impl Stock {
    /// Compile a monotone engineering stress/strain curve as parallel
    /// elastic-perfectly-plastic branches. Each [strain, stress_Pa] is a
    /// vertex after the implicit origin. Stress plateaus at the last vertex.
    /// This describes the initial loading path. It does not model necking,
    /// fracture, intrinsic rate dependence or the full cyclic response.
    pub fn coupon(
        self,
        length_m: f32,
        knots: &[[f32; 2]],
        ends: Ends,
    ) -> Result<Coupon, &'static str> {
        let area_m2 = self.width_m * self.thickness_m;
        let mass_kg = area_m2 * length_m * self.density_kg_m3;
        let valid = |v: f32| v.is_normal() && v > 0.;
        if ![
            self.width_m,
            self.thickness_m,
            length_m,
            self.density_kg_m3,
            area_m2,
            mass_kg * 0.5,
        ]
        .into_iter()
        .all(valid)
        {
            return Err("invalid dimensions, area, density or mass");
        }
        if knots.is_empty() {
            return Err("expected at least one stress-strain point");
        }
        let mut slopes = Vec::with_capacity(knots.len() + 1);
        let [mut e0, mut s0] = [0., 0.];
        for &[e, s] in knots {
            let slope = (s - s0) / (e - e0);
            if e <= e0
                || !valid(slope)
                || !valid(e)
                || !valid(s)
                || slopes.last().is_some_and(|&m| slope >= m)
            {
                return Err(
                    "expected rising strains and stresses with decreasing positive tangent moduli",
                );
            }
            slopes.push(slope);
            [e0, s0] = [e, s];
        }
        let stiffness_n_m = slopes[0] * area_m2 / length_m;
        // For two masses m/2 on an undamped spring K, omega²=4K/m.
        let free_step_limit_s = (mass_kg / stiffness_n_m).sqrt();
        if !valid(stiffness_n_m) || !valid(free_step_limit_s) {
            return Err("unrepresentable stiffness or free step limit");
        }
        if ends == Ends::Free && STEP >= free_step_limit_s {
            return Err("free coupon is unstable at the solver step; use prescribed grips for a constitutive test");
        }
        // Each drop in tangent modulus is one branch that stops stiffening
        // at this knot. The sum of all slopes before first yield is EA/L.
        slopes.push(0.);
        let mut beams = Vec::with_capacity(knots.len());
        for (pair, &[strain, _]) in slopes.windows(2).zip(knots) {
            let ea = (pair[0] - pair[1]) * area_m2;
            let k = ea / length_m;
            let proof = ea * strain;
            if !valid(k) || !valid(proof) {
                return Err("unrepresentable branch stiffness or yield force");
            }
            let mut b = Beam::new(
                0,
                1,
                ExplicitKind::JbeamPlain,
                ExplicitType::Deformable,
                k,
                0.,
                length_m,
                proof,
                f32::INFINITY,
                0.,
            );
            b.limit_k = proof;
            b.long_bound = f32::INFINITY;
            beams.push(b);
        }
        let flags = NODE_NO_GROUND
            | if ends == Ends::Prescribed {
                NODE_IMMOVABLE
            } else {
                0
            };
        let nodes = [Vec3::ZERO, Vec3::X * length_m].map(|pos| Node {
            pos,
            vel: Vec3::ZERO,
            force: Vec3::ZERO,
            mass: mass_kg * 0.5,
            friction: 1.,
            flags,
        });
        Ok(Coupon {
            area_m2,
            mass_kg,
            stiffness_n_m,
            free_step_limit_s,
            nodes,
            beams,
        })
    }
}
