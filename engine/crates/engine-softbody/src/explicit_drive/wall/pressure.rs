//! CPU experiment on a single broad upright wall. Each raycast tyre is
//! an ideal annular chamber. The wall flattens its cylindrical tread,
//! displacing a circular segment of air per axial slice. Isothermal sealed
//! gas as in pressure_group_gauge, without a pressure cap. This isolates
//! air support. No casing stiffness, bulge, ground flattening or hysteresis.
//! The independent metal guard still limits the available radial stroke.
use super::{ExplicitBeams, StaticBox, NODE_IMMOVABLE, NODE_NO_GROUND};
use crate::explicit_drive::Drive;
use crate::explicit_jbeam_ext::{ATMOSPHERE, PSI};
use crate::{JbeamPressureWheel, SoftVehicleDesc};
use glam::DVec3;
use std::f64::consts::PI;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PressureWall {
    chambers: Vec<Chamber>,
    /// At force sampling time, before the node step. Reversible energy
    /// transfers from the gas state function, separate from rim loss.
    pub stored_j: f64,
    pub peak_j: f64,
    pub charged_j: f64,
    pub released_j: f64,
    pub peak_n: f64,
    /// Trapezoidal integral of the pressure forces along the axle nodes'
    /// observed paths. Compare with the state energy to assess timestep error.
    pub sampled_work_j: f64,
}

#[derive(Clone, Debug, PartialEq)]
struct Chamber {
    radius: f64,
    half: f64,
    volume: f64,
    absolute: f64,
    stored_j: f64,
    previous: Option<([DVec3; 2], [DVec3; 2])>,
}

impl PressureWall {
    pub(in crate::explicit_drive) fn configured(
        desc: &SoftVehicleDesc,
        drive: &Drive,
    ) -> Result<Option<Self>, String> {
        if !std::env::var("RUBBLE_PRESSURE_WALL").is_ok_and(|v| v == "1") {
            return Ok(None);
        }
        if drive.rim_wall.is_none() || drive.tyre_wall.is_some() {
            return Err("pressure wall needs RUBBLE_RIM_WALL=1 and RUBBLE_TYRE_WALL=0".into());
        }
        let mut ledger = Self::default();
        for (i, w) in drive.config.wheels.iter().enumerate() {
            let chamber = desc.pressure_wheels.iter()
                .find(|p| p.wheel as usize == i && [p.node1, p.node2] == [w.node1, w.node2])
                .and_then(|p| Chamber::new(p, w.radius, w.width, w.rim?))
                .ok_or_else(|| format!("pressure wall needs wheel {i} to have two axle nodes, matching rim and tyre dimensions and positive pressurePSI"))?;
            ledger.chambers.push(chamber);
        }
        Ok(Some(ledger))
    }
}

#[derive(Default)]
struct Load {
    energy: f64,
    force: [DVec3; 2],
}

impl Chamber {
    fn new(p: &JbeamPressureWheel, radius: f32, width: f32, rim: super::Rim) -> Option<Self> {
        let gauge = *p.values.get("pressurePSI")? as f64 * PSI as f64;
        if p.node1 == p.node2
            || p.flags.get("hasTire") == Some(&false)
            || !gauge.is_finite()
            || gauge <= 0.
            || !width.is_finite()
            || width < 2. * rim.half
            || !radius.is_finite()
            || radius <= rim.radius
            || *p.values.get("radius")? != radius
            || *p.values.get("tireWidth")? != width
        {
            return None;
        }
        let (radius, half) = (radius as f64, width as f64 * 0.5);
        Some(Self {
            radius,
            half,
            volume: 2. * half * PI * (radius * radius - (rim.radius as f64).powi(2)),
            absolute: ATMOSPHERE as f64 + gauge,
            stored_j: 0.,
            previous: None,
        })
    }

    fn load(&self, x: [DVec3; 2], wall: &StaticBox) -> Load {
        let (lo, hi) = (wall.lo.as_dvec3(), wall.hi.as_dvec3());
        let c = (x[0] + x[1]) * 0.5;
        let gap = c.clamp(lo, hi) - c;
        let (r, h) = (self.radius, self.half);
        if gap.length_squared() > r * r + h * h {
            return Load::default();
        }
        assert!(
            gap.y == 0. && ((gap.x == 0.) != (gap.z == 0.)),
            "pressure wall requires an upright face, no edges or pre-embedded hubs"
        );
        let d = if gap.z != 0. {
            DVec3::Z * gap.z.signum()
        } else {
            DVec3::X * gap.x.signum()
        };
        let axle = x[1] - x[0];
        let u = axle.normalize();
        let a = d.dot(u);
        let b = d.cross(u).length();
        let near = gap.length() - a.abs() * h;
        if near >= b * r {
            return Load::default();
        }
        assert!(
            near > 0. && b > 0.,
            "pressure wall cannot model sidewall crush"
        );
        let radial = (d - u * a) / b;
        let tangent = d.cross(u) / b;
        let (q, slope) = (near / b, a.abs() / b);
        let span = if slope * (2. * h) > r - q {
            (r - q) / slope
        } else {
            2. * h
        };
        // Conservative bound on the patch at the two end stations.
        let bound = tangent.abs() * (r * r - q * q).sqrt();
        let along = DVec3::ONE - d.abs();
        for s in [0., span] {
            let at = c + u * ((h - s) * a.signum()) + radial * (q + s * slope);
            assert!(
                ((at - lo - bound) * along).min_element() >= 0.
                    && ((hi - at - bound) * along).min_element() >= 0.,
                "pressure wall does not cover the whole patch {at:?} ± {bound:?} lo {lo:?} hi {hi:?}"
            );
        }

        let (dv, area, moment) = section(r, h, q, slope, span, a.signum(), b, u, radial);
        assert!(dv < self.volume, "pressure wall exhausted chamber volume");
        let p = self.absolute * self.volume / (self.volume - dv) - ATMOSPHERE as f64;
        let energy =
            -self.absolute * self.volume * (-dv / self.volume).ln_1p() - ATMOSPHERE as f64 * dv;
        // Normal pressure integrated over the patch and its first moment.
        // Gradient of the orientation with respect to the second endpoint.
        let g = (d * u.dot(moment) - moment * a) / axle.length();
        let force = [d * (0.5 * area) - g, d * (0.5 * area) + g].map(|j| -p * j);
        Load { energy, force }
    }
}

// Integrate from the farthest contacting station towards the near
// shoulder. A quadratic parameter smooths the square-root chord tip.
// Eight-point Gauss-Legendre quadrature, mirrored onto [0,1].
fn section(
    r: f64,
    h: f64,
    q: f64,
    slope: f64,
    span: f64,
    side: f64,
    b: f64,
    u: DVec3,
    radial: DVec3,
) -> (f64, f64, DVec3) {
    // Parameterise by sqrt(r-z) for both partial and full-width hits.
    // Rationalising (w0-w1) avoids cancellation at a parallel axle.
    let w0 = (r - q).sqrt();
    let w1 = ((r - q) - span * slope).max(0.).sqrt();
    let mut volume = 0.;
    let mut area = 0.;
    let mut moment = DVec3::ZERO;
    for (node, weight) in [
        (0.9602898564975363, 0.1012285362903763),
        (0.7966664774136267, 0.2223810344533745),
        (0.525532409916329, 0.3137066458778873),
        (0.1834346424956498, 0.362683783378362),
    ] {
        for t in [(1. - node) * 0.5, (1. + node) * 0.5] {
            let w = w1 + (w0 - w1) * t;
            let s = span * (1. - t) * (w0 + w) / (w0 + w1);
            let ds = span * weight * w / (w0 + w1);
            let z = q + s * slope;
            let y = w * (r + z).sqrt();
            let da = 2. * y * ds / b;
            volume += (r * r * y.atan2(z) - z * y) * ds;
            area += da;
            moment += (u * ((h - s) * side) + radial * z) * da;
        }
    }
    (volume, area, moment)
}

pub(in crate::explicit_drive) fn pressure_load(s: &mut ExplicitBeams, d: &mut Drive) {
    let Some(ledger) = d.pressure_wall.as_mut() else {
        return;
    };
    assert!(
        s.surface_contact && s.boxes.len() == 1 && s.shapes.is_empty(),
        "pressure wall experiment requires surface contact and one static box"
    );
    let wall = s.boxes[0];
    ledger.stored_j = 0.;
    for (cell, wheel) in ledger.chambers.iter_mut().zip(&d.config.wheels) {
        let nodes = [wheel.node1, wheel.node2];
        let x = nodes.map(|n| {
            let i = n as usize;
            let node = &s.nodes[i];
            assert!(
                node.has(NODE_NO_GROUND)
                    && !node.has(NODE_IMMOVABLE)
                    && !s.retired.get(i).copied().unwrap_or(false),
                "pressure wall requires live raycast hubs"
            );
            node.pos.as_dvec3() + s.origin.as_dvec3()
        });
        let load = cell.load(x, &wall);
        if let Some((last, forces)) = cell.previous.replace((x, load.force)) {
            for k in 0..2 {
                ledger.sampled_work_j += 0.5 * (forces[k] + load.force[k]).dot(x[k] - last[k]);
            }
        } else {
            assert_eq!(
                load.energy, 0.,
                "start pressure wall trials with unloaded tyres"
            );
        }
        let delta = load.energy - cell.stored_j;
        ledger.charged_j += delta.max(0.);
        ledger.released_j += (-delta).max(0.);
        cell.stored_j = load.energy;
        ledger.stored_j += cell.stored_j;
        ledger.peak_n = ledger.peak_n.max((load.force[0] + load.force[1]).length());
        for (node, f) in nodes.into_iter().zip(load.force) {
            if f != DVec3::ZERO {
                // Structural force, like the pressure groups. No clipping
                // or collision-energy removal in the pressure response.
                s.nodes[node as usize].force += f.as_vec3();
            }
        }
    }
    ledger.peak_j = ledger.peak_j.max(ledger.stored_j);
}

#[cfg(test)]
#[path = "pressure_tests.rs"]
mod tests;
