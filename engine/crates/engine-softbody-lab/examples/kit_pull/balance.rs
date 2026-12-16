//! Work of one fixed-weight attachment. Split the discrepancy between
//! midpoint kinetic work and trapezoidal force times material displacement.
//! Each interval uses the actual node positions, including shifts and
//! changes of origin. No state changes or corrective forces.
use engine_softbody::{explicit_beams::ExplicitBeams, explicit_tab::Response};
use glam::DVec3;
use serde_json::{json, Value};

#[derive(Default)]
pub struct Balance {
    displacement: f64,
    impulse: f64,
    trapezoid: f64,
    transport: f64,
    shift: f64,
    lift: f64,
    boundary: f64,
    end: Option<Response>,
}

impl Balance {
    pub fn sample(
        &mut self,
        car: &ExplicitBeams,
        loads: &[(usize, DVec3, f64, DVec3)],
        start: Response,
        end: Response,
    ) {
        let h = f64::from(super::super::STEP);
        for &(i, x, weight, v) in loads {
            let u = car.nodes[i].vel.as_dvec3();
            let dx = car.origin.as_dvec3() + car.nodes[i].pos.as_dvec3() - x;
            let f = -weight * start.force_on_a_n;
            let g = -weight * end.force_on_a_n;
            let mean = 0.5 * (f + g);
            self.displacement += f.dot(dx);
            self.impulse += f.dot(v + u) * 0.5 * h;
            self.trapezoid += mean.dot(dx);
            self.transport += mean.dot(u * h - dx);
            self.boundary += (f.dot(v) - g.dot(u)) * 0.5 * h;
            if let Some(d) = car.shift_applied.get(i) {
                self.shift -= mean.dot(d.as_dvec3());
            }
            if let Some(d) = car.ground_lift.get(i) {
                self.lift -= mean.y * f64::from(*d);
            }
        }
        self.end = Some(end);
    }

    pub fn report(&self) -> Value {
        let r = self.end.unwrap_or_default();
        let cost = r.stored_j + r.plastic_j + r.fracture_j;
        json!({
            "stored":r.stored_j, "plastic":r.plastic_j, "fracture":r.fracture_j,
            "impulse":self.impulse, "impulseResidual":self.impulse+cost,
            "onNodes":self.displacement, "residual":self.displacement+cost,
            "trapezoid":self.trapezoid, "lawResidual":self.trapezoid+cost,
            "transport":self.transport, "contactShift":self.shift, "groundLift":self.lift,
            "otherTransport":self.transport-self.shift-self.lift, "boundary":self.boundary,
            "accountingError":self.impulse-self.trapezoid-self.transport-self.boundary
        })
    }
}
