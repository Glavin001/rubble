//! Attribute the pre-reverse loss to steps, constraint rows and impact
//! zones. Keep the actual signed work and independent ledger alongside
//! phase estimates. The worst row alone cannot explain a whole step.
use super::*;
use serde_json::{json, Value};

pub(super) struct Audit {
    out: Option<std::path::PathBuf>,
    history: Vec<Value>,
}

impl Audit {
    pub(super) fn new() -> Self {
        Self {
            out: std::env::var_os("RUBBLE_LAB_OUT").map(Into::into),
            history: Vec::new(),
        }
    }

    pub(super) fn sample(&mut self, w: &ExplicitBeamsWorld) {
        if self.out.is_none() {
            return;
        }
        let (Some(d), Some(e)) = (&w.continuous, &w.ledger) else {
            return;
        };
        let c = &d.last.ccd;
        let loss = c.largest_loss.map(|r| {
            json!({
                "nodes":r.nodes, "split":r.split, "weights":r.weights,
                "normal":r.normal,"pre":r.pre,"post":r.post,"prior":r.prior,
                "impulse":r.impulse,"work":r.work
            })
        });
        self.history.push(json!({
            "step":d.total.steps,"contact":d.total.contact_work,
            "ledger":e.w_continuous,"beam":e.w_beams,"stored":e.elastic,
            "rows":c.work_rows,"zones":c.work_zones,"zone_count":c.zones,
            "unresolved":c.unresolved,"largest":loss
        }));
    }

    pub(super) fn finish(self, incident: f64, kmh: f32, offset: f32) {
        if let Some(out) = self.out {
            std::fs::create_dir_all(&out).unwrap();
            let data = json!({"kmh":kmh,"offset":offset,"incident":incident,"steps":self.history});
            std::fs::write(out.join(format!("impact-{kmh}.json")), data.to_string()).unwrap();
        }
    }
}
