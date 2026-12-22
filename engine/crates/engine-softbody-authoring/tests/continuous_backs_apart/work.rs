//! Attribute the pre-reverse loss to steps, constraint rows and impact
//! zones. Keep the actual signed work and independent ledger alongside
//! phase estimates. The worst row alone cannot explain a whole step.
use super::*;
use serde_json::{json, Value};
use std::io::{BufWriter, Write};

pub(super) struct Audit {
    out: Option<std::path::PathBuf>,
    history: Vec<Value>,
    geometry: Option<BufWriter<std::fs::File>>,
    topology: Vec<Value>,
}

impl Audit {
    pub(super) fn new(w: &ExplicitBeamsWorld, kmh: f32) -> Self {
        let out = std::env::var_os("RUBBLE_LAB_OUT").map(std::path::PathBuf::from);
        let mut topology = Vec::new();
        let geometry = out.as_ref().map(|folder| {
            std::fs::create_dir_all(folder).unwrap();
            for car in &w.vehicles {
                let faces: Vec<_> = car.triangles.iter().map(|t| t.nodes).collect();
                topology.push(json!({"nodes":car.nodes.len(),"faces":faces}));
            }
            BufWriter::new(std::fs::File::create(folder.join(format!("impact-{kmh}.bin"))).unwrap())
        });
        Self {
            out,
            geometry,
            topology,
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
        // One frame per measured work increment, after the same step.
        // Bare collision nodes, never an interpolated render skin.
        if let Some(writer) = self.geometry.as_mut() {
            for car in &w.vehicles {
                for node in &car.nodes {
                    for x in (node.pos + car.origin).to_array() {
                        writer.write_all(&x.to_le_bytes()).unwrap();
                    }
                }
                for i in 0..car.triangles.len() {
                    writer
                        .write_all(&[u8::from(!car.tri_anti_only(i) && !car.tri_torn(i))])
                        .unwrap();
                }
            }
        }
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
            "zone_spin":c.zone_spin,"unresolved":c.unresolved,"largest":loss
        }));
    }

    pub(super) fn finish(self, incident: f64, kmh: f32, offset: f32) {
        if let Some(out) = self.out {
            self.geometry.unwrap().flush().unwrap();
            std::fs::create_dir_all(&out).unwrap();
            let data = json!({"kmh":kmh,"offset":offset,"incident":incident,"steps":self.history,"topology":self.topology});
            std::fs::write(out.join(format!("impact-{kmh}.json")), data.to_string()).unwrap();
        }
    }
}
