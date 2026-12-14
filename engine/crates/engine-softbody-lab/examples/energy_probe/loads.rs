//! Single-pass diagnostic of finite-strength JBeam links. JBeamPlain's stored
//! force is the spring and damper trial force, before plastic relief. The break
//! check uses the force after relief. A ratio above one here is NOT a break.
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitKind};
use serde_json::{json, Value};

struct Link {
    index: usize,
    step_ms: f64,
    force: f32,
    strength: f32,
    peak: f32,
}

pub(super) struct Loads(Vec<Link>);

impl Loads {
    pub(super) fn new(initial: &ExplicitBeams, enabled: bool) -> Self {
        if !enabled {
            return Self(Vec::new());
        }
        Self(
            initial
                .beams
                .iter()
                .enumerate()
                .filter(|(_, b)| b.kind == ExplicitKind::JbeamPlain && b.strength.is_finite() && b.strength > 0.)
                .map(|(index, b)| Link {
                    index,
                    step_ms: 0.,
                    force: 0.,
                    strength: b.strength,
                    peak: 0.,
                })
                .collect(),
        )
    }

    pub(super) fn observe(&mut self, v: &ExplicitBeams, time: f64) {
        for link in &mut self.0 {
            let b = &v.beams[link.index];
            if b.broken || b.strength <= 0. {
                continue;
            }
            let ratio = b.force.abs() / b.strength;
            if ratio > link.peak {
                link.peak = ratio;
                link.step_ms = time;
                link.force = b.force;
                link.strength = b.strength;
            }
        }
    }

    pub(super) fn append(&self, report: &mut Value, v: &ExplicitBeams, info: &super::Info) {
        if self.0.is_empty() {
            return;
        }
        let links = self.0.iter().map(|link| {
            let b = &v.beams[link.index];
            json!({
                "index": link.index, "a": info.name(b.a as usize), "b": info.name(b.b as usize),
                "simulation_ms": link.step_ms, "trial_n": link.force, "strength_n": link.strength,
                "trial_ratio": link.peak, "broken_at_end": b.broken,
            })
        }).collect::<Vec<_>>();
        report["live_trial_loads"] = Value::Array(links);
    }
}
