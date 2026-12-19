//! Observe only committed trial frames. An error may leave the world
//! partially advanced, so the rejected state is never sampled.
use super::*;
use serde_json::Value;

#[derive(Default)]
pub(super) struct Trace {
    frames: Vec<Value>,
    geometry: Option<Value>,
}

impl Trace {
    pub(super) fn sample(
        &mut self,
        w: &ExplicitBeamsWorld,
        skin: &Skin,
        crossings: usize,
        strikes: &[engine_softbody::torn_patch::TrussStrike],
    ) {
        let s = &w.vehicles[0];
        let tool = &w.vehicles[1];
        if self.geometry.is_none() {
            let edges = |b: &ExplicitBeams| b.beams.iter().map(|e| [e.a, e.b]).collect::<Vec<_>>();
            self.geometry = Some(json!({
                "triangles": s.triangles.iter().map(|t| t.nodes).collect::<Vec<_>>(),
                "edges": edges(s),
                "truss": edges(tool),
                "anchors": s.nodes.iter().enumerate().filter_map(|(i,n)| n.has(NODE_IMMOVABLE).then_some(i)).collect::<Vec<_>>(),
                "tool_kg": tool.nodes.iter().map(|n| n.mass).sum::<f32>(),
                "tip_kg": tool.nodes[0].mass,
            }));
        }
        let xyz = |b: &ExplicitBeams| {
            b.nodes
                .iter()
                .map(|n| (n.pos + b.origin).to_array())
                .collect::<Vec<_>>()
        };
        assert_eq!(w.steps, self.frames.len() as u64);
        self.frames.push(json!({
            "step": w.steps, "sheet": xyz(s), "tool": xyz(tool), "skin": skin,
            "tip_vz":tool.nodes[0].vel.z, "work_j": total_contact_work(w),
            "plastic":s.beams.iter().map(|b| b.rest/b.rest0-1.).collect::<Vec<_>>(),
            "breaks":s.beams.iter().enumerate().filter_map(|(i,b)| b.broken.then_some(i)).collect::<Vec<_>>(),
            "strikes":strikes.iter().map(|h|json!({
                "point":h.position.to_array(),"face":h.face,"sector":h.sector,"edge":h.edge,
                "impulse_ns":h.impulse_ns,"fraction":h.fraction,"kinetic_j":h.work_j,"midpoint_j":h.midpoint_j
            })).collect::<Vec<_>>(),
            "crossings":crossings, "hits": w.continuous.as_ref().unwrap().total.ccd.hits,
        }));
    }

    pub(super) fn finish(self, x: f32, error: Option<&String>, failed: &[String]) -> Value {
        json!({"lane":x, "geometry":self.geometry, "frames": self.frames, "stop":error,"failures":failed})
    }
}

pub(super) fn save(folder: &std::path::Path, lanes: Vec<Value>, speed: f32) {
    assert_eq!(lanes.len(), 2);
    let data = json!({"lanes":lanes, "speed":speed, "step_ms":engine_softbody::explicit_beams::STEP*1000.,
        "budget_j": 0.05 * 0.5 * speed * speed});
    std::fs::create_dir_all(folder).unwrap();
    let raw = serde_json::to_string(&data)
        .unwrap()
        .replace('<', "\\u003c");
    std::fs::write(folder.join("trial.json"), &raw).unwrap();
    std::fs::write(
        folder.join("index.html"),
        include_str!("replay.html").replace("__TRIAL__", &raw),
    )
    .unwrap();
    eprintln!("V7 replay {}", folder.join("index.html").display());
}
