//! Side view of the four measured support-edge cases.
use serde_json::{json, Value};
use stress_ref::world::World;

pub(super) struct Trace {
    enabled: bool,
    pub frames: Vec<Value>,
}

impl Trace {
    pub fn new(w: &World) -> Self {
        let mut trace = Self {
            enabled: std::env::var_os("RUBBLE_LAB_OUT").is_some(),
            frames: Vec::new(),
        };
        trace.record(w);
        trace
    }

    pub fn record(&mut self, w: &World) {
        if !self.enabled {
            return;
        }
        let state = w.snapshot();
        let b = &state.chunks[1];
        self.frames.push(json!({
            "ms":w.solver.time*1000.,
            "xM":b.center[0],
            "zM":b.center[2],
            "angleRad":b.rotation[0][2].atan2(b.rotation[2][2]),
            "contactJ":state.energy.contact_dissipation,
        }));
    }
}

pub(super) fn write(cases: Vec<Value>) {
    let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let record = json!({
        "test":"a_loose_block_tips_only_beyond_the_support_edge",
        "method":"stress-ref · finite_surface_crush",
        "cases":cases
    })
    .to_string();
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("edge.json"), &record).unwrap();
    std::fs::write(
        dir.join("index.html"),
        include_str!("edge.html").replace("__TRACE__", &record),
    )
    .unwrap();
}
