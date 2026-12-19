//! Replay of the same CPU steps as the sustained press acceptance test.
use serde_json::{json, Value};
use std::path::PathBuf;
use stress_ref::world::World;

pub(super) struct Trace {
    out: Option<PathBuf>,
    side: f64,
    frames: Vec<Value>,
}

impl Trace {
    pub fn new(w: &World, side: f64) -> Self {
        let mut trace = Self {
            out: std::env::var_os("RUBBLE_LAB_OUT").map(PathBuf::from),
            side,
            frames: Vec::new(),
        };
        if trace.out.is_some() {
            trace.sample(w, 0., 0.);
        }
        trace
    }

    pub fn record(&mut self, w: &mut World, load_time: f64, depth: f64) {
        if self.out.is_some() {
            // The solver samples external loads at the beginning of
            // the step. A centred point force does not depend on pose.
            let load = -w.scene_loads_at(load_time).force[0][1].z;
            self.sample(w, load, depth);
        }
    }

    fn sample(&mut self, w: &World, load: f64, depth: f64) {
        let joint = &w.solver.bonds[0][0];
        self.frames.push(json!({
            "ms":w.solver.time*1000.,
            "loadN":load,
            "reactionN":w.solver.reaction_world(0,0).0.z,
            "closureMm":depth*1000.,
            "broken":!joint.alive,
            "crushDamage":joint.joint.crush,
            "bondJ":w.solver.energy.bond_dissipation,
            "contactJ":w.contact.dissipated,
        }));
    }

    pub fn write(self, program: Vec<[f64; 2]>, stroke: f64, fracture: f64, dt: f64) {
        let Some(dir) = self.out else { return };
        let record = json!({
            "test":"failed_joint_supports_a_sustained_press",
            "method":"stress-ref · finite_surface_crush",
            "sideMm":self.side*1000.,
            "strokeMm":stroke*1000.,
            "fractureJ":fracture,
            "stepSeconds":dt,
            "loadSecondsN":program,
            "frames":self.frames,
        })
        .to_string();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("press.json"), &record).unwrap();
        let html = include_str!("press.html").replace("__TRACE__", &record);
        std::fs::write(dir.join("index.html"), html).unwrap();
    }
}
