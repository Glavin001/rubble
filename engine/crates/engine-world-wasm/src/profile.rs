//! The profilers' bindings (`tools/webgpu-profile`, the pages' profiler panel,
//! `engine-webgpu/profiler.mjs`): host spans as `performance.measure`s, debug labels on the
//! step's GPU work, and the kernel replay. All measurement: none changes the simulation.

use crate::WebWorld;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = performance, js_name = now)]
    fn performance_now() -> f64;
    #[wasm_bindgen(js_namespace = performance, js_name = measure, catch)]
    fn performance_measure(name: &str, options: &JsValue) -> Result<JsValue, JsValue>;
}

fn now() -> f64 {
    performance_now()
}

/// A finished span as a `performance.measure` (Chrome's trace: User Timing, `blink.user_timing`).
fn measure(name: &'static str, start: f64, end: f64) {
    let o = js_sys::Object::new();
    let _ = js_sys::Reflect::set(&o, &"start".into(), &start.into());
    let _ = js_sys::Reflect::set(&o, &"end".into(), &end.into());
    let _ = performance_measure(name, &o);
}

std::thread_local! {
    static REPLAY: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Record host spans (`engine_webgpu::host_profile`) on the page's clock; with `measures`
/// each also becomes a `performance.measure` (for traces; it costs a call per span).
#[wasm_bindgen(js_name = setHostProfile)]
pub fn set_host_profile(on: bool, measures: bool) {
    engine_webgpu::host_profile::set_clock(now);
    engine_webgpu::host_profile::set_sink(if on && measures { Some(measure) } else { None });
    engine_webgpu::host_profile::set_enabled(on);
}

/// The spans since the last call, as JSON `[{n, s, d, y}]` (name, start ms, ms, GPU-wait
/// suspensions inside it).
#[wasm_bindgen(js_name = hostSpans)]
pub fn host_spans() -> String {
    engine_webgpu::host_profile::drain_json()
}

#[wasm_bindgen]
impl WebWorld {
    /// Name the step's GPU work after the plan (passes `step:<phase>`, debug groups
    /// `phase/kernel`), for Chrome's GPU traces. The same work either way.
    #[wasm_bindgen(js_name = setDebugLabels)]
    pub fn set_debug_labels(&mut self, on: bool) {
        self.world.sim_mut().set_debug_labels(on);
        if let Some(x) = self.world.explicit_vehicles() {
            x.set_debug_labels(on);
        }
    }

    /// The kernel replay of the next step (`WgpuSim::kernel_replay`): 1 when it ran (read
    /// [`Self::kernel_replay_result`]), 0 on an error (the result is `{"error": ...}`). It
    /// waits on the GPU, so call it through `WebAssembly.promising` (profiler.mjs
    /// `kernelReplay`), with the page's frame loop held: the world is borrowed throughout.
    #[wasm_bindgen(js_name = kernelReplayRun)]
    pub fn kernel_replay_run(&mut self, reps: u32) -> u32 {
        let opts = engine_webgpu::KernelReplayOptions {
            reps,
            whole_step_only: false,
        };
        let (ok, text) = match self.world.sim_mut().kernel_replay(opts) {
            Ok(r) => {
                let mut j = r.to_json();
                j["table"] = serde_json::Value::String(r.table(0));
                (1, j.to_string())
            }
            Err(e) => (0, serde_json::json!({ "error": format!("{e:#}") }).to_string()),
        };
        REPLAY.with(|r| *r.borrow_mut() = text);
        ok
    }

    /// Measurement (read-only, for the peak gate's configuration columns): what this World
    /// runs, from its own state rather than a page's URL. JSON: `rigidSleep` (bodies sleep:
    /// the solver's sleep time is finite), `vehicles` (count), per vehicle `selfColliders`
    /// (nodes in its self-collision candidate list, as uploaded: 0 means the car has no
    /// self-collision), `triangles` (its collision triangles), `cars` (per vehicle: nodes,
    /// beams and a structural fingerprint, to tell which car file it is), and for the fleet
    /// `surface`
    /// (surface contact), `vehicleSleep`, `bitExact`, `perfFlags`, `perfFlags2` (the second word), `selfSplitUsed` (the
    /// last frame ran self-collision's split passes).
    #[wasm_bindgen(js_name = runConfig)]
    pub fn run_config(&self) -> String {
        let solver = self.world.solver();
        let mut j = serde_json::json!({
            "rigidSleep": solver.sleep_time < engine_exec::rigid_plan::SLEEP_NEVER_S,
            "vehicles": self.world.explicit_vehicles_as_added().len(),
            "selfColliders": self.world.explicit_vehicles_as_added().iter().map(|v| v.candidates.len()).collect::<Vec<_>>(),
            "triangles": self.world.explicit_vehicles_as_added().iter().map(|v| v.triangles.len()).collect::<Vec<_>>(),
            // Which car each is, from the World's own copy: its size and a fingerprint of its
            // structure (FNV-1a of node and beam counts, every beam's ends and rest length and
            // every node's mass), the same for two loads of one car file.
            "cars": self.world.explicit_vehicles_as_added().iter().map(|v| {
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                let mut eat = |x: u32| {
                    for b in x.to_le_bytes() {
                        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
                    }
                };
                eat(v.nodes.len() as u32);
                eat(v.beams.len() as u32);
                for b in &v.beams {
                    eat(b.a);
                    eat(b.b);
                    eat(b.rest.to_bits());
                }
                for n in &v.nodes {
                    eat(n.mass.to_bits());
                }
                serde_json::json!({ "nodes": v.nodes.len(), "beams": v.beams.len(), "fingerprint": format!("{h:016x}") })
            }).collect::<Vec<_>>(),
        });
        if let Some(g) = self.world.explicit_vehicles() {
            j["surface"] = g.layout().surface.into();
            j["vehicleSleep"] = g.sleep_on().into();
            j["bitExact"] = g.bit_exact().into();
            j["perfFlags"] = g.perf_flags().into();
            j["perfFlags2"] = g.perf_flags2().into();
            j["selfSplitUsed"] = g.self_split_used().into();
            // Vehicle contact's frames without a group on the wide passes: the setting can
            // act, frames on the split group path and those that took them, the host's
            // reads of the plan's count (the last one and the read's state), and why the
            // last sampled group frame did not take them.
            let v = g.vv_wide_stats();
            j["vvWide"] = serde_json::json!({
                "on": v.on, "groupFrames": v.group_frames, "wideFrames": v.wide_frames,
                "reads": v.reads, "seen": v.seen, "readState": v.read_state, "why": v.why,
            });
        }
        // (Modules created synchronously after the first step before their compile finished:
        // none on a correct schedule; engine_webgpu::note_pipeline_creation.)
        j["coldPipelines"] = engine_webgpu::cold_pipeline_creations().into();
        j.to_string()
    }

    /// The last kernel replay's report (JSON).
    #[wasm_bindgen(js_name = kernelReplayResult)]
    pub fn kernel_replay_result(&self) -> String {
        REPLAY.with(|r| r.borrow().clone())
    }
}
