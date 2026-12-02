//! A compute pipeline exactly as a host creates it (its WGSL, entry point and bind
//! group layout), so a browser host can compile it ahead with
//! `createComputePipelineAsync` before the synchronous creation.
//!
//! Why: in Chrome a synchronous `createComputePipeline` compiles on the GPU
//! process's main thread. A kernel whose Metal compile takes longer than Chrome's
//! GPU watchdog (the explicit solver's contact frame: about a minute cold on an
//! M3 Max) makes a windowed Chrome kill the GPU process, and every WebGPU device
//! is lost ("A valid external Instance reference no longer exists"). Headless
//! Chrome does not arm that watchdog. An async creation compiles on a worker
//! thread instead; once it finishes, the synchronous creation of the same
//! descriptor is a cache hit (Dawn's pipeline cache, then the Metal shader cache).
//! The pipelines are the same objects either way: nothing about the kernels changes.

/// One compute pipeline's descriptor, as plain data.
#[derive(Clone, Debug)]
pub struct ComputeSpec {
    pub label: &'static str,
    /// The module's name (a loading card's progress line).
    pub module: &'static str,
    /// The WGSL exactly as passed to `create_shader_module`.
    pub wgsl: String,
    pub entry: &'static str,
    /// The single bind group's layout entries; `None`: the automatic layout.
    pub layout: Option<Vec<wgpu::BindGroupLayoutEntry>>,
    /// Not needed for the first frame (the host creates it at first use): a browser
    /// host compiles it after the others, without waiting for it.
    pub deferred: bool,
}

/// Pipelines compiled ahead (a browser host's `createComputePipelineAsync`): a host
/// that compiles deferred specs turns the gate on and marks each module when its
/// compile has finished; until then a path that only saves time (self-collision split,
/// [`crate::ExplicitBeamsGpu::set_self_split`]) keeps the path it replaces (the same
/// results), so the page never waits on a synchronous compile of a deferred kernel.
/// Without the gate (native hosts) every module counts as ready.
mod ready {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;
    static GATE: AtomicBool = AtomicBool::new(false);
    static DONE: Mutex<Vec<String>> = Mutex::new(Vec::new());

    /// Gate the deferred paths on their compiles ([`mark_pipeline_compiled`]).
    pub fn set_pipeline_gate(on: bool) {
        GATE.store(on, Ordering::Relaxed);
    }

    /// Module `module`'s async compile has finished.
    pub fn mark_pipeline_compiled(module: &str) {
        let mut d = DONE.lock().unwrap_or_else(|e| e.into_inner());
        if !d.iter().any(|m| m == module) {
            d.push(module.to_string());
        }
    }

    /// Whether a host compiles pipelines ahead ([`set_pipeline_gate`]): a browser's.
    pub fn pipeline_gated() -> bool {
        GATE.load(Ordering::Relaxed)
    }

    /// Whether `module` can be created without waiting on its compile.
    pub fn pipeline_ready(module: &str) -> bool {
        !GATE.load(Ordering::Relaxed) || DONE.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|m| m == module)
    }

    static STEPPING: AtomicBool = AtomicBool::new(false);
    static COLD: Mutex<Vec<String>> = Mutex::new(Vec::new());
    /// The gated specs' (module, label, entry): a creation names its module by one of them.
    static SPECS: Mutex<Vec<[String; 3]>> = Mutex::new(Vec::new());

    /// The specs a gated host compiles ([`set_pipeline_gate`]): the modules
    /// [`note_pipeline_creation`] judges.
    pub fn register_pipeline_specs(specs: &[super::ComputeSpec]) {
        let mut d = SPECS.lock().unwrap_or_else(|e| e.into_inner());
        for s in specs {
            if !d.iter().any(|k| k[0] == s.module) {
                d.push([s.module.to_string(), s.label.to_string(), s.entry.to_string()]);
            }
        }
    }

    /// The host's first step has run: from now on a gated host must never create a module
    /// whose compile has not finished ([`note_pipeline_creation`]).
    pub fn mark_first_step() {
        STEPPING.store(true, Ordering::Relaxed);
    }

    /// A host is about to create a pipeline of `module` synchronously. On a gated host (a
    /// browser's) after the first step, a module whose async compile has not finished
    /// compiles on the GPU process's main thread, the way a windowed Chrome's GPU watchdog
    /// kills the device: a schedule that let a frame take a path before its module was
    /// ready. Debug builds panic; release builds count it ([`cold_pipeline_creations`],
    /// the peak gate's "pipelines created after the first step"). A module whose compile
    /// has finished is a cache hit and is not counted here.
    pub fn note_pipeline_creation(module: &str) {
        if !GATE.load(Ordering::Relaxed) || !STEPPING.load(Ordering::Relaxed) {
            return;
        }
        // (A creation names its module, label or entry; one of no gated spec is not judged.)
        let known = {
            let d = SPECS.lock().unwrap_or_else(|e| e.into_inner());
            let by = |i: usize| d.iter().find(|k| k[i] == module).map(|k| k[0].clone());
            by(0).or_else(|| by(1)).or_else(|| by(2))
        };
        let Some(module) = known else { return };
        if pipeline_ready(&module) {
            return;
        }
        let module = module.as_str();
        if cfg!(debug_assertions) {
            panic!("pipeline {module} created synchronously after the first step before its compile finished");
        }
        COLD.lock().unwrap_or_else(|e| e.into_inner()).push(module.to_string());
    }

    /// The modules created cold after the first step ([`note_pipeline_creation`]): none on
    /// a correct schedule.
    pub fn cold_pipeline_creations() -> Vec<String> {
        COLD.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}
pub use ready::{
    cold_pipeline_creations, mark_first_step, mark_pipeline_compiled, note_pipeline_creation, pipeline_gated,
    pipeline_ready, register_pipeline_specs, set_pipeline_gate,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// A gated host's creation of a registered module after the first step: a cold one
    /// (its compile not finished) is an error (debug: a panic; release: counted), a
    /// compiled one (a cache hit) and a module of no spec are not. Before the first step
    /// nothing is judged.
    #[test]
    fn cold_creation_after_the_first_step_is_caught() {
        let spec = |module: &'static str, label: &'static str, entry: &'static str| ComputeSpec {
            label,
            module,
            wgsl: String::new(),
            entry,
            layout: None,
            deferred: true,
        };
        register_pipeline_specs(&[spec("test_cold_mod", "test_cold_label", "test_cold_entry"), spec("test_warm_mod", "l", "e")]);
        set_pipeline_gate(true);
        note_pipeline_creation("test_cold_mod"); // (before the first step: not judged)
        mark_first_step();
        mark_pipeline_compiled("test_warm_mod");
        note_pipeline_creation("test_warm_mod");
        note_pipeline_creation("not_a_spec");
        let cold = std::panic::catch_unwind(|| note_pipeline_creation("test_cold_label"));
        set_pipeline_gate(false);
        if cfg!(debug_assertions) {
            assert!(cold.is_err(), "a cold creation must panic in debug builds");
        } else {
            assert_eq!(cold_pipeline_creations(), vec!["test_cold_mod".to_string()]);
        }
    }
}
