//! Rubble's [`World`] for the web pages (wasm-bindgen): the host native and Unreal
//! run, on the browser's WebGPU through wgpu. A thin boundary like `engine-ffi`'s C
//! ABI: definitions arrive as plain objects whose missing fields keep the Rust
//! defaults, handles are numbers (`u64` bits as `f64`, exact below 2^53), and frames
//! leave as flat typed arrays.
//!
//! Nothing here waits on the GPU. [`WebWorld::step`] steps only while a readback
//! slot is free (otherwise it returns `false` and the page tries again next frame),
//! so a step never blocks on an earlier one's readback; [`WebWorld::poll`] returns
//! the frames that are ready.
//!
//! The page renders on the world's own device ([`WebWorld::device`]) and can bind
//! the world's buffers in place ([`WebWorld::pose_buffer`]).

use rubble::*;
use wasm_bindgen::prelude::*;

/// The range scenes (`rubble::play`), at the paths the pages' bindings use.
pub use rubble::play::{broadside, range, timber_yard};
/// Broadside (`broadside.html`) and the timber yard (`timber.html`): their scenes stepped
/// in Rust, the page draws their poses.
mod broadside_page;
pub use broadside_page::*;
/// What a range page plays (`rubble::play::stage`, also drawn natively by engine-viewer's
/// `world_viewer`).
pub use rubble::play::stage as play;

/// The large-maps city (`city.html`): `rubble::city` placed over frames.
mod city;
mod compare;
mod defs;
mod demo;
mod explicit;
mod explicit_world;
mod frame;
/// Physics first: which displayed frames a page draws while the World steps.
mod draw_pacer;
/// Real-time pacing of the explicit solver's fixed steps on a display.
mod frame_pacer;
mod guidance;
/// The fracture lab (`fracture/`): its scenes as destructibles, its shots.
mod lab;
pub mod lab_scenes;
mod motion;
mod presets;
mod profile;
mod read;
mod scene;
mod showcase;
mod showcase_world;
mod stability;
mod studio;
mod ring_drive;
mod vehicle_lab;
mod soft;
mod terrain;
mod vehicle;

pub use city::WebCity;
pub use frame::WebFrame;
pub use draw_pacer::DrawPacer;
pub use frame_pacer::FramePacer;
pub use lab::{check_lab_chunk_order, LabRun, LabScene, LabSettleJob};
/// The lab's scene bindings (`engine-fracture-wasm`), exported from this module too.
pub use engine_fracture_wasm;
pub use scene::WebSnapshot;
pub use explicit::{crash_reference_registry, crash_reference_registry_json, explicit_sedan_truck, ExplicitSim};

fn err(e: impl std::fmt::Display) -> JsValue {
    js_sys::Error::new(&e.to_string()).into()
}

/// An error, with the device's first uncaptured error or loss after it: a failed
/// readback says only that the browser refused to map it.
fn res<T>(r: anyhow::Result<T>) -> Result<T, JsValue> {
    r.map_err(|e| {
        let gpu = gpu_error();
        if gpu.is_empty() {
            err(format!("{e:#}"))
        } else {
            err(format!("{e:#} (GPU: {gpu})"))
        }
    })
}

static GPU_ERROR: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// The world device's first uncaptured WebGPU error and its loss, if any ("" while
/// there is none): what a phone's missing console would otherwise hide.
#[wasm_bindgen(js_name = gpuError)]
pub fn gpu_error() -> String {
    GPU_ERROR.lock().map(|s| s.clone()).unwrap_or_default()
}

fn note_gpu_error(what: String) {
    web_sys::console::error_1(&what.clone().into());
    if let Ok(mut e) = GPU_ERROR.lock() {
        if e.len() < 2000 {
            if !e.is_empty() {
                e.push_str("; ");
            }
            e.push_str(&what);
        }
    }
}

// A fast web build's kernels (compiled at run time, engine_webgpu::kernel_store): read
// from `generated/kernels/` beside this module (build-web.sh copies the native store
// there), synchronously, as the engine asks for one (its constructors do not wait).
#[wasm_bindgen(inline_js = "export function rubble_kernel_file(rel) {
  const r = new XMLHttpRequest();
  r.open('GET', new URL('../../../kernels/' + rel, import.meta.url), false);
  r.send();
  if (r.status !== 200) throw new Error('kernels/' + rel + ': HTTP ' + r.status);
  return r.responseText;
}")]
extern "C" {
    #[wasm_bindgen(catch)]
    fn rubble_kernel_file(rel: &str) -> Result<String, JsValue>;
}

fn kernel_file(rel: &str) -> Result<String, String> {
    rubble_kernel_file(rel).map_err(|e| format!("{e:?}"))
}

#[wasm_bindgen(start)]
pub fn start() {
    engine_webgpu::set_kernel_loader(kernel_file);
    std::panic::set_hook(Box::new(|info| {
        web_sys::console::error_1(&info.to_string().into());
        if let Ok(mut last) = PANIC.lock() {
            *last = info.to_string();
        }
    }));
}

static PANIC: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// The last panic's message (a panic traps the export as "unreachable").
#[wasm_bindgen(js_name = lastPanic)]
pub fn last_panic() -> String {
    PANIC.lock().map(|s| s.clone()).unwrap_or_default()
}

/// A high-performance WebGPU adapter's device with its full limits: what
/// `engine_webgpu::default_device` opens natively.
pub(crate) async fn web_device() -> Result<(wgpu::AdapterInfo, wgpu::Device, wgpu::Queue), JsValue> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::BROWSER_WEBGPU;
    let instance = wgpu::Instance::new(desc);
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            ..Default::default()
        })
        .await
        .map_err(|e| err(format!("no WebGPU adapter: {e}")))?;
    let info = adapter.get_info();
    let features = adapter.features()
        & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("rubble world"),
            required_features: features,
            required_limits: adapter.limits(),
            ..Default::default()
        })
        .await
        .map_err(|e| err(format!("WebGPU device: {e}")))?;
    device.on_uncaptured_error(std::sync::Arc::new(|e: wgpu::Error| note_gpu_error(e.to_string())));
    DEVICE_LOST.store(false, std::sync::atomic::Ordering::Relaxed);
    device.set_device_lost_callback(|reason, message| {
        DEVICE_LOST.store(true, std::sync::atomic::Ordering::Relaxed);
        note_gpu_error(format!("device lost ({reason:?}): {message}"))
    });
    Ok((info, device, queue))
}

/// Set by the device-lost callback; cleared when a new device is opened.
static DEVICE_LOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set by the first step taken after a load's kernels were compiled: the page is
/// running (its renderers built, its first frame owed). The deferred kernels' compiles
/// start only then: started before, Chrome builds the page's render pipelines behind
/// them (measured: "Building the renderers" 50 s behind a 50 s fallback kernel).
static RUNNING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What a load reports to its page (`load-progress.mjs` `loading.progress`), one
/// line per event:
/// - `spawn`: the vehicles are being built;
/// - `kernels <json>`: the kernels about to compile, `[{name, key, bytes, deferred}]`
///   (`key`: a hash of the kernel's WGSL and entry, so a page can tell a kernel it
///   has compiled before from a changed one);
/// - `compiling <name>`: that kernel's compile starts (they run one at a time);
/// - `compiled <name> <ms>`: it finished, `ms` after it started;
/// - `failed <name> <ms> <message>`: the browser rejected it (or lost the device);
/// - `stage <text>`: a stage of the load (the World's own kernels: [`warm_world`]).
pub(crate) type Hear = std::rc::Rc<dyn Fn(String)>;

/// Whether the browser has lost the world's device (nothing more may be created
/// or submitted on it: wgpu panics on a lost device's errors).
pub(crate) fn device_lost() -> bool {
    DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the browser has lost the world's WebGPU device. A page checks this
/// before stepping and stops for good when it is set (no rebuild by itself).
#[wasm_bindgen(js_name = deviceLost)]
pub fn device_lost_js() -> bool {
    device_lost()
}

/// World steps a page keeps in flight (submitted, their readback not yet back) in
/// a world with explicit vehicles: the queue stays this short whatever a step
/// costs, so a slow or broken state cannot pile up GPU work behind it. A step not
/// taken is not owed later (the simulation runs slower instead). Pacing only: the
/// steps taken are the same steps.
pub const EXPLICIT_STEPS_IN_FLIGHT: usize = 2;
static STEPS_IN_FLIGHT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(EXPLICIT_STEPS_IN_FLIGHT);

/// World steps with explicit vehicles kept in flight (1 to 4; the default is
/// [`EXPLICIT_STEPS_IN_FLIGHT`]): more lets the GPU start a step while the last one's
/// readback is still on its way back (the browser lands a map a while after the GPU is
/// done), at the cost of the host's readings arriving that many steps later. Pacing
/// only: the steps taken are the same steps.
#[wasm_bindgen(js_name = setStepsInFlight)]
pub fn set_steps_in_flight(n: u32) {
    STEPS_IN_FLIGHT.store((n as usize).clamp(1, 4), std::sync::atomic::Ordering::Relaxed);
}

/// A page's optional progress function as a [`Hear`].
pub(crate) fn hear_fn(progress: Option<js_sys::Function>) -> Hear {
    std::rc::Rc::new(move |line: String| {
        if let Some(f) = progress.as_ref() {
            let _ = f.call1(&JsValue::NULL, &line.into());
        }
    })
}

/// Each spec's display name: its module, with the entry point where two specs
/// share a module.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
fn kernel_names(specs: &[engine_webgpu::ComputeSpec]) -> Vec<String> {
    specs
        .iter()
        .map(|s| {
            if specs.iter().filter(|o| o.module == s.module).count() > 1 {
                format!("{}:{}", s.module, s.entry)
            } else {
                s.module.to_string()
            }
        })
        .collect()
}

/// FNV-1a of a kernel's WGSL and entry point (the `key` of a `kernels` event).
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
fn kernel_key(s: &engine_webgpu::ComputeSpec) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.wgsl.bytes().chain([0]).chain(s.entry.bytes()) {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")
}

/// Start one spec's `createComputePipelineAsync` (`None`: a layout this cannot
/// express; the synchronous creation makes it).
#[cfg(target_arch = "wasm32")]
fn start_pipeline(device: &wgpu::Device, s: &engine_webgpu::ComputeSpec) -> Result<Option<js_sys::Promise>, JsValue> {
    start_pipeline_parts(device, s.label, &s.wgsl, Some(s.entry), s.layout.as_deref())
}

/// [`start_pipeline`] from its parts (`entry` `None`: the module's one entry point, as a
/// World kernel is created; `layout` `None`: the automatic layout).
#[cfg(target_arch = "wasm32")]
fn start_pipeline_parts(
    device: &wgpu::Device,
    label: &str,
    wgsl: &str,
    entry_point: Option<&str>,
    layout: Option<&[wgpu::BindGroupLayoutEntry]>,
) -> Result<Option<js_sys::Promise>, JsValue> {
    use js_sys::{Array, Function, Object, Reflect};
    use wasm_bindgen::JsCast;
    let Some(gpu) = device.as_webgpu() else {
        return Ok(None);
    };
    let gpu: &JsValue = gpu.as_ref();
        let call = |obj: &JsValue, name: &str, arg: &JsValue| -> Result<JsValue, JsValue> {
            let f: Function = Reflect::get(obj, &name.into())?.dyn_into()?;
            f.call1(obj, arg)
        };
        let object = |fields: &[(&str, JsValue)]| -> Result<JsValue, JsValue> {
            let o = Object::new();
            for (k, v) in fields {
                Reflect::set(&o, &(*k).into(), v)?;
            }
            Ok(o.into())
        };
        let entry = |e: &wgpu::BindGroupLayoutEntry| -> Option<Result<JsValue, JsValue>> {
            let wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset,
                min_binding_size,
            } = e.ty
            else {
                return None;
            };
            let kind = match ty {
                wgpu::BufferBindingType::Uniform => "uniform",
                wgpu::BufferBindingType::Storage { read_only: true } => "read-only-storage",
                wgpu::BufferBindingType::Storage { read_only: false } => "storage",
            };
            Some((|| {
                let buffer = object(&[
                    ("type", kind.into()),
                    ("hasDynamicOffset", has_dynamic_offset.into()),
                    (
                        "minBindingSize",
                        (min_binding_size.map_or(0, |n| n.get()) as f64).into(),
                    ),
                ])?;
                object(&[
                    ("binding", e.binding.into()),
                    ("visibility", e.visibility.bits().into()),
                    ("buffer", buffer),
                ])
            })())
        };
            let layout = match layout {
                None => JsValue::from_str("auto"),
                Some(entries) => {
                    let list = Array::new();
                    for e in entries {
                        match entry(e) {
                            Some(v) => list.push(&v?),
                            None => return Ok(None),
                        };
                    }
                    let bgl = call(
                        gpu,
                        "createBindGroupLayout",
                        &object(&[("entries", list.into())])?,
                    )?;
                    let groups = Array::of1(&bgl);
                    call(
                        gpu,
                        "createPipelineLayout",
                        &object(&[("bindGroupLayouts", groups.into())])?,
                    )?
                }
            };
            let module = call(
                gpu,
                "createShaderModule",
                &object(&[("label", label.into()), ("code", wgsl.into())])?,
            )?;
            let compute = match entry_point {
                Some(e) => object(&[("module", module), ("entryPoint", e.into())])?,
                None => object(&[("module", module)])?,
            };
            let desc = object(&[
                ("label", label.into()),
                ("layout", layout),
                ("compute", compute),
            ])?;
            Ok(Some(
                call(gpu, "createComputePipelineAsync", &desc)?.dyn_into()?,
            ))
}

/// Compile `specs` with `createComputePipelineAsync`, one at a time (the smallest
/// first), and wait for them (`engine_webgpu::ComputeSpec`): the host's synchronous creation of the same
/// descriptors afterwards is a cache hit. Chrome compiles an async pipeline on a
/// worker thread; a synchronous one on the GPU process's main thread, where a
/// kernel compiling for longer than the GPU watchdog kills the GPU process in a
/// windowed browser.
/// A spec this cannot express, or a compile the browser rejects, is left to the
/// synchronous creation, which reports it as before. `hear` gets the [`Hear`]
/// events (`kernels`, then per kernel `compiling` and `compiled`/`failed`).
///
/// One at a time because a compile cannot be taken back: on macOS the Metal
/// compiler service (`MTLCompilerService`) goes on compiling a pipeline after the
/// page that asked is closed, reloaded or has lost its device (seen at 100 % CPU for
/// 9.5 and 28 minutes after the page was gone), and those leftovers slow every later
/// load. Started all at once, an abandoned load leaves every kernel compiling;
/// started in turn, at most the one in flight.
/// A deferred spec ([`engine_webgpu::ComputeSpec::deferred`]) starts once the others
/// are done and is not waited for: the host creates it at first use.
///
/// `Err`: the browser lost the device while these compiled. The caller must stop
/// there (creating anything on a lost device panics in wgpu); the page offers a
/// retry.
pub(crate) async fn warm_pipelines(
    device: &wgpu::Device,
    specs: &[engine_webgpu::ComputeSpec],
    hear: Hear,
) -> Result<(), String> {
    #[cfg(target_arch = "wasm32")]
    {
        use js_sys::{Promise, Reflect};
        use wasm_bindgen::JsCast;
        if device.as_webgpu().is_none() {
            return Ok(());
        }
        // Paths that only save time wait for their deferred kernels' compiles
        // (engine_webgpu::pipeline_ready): marked below as each one finishes.
        engine_webgpu::set_pipeline_gate(true);
        RUNNING.store(false, std::sync::atomic::Ordering::Relaxed);
        let names = kernel_names(specs);
        hear(format!(
            "kernels {}",
            serde_json::Value::Array(
                specs
                    .iter()
                    .zip(&names)
                    .map(|(s, name)| {
                        serde_json::json!({
                            "name": name,
                            "key": kernel_key(s),
                            "bytes": s.wgsl.len(),
                            "deferred": s.deferred,
                        })
                    })
                    .collect()
            )
        ));
        let start = |s: &engine_webgpu::ComputeSpec| start_pipeline(device, s);
        let now = || js_sys::Date::now();
        let t0 = now();
        fn text(e: &JsValue) -> String {
            Reflect::get(e, &"message".into())
                .ok()
                .and_then(|m| m.as_string())
                .or_else(|| e.as_string())
                .unwrap_or_else(|| format!("{e:?}"))
                .replace('\n', " ")
        }
        let lost = || DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed);
        // One at a time, the smallest first: the page shows which one is compiling, and
        // a load that is cancelled or loses its device leaves at most one compile
        // behind (see the doc comment).
        let mut order: Vec<usize> = (0..specs.len()).filter(|&i| !specs[i].deferred).collect();
        order.sort_by_key(|&i| specs[i].wgsl.len());
        let total = order.len();
        for (k, &i) in order.iter().enumerate() {
            let (s, name) = (&specs[i], &names[i]);
            hear(format!("compiling {name}"));
            let at = now();
            let failed = match start(s) {
                Ok(Some(p)) => wasm_bindgen_futures::JsFuture::from(p).await.err(),
                Ok(None) => None,
                Err(e) => Some(e),
            };
            let Some(e) = failed else {
                engine_webgpu::mark_pipeline_compiled(s.module);
                hear(format!("compiled {name} {:.0}", now() - at));
                continue;
            };
            hear(format!("failed {name} {:.0} {}", now() - at, text(&e)));
            // The device-lost callback is a task of its own: let it run before deciding
            // what this failure was.
            let _ = wasm_bindgen_futures::JsFuture::from(Promise::resolve(&JsValue::NULL)).await;
            if lost() {
                return Err(format!(
                    "The browser lost the GPU device while compiling the solver's kernels ({k} of {total} done, {name} after {:.0} s; {:.0} s in all): {}",
                    (now() - at) / 1000.0,
                    (now() - t0) / 1000.0,
                    gpu_error()
                ));
            }
            web_sys::console::warn_2(
                &format!("pipeline warm-up failed ({}); the synchronous creation reports it", s.label).into(),
                &e,
            );
        }
        if lost() {
            return Err(format!(
                "The browser lost the GPU device while compiling the solver's kernels (after {:.0} s): {}",
                (now() - t0) / 1000.0,
                gpu_error()
            ));
        }
        // The deferred ones afterwards, also one at a time, not waited for.
        let mut later = Vec::new();
        for (s, name) in specs.iter().zip(&names).filter(|(s, _)| s.deferred) {
            // (The module and layout objects are made now; the compile starts in turn.)
            let layout = s.layout.clone();
            later.push((
                engine_webgpu::ComputeSpec {
                    label: s.label,
                    module: s.module,
                    wgsl: s.wgsl.clone(),
                    entry: s.entry,
                    layout,
                    deferred: true,
                },
                name.clone(),
            ));
        }
        if !later.is_empty() {
            let device = device.clone();
            let hear = hear.clone();
            wasm_bindgen_futures::spawn_local(async move {
                // Not before the page runs (see RUNNING); a host that never steps
                // through `step` starts them after two minutes.
                let started = js_sys::Date::now();
                while !RUNNING.load(std::sync::atomic::Ordering::Relaxed) && js_sys::Date::now() - started < 120_000.0 {
                    let wait = Promise::new(&mut |done, _| {
                        let timer = Reflect::get(&js_sys::global(), &"setTimeout".into()).ok();
                        if let Some(f) = timer.and_then(|t| t.dyn_into::<js_sys::Function>().ok()) {
                            let _ = f.call2(&JsValue::NULL, &done, &JsValue::from_f64(100.0));
                        } else {
                            let _ = done.call0(&JsValue::NULL);
                        }
                    });
                    let _ = wasm_bindgen_futures::JsFuture::from(wait).await;
                    if DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                }
                for (s, name) in later {
                    if DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    hear(format!("compiling {name}"));
                    let at = js_sys::Date::now();
                    match start_pipeline(&device, &s) {
                        Ok(Some(p)) => match wasm_bindgen_futures::JsFuture::from(p).await {
                            Ok(_) => {
                                engine_webgpu::mark_pipeline_compiled(s.module);
                                hear(format!("compiled {name} {:.0}", js_sys::Date::now() - at))
                            }
                            Err(e) => hear(format!("failed {name} {:.0} {}", js_sys::Date::now() - at, text(&e))),
                        },
                        Ok(None) => {}
                        Err(e) => web_sys::console::warn_2(
                            &format!("pipeline warm-up skipped ({})", s.label).into(),
                            &e,
                        ),
                    }
                }
            });
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    let _ = (device, specs, hear);
    Ok(())
}

/// The World's own kernels (rigid bodies, the coupling: everything but the explicit
/// vehicles' modules) compiled before the first step: each kernel the World has not built
/// yet (`WgpuSim::unbuilt_specs`: the kernels in no feature group, and those of `groups`)
/// compiled with `createComputePipelineAsync` off the GPU process's main thread, a few at a
/// time, then created synchronously (`prewarm_specs`: cache hits). Without it the World
/// creates each kernel synchronously at its first dispatch: most in the first step, the
/// rest (sleep, contact paths that appear later) in whichever real-time step first needs
/// them (`first-load-peaks.md`). The same pipelines either way. `hear` gets two `stage`
/// lines (a loading card's stage: the count before, the seconds after).
pub(crate) async fn warm_world(world: &rubble::World, groups: engine_webgpu::KernelGroups, hear: &Hear) -> Result<(), String> {
    #[cfg(target_arch = "wasm32")]
    {
        let device = world.device();
        if device.as_webgpu().is_none() {
            return Ok(());
        }
        let specs = world.sim().unbuilt_specs(groups, true);
        if specs.is_empty() {
            return Ok(());
        }
        let t0 = js_sys::Date::now();
        hear(format!("stage Compiling the World's {} GPU kernels", specs.len()));
        // A few at a time (they are small; one at a time took longer than the rest of the
        // load): at most this many left compiling if the page is closed meanwhile.
        const IN_FLIGHT: usize = 4;
        for chunk in specs.chunks(IN_FLIGHT) {
            let mut waits = Vec::new();
            for (name, wgsl, entries) in chunk {
                match start_pipeline_parts(device, name, wgsl, None, Some(entries)) {
                    Ok(Some(p)) => waits.push(wasm_bindgen_futures::JsFuture::from(p)),
                    Ok(None) => {}
                    Err(e) => web_sys::console::warn_2(&format!("world kernel warm-up skipped ({name})").into(), &e),
                }
            }
            for w in waits {
                // A rejected compile is left to the synchronous creation, which reports it.
                let _ = w.await;
            }
            if DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(format!("The browser lost the GPU device while compiling the World's kernels: {}", gpu_error()));
            }
        }
        let built = world.sim().prewarm_specs(groups, true);
        hear(format!("stage The World's {built} GPU kernels compiled in {:.1} s", (js_sys::Date::now() - t0) / 1000.0));
    }
    #[cfg(not(target_arch = "wasm32"))]
    let _ = (world, groups, hear);
    Ok(())
}

/// The limits a world's buffers and kernels run into, as one line.
pub(crate) fn limits_text(l: &wgpu::Limits) -> String {
    format!(
        "maxBufferSize {}, maxStorageBufferBindingSize {}, maxStorageBuffersPerShaderStage {}, maxBindGroups {}, maxBindingsPerBindGroup {}, maxComputeWorkgroupStorageSize {}, maxComputeInvocationsPerWorkgroup {}, maxComputeWorkgroupsPerDimension {}, maxUniformBufferBindingSize {}",
        l.max_buffer_size,
        l.max_storage_buffer_binding_size,
        l.max_storage_buffers_per_shader_stage,
        l.max_bind_groups,
        l.max_bindings_per_bind_group,
        l.max_compute_workgroup_storage_size,
        l.max_compute_invocations_per_workgroup,
        l.max_compute_workgroups_per_dimension,
        l.max_uniform_buffer_binding_size,
    )
}

/// Fails with every buffer, layout, shader or pipeline creation the browser rejected
/// while the world was built (`engine_webgpu::creation_errors`), named, with the device's
/// limits: the uncaptured error the page would see instead names none of them.
pub(crate) async fn creation_check(world: &World) -> Result<(), JsValue> {
    let errors = engine_webgpu::creation_errors().await;
    if errors.is_empty() {
        return Ok(());
    }
    let (total, largest, at) = world.sim().buffer_bytes();
    Err(err(format!(
        "WebGPU rejected {} object(s) while building the world: {} — device limits: {}; world buffers {} MB, largest b{at} {} MB",
        errors.len(),
        errors.join(" | "),
        limits_text(&world.device().limits()),
        total >> 20,
        largest >> 20
    )))
}

/// A world and the device it runs on.
#[wasm_bindgen]
pub struct WebWorld {
    world: World,
    /// The placed scene's script and actions (`placeScene`), run before every step.
    director: Option<rubble::play::Director>,
}

impl WebWorld {
    pub(crate) fn of(world: World) -> WebWorld {
        WebWorld {
            world,
            director: None,
        }
    }
}

#[wasm_bindgen]
impl WebWorld {
    /// A world on a new device. `def`: a `WorldDef` (`defs::world_def`).
    pub async fn create(def: JsValue) -> Result<WebWorld, JsValue> {
        let def = defs::world_def(def)?;
        let (info, device, queue) = web_device().await?;
        let world = res(World::new(GpuContext::Shared { info, device, queue }, &def))?;
        creation_check(&world).await?;
        Ok(WebWorld::of(world))
    }

    /// The device's limits that size a world (requested as the adapter's): for a page's
    /// error line and diagnostics.
    #[wasm_bindgen(js_name = deviceLimits)]
    pub fn device_limits(&self) -> String {
        let (total, largest, at) = self.world.sim().buffer_bytes();
        format!(
            "{}; world buffers {} MB, largest b{at} {} MB",
            limits_text(&self.world.device().limits()),
            total >> 20,
            largest >> 20
        )
    }

    /// The world's `GPUDevice`: the page renders on it, so its passes read the
    /// world's buffers in place.
    pub fn device(&self) -> JsValue {
        gpu_device(self.world.device())
    }

    /// The `GPUBuffer` of body poses (`engine_webgpu::POSE_RECORD_BYTES` per
    /// body slot, in slot order), as the step left it.
    #[wasm_bindgen(js_name = poseBuffer)]
    pub fn pose_buffer(&self) -> JsValue {
        gpu_buffer(self.world.sim().pose_buffer())
    }

    #[wasm_bindgen(js_name = stepCount)]
    pub fn step_count(&self) -> f64 {
        self.world.step_count() as f64
    }

    /// Whether a step can be taken now without waiting on a readback.
    #[wasm_bindgen(js_name = canStep)]
    pub fn can_step(&self) -> bool {
        self.world.can_step_without_waiting()
            && !device_lost()
            && (self.world.explicit_vehicles().is_none() || self.world.readbacks_in_flight() < STEPS_IN_FLIGHT.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The stability check of this world's explicit vehicles (`stability.rs`:
    /// read-only; the page stops stepping when it reports), `undefined` without
    /// explicit vehicles.
    #[wasm_bindgen(js_name = explicitHealth)]
    pub fn explicit_health(&self) -> Option<stability::VehicleHealth> {
        self.world
            .explicit_vehicles()
            .map(|g| stability::VehicleHealth::new(self.world.device(), self.world.queue(), g))
    }

    /// One fixed step if it can be taken without waiting (see [`Self::can_step`]);
    /// `false`: nothing happened, try again after a poll.
    pub fn step(&mut self) -> Result<bool, JsValue> {
        if device_lost() {
            return Err(err(format!("the browser lost the GPU device: {}", gpu_error())));
        }
        if !self.can_step() {
            let _ = self.world.device().poll(wgpu::PollType::Poll);
            return Ok(false);
        }
        if let Some(d) = &mut self.director {
            res(d.before_step(&mut self.world))?;
        }
        res(self.world.step())?;
        RUNNING.store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(true)
    }

    /// Every ready frame folded into one (never waits).
    pub fn poll(&mut self) -> Result<WebFrame, JsValue> {
        let frame = res(self.world.poll_coalesced())?;
        Ok(WebFrame::new(&self.world, frame))
    }

    // ---- bodies ----

    /// A body (`BodyDef`); returns its handle.
    #[wasm_bindgen(js_name = createBody)]
    pub fn create_body(&mut self, def: JsValue) -> Result<f64, JsValue> {
        let def = defs::body_def(def)?;
        Ok(handle(res(self.world.create_body(&def))?.to_bits()))
    }

    #[wasm_bindgen(js_name = destroyBody)]
    pub fn destroy_body(&mut self, body: f64) -> Result<(), JsValue> {
        res(self.world.destroy_body(BodyId::from_bits(bits(body))))
    }

    /// A shape on `body`: `def` a `ShapeDef`, `geometry` a tagged `Geometry`
    /// (`{ sphere: { center, radius } }`, `{ box: { half, transform } }`, ...).
    #[wasm_bindgen(js_name = createShape)]
    pub fn create_shape(&mut self, body: f64, def: JsValue, geometry: JsValue) -> Result<f64, JsValue> {
        let def = defs::shape_def(def)?;
        let geometry = defs::geometry(geometry)?;
        let id = res(self.world.create_shape(BodyId::from_bits(bits(body)), &def, geometry))?;
        Ok(handle(id.to_bits()))
    }

    /// A body's slot: its index in [`Self::pose_buffer`] and in frames.
    #[wasm_bindgen(js_name = bodySlot)]
    pub fn body_slot(&self, body: f64) -> u32 {
        BodyId::from_bits(bits(body)).index()
    }

    #[wasm_bindgen(js_name = bodyCount)]
    pub fn body_count(&self) -> u32 {
        self.world.body_count() as u32
    }

    /// Enable or disable per-step `pose_pack` + `moved_buffer` CPU readbacks.
    #[wasm_bindgen(js_name = setReadbackPoses)]
    pub fn set_readback_poses(&mut self, on: bool) {
        self.world.set_readback_poses(on);
    }

    /// Mass, centre (body frame) and principal inertia about it, axes aligned.
    #[wasm_bindgen(js_name = bodySetMassData)]
    pub fn body_set_mass_data(&mut self, body: f64, mass: f32, center: &[f32], inertia: &[f32]) -> Result<(), JsValue> {
        let mass = MassData::principal(mass, vec3(center)?, vec3(inertia)?);
        res(self.world.body_set_mass_data(id(body), mass))
    }

    #[wasm_bindgen(js_name = bodySetTransform)]
    pub fn body_set_transform(&mut self, body: f64, position: &[f32], rotation: &[f32]) -> Result<(), JsValue> {
        let t = Transform::new(vec3(position)?, vec4(rotation)?);
        res(self.world.body_set_transform(id(body), t))
    }

    #[wasm_bindgen(js_name = bodySetVelocity)]
    pub fn body_set_velocity(&mut self, body: f64, linear: &[f32], angular: &[f32]) -> Result<(), JsValue> {
        res(self.world.body_set_velocity(id(body), vec3(linear)?, vec3(angular)?))
    }

    #[wasm_bindgen(js_name = bodyApplyLinearImpulse)]
    pub fn body_apply_linear_impulse(&mut self, body: f64, impulse: &[f32], point: &[f32], wake: bool) -> Result<(), JsValue> {
        res(self.world.body_apply_linear_impulse(id(body), vec3(impulse)?, vec3(point)?, wake))
    }

    #[wasm_bindgen(js_name = bodySetAwake)]
    pub fn body_set_awake(&mut self, body: f64, awake: bool) -> Result<(), JsValue> {
        res(self.world.body_set_awake(id(body), awake))
    }

    // ---- shapes ----

    /// A heightfield of `nx × nz` samples (row-major `heights`, centred on
    /// `transform`) on a static body.
    #[wasm_bindgen(js_name = createHeightField)]
    #[allow(clippy::too_many_arguments)]
    pub fn create_height_field(
        &mut self,
        body: f64,
        def: JsValue,
        nx: u32,
        nz: u32,
        dx: f32,
        dz: f32,
        heights: Vec<f32>,
        transform: JsValue,
    ) -> Result<f64, JsValue> {
        let def = defs::shape_def(def)?;
        let field = HeightField::new(nx, nz, dx, dz, heights).map_err(err)?;
        let mut f = defs::Fields::new("createHeightField", serde_json::Map::new());
        if !transform.is_undefined() && !transform.is_null() {
            let mut m = serde_json::Map::new();
            m.insert("t".into(), serde_wasm_bindgen::from_value(transform).map_err(err)?);
            f = defs::Fields::new("createHeightField", m);
        }
        let t = defs::transform(&mut f, "t")?;
        let s = res(self.world.create_height_field_shape(id(body), &def, &field, t))?;
        Ok(handle(s.to_bits()))
    }

    /// Overwrite samples `[i0, i0 + w) × [j0, j0 + d)` (row-major `values`).
    #[wasm_bindgen(js_name = setHeightFieldRegion)]
    pub fn set_height_field_region(&mut self, shape: f64, i0: u32, j0: u32, w: u32, d: u32, values: &[f32]) -> Result<(), JsValue> {
        res(self.world.set_height_field_region(ShapeId::from_bits(bits(shape)), i0, j0, w, d, values))
    }

    /// The heightfield's surface height under shape-local `(x, z)`, as the GPU
    /// evaluates it (the triangle containing the point); `NaN` off the field.
    #[wasm_bindgen(js_name = heightFieldSurface)]
    pub fn height_field_surface(&self, shape: f64, x: f32, z: f32) -> Result<f32, JsValue> {
        match res(self.world.shape_geometry(ShapeId::from_bits(bits(shape))))? {
            Geometry::HeightField { field, .. } => Ok(field.surface(x, z).map_or(f32::NAN, |(h, _)| h)),
            _ => Err(err("not a heightfield")),
        }
    }

    /// The shape's index in [`Self::collider_buffer`].
    #[wasm_bindgen(js_name = shapeCollider)]
    pub fn shape_collider(&self, shape: f64) -> Result<u32, JsValue> {
        res(self.world.shape_collider(ShapeId::from_bits(bits(shape))))
    }

    /// The arena base of a hull or heightfield shape's records in
    /// [`Self::hull_arena_buffer`].
    #[wasm_bindgen(js_name = shapeArenaBase)]
    pub fn shape_arena_base(&self, shape: f64) -> Result<u32, JsValue> {
        let c = self.shape_collider(shape)?;
        Ok(engine_schema::convex::convex_params_base(self.world.sim().collider_record(c).params))
    }

    /// Collider records in use (the instance count for drawing every collider).
    #[wasm_bindgen(js_name = colliderCount)]
    pub fn collider_count(&self) -> u32 {
        self.world.sim().collider_count()
    }

    // ---- solver ----

    /// The solver constants (`AvbdParams`) as an object.
    pub fn solver(&self) -> JsValue {
        defs::solver_to_js(&self.world.solver())
    }

    /// Change solver constants: the fields given replace the current ones.
    #[wasm_bindgen(js_name = setSolver)]
    pub fn set_solver(&mut self, params: JsValue) -> Result<(), JsValue> {
        let p = defs::solver(params, self.world.solver())?;
        self.world.set_solver(p);
        Ok(())
    }

    // ---- GPU buffers, for renderers on [`Self::device`] ----
    // A buffer can be replaced when it grows: fetch it each frame and rebind
    // when it is a different object.

    /// `BodyState` records (112 B) by body slot: solver-frame (centre of mass) poses.
    #[wasm_bindgen(js_name = bodyBuffer)]
    pub fn body_buffer(&self) -> JsValue {
        gpu_buffer(self.world.sim().body_buffer())
    }

    /// `Collider` records (64 B).
    #[wasm_bindgen(js_name = colliderBuffer)]
    pub fn collider_buffer(&self) -> JsValue {
        gpu_buffer(self.world.sim().collider_buffer())
    }

    /// The hull and heightfield arena (`vec4<u32>` records).
    #[wasm_bindgen(js_name = hullArenaBuffer)]
    pub fn hull_arena_buffer(&self) -> JsValue {
        gpu_buffer(self.world.sim().hull_arena_buffer())
    }

    /// Changes whenever a collider is added, removed or rewritten
    /// (`World::render_version`): rebuild draw groups when it does.
    #[wasm_bindgen(js_name = renderVersion)]
    pub fn render_version(&self) -> f64 {
        self.world.render_version() as f64
    }

    /// What to draw (`World::render_manifest`): `{ version, groups, planes, skipped }`.
    /// A group is `{ kind: 'box' | 'sphere' | 'capsule', tag, colliders: Uint32Array }` or
    /// `{ kind: 'mesh', tag, positions, normals: Float32Array, indices, vertexColliders:
    /// Uint32Array }`, read with [`Self::body_buffer`] and [`Self::collider_buffer`].
    #[wasm_bindgen(js_name = renderManifest, unchecked_return_type = "RenderManifest")]
    pub fn render_manifest(&self) -> Result<JsValue, JsValue> {
        render_manifest_js(&self.world.render_manifest())
    }
}

/// Solver flag bits (`AvbdParams::flags`).
#[wasm_bindgen(js_name = solverFlags)]
pub fn solver_flags() -> JsValue {
    let o = js_sys::Object::new();
    for (k, v) in [
        ("REUSE_CONTACTS", engine_schema::FLAG_REUSE_CONTACTS),
        ("CONTACT_GAP", engine_schema::FLAG_CONTACT_GAP),
        ("SPEC_VELOCITY", engine_schema::FLAG_SPEC_VELOCITY),
        ("WORLD_INERTIA", engine_schema::FLAG_WORLD_INERTIA),
    ] {
        let _ = js_sys::Reflect::set(&o, &k.into(), &v.into());
    }
    o.into()
}

/// The browser's `GPUBuffer` under `b` (`null` off the WebGPU backend, e.g. a
/// native build of this crate for its tests).
pub(crate) fn gpu_buffer(b: &wgpu::Buffer) -> JsValue {
    #[cfg(target_arch = "wasm32")]
    if let Some(b) = b.as_webgpu() {
        return JsValue::from(b.clone());
    }
    let _ = b;
    JsValue::NULL
}

/// The browser's `GPUDevice` under `d` (`null` off the WebGPU backend).
pub(crate) fn gpu_device(d: &wgpu::Device) -> JsValue {
    #[cfg(target_arch = "wasm32")]
    if let Some(d) = d.as_webgpu() {
        return JsValue::from(d.clone());
    }
    let _ = d;
    JsValue::NULL
}

fn id(body: f64) -> BodyId {
    BodyId::from_bits(bits(body))
}

fn vec3(v: &[f32]) -> Result<[f32; 3], JsValue> {
    v.try_into().map_err(|_| err("expected 3 numbers"))
}

fn vec4(v: &[f32]) -> Result<[f32; 4], JsValue> {
    v.try_into().map_err(|_| err("expected 4 numbers"))
}

fn handle(bits: u64) -> f64 {
    debug_assert!(bits < (1 << 53));
    bits as f64
}

fn bits(handle: f64) -> u64 {
    handle as u64
}

/// A render manifest as JS, its arrays as typed arrays (meshes can be large).
fn render_manifest_js(m: &rubble::RenderManifest) -> Result<JsValue, JsValue> {
    use rubble::RenderGroup;
    use js_sys::{Array, Float32Array, Object, Reflect, Uint32Array};
    let set = |o: &Object, k: &str, v: JsValue| Reflect::set(o, &k.into(), &v).map(|_| ());
    let groups = Array::new();
    for g in &m.groups {
        let o = Object::new();
        match g {
            RenderGroup::Box { tag, colliders }
            | RenderGroup::Sphere { tag, colliders }
            | RenderGroup::Capsule { tag, colliders } => {
                let kind = match g {
                    RenderGroup::Box { .. } => "box",
                    RenderGroup::Sphere { .. } => "sphere",
                    _ => "capsule",
                };
                set(&o, "kind", kind.into())?;
                set(&o, "tag", (*tag).into())?;
                set(&o, "colliders", Uint32Array::from(colliders.as_slice()).into())?;
            }
            RenderGroup::Mesh { tag, positions, normals, indices, vertex_colliders } => {
                set(&o, "kind", "mesh".into())?;
                set(&o, "tag", (*tag).into())?;
                set(&o, "positions", Float32Array::from(positions.as_slice()).into())?;
                set(&o, "normals", Float32Array::from(normals.as_slice()).into())?;
                set(&o, "indices", Uint32Array::from(indices.as_slice()).into())?;
                set(&o, "vertexColliders", Uint32Array::from(vertex_colliders.as_slice()).into())?;
            }
        }
        groups.push(&o);
    }
    let out = Object::new();
    set(&out, "version", (m.version as f64).into())?;
    set(&out, "groups", groups.into())?;
    set(&out, "planes", serde_wasm_bindgen::to_value(&m.planes)?)?;
    set(&out, "skipped", serde_wasm_bindgen::to_value(&m.skipped)?)?;
    Ok(out.into())
}
