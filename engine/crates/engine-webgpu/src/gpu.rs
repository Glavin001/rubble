//! wgpu submission of the Slang→WGSL phase graph (same buffers/order as Metal).
//! This is the fair path vs three-avbd Chrome WebGPU.

use bytemuck::bytes_of;
use engine_exec::rigid_plan;
// Kernel fixtures in gpu_tests reach these through `super::*`.
#[cfg(test)]
use engine_exec::rigid_plan::{constraint_id_words, HostUniforms};
use engine_exec::{ExecError, PhaseTimingsMs};
use engine_schema::convex::HullArena;
use engine_schema::guidance::{self, GuideBodyGpu, GuideParamsGpu, GuideZoneGpu, GuidanceCapacity};
use engine_schema::*;
use engine_vehicle::{
    FunctionalState, Ray, RayHit, VehicleBackend, VehicleCapacity, VehicleDesc, VehicleEvent,
    VehicleHandle, VehicleHost, VehicleInput, VehicleState, WheelDesc,
};
use std::collections::HashMap;

use crate::features::{
    check_limits, ContactStorage, EngineFeatures, GridLayout, ManifoldPersistence, SimOptions,
    WarmHash,
};
use engine_exec::rigid_plan::{BIND_COUNT, PASS_ALIGN};
use engine_softbody::{
    SoftBackend, SoftCapacity, SoftHandle, SoftHost, SoftSettings, SoftVehicleDesc, SpawnOptions,
};

use std::sync::Arc;

/// Bindings of the render-pose buffers, after the shared plan's `BIND_COUNT`.
pub const POSES_BINDING: usize = BIND_COUNT;
pub const POSE_HEADER_BINDING: usize = BIND_COUNT + 1;
pub const MOVED_BINDING: usize = BIND_COUNT + 2;

/// Where the last step left the awake-indexed broadphase's resting table
/// ([`WgpuSim::rest_view`]), in binding 14's words.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RestView {
    /// world_step.slang restBase(): the 32-word header, then the resting heads
    /// (`hash_size`), the awake heads (`hash_size`), a resting link per collider, then
    /// the moving-collider list (its count: scratch word 6).
    pub rest_base: u32,
    pub hash_size: u32,
    /// gAabbs index of collider 0's bounds (HOST_S(1)).
    pub aabb_base: u32,
    /// The hierarchical grid's levels (0: the uniform split grid's table).
    pub levels: u32,
    /// The grid's base cell size (m).
    pub cell: f32,
    pub uniform: bool,
    pub colliders: u32,
}
/// Bytes of one [`crate::PoseRecord`].
pub const POSE_RECORD_BYTES: u64 = 32;

struct Pipe {
    /// Built on the first dispatch ([`Pipe::pipeline`]) or by a prewarm: a world
    /// compiles only the kernels it runs, not every character, vehicle, soft-body
    /// and terrain kernel. Shared with prewarm threads.
    kernel: Arc<LazyKernel>,
    bind: wgpu::BindGroup,
    dynamic_pass: bool,
    /// Kept so bind groups can be rebuilt when a buffer is replaced (hull growth).
    layout: wgpu::BindGroupLayout,
    bindings: Vec<u32>,
}

impl Pipe {
    fn pipeline(&self, device: &wgpu::Device, name: &str) -> &wgpu::ComputePipeline {
        self.kernel.build(device, name)
    }
}

/// A kernel's pipeline, compiled once by whichever thread asks first (a step or a
/// prewarm thread; another thread asking meanwhile waits for that compile).
struct LazyKernel {
    pipeline: std::sync::OnceLock<wgpu::ComputePipeline>,
    wgsl: String,
    layout: wgpu::BindGroupLayout,
}

impl LazyKernel {
    fn build(&self, device: &wgpu::Device, name: &str) -> &wgpu::ComputePipeline {
        self.pipeline.get_or_init(|| scoped(device, || format!("pipeline {name}"), || {
            let (_t, off) = (crate::explicit_pipe_log::Timed::new(name), rigid_shader_checks_off(device, name));
            let module = crate::explicit_beams_gpu::shader_module_without(device, wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(self.wgsl.as_str().into()),
            }, off);
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(
                    &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some(name),
                        bind_group_layouts: &[Some(&self.layout)],
                        immediate_size: 0,
                    }),
                ),
                module: &module,
                entry_point: None,
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: off & 8 == 0,
                    ..Default::default()
                },
                cache: None,
            })
        }))
    }
}

/// What the World's own kernel `name` (every module but the explicit vehicles') is
/// compiled without: 1 wgpu's bounds checks, 2 its forced loop bound, 4 its
/// integer-division guards, 8 the zeroing of workgroup memory at each workgroup's start.
/// `RUBBLE_RIGID_SHADER_CHECKS_OFF=MASK` sets it for every kernel (0: every check and the
/// zeroing; a measurement, or the debugging mode). The default keeps what a result
/// depends on or what is not proven (vehicle-perf-first-principles.md §8.49):
/// - the loop bound out on native Metal: it changes nothing of a loop that ends, the
///   rigid scenes' end states are the same bit for bit, and Metal is where it is measured;
/// - the zeroing out, natively, for the `solve_primal*` kernels alone: their workgroup
///   memory is 864 floats a workgroup, zeroed by one lane at every dispatch, and every
///   value they read from it was written in the same dispatch before a barrier (a body's
///   lanes are live together, so a lane's partner in `primalReduceStep` has written the
///   slot it reads; `gsUniformLanes` is written by lane 0 before each read);
/// - the bounds checks stay: without them the end states differ from step 20 on, through
///   `narrowphase_fresh_copy_persistent` and `ccd_emit_copy_persistent` (the manifold
///   code), and the other kernels gain nothing without them. The division guards stay:
///   unproven.
fn rigid_shader_checks_off(device: &wgpu::Device, name: &str) -> u32 {
    static ENV: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    if let Some(mask) = *ENV.get_or_init(|| std::env::var("RUBBLE_RIGID_SHADER_CHECKS_OFF").ok().and_then(|v| v.parse().ok())) {
        return mask;
    }
    // The search for the kernel whose result depends on the bounds checks:
    // `RUBBLE_RIGID_BOUNDS_OFF_NAMES=a,b` compiles those kernels alone without them
    // (`RUBBLE_RIGID_KERNEL_NAMES=1` prints each kernel as it is built).
    static NAMES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let names = NAMES.get_or_init(|| {
        std::env::var("RUBBLE_RIGID_BOUNDS_OFF_NAMES").map(|v| v.split(',').map(str::to_owned).collect()).unwrap_or_default()
    });
    if std::env::var_os("RUBBLE_RIGID_KERNEL_NAMES").is_some() {
        eprintln!("rigid kernel: {name}");
    }
    if cfg!(target_arch = "wasm32") {
        return 0;
    }
    let mut off = u32::from(names.iter().any(|n| n == name));
    if device.adapter_info().backend == wgpu::Backend::Metal {
        off |= 2;
    }
    if name.starts_with("solve_primal") {
        off |= 8;
    }
    off
}

/// A prewarm running on background threads ([`WgpuSim::prewarm_async`]): poll
/// [`Self::progress`] each frame to draw a loading screen. Dropping it does not
/// stop the compile; the world can step meanwhile (a step that needs a kernel
/// being compiled waits for that one).
pub struct Prewarm {
    done: Arc<std::sync::atomic::AtomicUsize>,
    failed: Arc<std::sync::atomic::AtomicUsize>,
    errors: Arc<std::sync::Mutex<Vec<String>>>,
    total: usize,
}

/// One background kernel build: a build that fails (a driver's compiler can fail
/// transiently: seen on CI's Metal, "Compilation failed") is tried once more, and a
/// build that still fails is counted in `failed`. Either way it counts in `done`, so a
/// prewarm always finishes: a failure is reported, never a progress that stops short
/// (a host waiting for `done == total` waited forever). The kernel is built again,
/// and its error raised, by the first step that needs it.
///
/// Every failed attempt is written to stderr and kept in `errors` with all the
/// platform said (wgpu's error text, which on Metal is the whole `NSError`), the
/// kernel's WGSL size, how long the attempt ran and how many other kernels this
/// prewarm was compiling at that moment: a compiler that gives up says little else.
#[cfg(not(target_arch = "wasm32"))]
fn prewarm_one(
    name: &str,
    wgsl_bytes: usize,
    build: impl Fn(),
    counts: &PrewarmCounts,
) {
    use std::sync::atomic::Ordering;
    const ATTEMPTS: u32 = 2;
    let mut built = false;
    for attempt in 1..=ATTEMPTS {
        let others = counts.compiling.fetch_add(1, Ordering::AcqRel);
        let start = std::time::Instant::now();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(&build));
        counts.compiling.fetch_sub(1, Ordering::AcqRel);
        match result {
            Ok(()) => {
                built = true;
                break;
            }
            Err(payload) => {
                let text = payload
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| payload.downcast_ref::<&str>().copied())
                    .unwrap_or("(a panic without a message)");
                let message = format!(
                    "prewarm: kernel '{name}' ({wgsl_bytes} bytes of WGSL) failed to compile \
                     after {:.1} s, attempt {attempt} of {ATTEMPTS}, with {others} other \
                     kernel(s) compiling: {}",
                    start.elapsed().as_secs_f64(),
                    text.trim()
                );
                eprintln!("{message}");
                counts.errors.lock().unwrap_or_else(|e| e.into_inner()).push(message);
            }
        }
    }
    if !built {
        counts.failed.fetch_add(1, Ordering::Release);
    }
    counts.done.fetch_add(1, Ordering::Release);
}

/// What a prewarm's threads share: its progress and what failed.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct PrewarmCounts {
    done: Arc<std::sync::atomic::AtomicUsize>,
    failed: Arc<std::sync::atomic::AtomicUsize>,
    errors: Arc<std::sync::Mutex<Vec<String>>>,
    /// Kernels being compiled right now.
    compiling: std::sync::atomic::AtomicUsize,
}

impl Prewarm {
    /// Kernels this prewarm could not build (after a retry); they count as done.
    pub fn failed(&self) -> usize {
        self.failed.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Every failed build attempt so far, in order (a kernel that built on its retry
    /// is here once and not in [`Self::failed`]): the kernel, the platform's whole
    /// error text and the conditions of the attempt.
    pub fn errors(&self) -> Vec<String> {
        self.errors.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Kernels compiled so far, and how many this prewarm compiles in all.
    pub fn progress(&self) -> (usize, usize) {
        (self.done.load(std::sync::atomic::Ordering::Acquire), self.total)
    }

    pub fn is_done(&self) -> bool {
        let (done, total) = self.progress();
        done == total
    }
}


// ---- Creation error scopes (web) ----
// A browser reports a failed buffer, layout, shader or pipeline creation only as an
// uncaptured error, without saying which object failed (WebKit's text can be just
// "Validation failure."). On wasm each creation below runs in its own validation and
// out-of-memory scopes, and `creation_errors` (awaited by the web world's constructor)
// names the object, its binding count and the device limits beside the browser's text.
#[cfg(target_arch = "wasm32")]
type ScopeFuture = std::pin::Pin<Box<dyn std::future::Future<Output = Option<wgpu::Error>>>>;
#[cfg(target_arch = "wasm32")]
thread_local! {
    static CREATION_SCOPES: std::cell::RefCell<Vec<(String, ScopeFuture)>> =
        std::cell::RefCell::new(Vec::new());
}

/// `f` inside validation and out-of-memory error scopes labelled `what()` (wasm only).
pub(crate) fn scoped<T>(device: &wgpu::Device, what: impl FnOnce() -> String, f: impl FnOnce() -> T) -> T {
    #[cfg(target_arch = "wasm32")]
    {
        let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let val = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let r = f();
        let v = val.pop();
        let o = oom.pop();
        let label = what();
        CREATION_SCOPES.with(|s| {
            let mut s = s.borrow_mut();
            s.push((label.clone(), Box::pin(v)));
            s.push((label, Box::pin(o)));
        });
        r
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (device, what);
        f()
    }
}

/// The creation errors captured since the last call, each `label: browser text`
/// (empty off the web).
pub async fn creation_errors() -> Vec<String> {
    #[cfg(target_arch = "wasm32")]
    {
        let pending = CREATION_SCOPES.with(|s| std::mem::take(&mut *s.borrow_mut()));
        let mut out = Vec::new();
        for (label, f) in pending {
            if let Some(e) = f.await {
                out.push(format!("{label}: {e}"));
            }
        }
        out
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        Vec::new()
    }
}

/// One kernel over `bufs`: its bind group now, its pipeline on first use (`LazyKernel`).
fn build_pipe(device: &wgpu::Device, name: &str, wgsl: String, bufs: &[wgpu::Buffer]) -> Pipe {
    let storage = wgsl.matches("var<storage").count();
    let workgroup = wgsl.matches("var<workgroup>").count();
    scoped(
        device,
        || format!("kernel {name} ({storage} storage buffers, {workgroup} workgroup arrays)"),
        || build_pipe_inner(device, name, wgsl, bufs),
    )
}

fn build_pipe_inner(device: &wgpu::Device, name: &str, wgsl: String, bufs: &[wgpu::Buffer]) -> Pipe {
    let binds = bindings_of(&wgsl);
    let entries = layout_entries(&binds);
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(name),
        entries: &entries,
    });
    let bindings: Vec<u32> = binds.iter().map(|b| b.index).collect();
    let bind = make_bind_group(device, name, &layout, &bindings, bufs);
    Pipe {
        kernel: Arc::new(LazyKernel {
            pipeline: std::sync::OnceLock::new(),
            wgsl,
            layout: layout.clone(),
        }),
        bind,
        dynamic_pass: binds.iter().any(|b| b.index == 22),
        layout,
        bindings,
    }
}

/// A World kernel's bind group layout entries, from its WGSL's bindings.
fn layout_entries(binds: &[Bind]) -> Vec<wgpu::BindGroupLayoutEntry> {
    let mut entries = Vec::new();
    for b in binds {
        let dynamic = b.index == 22;
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: b.index,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if b.uniform {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage { read_only: false }
                },
                has_dynamic_offset: dynamic,
                min_binding_size: if dynamic {
                    std::num::NonZeroU64::new(16)
                } else {
                    None
                },
            },
            count: None,
        });
    }
    entries
}

fn make_bind_group(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    bindings: &[u32],
    bufs: &[wgpu::Buffer],
) -> wgpu::BindGroup {
    let resources: Vec<wgpu::BindGroupEntry> = bindings
        .iter()
        .map(|&b| wgpu::BindGroupEntry {
            binding: b,
            resource: if b == 22 {
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &bufs[22],
                    offset: 0,
                    size: std::num::NonZeroU64::new(16),
                })
            } else {
                bufs[b as usize].as_entire_binding()
            },
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &resources,
    })
}

/// Host side of directed debris (`WgpuSim::allocate_guidance`).
struct GuideHost {
    cap: GuidanceCapacity,
    /// Tuning; the per-step fields are filled by `write_guide_params`.
    params: GuideParamsGpu,
    enabled: bool,
    zones: u32,
}

/// The step's timestamp queries and their resolve buffer ([`WgpuSim::set_gpu_timing`]).
struct StepQueries {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    /// Pass segments one step can time.
    segments: u32,
}

/// A compute pass of the step, timestamped as segment `segment` when the
/// queries have room for it.
/// The pass is labelled `label` (`step`, or `step:<phase>` with debug labels, `gpu_labels`).
fn begin_timed_named<'e>(enc: &'e mut wgpu::CommandEncoder, queries: Option<&StepQueries>, segment: usize, label: &str) -> wgpu::ComputePass<'e> {
    let timestamp_writes = queries
        .filter(|q| segment < q.segments as usize)
        .map(|q| wgpu::ComputePassTimestampWrites {
            query_set: &q.set,
            beginning_of_pass_write_index: Some(2 * segment as u32),
            end_of_pass_write_index: Some(2 * segment as u32 + 1),
        });
    enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes,
    })
}

impl StepQueries {
    fn new(device: &wgpu::Device) -> Self {
        // (Room for a frame's dispatches each timed on its own: self-collision split
        // runs three a substep, with contact groups up to seven: 34 × 7 + the step's.)
        let segments = 512;
        Self {
            set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("step timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2 * segments,
            }),
            resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("step timestamps"),
                size: 16 * u64::from(segments),
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            segments,
        }
    }
}

pub struct WgpuSim {
    /// Directed debris (`allocate_guidance`); `None`: not allocated.
    guide: Option<GuideHost>,
    compact_contacts: bool,
    persistent_contacts: bool,
    sparse_start: u32,
    /// The look-ahead contacts' largest reach per collider (m; 0: the kernels' 0.5).
    spec_reach_max: f32,
    manifold_persistence: bool,
    /// Opt-in three-avbd shape: warm-hash insert per previous manifold.
    pub(crate) manifold_hash_insert: bool,
    /// Record warm hash: 16-byte slots carrying the pair key and previous run.
    pub(crate) warm_record_hash: bool,
    /// Narrowphase finishes reused copies (persistent contacts only).
    pub(crate) reuse_copy: bool,
    /// Two-pass narrowphase (8ek): reuse, then shape tests over compacted pairs.
    pub(crate) np_split: bool,
    /// Persist work list (8em, HOST_S(22)); requires reuse copy.
    pub(crate) persist_list: bool,
    /// Carry resting pairs across sleep (8ep, HOST_S(28)).
    pub(crate) carry_rest: bool,
    /// Awake-indexed broadphase on hierarchical grids (`EngineFeatures::awake_broadphase`).
    pub(crate) awake_broadphase: bool,
    /// ...and on the uniform split grid (`EngineFeatures::awake_uniform`).
    pub(crate) awake_uniform: bool,
    /// Whether the uniform grid takes the awake-indexed pass now: while few bodies are
    /// awake (it costs a scan over every collider plus work per awake one, the full
    /// pass work per collider), with hysteresis ([`UNIFORM_REST_ENTER`], [`UNIFORM_REST_LEAVE`]).
    uniform_rest_now: std::cell::Cell<bool>,
    /// Test control: the uniform grid's awake-indexed pass at any awake fraction.
    uniform_rest_always: bool,
    /// Incremental resting-table inserts (`EngineFeatures::rest_incremental`).
    pub(crate) rest_incremental: bool,
    /// `ccd_wake` / `ccd_unhold` a thread per collider (`EngineFeatures::ccd_by_collider`),
    /// unless a dynamic body has no collider (`colliderless`, from the mirror; the
    /// per-collider passes never see such a body, which `ccd_wake` may wake).
    ccd_by_collider: bool,
    /// Prediction and velocity extraction over the awake list
    /// (`EngineFeatures::awake_body_passes`).
    awake_body_passes: bool,
    /// The primal's headroom colours in the sparse tail's workgroup
    /// (`EngineFeatures::primal_tail`).
    primal_tail: bool,
    /// The solver iterations in one workgroup while few are awake
    /// (`EngineFeatures::solve_loop`).
    solve_loop: bool,
    colliderless: std::cell::Cell<Option<bool>>,
    /// Measurement variants of the sleep archive (`EngineFeatures::archive_cold`,
    /// `archive_spread_rounds`).
    archive_cold: bool,
    archive_spread_rounds: u32,
    /// The archive's touch query (`EngineFeatures::archive_touch_query`).
    archive_touch_query: bool,
    /// Keep the resting-pair carry when the sleep archive is enabled.
    carry_with_archive: bool,
    /// The resting table no longer matches the bodies and colliders: a host wrote
    /// them, or the last step did not keep the table. The next awake-indexed step
    /// rebuilds it and bounds every collider.
    pub(crate) rest_stale: bool,
    /// A GPU fracture re-frames this world's bodies between steps (`StepModes::gpu_reframes`).
    pub(crate) gpu_reframes: bool,
    /// Test control: dispatch all FAST_CAP `broadphase_fast` workgroups (the old way).
    fast_direct: bool,
    /// Local incremental color repair (8en, HOST_S(27)).
    pub(crate) local_repair: bool,
    /// Test hook: caps the persist list (HOST_S(23)); 0 uses the whole region.
    pub(crate) persist_list_limit: u32,
    /// Test hook: caps deferred pairs (HOST_S(21)); 0 uses the whole tail.
    pub(crate) np_defer_limit: u32,
    fused_persistence: bool,
    /// Split broadphase grid (8ej, HOST_S(20)); resolved once, not per step.
    grid_split: bool,
    /// `ENGINE_GRID=fixed`: the old 131072-head table (comparison control).
    grid_fixed: bool,
    /// `ENGINE_GRID_LEVELS` override of the hierarchical grid (None: convex scenes).
    grid_levels_mode: Option<bool>,
    /// The largest collider radius a GPU kernel may turn dynamic behind the host's
    /// mirror (`reserve_movable_radius`); the grid is sized as if one moved.
    movable_radius: f32,
    /// Diagnostic dispatch filters (`WG_ONLY` / `WG_SKIP`), parsed once.
    wg_only: Option<Vec<String>>,
    wg_skip: Option<Vec<String>>,
    /// Primal colours dispatched one by one: last step's colour count plus this
    /// headroom; later colours run in the sparse tail (`None`: whole palette).
    color_headroom: Option<u32>,
    /// JP rounds dispatched: last step's rounds plus this headroom, then
    /// `color_bodies_tail` (`None`: all 32 rounds).
    color_round_headroom: Option<u32>,
    /// One dispatch per soft particle colour (comparison control).
    soft_unfused: bool,
    device: wgpu::Device,
    queue: wgpu::Queue,
    capacity: WorldCapacity,
    params: AvbdParams,
    pipes: HashMap<String, Pipe>,
    bufs: Vec<wgpu::Buffer>,
    body_count: u32,
    collider_count: u32,
    joint_count: u32,
    command_count: u32,
    /// This step's commands may move a pose or a collider that does not move after
    /// (any but the velocity, force, lock and wake commands): the awake-indexed
    /// broadphase bounds every collider and rebuilds its resting table.
    pub(crate) commands_move_poses: bool,
    /// Run `pose_pack` each step (render poses and the moved-body list).
    pose_output: bool,
    /// Deformable-terrain MPM pool (`terrain_enable`).
    terrain: Option<terrain::TerrainState>,
    /// A host's GPU pass (terrain, explicit vehicles) appended impulse records for this step.
    pub(crate) gpu_impulses: engine_exec::rigid_host::GpuImpulses,
    /// A heightfield is watched by the terrain look-ahead.
    terrain_watch_on: bool,
    /// Run `contact_events` each step (`set_contact_events`).
    contact_events: bool,
    /// Explosions queued for the next step (`write_explosions`).
    explosion_count: u32,
    /// Some body has motion locks (`set_motion_locks`).
    motion_locks: bool,
    /// The last `step*` call ran the GPU step (false: skipped, nothing awake).
    last_step_ran: bool,
    /// Timestamp queries around the step's passes ([`WgpuSim::set_gpu_timing`]).
    gpu_timing: crate::GpuTiming,
    step_queries: Option<StepQueries>,
    /// Segments the last encoded step timed (empty: not timed), in pass order.
    timed_segments: Vec<&'static str>,
    /// Host passes timed before the next step's ([`WgpuSim::host_segment_before_step`]):
    /// the step's own segments follow them.
    pre_segments: Vec<&'static str>,
    sleep_island_rounds: u32,
    last_counters: StepCounters,
    last_timings: PhaseTimingsMs,
    steps_done: u32,
    contacts_parity: u32,
    host_bodies: Vec<BodyState>,
    host_cols: Vec<Collider>,
    /// Released joint slots, reused by `add_joint`.
    free_joints: Vec<u32>,
    /// Body commands queued for the next step (`push_body_commands`).
    pending_commands: Vec<GpuCommand>,
    /// Per-body collider reach (torque arm default).
    body_reach: Vec<f32>,
    chip: String,
    /// Any convex hull collider: schedules the convex_* narrowphase entries.
    has_convex: bool,
    /// Any heightfield collider: its pairs take the convex_* entries too.
    has_height_field: bool,
    /// Size levels of the hierarchical broadphase grid (0 = uniform grid).
    grid_levels: u32,
    /// (collider count, base cell, levels): recomputed only when colliders change.
    grid_cache: Option<(u32, f32, u32)>,
    /// The uniform grid's cell (`grid_cell_with` over every collider of the mirror), kept
    /// until a write or a mirror update could change it: computing it is a pass over every
    /// collider on the CPU each step.
    uniform_cell: Option<(f32, u32)>,
    /// The hierarchical grid's sizing from the colliders' shapes and sizes alone (their
    /// median diameter and counts per level), kept until a collider is added or its shape
    /// or size changes: a split's mirror update changes neither, and without this every
    /// step that adopts one sorted every collider again. `Some(None)`: no collider but planes.
    hier_geometry: Option<Option<engine_schema::convex::HierGridGeometry>>,
    /// Colliders were added after step 0; see `build_all_bounds`.
    bounds_dirty: bool,
    /// Bumped on every collider write (add, replace, adopt): renderers rebuild their
    /// draw groups when it changes (`collider_epoch`).
    collider_epoch: u64,
    /// Diagnostic GPU timing marks at the plan's phases (`set_marks`, `RUBBLE_GPU_TIMING`).
    marks: Option<std::sync::Arc<crate::gpu_marks::GpuMarks>>,
    /// Debug groups named `phase/kernel` around every dispatch of the step, so Dawn/Chrome
    /// traces and Xcode captures read like the plan ([`WgpuSim::set_debug_labels`],
    /// `RUBBLE_GPU_LABELS=1`). Off by default: it changes no work, only names it.
    debug_labels: bool,
    /// The sleep archive's blocks (`enable_sleep_archive`; 0: off).
    sleep_archive_blocks: u32,
    /// The sleep archive keeps no rows and is laid out without them (archiveCompact).
    sleep_archive_compact: bool,
    /// Any collider carries a collision filter (HOST_S(21)).
    has_filters: bool,
    /// Some heightfield in the hull arena carries a soil (vehicle ruts, T5):
    /// the step plans `wheel_soil` / `wheel_soil_press`. Set once, from the
    /// arena uploads (`sync_hulls`).
    has_soil: bool,
    /// The last step's manifolds still describe the scene (whole-step reuse).
    manifolds_valid: bool,
    /// Records the hull buffer (binding 18) holds; grows on demand.
    hull_records_capacity: u32,
    /// The host wrote body state since the last step (`write_bodies`): step even
    /// if the last step left no body awake.
    wake_pending: bool,
    /// Steps the counters in `last_counters` describe (pipelined steps leave
    /// them stale until `drain`; the asleep skip needs current counters).
    counted_steps: u32,
    /// Step-start counter values, copied into binding 7 inside the step's
    /// encoder after the previous counts were forwarded to the host uniform.
    counter_upload: wgpu::Buffer,
    /// Offset of the last step's contact rows in binding 4 (`last_contacts`).
    last_contact_offset: u32,
    /// Vehicle controller pool (`vehicle_step.slang`).
    vehicles: Option<VehicleHost>,
    /// Soft-body particles and beams (`soft_step.slang`, binding 32).
    soft: Option<SoftHost>,
    /// Event ring read cursor (`poll_joint_breaks`).
    events_seen: u32,
    /// Some body carries `BODY_CCD` (the continuous-collision passes run).
    has_ccd: bool,
    /// Some body is kinematic: its motion needs every step (no asleep skip).
    has_kinematic: bool,
    /// Impulse records for the next step (`apply_impulses`).
    impulse_queue: Vec<ImpulseRecord>,
    /// The step being encoded applies impulse records.
    impulses_this_step: bool,
    /// Character / query / projectile pool (binding 33).
    char_cap: engine_schema::character::CharacterCapacity,
    /// Characters: (inner kinematic body, inner collider).
    characters: Vec<(u32, u32)>,
    query_count: u32,
    projectile_count: u32,
    /// Event ring read cursor of `poll_motion_events`.
    motion_events_seen: u32,
    /// Measurement control (`set_fast_list`): long sweeps stay in the grid.
    fast_list_off: bool,
    /// Event ring read cursor (`poll_beam_breaks`).
    beam_events_seen: u32,
    /// Event ring read cursor (`poll_mount_breaks`).
    mount_events_seen: u32,
}

/// Motion bookkeeping of uploaded bodies: CCD and kinematic flags.
pub(crate) fn body_motion_flags(bodies: &[BodyState]) -> (bool, bool) {
    engine_exec::rigid_host::body_motion_flags(bodies)
}

/// Must agree with Slang dispatchIndex: 2^21 threads per row, with no truncation.
fn groups(threads: u64) -> (u32, u32) {
    let g = threads.max(1).div_ceil(64);
    let x = g.min(32768);
    let y = g.div_ceil(32768);
    assert!(
        y <= 65535,
        "dispatch exceeds WebGPU's two-dimensional workgroup limit"
    );
    (x as u32, y as u32)
}

struct Bind {
    index: u32,
    uniform: bool,
}

fn bindings_of(wgsl: &str) -> Vec<Bind> {
    let mut out = Vec::new();
    for line in wgsl.lines() {
        let Some(i) = line.find("@binding(") else {
            continue;
        };
        let rest = &line[i + "@binding(".len()..];
        let end = rest.find(')').unwrap_or(0);
        let Ok(index) = rest[..end].trim().parse::<u32>() else {
            continue;
        };
        if out.iter().any(|b: &Bind| b.index == index) {
            continue;
        }
        out.push(Bind {
            index,
            uniform: line.contains("var<uniform"),
        });
    }
    out.sort_by_key(|b| b.index);
    out
}

/// Awake fraction of the bodies below which the uniform grid enters its awake-indexed
/// pass, and above which it leaves it (measured: gables506k, 5% awake, 1.5 → 0.8 ms;
/// ring110k, 22% awake, 0.8 → 1.0 ms).
const UNIFORM_REST_ENTER: f64 = 0.10;
const UNIFORM_REST_LEAVE: f64 = 0.15;

/// Word offset where the CSR index lives inside `gConstraintIds` on the WGSL path.
fn persistent_entry(name: &str) -> &str {
    match name {
        "apply_commands" => "apply_commands_persistent",
        "narrowphase" => "narrowphase_persistent",
        "contact_hash_insert" => "contact_hash_insert_persistent",
        "contact_hash_insert_manifolds" => "contact_hash_insert_manifolds_persistent",
        "persist_contacts" => "persist_contacts_persistent",
        "persist_manifolds" | "persist_manifolds_compact" => "persist_manifolds_persistent",
        "pack_solver_contacts" => "pack_solver_pairs_persistent",
        // 8el: persistent hosts pack pairs before the graph; CSR reads their body ids.
        "csr_degree_contacts" => "csr_degree_contacts_persistent",
        "csr_scatter_contacts" => "csr_scatter_contacts_persistent",
        "solve_primal_color_compact" => "solve_primal_color_persistent",
        "solve_primal_sparse_compact" => "solve_primal_sparse_persistent",
        "solve_primal_sparse_tail_compact" => "solve_primal_sparse_tail_persistent",
        "solve_primal_sparse_loop_compact" => "solve_primal_sparse_loop_persistent",
        "solve_primal_one_compact" => "solve_primal_one_persistent",
        "solve_dual_compact" => "solve_dual_persistent",
        "convex_classify" => "convex_classify_persistent",
        "convex_manifold" => "convex_manifold_persistent",
        "reuse_all_manifolds" => "reuse_all_manifolds_persistent",
        "vehicle_loads" => "vehicle_loads_persistent",
        "contact_events" => "contact_events_persistent",
        "archive_count" => "archive_count_persistent",
        "archive_scatter" => "archive_scatter_persistent",
        _ => name,
    }
}

/// Instance flags of the devices engine-webgpu creates: in release builds, wgpu's
/// defaults without its indirect-call validation (`WGPU_VALIDATION_INDIRECT_CALL=1` turns it back on, as do
/// the other `WGPU_*` flag variables). That validation runs an extra compute pass before
/// every indirect dispatch to clamp its arguments to the device limits; a step has dozens of
/// indirect dispatches, and it cost about 0.5 ms a step (city drive, 256 houses). The
/// plans' indirect arguments are always within the limits: the step's come from
/// `writeDispatchArgs` / `writeGroupArgs` (at most 32,768 groups a row, rows below the
/// limit), and the terrain's particle, parcel and block counts are checked at
/// `terrain_enable` (tests/indirect_args_writers.rs fails on any other writer). Debug
/// builds keep the validation (wgpu's debug defaults). The browser validates indirect
/// dispatches itself.
pub fn instance_flags() -> wgpu::InstanceFlags {
    let mut flags = wgpu::InstanceFlags::from_build_config();
    if !cfg!(debug_assertions) {
        flags -= wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL;
    }
    flags.with_env()
}

/// The host words as the scratch block (binding 21) starts a step: word 5, the
/// uniform's last-step sleep events (`rigid_plan::host_words`), is the finer-scan
/// count there (world_step.slang FINER_COUNT_SLOT), which starts at zero.
fn scratch_words(s: &[u32; 64]) -> [u32; 64] {
    let mut w = *s;
    w[5] = 0;
    w
}

/// One GPU job on the machine at a time: before its first native device, a process
/// takes an exclusive lock on `~/.rubble/gpu.lock` (`RUBBLE_GPU_LOCK` overrides the
/// path; `RUBBLE_GPU_LOCK=0` turns it off) and holds it until it exits, waiting for
/// any other process that holds it. Two jobs sharing the GPU made runaway kernels
/// hard to trace and hung submissions pile up; a job that waits here costs nothing.
/// Devices of one process share the lock (tests in parallel threads).
pub fn hold_gpu_lock() {
    use std::sync::OnceLock;
    static LOCK: OnceLock<Option<std::fs::File>> = OnceLock::new();
    LOCK.get_or_init(|| {
        let path = match std::env::var("RUBBLE_GPU_LOCK") {
            Ok(v) if v == "0" => return None,
            Ok(v) if !v.is_empty() => std::path::PathBuf::from(v),
            _ => std::path::PathBuf::from(std::env::var("HOME").ok()?).join(".rubble/gpu.lock"),
        };
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .ok()?;
        if file.try_lock().is_err() {
            eprintln!("rubble: waiting for the GPU lock {} (another GPU job is running)", path.display());
            file.lock().ok()?;
        }
        Some(file)
    });
}

/// A high-performance adapter's device with its full limits.
pub fn default_device() -> anyhow::Result<(wgpu::AdapterInfo, wgpu::Device, wgpu::Queue)> {
    default_device_with(false)
}

/// [`default_device`], also with timestamp queries when `timestamps` and the
/// adapter has them (`WorldDef::gpu_timing`).
pub fn default_device_with(
    timestamps: bool,
) -> anyhow::Result<(wgpu::AdapterInfo, wgpu::Device, wgpu::Queue)> {
    hold_gpu_lock();
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::GL;
    desc.flags = instance_flags();
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        ..Default::default()
    }))
    .map_err(|e| anyhow::anyhow!("no wgpu adapter: {e}"))?;
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(
        adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("engine-webgpu-sim"),
            // Per-phase GPU timing (`RUBBLE_GPU_TIMING=1`, and the terrain's
            // `RUBBLE_TERRAIN_TIMING` / `RUBBLE_TERRAIN_GPU_MS`) needs timestamp queries.
            required_features: if timestamps
                || [
                    "RUBBLE_GPU_TIMING",
                    "RUBBLE_TERRAIN_TIMING",
                    "RUBBLE_TERRAIN_GPU_MS",
                ]
                .iter()
                .any(|k| std::env::var(k).is_ok_and(|v| v == "1"))
            {
                adapter.features()
                    & (wgpu::Features::TIMESTAMP_QUERY
                        | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)
            } else {
                wgpu::Features::empty()
            },
            required_limits: adapter.limits(),
            ..Default::default()
        }),
    )?;
    Ok((info, device, queue))
}

impl WgpuSim {
    /// The shipped configuration on the default device, with the `ENGINE_*`
    /// control variables applied ([`SimOptions::from_env`]).
    pub fn new(capacity: WorldCapacity) -> anyhow::Result<Self> {
        // Unit-test fixtures read the canonical 128-byte contact layout.
        if cfg!(test) {
            return Self::new_with_compact_contacts(capacity, false);
        }
        Self::new_with_options(capacity, SimOptions::from_env())
    }

    pub fn new_with_compact_contacts(
        capacity: WorldCapacity,
        compact_contacts: bool,
    ) -> anyhow::Result<Self> {
        let contacts = if compact_contacts {
            ContactStorage::Compact
        } else {
            ContactStorage::Canonical
        };
        Self::new_with_options(
            capacity,
            SimOptions {
                contacts,
                ..SimOptions::from_env()
            },
        )
    }

    pub fn new_with_persistent_contacts(capacity: WorldCapacity) -> anyhow::Result<Self> {
        Self::new_with_options(
            capacity,
            SimOptions {
                contacts: ContactStorage::Persistent,
                ..SimOptions::from_env()
            },
        )
    }

    /// Canonical contacts with an explicit vehicle pool size.
    pub fn new_with_vehicles(
        capacity: WorldCapacity,
        vehicles: VehicleCapacity,
    ) -> anyhow::Result<Self> {
        Self::new_with_options(
            capacity,
            SimOptions {
                contacts: ContactStorage::Canonical,
                vehicles,
                ..SimOptions::from_env()
            },
        )
    }

    /// Canonical contacts with a vehicle pool and a soft-body arena (soft bodies
    /// need the canonical contact layout their particle kernel reads).
    pub fn new_with_soft(
        capacity: WorldCapacity,
        vehicles: VehicleCapacity,
        soft: SoftCapacity,
    ) -> anyhow::Result<Self> {
        Self::new_with_options(
            capacity,
            SimOptions {
                contacts: ContactStorage::Canonical,
                vehicles,
                soft: Some(soft),
                ..SimOptions::from_env()
            },
        )
    }

    /// Any configuration on the default device ([`default_device`]).
    pub fn new_with_options(capacity: WorldCapacity, options: SimOptions) -> anyhow::Result<Self> {
        let (info, device, queue) = default_device()?;
        Self::with_device_options(capacity, options, info, device, queue)
    }

    /// The simulation on an existing device (e.g. one shared with the GPU stress solver,
    /// so both read each other's buffers without a host round trip). Canonical
    /// contacts, the default vehicle pool, environment-resolved features.
    pub fn with_device(
        capacity: WorldCapacity,
        info: wgpu::AdapterInfo,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> anyhow::Result<Self> {
        Self::with_device_options(
            capacity,
            SimOptions {
                contacts: ContactStorage::Canonical,
                ..SimOptions::from_env()
            },
            info,
            device,
            queue,
        )
    }

    /// Every configuration on a caller's device: the one constructor the others wrap.
    /// Fails with a clear error when the device's limits cannot hold the capacity.
    pub fn with_device_options(
        mut capacity: WorldCapacity,
        options: SimOptions,
        info: wgpu::AdapterInfo,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> anyhow::Result<Self> {
        let SimOptions {
            contacts,
            vehicles: vehicle_capacity,
            characters: char_cap,
            soft,
            features,
            pose_output,
            guidance,
        } = options;
        anyhow::ensure!(
            soft.is_none() || contacts == ContactStorage::Canonical,
            "soft bodies need ContactStorage::Canonical (got {contacts:?})"
        );
        let compact_contacts = contacts.compact();
        let persistent_contacts = contacts.persistent();
        // One tyre joint per vehicle wheel slot rides on top of the user joints.
        capacity.max_joints += vehicle_capacity.max_wheels;
        anyhow::ensure!(
            capacity.max_colliders < 0x7fff_ffff,
            "grid collider ID overlaps awake-dynamic flag or empty sentinel"
        );
        if persistent_contacts {
            anyhow::ensure!(
                capacity.max_candidates < 0x3fff_ffff,
                "persistent owner index exceeds 30 bits"
            );
        }
        anyhow::ensure!(
            capacity.max_candidates < 0x7fff_ffff,
            "compact pair index exceeds 31 bits"
        );
        let mut sim = Self::with_device_storage(
            capacity,
            compact_contacts,
            persistent_contacts,
            vehicle_capacity,
            char_cap,
            features,
            pose_output,
            info,
            device,
            queue,
        )?;
        if let Some(soft) = soft {
            let bytes = soft.bytes();
            sim.check_buffer_fits(32, bytes)?;
            sim.bufs[32] = sim.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("b32 soft"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            sim.rebind_buffer(32);
            sim.soft = Some(SoftHost::new(soft));
        }
        if let Some(cap) = guidance {
            sim.allocate_guidance(cap)?;
        }
        Ok(sim)
    }

    /// A storage binding of `bytes` must fit the device's binding and buffer limits.
    fn check_buffer_fits(&self, binding: usize, bytes: u64) -> anyhow::Result<()> {
        check_limits(&self.device.limits(), binding, bytes)
    }

    #[allow(clippy::too_many_arguments)]
    fn with_device_storage(
        capacity: WorldCapacity,
        compact_contacts: bool,
        persistent_contacts: bool,
        vehicle_capacity: VehicleCapacity,
        char_cap: engine_schema::character::CharacterCapacity,
        features: EngineFeatures,
        pose_output: bool,
        info: wgpu::AdapterInfo,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> anyhow::Result<Self> {
        let align = device.limits().min_storage_buffer_offset_alignment;
        if u64::from(align) > PASS_ALIGN {
            anyhow::bail!("storage offset alignment {align} > {PASS_ALIGN}");
        }

        let sizes = rigid_plan::buffer_sizes(&capacity, compact_contacts, persistent_contacts);
        // Collider AABBs, then a 4-entry wheel-row block per vehicle and a
        // 4-entry ground block per wheel slot (two-body tyre rows); the vehicle
        // pool itself is binding 31.
        let aabb_tail = capacity.max_bodies + capacity.max_colliders;
        let mut sizes = sizes;
        sizes[9] +=
            u64::from(4 * (vehicle_capacity.max_vehicles + vehicle_capacity.max_wheels)) * 32;
        sizes[31] = vehicle_capacity.bytes().max(16);
        sizes[33] = char_cap.bytes().max(16);
        let limits = device.limits();
        for (i, &bytes) in sizes.iter().enumerate() {
            check_limits(&limits, i, bytes)?;
        }
        let mut bufs = Vec::with_capacity(BIND_COUNT);
        for (i, &bytes) in sizes.iter().enumerate() {
            let usage = wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC
                | if i == 6 || i == 22 {
                    wgpu::BufferUsages::UNIFORM
                } else {
                    wgpu::BufferUsages::STORAGE
                }
                | if i == 23 {
                    wgpu::BufferUsages::INDIRECT
                } else {
                    wgpu::BufferUsages::empty()
                };
            bufs.push(scoped(
                &device,
                || format!("buffer b{i} ({} bytes)", bytes.max(4)),
                || {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(&format!("b{i}")),
                        size: bytes.max(4),
                        usage,
                        mapped_at_creation: false,
                    })
                },
            ));
        }
        // Render-pose buffers (pose_pack.slang), past the shared plan's bindings:
        // full size only when the host asked for pose output.
        let pose_bytes = if pose_output {
            u64::from(capacity.max_bodies.max(1)) * POSE_RECORD_BYTES
        } else {
            256
        };
        for (binding, bytes) in [
            (POSES_BINDING, pose_bytes),
            (POSE_HEADER_BINDING, 16),
            (MOVED_BINDING, pose_bytes),
        ] {
            check_limits(&limits, binding, bytes)?;
            debug_assert_eq!(bufs.len(), binding);
            bufs.push(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("b{binding} poses")),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
        }
        // Deformable-terrain MPM buffers (terrain_mpm.slang): placeholders until
        // `terrain_enable` sizes them from a TerrainConfig.
        for binding in
            engine_terrain::layout::MPM_PARAMS_BINDING..engine_terrain::layout::MPM_BINDING_END
        {
            debug_assert_eq!(bufs.len(), binding);
            bufs.push(terrain_buffer(&device, binding, 256));
        }
        // The render-only surface pass (terrain_surface.slang) binds 53: a
        // placeholder (hosts that run the pass size it from SurfacePlan).
        debug_assert_eq!(bufs.len(), engine_terrain::surface::SURFACE_BINDING);
        bufs.push(terrain_buffer(
            &device,
            engine_terrain::surface::SURFACE_BINDING,
            256,
        ));
        // 54 is Metal's terrain partials (terrain_mpm_fast.slang): unused here.
        const _: () = assert!(
            guidance::GUIDE_PARAMS_BINDING == engine_terrain::surface::SURFACE_BINDING + 2
        );
        bufs.push(terrain_buffer(&device, engine_terrain::surface::SURFACE_BINDING + 1, 256));
        // Directed-debris buffers (guide_step.slang): placeholders until a world
        // asks for guidance (`allocate_guidance`).
        for binding in guidance::GUIDE_PARAMS_BINDING..=guidance::GUIDE_SLOTS_BINDING {
            debug_assert_eq!(bufs.len(), binding);
            bufs.push(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("b{binding} guide")),
                size: 256,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
        }
        // Pass table slots (256-byte aligned so dynamic offsets are legal).
        queue.write_buffer(&bufs[22], 0, &rigid_plan::pass_table());

        let mats = [Material {
            friction: 0.5,
            restitution: 0.0,
            contact_offset: 0.01,
            _pad: 0.0,
        }; 64];
        queue.write_buffer(&bufs[3], 0, bytemuck::cast_slice(&mats));

        let shaders = crate::WebGpuWorld::compile_shaders_report();
        let mut pipes = HashMap::new();
        for (name, canonical) in &shaders {
            // Persistent variants load under their canonical aliases; reuse-copy
            // entries keep their own names (they have no canonical twin).
            if name.ends_with("_persistent")
                && !(persistent_contacts && name.ends_with("_copy_persistent"))
            {
                continue;
            }
            let entry = if persistent_contacts {
                persistent_entry(name)
            } else {
                name.as_str()
            };
            let r = if entry == name {
                canonical
            } else {
                &shaders
                    .iter()
                    .find(|(n, _)| n == entry)
                    .ok_or_else(|| anyhow::anyhow!("missing persistent shader {entry}"))?
                    .1
            };
            if !compact_contacts
                && (name.ends_with("_compact") || name.ends_with("_solver_contacts"))
            {
                continue;
            }
            let wgsl = r
                .as_ref()
                .map_err(|e| anyhow::anyhow!("{entry}: {e}"))?
                .clone();
            // Each pipeline compiles on its first dispatch (`LazyKernel`): a world that never
            // has characters, queries or projectiles never compiles their kernels.
            // The solve loop binds the primal's and the dual's buffers at once: past a
            // device's storage-buffer limit (Chrome allows 10 a stage) it is not built,
            // and the step keeps a dispatch per colour and dual.
            if name.starts_with("solve_primal_sparse_loop")
                && wgsl.matches("var<storage").count() as u32
                    > device.limits().max_storage_buffers_per_shader_stage
            {
                continue;
            }
            pipes.insert(name.clone(), build_pipe(&device, name, wgsl, &bufs));
        }

        let _ = mats;
        let hull_records = capacity.max_hull_vertices;
        // Every arena starts with the unit cube that box-versus-hull pairs reuse.
        let arena = HullArena::new();
        queue.write_buffer(&bufs[18], 0, bytemuck::cast_slice(arena.records()));
        let counter_upload = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("counter-upload"),
            size: std::mem::size_of::<StepCounters>() as u64,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        #[allow(unused_mut)]
        let mut sim = Self {
            counted_steps: 0,
            counter_upload,
            compact_contacts,
            persistent_contacts,
            spec_reach_max: 0.0,
            sparse_start: features.sparse_colors.min(32),
            fused_persistence: compact_contacts
                && features.manifold_persistence == ManifoldPersistence::Fused,
            manifold_persistence: features.manifold_persistence == ManifoldPersistence::Manifolds,
            // Record warm hash (8ed) is the default; WarmHash::{Manifold, Contact} are controls.
            manifold_hash_insert: features.warm_hash != WarmHash::Contact,
            warm_record_hash: features.warm_hash == WarmHash::Record,
            reuse_copy: persistent_contacts && features.reuse_copy,
            np_split: persistent_contacts && features.reuse_copy && features.np_split,
            np_defer_limit: 0,
            persist_list_limit: 0,
            local_repair: features.local_repair,
            carry_rest: features.carry_rest,
            awake_broadphase: features.awake_broadphase,
            awake_uniform: features.awake_uniform,
            uniform_rest_now: std::cell::Cell::new(true),
            uniform_rest_always: false,
            rest_incremental: features.rest_incremental,
            ccd_by_collider: features.ccd_by_collider,
            awake_body_passes: features.awake_body_passes,
            primal_tail: features.primal_tail,
            solve_loop: features.solve_loop,
            colliderless: std::cell::Cell::new(None),
            archive_cold: features.archive_cold,
            archive_spread_rounds: features.archive_spread_rounds,
            archive_touch_query: features.archive_touch_query,
            carry_with_archive: features.carry_with_archive,
            rest_stale: true,
            gpu_reframes: false,
            fast_direct: false,
            persist_list: persistent_contacts && features.reuse_copy && features.persist_list,
            // Split broadphase grids: awake dynamics in one table, sleepers and small
            // statics in a second (HOST_S(20)); awake queriers walk 14 cells.
            grid_split: features.grid == GridLayout::Split,
            grid_fixed: features.grid == GridLayout::Fixed,
            grid_levels_mode: features.grid_levels,
            movable_radius: 0.0,
            color_headroom: features.color_headroom,
            color_round_headroom: features.color_round_headroom,
            soft_unfused: features.soft_unfused,
            wg_only: features.wg_only,
            wg_skip: features.wg_skip,
            device,
            queue,
            capacity,
            params: AvbdParams::default(),
            pipes,
            bufs,
            body_count: 0,
            collider_count: 0,
            joint_count: 0,
            command_count: 0,
            commands_move_poses: false,
            pose_output,
            terrain: None,
            gpu_impulses: Default::default(),
            terrain_watch_on: false,
            contact_events: false,
            explosion_count: 0,
            motion_locks: false,
            last_step_ran: false,
            gpu_timing: crate::GpuTiming::Off,
            step_queries: None,
            timed_segments: Vec::new(),
            pre_segments: Vec::new(),
            sleep_island_rounds: 8,
            last_counters: StepCounters::default(),
            last_timings: PhaseTimingsMs::default(),
            steps_done: 0,
            contacts_parity: 0,
            host_bodies: Vec::new(),
            host_cols: Vec::new(),
            free_joints: Vec::new(),
            pending_commands: Vec::new(),
            body_reach: Vec::new(),
            chip: format!("{} / {}", info.name, info.backend),
            has_convex: false,
            has_height_field: false,
            grid_levels: 0,
            grid_cache: None,
            uniform_cell: None,
            hier_geometry: None,
            bounds_dirty: false,
            collider_epoch: 0,
            marks: None,
            debug_labels: crate::gpu_labels::env_enabled(),
            sleep_archive_blocks: 0,
            sleep_archive_compact: false,
            has_filters: false,
            has_soil: false,
            manifolds_valid: false,
            hull_records_capacity: hull_records,
            wake_pending: false,
            last_contact_offset: 0,
            vehicles: Some(VehicleHost::new(vehicle_capacity, aabb_tail)),
            soft: None,
            events_seen: 0,
            has_ccd: false,
            has_kinematic: false,
            impulse_queue: Vec::new(),
            impulses_this_step: false,
            char_cap,
            characters: Vec::new(),
            query_count: 0,
            projectile_count: 0,
            motion_events_seen: 0,
            fast_list_off: false,
            beam_events_seen: 0,
            mount_events_seen: 0,
            guide: None,
        };
        sim.write_character_header();
        // Kernel fixtures in the unit tests set the modes they exercise on top
        // of the pre-P0 controls; integration tests run the shipped defaults.
        #[cfg(test)]
        sim.use_control_modes();
        Ok(sim)
    }

    /// The pre-ENGINE_AUDIT configuration: per-contact warm hash, separate
    /// persistence, global colouring rounds, scaled grid, full palette.
    #[cfg(test)]
    /// Dispatch the whole colour palette every iteration instead of last step's
    /// colour count plus headroom (ENGINE_COLOR_HEADROOM=full), for tests.
    pub(crate) fn use_full_color_palette(&mut self) {
        self.color_headroom = None;
    }

    /// The resting-pair carry (`EngineFeatures::carry_rest`) from the next step on. Off
    /// (`ENGINE_REST=drop`): a pair whose bodies are both at rest is no longer
    /// re-emitted each step, so sleeping pairs keep no contact rows.
    pub fn set_carry_rest(&mut self, on: bool) {
        self.carry_rest = on;
    }

    /// Whether the resting-pair carry runs ([`Self::set_carry_rest`]).
    pub fn carry_rest(&self) -> bool {
        self.carry_rest
    }

    /// The browser host's step modes (rigid_plan::StepModes::default): the
    /// control path for checks that matched the former JS host (world-host.mjs).
    pub fn use_control_modes(&mut self) {
        self.manifold_hash_insert = false;
        self.warm_record_hash = false;
        self.reuse_copy = false;
        self.np_split = false;
        self.persist_list = false;
        self.local_repair = false;
        self.carry_rest = false;
        self.grid_split = false;
        self.color_headroom = None;
        self.color_round_headroom = None;
    }

    pub fn chip(&self) -> &str {
        &self.chip
    }

    /// Overwrite one of the 64 material slots (friction is combined per contact).
    pub fn set_material(&mut self, index: u32, material: Material) {
        self.mark_rest_stale();
        assert!(index < 64, "material slot out of range");
        self.queue
            .write_buffer(&self.bufs[3], u64::from(index) * 16, bytes_of(&material));
    }

    pub fn set_params(&mut self, params: AvbdParams) {
        self.mark_rest_stale();
        self.params = params;
    }

    /// Replace the material table that `Collider::material` indexes (64 entries, all
    /// friction 0.5 until set).
    pub fn set_materials(&mut self, mats: &[Material]) {
        self.mark_rest_stale();
        assert!(mats.len() <= 64, "the material table holds 64 entries");
        self.queue
            .write_buffer(&self.bufs[3], 0, bytemuck::cast_slice(mats));
    }

    pub fn add_body(&mut self, body: BodyState) -> u32 {
        self.add_bodies(std::slice::from_ref(&body)).start
    }

    /// Append a scene-sized batch with one upload for current poses and one for
    /// previous poses. A write per body can exhaust Metal staging allocations
    /// before the first submission on half-million-body scenes.
    pub fn add_bodies(&mut self, bodies: &[BodyState]) -> std::ops::Range<u32> {
        self.mark_rest_stale();
        let start = self.body_count;
        let count = u32::try_from(bodies.len()).expect("body batch exceeds u32 index space");
        assert!(
            count <= self.capacity.max_bodies.saturating_sub(start),
            "body upload exceeds capacity: {start} existing + {count} new > {}",
            self.capacity.max_bodies
        );
        if count > 0 {
            let stride = std::mem::size_of::<BodyState>() as u64;
            let bytes = bytemuck::cast_slice(bodies);
            self.queue
                .write_buffer(&self.bufs[0], u64::from(start) * stride, bytes);
            // WGSL packs previous poses at gBodies[maxBodies + i].
            self.queue.write_buffer(
                &self.bufs[0],
                (u64::from(self.capacity.max_bodies) + u64::from(start)) * stride,
                bytes,
            );
            self.host_bodies.extend_from_slice(bodies);
            self.body_count += count;
            self.manifolds_valid = false;
            self.note_motion_flags(bodies);
            // A body added to a world that fell asleep must still step: the
            // all-asleep skip only knows the last step's awake count.
            self.wake_pending = true;
        }
        start..self.body_count
    }

    /// Some body has carried `BODY_CCD`: the step schedules the continuous
    /// collision passes.
    pub fn has_ccd(&self) -> bool {
        self.has_ccd
    }

    pub(crate) fn note_motion_flags(&mut self, bodies: &[BodyState]) {
        let (ccd, kin) = body_motion_flags(bodies);
        self.has_ccd |= ccd;
        self.has_kinematic |= kin;
    }

    /// Queue an impulse `j` (N·s) at world point `point` on a dynamic body, applied
    /// on the GPU at the start of the next step (`apply_impulses`): no body
    /// upload, so manifold reuse stays on. Records on one body are summed in
    /// queue order; the body wakes.
    pub fn apply_impulse(&mut self, body: u32, j: [f32; 3], point: [f32; 3]) {
        self.queue_impulses(&[ImpulseRecord::at_point(body, j, point)]);
    }

    /// Queue a linear impulse through the body's centre of mass and an angular
    /// impulse (world, N·m·s), applied on the GPU at the next step's start.
    pub fn apply_linear_angular_impulse(&mut self, body: u32, linear: [f32; 3], angular: [f32; 3]) {
        self.queue_impulses(&[ImpulseRecord::linear_angular(body, linear, angular)]);
    }

    /// Set a kinematic body's velocity (linear m/s, angular rad/s) from the next
    /// step on, on the GPU: the body moves by it each step (contacts carry what
    /// rides on it) until changed.
    pub fn set_kinematic_velocity(&mut self, body: u32, linear: [f32; 3], angular: [f32; 3]) {
        self.queue_impulses(&[ImpulseRecord::set_velocity(body, linear, angular)]);
    }

    /// A host's GPU pass appends impulse records for the next step after the host's
    /// (as the terrain coupling does, `IMPULSE_COUNT` atomics, then `IMPULSE_FIRST` set
    /// to the count): the step schedules `apply_impulses` and wakes.
    pub fn mark_gpu_impulses(&mut self) {
        self.gpu_impulses.mark();
        self.wake_pending = true;
    }

    /// [`Self::mark_gpu_impulses`] without the wake: the next step that runs applies the
    /// records, and a step with nothing awake may still be skipped (a host whose pass
    /// can only have appended records while some body is awake: explicit vehicles with
    /// every one asleep).
    pub fn schedule_gpu_impulses(&mut self) {
        self.gpu_impulses.mark();
    }

    /// The scratch atomics buffer (binding 21: the impulse records at `IMPULSE_BASE`).
    pub fn scratch_buffer(&self) -> &wgpu::Buffer {
        &self.bufs[21]
    }

    /// Queue impulse records for the next step. Panics past `IMPULSE_CAP` records
    /// in one step (an explicit limit, never a silent drop).
    pub fn queue_impulses(&mut self, records: &[ImpulseRecord]) {
        assert!(
            self.impulse_queue.len() + records.len() <= IMPULSE_CAP as usize,
            "more than {IMPULSE_CAP} impulse records in one step"
        );
        for r in records {
            assert!(
                r.body < self.body_count,
                "impulse on body {} of {}",
                r.body,
                self.body_count
            );
        }
        self.impulse_queue.extend_from_slice(records);
        self.wake_pending = true;
    }

    /// Upload the queued impulse records and their count (scratch words), before
    /// the step's uniforms (which schedule `apply_impulses` from it).
    fn upload_impulses(&mut self) {
        let n = self.impulse_queue.len() as u32;
        // Terrain coupling appended its reaction records on the GPU after these.
        self.impulses_this_step = self.gpu_impulses.this_step(n as usize);
        if n > 0 {
            // Mode word: mode | queue index << 8 (the per-body sum order).
            let keyed: Vec<ImpulseRecord> = self
                .impulse_queue
                .iter()
                .enumerate()
                .map(|(k, r)| ImpulseRecord {
                    mode: (r.mode & 255) | ((k as u32) << 8),
                    ..*r
                })
                .collect();
            self.queue.write_buffer(
                &self.bufs[21],
                u64::from(IMPULSE_BASE) * 4,
                bytemuck::cast_slice(&keyed),
            );
            // IMPULSE_COUNT and IMPULSE_FIRST are adjacent words.
            self.queue.write_buffer(
                &self.bufs[21],
                u64::from(IMPULSE_COUNT) * 4,
                bytemuck::bytes_of(&n),
            );
            self.queue.write_buffer(
                &self.bufs[21],
                u64::from(IMPULSE_FIRST) * 4,
                bytemuck::bytes_of(&n),
            );
        }
        self.impulse_queue.clear();
    }

    /// TOI casts that fell back to look-ahead in the last step (GJK budget):
    /// a diagnostic read of the scratch word.
    pub fn ccd_fallbacks(&self) -> u32 {
        self.read_buffer_range::<u32>(21, u64::from(CCD_FALLBACKS) * 4, 1)[0]
    }

    pub fn add_collider(&mut self, col: Collider) -> u32 {
        self.add_colliders(std::slice::from_ref(&col)).start
    }

    /// Append collider records in one contiguous upload, preserving body indices.
    pub fn add_colliders(&mut self, colliders: &[Collider]) -> std::ops::Range<u32> {
        self.mark_rest_stale();
        self.collider_epoch += 1;
        self.bounds_dirty |= self.steps_done > 0 && !colliders.is_empty();
        let start = self.collider_count;
        let count = u32::try_from(colliders.len()).expect("collider batch exceeds u32 index space");
        assert!(
            count <= self.capacity.max_colliders.saturating_sub(start),
            "collider upload exceeds capacity: {start} existing + {count} new > {}",
            self.capacity.max_colliders
        );
        if count > 0 {
            let f = engine_exec::rigid_host::ColliderFlags::of(colliders);
            self.has_convex |= f.convex;
            self.has_height_field |= f.height_field;
            self.has_filters |= f.filters;
            self.manifolds_valid = false;
            self.queue.write_buffer(
                &self.bufs[2],
                u64::from(start) * std::mem::size_of::<Collider>() as u64,
                bytemuck::cast_slice(colliders),
            );
            self.host_cols.extend_from_slice(colliders);
            self.hier_geometry = None;
            self.collider_count += count;
            engine_exec::rigid_host::note_collider_reach(&mut self.body_reach, colliders);
        }
        start..self.collider_count
    }

    /// Upload the whole hull arena (binding 18), growing the buffer if needed.
    pub fn set_hulls(&mut self, arena: &mut HullArena) {
        arena.mark_all_dirty();
        self.sync_hulls(arena);
    }

    /// Upload the records the arena changed since the last sync (inserts and
    /// first-fit reuse of released blocks). Grows the GPU buffer to the next
    /// power of two and rebuilds the bind groups that reference it.
    pub fn sync_hulls(&mut self, arena: &mut HullArena) {
        self.mark_rest_stale();
        let needed = arena.len() as u32;
        if needed > self.hull_records_capacity {
            let records = needed.next_power_of_two();
            let bytes = u64::from(records) * 16;
            assert!(
                bytes <= self.device.limits().max_storage_buffer_binding_size as u64,
                "hull arena of {records} records exceeds the device storage binding limit"
            );
            let grown = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("b18"),
                size: bytes,
                usage: wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(
                &self.bufs[18],
                0,
                &grown,
                0,
                u64::from(self.hull_records_capacity) * 16,
            );
            self.queue.submit([enc.finish()]);
            self.bufs[18] = grown;
            self.hull_records_capacity = records;
            for (name, pipe) in self.pipes.iter_mut() {
                if pipe.bindings.contains(&18) {
                    pipe.bind = make_bind_group(
                        &self.device,
                        name,
                        &pipe.layout,
                        &pipe.bindings,
                        &self.bufs,
                    );
                }
            }
        }
        let dirty = arena.take_dirty();
        let records = arena.records();
        // A heightfield placed (or rewritten) with a soil: plan the soil passes
        // from now on. Every upload of a field includes its header. (A record
        // that only looks like one costs two idle dispatches per step.)
        if !self.has_soil {
            self.has_soil = dirty.iter().any(|r| {
                engine_exec::rigid_host::records_have_soil(&records[r.start as usize..r.end as usize])
            });
        }
        for r in dirty {
            self.queue.write_buffer(
                &self.bufs[18],
                u64::from(r.start) * 16,
                bytemuck::cast_slice(&records[r.start as usize..r.end as usize]),
            );
        }
        self.manifolds_valid = false;
    }

    /// The host's copy of a collider record.
    pub fn collider(&self, id: u32) -> Collider {
        self.host_cols[id as usize]
    }

    /// Replace a collider (e.g. swap a fractured chunk's hull or its filter).
    /// Release the old hull's arena reference yourself once nothing uses it.
    pub fn set_collider(&mut self, id: u32, col: Collider) {
        self.set_colliders(id, std::slice::from_ref(&col));
    }

    /// Bodies and colliders a GPU kernel already wrote at the next slots (bodies in both
    /// regions, as `add_bodies` writes them; colliders as `add_colliders`): the host's
    /// counts and mirrors follow, with no upload. For bodies made on the GPU (a split's
    /// children, stress-gpu `spawn.slang`).
    pub fn adopt_appended(
        &mut self,
        bodies: &[BodyState],
        colliders: &[Collider],
    ) -> (std::ops::Range<u32>, std::ops::Range<u32>) {
        self.collider_epoch += 1;
        let body_start = self.body_count;
        let count = u32::try_from(bodies.len()).expect("body batch exceeds u32 index space");
        assert!(
            count <= self.capacity.max_bodies.saturating_sub(body_start),
            "adopted bodies exceed capacity"
        );
        if count > 0 {
            self.host_bodies.extend_from_slice(bodies);
            self.body_count += count;
            self.manifolds_valid = false;
            self.colliderless.set(None);
            self.uniform_cell = None;
            self.note_motion_flags(bodies);
        }
        let col_start = self.collider_count;
        let count = u32::try_from(colliders.len()).expect("collider batch exceeds u32 index space");
        assert!(
            count <= self.capacity.max_colliders.saturating_sub(col_start),
            "adopted colliders exceed capacity"
        );
        if count > 0 {
            let f = engine_exec::rigid_host::ColliderFlags::of(colliders);
            self.has_convex |= f.convex;
            self.has_height_field |= f.height_field;
            self.has_filters |= f.filters;
            self.manifolds_valid = false;
            self.host_cols.extend_from_slice(colliders);
            self.hier_geometry = None;
            self.collider_count += count;
            // The resting table's per-collider words are laid out by the collider count.
            self.mark_rest_stale();
            engine_exec::rigid_host::note_collider_reach(&mut self.body_reach, colliders);
        }
        (body_start..self.body_count, col_start..self.collider_count)
    }

    /// Bodies a GPU kernel already rewrote in place, in both regions (as `write_bodies`):
    /// the host's mirror follows, with no upload.
    pub fn mirror_bodies(&mut self, first: u32, bodies: &[BodyState]) {
        let count = bodies.len() as u32;
        assert!(
            first <= self.body_count && count <= self.body_count - first,
            "mirror_bodies outside the bodies"
        );
        if count == 0 {
            return;
        }
        self.host_bodies[first as usize..(first + count) as usize].copy_from_slice(bodies);
        self.manifolds_valid = false;
        self.wake_pending = true;
        self.colliderless.set(None);
        self.uniform_cell = None;
        self.note_motion_flags(bodies);
    }

    /// A body a GPU kernel retired in place (no mass, motion or flags; stress-gpu
    /// `spawn_retire`): the host's mirror follows, with no upload.
    pub fn mirror_retire(&mut self, id: u32) {
        let b = &mut self.host_bodies[id as usize];
        b.inv_mass = 0.0;
        b.inv_inertia = [0.0; 3];
        b.linear_vel = [0.0; 3];
        b.angular_vel = [0.0; 3];
        b.flags = 0;
        self.manifolds_valid = false;
        self.wake_pending = true;
        self.colliderless.set(None);
        self.uniform_cell = None;
    }

    /// Colliders a GPU kernel already rewrote in place (as `set_colliders`): the host's
    /// mirror and flags follow, with no upload.
    pub fn mirror_colliders(&mut self, first: u32, cols: &[Collider]) {
        let end = first as usize + cols.len();
        assert!(
            end <= self.collider_count as usize,
            "colliders {first}..{end} out of range"
        );
        if cols.is_empty() {
            return;
        }
        use engine_schema::convex::CollisionFilter;
        let cleared = self.host_cols[first as usize..end]
            .iter()
            .any(CollisionFilter::is_set);
        if !same_sizes(&self.host_cols[first as usize..end], cols) {
            self.hier_geometry = None;
        }
        self.host_cols[first as usize..end].copy_from_slice(cols);
        self.colliderless.set(None);
        self.uniform_cell = None;
        self.has_convex |= cols.iter().any(|c| c.shape == ShapeType::ConvexHull as u32);
        self.has_height_field |= cols
            .iter()
            .any(|c| c.shape == ShapeType::HeightField as u32);
        if cols.iter().any(CollisionFilter::is_set) {
            self.has_filters = true;
        } else if cleared {
            self.has_filters = self.host_cols.iter().any(CollisionFilter::is_set);
        }
        self.grid_cache = None;
        self.uniform_cell = None;
        self.manifolds_valid = false;
    }

    /// Renumber the bodies and colliders, keeping `keep_bodies` and `keep_colliders` (old
    /// ids, each ascending; every kept collider's body kept) at `0..` in the same order.
    /// Between steps only. Lossless for what the next step reads: the bodies (both pose
    /// regions) and colliders move, and last step's contacts and manifolds keep their
    /// warm-start data under the new ids (the order is kept, so every pair keeps its A/B
    /// order); rows that name a dropped collider are left dead. The colour history and
    /// the separating-axis cache, hints keyed by id, are cleared. Returns the old → new
    /// maps (`u32::MAX`: dropped). For appenders that retire slots instead of reusing
    /// them (stress-rubble's fracture splits).
    /// Characters, projectiles and queued impulses are renumbered too (a
    /// character's inner capsule must be kept; a dropped ground or hit reads
    /// as none, a queued impulse on a dropped body is discarded).
    pub fn compact(&mut self, keep_bodies: &[u32], keep_colliders: &[u32]) -> (Vec<u32>, Vec<u32>) {
        self.mark_rest_stale();
        assert!(
            self.joint_count == 0 && self.vehicle_count() == 0,
            "compact: joints and vehicles name bodies and are not renumbered"
        );
        let mut body_map = vec![u32::MAX; self.body_count as usize];
        for (new, &old) in keep_bodies.iter().enumerate() {
            assert!(
                (old as usize) < body_map.len() && (new == 0 || keep_bodies[new - 1] < old),
                "compact: kept bodies ascending and in range"
            );
            body_map[old as usize] = new as u32;
        }
        let mut col_map = vec![u32::MAX; self.collider_count as usize];
        for (new, &old) in keep_colliders.iter().enumerate() {
            assert!(
                (old as usize) < col_map.len() && (new == 0 || keep_colliders[new - 1] < old),
                "compact: kept colliders ascending and in range"
            );
            col_map[old as usize] = new as u32;
        }
        let stride = std::mem::size_of::<BodyState>() as u64;
        let max_bodies = u64::from(self.capacity.max_bodies);
        let now: Vec<BodyState> = self.read_buffer_range(0, 0, self.body_count as usize);
        let prev: Vec<BodyState> =
            self.read_buffer_range(0, max_bodies * stride, self.body_count as usize);
        let bodies: Vec<BodyState> = keep_bodies.iter().map(|&b| now[b as usize]).collect();
        let prev: Vec<BodyState> = keep_bodies.iter().map(|&b| prev[b as usize]).collect();
        let cols: Vec<Collider> = keep_colliders
            .iter()
            .map(|&c| {
                let mut col = self.host_cols[c as usize];
                col.body = body_map[col.body as usize];
                assert!(
                    col.body != u32::MAX,
                    "compact: collider {c} kept but its body dropped"
                );
                col
            })
            .collect();
        // Last step's contacts (the half the next step reads as its previous one) and
        // manifolds: ids remapped; a row naming a dropped collider is dead.
        let remap = |a: &mut u32, b: &mut u32| -> bool {
            let (na, nb) = (
                col_map.get(*a as usize).copied().unwrap_or(u32::MAX),
                col_map.get(*b as usize).copied().unwrap_or(u32::MAX),
            );
            let live = na != u32::MAX && nb != u32::MAX;
            (*a, *b) = if live { (na, nb) } else { (0, 0) };
            live
        };
        let prev_off = if self.contacts_parity == 0 {
            0
        } else {
            u64::from(self.capacity.max_contacts)
        };
        let contact_size = std::mem::size_of::<Contact>() as u64;
        let n_contacts = self
            .last_counters
            .contact_count
            .min(self.capacity.max_contacts) as usize;
        let mut contacts: Vec<Contact> =
            self.read_buffer_range(4, prev_off * contact_size, n_contacts);
        for c in &mut contacts {
            if !remap(&mut c.collider_a, &mut c.collider_b) {
                c.alive = 0;
            }
        }
        let n_manifolds = self
            .last_counters
            .manifold_count
            .min(self.capacity.max_contacts) as usize;
        let mut manifolds: Vec<Manifold> = self.read_buffer_range(25, 0, n_manifolds);
        for m in &mut manifolds {
            if !remap(&mut m.collider_a, &mut m.collider_b) {
                m.contact_count = 0;
            }
        }
        let q = &self.queue;
        q.write_buffer(&self.bufs[0], 0, bytemuck::cast_slice(&bodies));
        q.write_buffer(
            &self.bufs[0],
            max_bodies * stride,
            bytemuck::cast_slice(&prev),
        );
        q.write_buffer(&self.bufs[2], 0, bytemuck::cast_slice(&cols));
        q.write_buffer(
            &self.bufs[4],
            prev_off * contact_size,
            bytemuck::cast_slice(&contacts),
        );
        q.write_buffer(&self.bufs[25], 0, bytemuck::cast_slice(&manifolds));
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("compact"),
            });
        enc.clear_buffer(&self.bufs[15], 0, None);
        enc.clear_buffer(&self.bufs[30], 0, None);
        q.submit([enc.finish()]);
        self.body_count = bodies.len() as u32;
        self.collider_count = cols.len() as u32;
        self.host_bodies = bodies;
        self.body_reach = vec![0.0; self.host_bodies.len()];
        for col in &cols {
            if let Some(r) = engine_schema::collider_reach(col) {
                let b = col.body as usize;
                self.body_reach[b] = self.body_reach[b].max(r);
            }
        }
        let f = engine_exec::rigid_host::ColliderFlags::of(&cols);
        self.has_convex = f.convex;
        self.has_height_field = f.height_field;
        self.has_filters = f.filters;
        self.host_cols = cols;
        self.hier_geometry = None;
        self.grid_cache = None;
        self.uniform_cell = None;
        self.manifolds_valid = false;
        self.wake_pending = true;
        self.remap_motion(&body_map, &col_map);
        (body_map, col_map)
    }

    /// Replace the contiguous colliders `first..first + cols.len()` in one upload.
    pub fn set_colliders(&mut self, first: u32, cols: &[Collider]) {
        self.mark_rest_stale();
        self.collider_epoch += 1;
        let end = first as usize + cols.len();
        assert!(
            end <= self.collider_count as usize,
            "colliders {first}..{end} out of range"
        );
        if cols.is_empty() {
            return;
        }
        self.queue.write_buffer(
            &self.bufs[2],
            u64::from(first) * std::mem::size_of::<Collider>() as u64,
            bytemuck::cast_slice(cols),
        );
        use engine_schema::convex::CollisionFilter;
        // Any filter left: only a replaced filtered collider can clear the flag, and
        // only then is every collider scanned again.
        let cleared = self.host_cols[first as usize..end]
            .iter()
            .any(CollisionFilter::is_set);
        if !same_sizes(&self.host_cols[first as usize..end], cols) {
            self.hier_geometry = None;
        }
        self.host_cols[first as usize..end].copy_from_slice(cols);
        self.colliderless.set(None);
        self.uniform_cell = None;
        self.has_convex |= cols.iter().any(|c| c.shape == ShapeType::ConvexHull as u32);
        self.has_height_field |= cols
            .iter()
            .any(|c| c.shape == ShapeType::HeightField as u32);
        if cols.iter().any(CollisionFilter::is_set) {
            self.has_filters = true;
        } else if cleared {
            self.has_filters = self.host_cols.iter().any(CollisionFilter::is_set);
        }
        self.grid_cache = None;
        self.uniform_cell = None;
        self.manifolds_valid = false;
    }

    /// Dynamic body made of convex hulls (a single hull or a compound) in one
    /// input frame placed by `pos`/`rot`. Mass and inertia are the compound's,
    /// from uniform `density`. Uploads the updated arena.
    pub fn add_convex_body(
        &mut self,
        arena: &mut HullArena,
        hulls: &[engine_schema::convex::ConvexHull],
        pos: glam::Vec3,
        rot: glam::Quat,
        density: f32,
    ) -> u32 {
        let (state, mut colliders) = engine_exec::rigid_host::convex_body(arena, hulls, pos, rot, density, 0);
        let body = self.add_body(state);
        for c in &mut colliders {
            c.body = body;
        }
        self.add_colliders(&colliders);
        self.sync_hulls(arena);
        body
    }

    /// A static heightfield body at `pos`/`rot` (the field is centred on it).
    /// Returns (body, collider).
    pub fn add_height_field(
        &mut self,
        arena: &mut HullArena,
        field: &engine_schema::heightfield::HeightField,
        pos: glam::Vec3,
        rot: glam::Quat,
        material: u32,
    ) -> Result<(u32, u32), engine_schema::heightfield::HeightFieldError> {
        let base = arena.insert_height_field(field)?;
        let body = self.add_body(engine_exec::rigid_host::height_field_support(pos, rot));
        let collider = self.add_collider(engine_exec::rigid_host::height_field_collider(body, base, field, material));
        self.sync_hulls(arena);
        Ok((body, collider))
    }

    /// Upload an edited heightfield (`rows` = the sample rows that changed).
    /// The collider's bounds follow the new height range; contacts are rebuilt.
    pub fn update_height_field(
        &mut self,
        arena: &mut HullArena,
        collider: u32,
        field: &engine_schema::heightfield::HeightField,
        rows: std::ops::Range<u32>,
    ) -> Result<(), engine_schema::heightfield::HeightFieldError> {
        let mut col = self.collider(collider);
        assert_eq!(
            col.shape,
            ShapeType::HeightField as u32,
            "collider {collider} is not a heightfield"
        );
        let base = engine_schema::convex::convex_params_base(col.params);
        arena.update_height_field(base, field, rows)?;
        col.params = engine_schema::heightfield::height_field_collider_params(base, field);
        self.set_colliders(collider, std::slice::from_ref(&col));
        self.sync_hulls(arena);
        self.mark_surface_moved(col.body);
        Ok(())
    }

    /// A static body's surface changed under its contacts (a heightfield edit,
    /// or terrain activation and bake on the GPU). Contact reuse
    /// (FLAG_REUSE_CONTACTS) keeps a pair's manifold until either body's
    /// generation passes the step it was made in, and a static body's never
    /// changes: mark it as moved this step, so no manifold made against the old
    /// surface is reused.
    pub(crate) fn mark_surface_moved(&mut self, body: u32) {
        let at = u64::from(body) * std::mem::size_of::<BodyState>() as u64
            + std::mem::offset_of!(BodyState, generation) as u64;
        self.queue
            .write_buffer(&self.bufs[0], at, bytemuck::bytes_of(&self.steps_done));
        if let Some(b) = self.host_bodies.get_mut(body as usize) {
            b.generation = self.steps_done;
        }
        self.wake_pending = true;
    }

    pub fn joint_count(&self) -> u32 {
        self.joint_count
    }

    /// Replay a scene built elsewhere (e.g. `MetalWorld::snapshot`).
    pub fn load_snapshot(&mut self, snap: &WorldSnapshot) {
        if let Some(p) = snap.params {
            self.set_params(p);
        }
        if !snap.materials.is_empty() {
            self.set_materials(&snap.materials[..snap.materials.len().min(64)]);
        }
        self.add_bodies(&snap.bodies);
        self.add_colliders(&snap.colliders);
        self.add_joints(&snap.joints);
    }

    fn joint_offset(id: u32) -> u64 {
        engine_exec::rigid_host::joint_offset(id)
    }

    /// Write a raw GPU joint, reusing a released slot when one is free.
    pub fn add_joint(&mut self, joint: Joint) -> u32 {
        let id = engine_exec::rigid_host::alloc_joint_slot(
            &mut self.joint_count,
            &mut self.free_joints,
            self.capacity.max_joints,
        );
        self.queue.write_buffer(
            &self.bufs[5],
            Self::joint_offset(id),
            bytemuck::bytes_of(&joint),
        );
        id
    }

    /// Batch upload (scene import); slots follow the current count.
    pub fn add_joints(&mut self, joints: &[Joint]) -> std::ops::Range<u32> {
        let start = self.joint_count;
        let count = joints.len() as u32;
        assert!(
            count <= self.capacity.max_joints.saturating_sub(start),
            "joint capacity exceeded"
        );
        if count > 0 {
            self.queue.write_buffer(
                &self.bufs[5],
                Self::joint_offset(start),
                bytemuck::cast_slice(joints),
            );
            self.joint_count += count;
        }
        start..self.joint_count
    }

    pub fn add_joint_desc(&mut self, desc: &JointDesc) -> u32 {
        let j = self.joint_from_desc(desc);
        self.add_joint(j)
    }

    pub fn download_joints(&self) -> Vec<Joint> {
        self.read_buffer_range(5, 0, self.joint_count as usize)
    }

    pub fn read_joint(&self, id: u32) -> Joint {
        self.read_buffer_range(5, Self::joint_offset(id), 1)[0]
    }

    /// Release a joint: the pair collides again and the slot is reused.
    pub fn remove_joint(&mut self, id: u32) {
        // Released = broken with both ends on body 0 (matches MetalWorld).
        let head = [0u32, 0, engine_schema::JOINT_FLAG_BROKEN];
        self.queue.write_buffer(
            &self.bufs[5],
            Self::joint_offset(id),
            bytemuck::cast_slice(&head),
        );
        self.free_joints.push(id);
    }

    /// Joints the GPU broke since the last call (one readback). Slots are released.
    pub fn drain_broken_joints(&mut self) -> Vec<u32> {
        let broken: Vec<u32> = self
            .download_joints()
            .iter()
            .enumerate()
            .filter(|(_, j)| j.is_broken() && j.body_a != j.body_b)
            .map(|(i, _)| i as u32)
            .collect();
        for &id in &broken {
            self.remove_joint(id);
        }
        broken
    }

    /// Re-express one side of a joint in its body's new solver frame (the
    /// body's centre of mass moved): that side's anchor and orientation, and
    /// for side B the rest orientation too. Solver state is untouched.
    pub fn set_joint_frame(&mut self, id: u32, side_b: bool, anchor: [f32; 3], rot: [f32; 4]) {
        let base = Self::joint_offset(id);
        let (a, r) = if side_b {
            (
                std::mem::offset_of!(Joint, anchor_b),
                std::mem::offset_of!(Joint, frame_b),
            )
        } else {
            (
                std::mem::offset_of!(Joint, anchor_a),
                std::mem::offset_of!(Joint, frame_a),
            )
        };
        self.queue.write_buffer(
            &self.bufs[5],
            base + a as u64,
            bytemuck::cast_slice(&anchor),
        );
        self.queue
            .write_buffer(&self.bufs[5], base + r as u64, bytemuck::cast_slice(&rot));
        if side_b {
            let rest = std::mem::offset_of!(Joint, rest_start) as u64;
            self.queue
                .write_buffer(&self.bufs[5], base + rest, bytemuck::cast_slice(&rot));
        }
    }

    /// Update a drive's targets in place without touching solver state.
    pub fn set_joint_drive(&mut self, id: u32, velocity: f32, target: f32) {
        let off = Self::joint_offset(id) + std::mem::offset_of!(Joint, drive_target) as u64;
        self.queue.write_buffer(
            &self.bufs[5],
            off,
            bytemuck::cast_slice(&[target, velocity]),
        );
    }

    /// Start a joint's linear rows (penalty slots 0..3) at stiffness `k`
    /// instead of the solver's `k_start`: the AVBD ramp continues from there.
    /// For a joint written this step, before it has been solved.
    pub fn set_joint_linear_penalty(&mut self, id: u32, k: f32) {
        let off = Self::joint_offset(id) + std::mem::offset_of!(Joint, penalty) as u64;
        self.queue
            .write_buffer(&self.bufs[5], off, bytemuck::cast_slice(&[k; 3]));
    }

    pub fn body_y(&self, id: u32) -> f32 {
        self.read_body(id).position[1]
    }

    pub fn read_body(&self, id: u32) -> BodyState {
        self.read_body_range(id, 1)[0]
    }

    /// Download one snapshot, avoiding a GPU synchronization per body in
    /// scale diagnostics and cross-backend comparisons.
    pub fn download_bodies(&self) -> Vec<BodyState> {
        self.read_body_range(0, self.body_count)
    }

    /// Every collider's GPU record (diagnostic read; waits for the GPU).
    pub fn download_colliders(&self) -> Vec<engine_schema::Collider> {
        self.read_buffer_range(2, 0, self.collider_count as usize)
    }

    fn read_body_range(&self, first: u32, count: u32) -> Vec<BodyState> {
        assert!(first <= self.body_count && count <= self.body_count - first);
        self.read_buffer_range(
            0,
            first as u64 * std::mem::size_of::<BodyState>() as u64,
            count as usize,
        )
    }

    /// Slow diagnostic readback: no two active endpoints may be solved in the
    /// same colour dispatch. Report the first offending body/manifold explicitly.
    pub fn validate_contact_coloring(&self) -> Result<(), String> {
        let bodies = self.download_bodies();
        let colors: Vec<u32> = self.read_buffer_range(12, 0, self.body_count as usize);
        let manifolds: Vec<Manifold> =
            self.read_buffer_range(25, 0, self.last_counters.manifold_count as usize);
        rigid_plan::validate_contact_coloring(
            &bodies,
            &colors,
            &manifolds,
            &self.host_cols,
            self.capacity.max_colors,
        )
    }

    /// Run the motion-lock passes each step (World turns them on while any
    /// body has locks).
    pub fn set_motion_locks(&mut self, enabled: bool) {
        self.motion_locks = enabled;
    }

    /// Run the `contact_events` pass each step (World turns it on while any
    /// shape reports contact events).
    pub fn set_contact_events(&mut self, enabled: bool) {
        self.contact_events = enabled;
    }

    /// Queue explosions for the next step (`explode` runs after the
    /// commands): `(centre, radius, falloff, impulse per area, mask bits)`.
    /// The step runs even if everything sleeps.
    pub fn write_explosions(
        &mut self,
        explosions: &[([f32; 3], f32, f32, f32, u32)],
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            explosions.len() as u32 <= engine_schema::EXPLODE_CAP,
            "{} explosions in one step exceed {}",
            explosions.len(),
            engine_schema::EXPLODE_CAP
        );
        let mut words = vec![explosions.len() as u32, 0, 0, 0];
        for (c, radius, falloff, per_area, mask) in explosions {
            words.extend([
                c[0].to_bits(),
                c[1].to_bits(),
                c[2].to_bits(),
                radius.to_bits(),
            ]);
            words.extend([falloff.to_bits(), per_area.to_bits(), *mask, 0]);
        }
        let offset = u64::from(engine_schema::EXPLODE_BASE) * 4;
        self.queue
            .write_buffer(&self.bufs[21], offset, bytemuck::cast_slice(&words));
        self.explosion_count = explosions.len() as u32;
        self.wake_pending = true;
        Ok(())
    }

    /// Queue overlap queries (boxes, with their filter) for
    /// [`Self::encode_overlap_queries`]: `(min, max, category bits, mask bits)`.
    pub fn write_overlap_queries(
        &mut self,
        queries: &[([f32; 3], [f32; 3], u32, u32)],
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            queries.len() as u32 <= engine_schema::QUERY_CAP,
            "{} overlap queries in one step exceed {}",
            queries.len(),
            engine_schema::QUERY_CAP
        );
        let mut words = vec![queries.len() as u32, 0, 0, 0];
        for (mn, mx, categories, mask) in queries {
            words.extend([
                mn[0].to_bits(),
                mn[1].to_bits(),
                mn[2].to_bits(),
                *categories,
            ]);
            words.extend([mx[0].to_bits(), mx[1].to_bits(), mx[2].to_bits(), *mask]);
        }
        let offset = u64::from(engine_schema::QUERY_BASE) * 4;
        self.queue
            .write_buffer(&self.bufs[21], offset, bytemuck::cast_slice(&words));
        self.wake_pending = true;
        Ok(())
    }

    /// After a step: refresh the bounds to its final poses and run the queued
    /// overlap queries (reads physics state only).
    pub fn encode_overlap_queries(&self, enc: &mut wgpu::CommandEncoder) {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("overlap queries"),
            timestamp_writes: None,
        });
        let n = u64::from(self.collider_count.max(1));
        self.disp(&mut pass, "build_aabbs", n, None);
        self.disp(&mut pass, "overlap_query", n, None);
    }

    /// The overlap results region: `[query count, result count, 0, 0]`, the
    /// queries, then the results. Buffer, byte offset, size.
    pub fn overlap_result_range(&self) -> (&wgpu::Buffer, u64, u64) {
        let words = engine_schema::EXPLODE_BASE - engine_schema::QUERY_BASE;
        (
            &self.bufs[21],
            u64::from(engine_schema::QUERY_BASE) * 4,
            u64::from(words) * 4,
        )
    }

    /// Zero the contact-event count before a step (records are appended).
    pub fn clear_contact_events(&self) {
        let offset = u64::from(engine_schema::CONTACT_EVENT_BASE) * 4;
        self.queue
            .write_buffer(&self.bufs[21], offset, bytemuck::cast_slice(&[0u32; 4]));
    }

    /// The contact-event region (header and records): buffer, byte offset, size.
    pub fn contact_event_range(&self) -> (&wgpu::Buffer, u64, u64) {
        let words = 4 + engine_schema::CONTACT_EVENT_WORDS * engine_schema::CONTACT_EVENT_CAP;
        (
            &self.bufs[21],
            u64::from(engine_schema::CONTACT_EVENT_BASE) * 4,
            u64::from(words) * 4,
        )
    }

    /// Diagnostic: run this step's graph only up to the end of the broadphase
    /// (bounds, grid, fast list) and return its candidate pairs (lower collider
    /// first). The step is not taken. The CSR build reuses the candidate buffer
    /// later in a step, so this is the only point where the pairs are readable.
    pub fn debug_broadphase_pairs(&mut self) -> Vec<(u32, u32)> {
        self.refresh_cell();
        self.ensure_rest_tables().expect("the awake broadphase's tables fit the device");
        self.write_host_uniforms_ex(false);
        let cmds = rigid_plan::encode_step(&self.step_modes(), &self.step_inputs(), false, false);
        let cut = cmds
            .iter()
            .position(|c| matches!(c, rigid_plan::Cmd::Phase { name: "broadphase" }))
            .expect("broadphase phase marker");
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("broadphase-only"),
            });
        self.encode_dispatches(&mut enc, &cmds[..cut]);
        self.queue.submit([enc.finish()]);
        let c = self.read_counters();
        let n = c.candidate_count.min(self.capacity.max_candidates) as usize;
        let words: Vec<u32> = self.read_buffer_range(10, 0, n * 4);
        (0..n)
            .map(|k| {
                (
                    words[4 * k].min(words[4 * k + 1]),
                    words[4 * k].max(words[4 * k + 1]),
                )
            })
            .collect()
    }

    /// Diagnostic: this step's plan up to (not including) its phase marker `phase`, on
    /// the GPU state as it is (no step is counted; commands are not flushed). For
    /// comparing passes on the same state (restore a `save_state` between runs).
    pub fn debug_step_until(&mut self, phase: &str) {
        self.refresh_cell();
        self.ensure_rest_tables().expect("the awake broadphase's tables fit the device");
        self.write_host_uniforms_ex(false);
        let cmds = rigid_plan::encode_step(&self.step_modes(), &self.step_inputs(), false, false);
        let cut = cmds
            .iter()
            .position(|c| matches!(c, rigid_plan::Cmd::Phase { name } if *name == phase))
            .expect("phase marker");
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("step-until"),
            });
        self.encode_dispatches(&mut enc, &cmds[..cut]);
        self.queue.submit([enc.finish()]);
    }

    /// Prediction and velocity extraction over the awake list or every body slot
    /// (`EngineFeatures::awake_body_passes`).
    pub fn set_awake_body_passes(&mut self, on: bool) {
        self.awake_body_passes = on;
    }

    /// Whether this device built the solve loop (it may bind more storage buffers than
    /// the device allows a stage).
    fn solve_loop_built(&self) -> bool {
        let k = if self.compact_contacts {
            "solve_primal_sparse_loop_compact"
        } else {
            "solve_primal_sparse_loop"
        };
        self.pipes.contains_key(k)
    }

    /// The solver iterations in one workgroup while few are awake, or a dispatch per
    /// colour and dual (`EngineFeatures::solve_loop`).
    pub fn set_solve_loop(&mut self, on: bool) {
        self.solve_loop = on;
    }

    /// The primal's headroom colours in one tail dispatch, or one dispatch each
    /// (`EngineFeatures::primal_tail`).
    pub fn set_primal_tail(&mut self, on: bool) {
        self.primal_tail = on;
    }

    /// `ccd_wake` / `ccd_unhold` by collider or by body (`EngineFeatures::ccd_by_collider`).
    pub fn set_ccd_by_collider(&mut self, on: bool) {
        self.ccd_by_collider = on;
    }

    /// Diagnostic read of `count` words of a binding from word `first` (waits
    /// for the GPU). For tests and probes; never on a host's hot path.
    pub fn read_words(&self, binding: usize, first: u64, count: usize) -> Vec<u32> {
        self.read_buffer_range(binding, first * 4, count)
    }

    pub(crate) fn pose_output_enabled(&self) -> bool {
        self.pose_output
    }

    /// Run the next step even if nothing is awake and nothing was written (a host
    /// pass that has to see every step, such as a sustained load integrating damage).
    pub fn request_step(&mut self) {
        self.wake_pending = true;
    }

    /// Whether the last `step*` call ran the GPU step (false: it was skipped
    /// because nothing was awake and nothing was written).
    pub fn last_step_ran(&self) -> bool {
        self.last_step_ran
    }

    pub(crate) fn buffer(&self, binding: usize) -> &wgpu::Buffer {
        &self.bufs[binding]
    }

    pub(crate) fn read_binding<T: bytemuck::Pod>(
        &self,
        binding: usize,
        offset: u64,
        count: usize,
    ) -> Vec<T> {
        self.read_buffer_range(binding, offset, count)
    }

    pub(crate) fn write_binding<T: bytemuck::Pod>(&self, binding: usize, offset: u64, data: &[T]) {
        self.queue
            .write_buffer(&self.bufs[binding], offset, bytemuck::cast_slice(data));
    }

    fn read_buffer_range<T: bytemuck::Pod>(
        &self,
        binding: usize,
        offset: u64,
        count: usize,
    ) -> Vec<T> {
        if count == 0 {
            return Vec::new();
        }
        let size = count as u64 * std::mem::size_of::<T>() as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("body-read"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_buffer_to_buffer(&self.bufs[binding], offset, &staging, 0, size);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        engine_gpu_wait::recv(&rx).unwrap();
        let data = slice.get_mapped_range().expect("mapped range");
        let bodies = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        bodies
    }

    /// The largest reach (m) the look-ahead contacts (`FLAG_SPEC_VELOCITY`) give one
    /// collider; 0 keeps the kernels' default (0.5 m). A fast body's contacts are found
    /// within its step's motion up to this, so it needs no substeps to meet what it hits.
    pub fn set_spec_reach_max(&mut self, reach: f32) {
        self.spec_reach_max = reach;
    }

    /// Measurement control: `false` never schedules the fast broadphase list or
    /// the oversize ownership, so long sweeps use the 27-cell stencil as before
    /// the CCD audit (they then miss pairs; see tests/broadphase_oracle.rs).
    pub fn set_fast_list(&mut self, on: bool) {
        self.fast_list_off = !on;
    }

    /// Test control: `false` dispatches every FAST_CAP `broadphase_fast` workgroup
    /// instead of sizing the dispatch from the fast list (the same pairs).
    pub fn set_fast_indirect(&mut self, on: bool) {
        self.fast_direct = !on;
    }

    /// A host write: the next awake-indexed step rebuilds the resting table and bounds
    /// every collider. `RUBBLE_REST_DEBUG=1` names the caller.
    #[track_caller]
    pub(crate) fn mark_rest_stale(&mut self) {
        if !self.rest_stale && std::env::var("RUBBLE_REST_DEBUG").is_ok() {
            eprintln!("rest table stale: {}", std::panic::Location::caller());
        }
        self.rest_stale = true;
        self.colliderless.set(None);
        self.uniform_cell = None;
    }

    /// The uniform grid's awake-indexed pass while at most [`UNIFORM_REST_ENTER`] of the
    /// bodies were awake last step, until more than [`UNIFORM_REST_LEAVE`] are (both
    /// passes give the same pairs; the choice is cost only).
    fn uniform_rest_wanted(&self) -> bool {
        if self.uniform_rest_always {
            return true;
        }
        let awake = f64::from(self.last_counters.awake_count);
        let bodies = f64::from(self.body_count.max(1));
        let on = if self.uniform_rest_now.get() {
            awake <= UNIFORM_REST_LEAVE * bodies
        } else {
            awake <= UNIFORM_REST_ENTER * bodies
        };
        self.uniform_rest_now.set(on);
        on
    }

    /// Whether some dynamic body of the host's mirror has no collider (cached until a
    /// write or mirror update).
    fn has_colliderless_dynamic(&self) -> bool {
        if let Some(v) = self.colliderless.get() {
            return v;
        }
        let mut has = vec![false; self.host_bodies.len()];
        for c in &self.host_cols[..(self.collider_count as usize).min(self.host_cols.len())] {
            if let Some(h) = has.get_mut(c.body as usize) {
                *h = true;
            }
        }
        let n = (self.body_count as usize).min(self.host_bodies.len());
        let v = self.host_bodies[..n]
            .iter()
            .zip(&has)
            .any(|(b, &h)| !h && b.is_dynamic());
        self.colliderless.set(Some(v));
        v
    }

    /// The awake-indexed broadphase on or off (`EngineFeatures::awake_broadphase`):
    /// both give the same candidate pairs (tests/awake_broadphase.rs). A step taken
    /// with it off leaves the resting table stale, so the next one with it on
    /// rebuilds the table.
    /// A GPU fracture re-frames this world's bodies and re-points its colliders between
    /// steps with no host write (stress-gpu's threshold fracture): the awake-indexed
    /// broadphase then bounds every collider and rebuilds its resting table on the steps
    /// that see a re-framed body at rest (`StepModes::gpu_reframes`).
    pub fn set_gpu_reframes(&mut self, on: bool) {
        self.gpu_reframes = on;
    }

    pub fn set_awake_broadphase(&mut self, on: bool) {
        self.awake_broadphase = on;
    }

    /// Test control: the uniform grid's awake-indexed pass at any awake fraction (it is
    /// otherwise taken only while few bodies are awake).
    pub fn set_uniform_rest_always(&mut self, on: bool) {
        self.uniform_rest_always = on;
    }

    /// Incremental resting-table inserts on or off (`EngineFeatures::rest_incremental`).
    pub fn set_rest_incremental(&mut self, on: bool) {
        self.rest_incremental = on;
    }

    /// Bytes of the simulation's GPU buffers (bindings, poses, terrain and guidance
    /// placeholders): the total and the largest with its binding.
    pub fn buffer_bytes(&self) -> (u64, u64, usize) {
        let mut total = 0;
        let (mut largest, mut at) = (0, 0);
        for (i, b) in self.bufs.iter().enumerate() {
            total += b.size();
            if b.size() > largest {
                largest = b.size();
                at = i;
            }
        }
        (total, largest, at)
    }

    /// The persistent resting table (world_step.slang restBase: statics and sleepers,
    /// each at its cell) and the moving-collider list as the last step left them, for
    /// walkers outside the step (the explicit vehicles' proxy query,
    /// `engine-world/src/explicit_vehicles.rs`). `None` when that step did not keep the
    /// table (the full pass, reused manifolds, a fracture world) or a host write since
    /// made it stale: then a walker must look at every collider.
    pub fn rest_view(&self) -> Option<RestView> {
        if self.rest_stale || !self.pose_output_enabled() {
            return None;
        }
        let (base, hash) = self.debug_rest_layout();
        let base = u32::try_from(base).ok()?;
        Some(RestView {
            rest_base: base,
            hash_size: hash,
            aabb_base: self.capacity.max_bodies,
            levels: self.grid_levels,
            cell: self.params.grid_cell_size,
            uniform: self.grid_levels == 0,
            colliders: self.collider_count,
        })
    }

    /// Binding 14 (constraint ids: the resting table, the moving-collider list) and
    /// binding 9 (collider bounds at [`RestView::aabb_base`]), for [`Self::rest_view`]'s
    /// walkers.
    pub fn rest_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.bufs[14], &self.bufs[9])
    }

    /// Whether the next step runs the awake-indexed broadphase (its gates on the
    /// grid, kinematics, characters and soft bodies all met). For tests.
    pub fn awake_broadphase_planned(&self) -> bool {
        rigid_plan::awake_broadphase(&self.step_modes(), &self.step_inputs())
    }

    /// The awake-indexed broadphase's tables (rigid_plan::rest_table_words) in binding 14
    /// before a step that takes that broadphase: binding 14 is created without them and
    /// grows the first time a step needs them, for the colliders present (rounded up to a
    /// power of two, at most the capacity), so a world whose steps never take it (a
    /// fracture world, a uniform grid that never falls below its awake fraction) spends
    /// nothing on them. Nothing in binding 14 outlives a step but those tables (the
    /// constraint ids, CSR index, warm hash, grid heads and awake bitmap are rebuilt every
    /// step), so the new buffer starts empty and the tables are rebuilt. A size past the
    /// device's limits fails the step.
    fn ensure_rest_tables(&mut self) -> anyhow::Result<()> {
        if !rigid_plan::awake_broadphase(&self.step_modes(), &self.step_inputs()) {
            return Ok(());
        }
        let c = &self.capacity;
        let cols = self
            .collider_count
            .max(1)
            .next_power_of_two()
            .min(c.max_colliders)
            .max(self.collider_count);
        let base = u64::from(rigid_plan::constraint_id_words(c))
            + u64::from(c.max_bodies)
            + 1
            + rigid_plan::awake_bits_words(c);
        let bytes = 4 * (base + rigid_plan::rest_table_words(c, cols, self.grid_split, self.grid_fixed));
        if self.bufs[14].size() >= bytes {
            return Ok(());
        }
        check_limits(&self.device.limits(), 14, bytes)?;
        let usage = self.bufs[14].usage();
        // Freed before the new one is created (nothing is copied; work already submitted
        // still completes), so the two never count together.
        self.bufs[14].destroy();
        self.bufs[14] = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("b14"),
            size: bytes,
            usage,
            mapped_at_creation: false,
        });
        self.rebind_buffer(14);
        self.rest_stale = true;
        Ok(())
    }

    /// Diagnostic: a copy of one binding (for [`WgpuSim::debug_restore_binding`]), so
    /// that two [`WgpuSim::debug_broadphase_pairs`] runs start from the same scratch
    /// (the sleep archive lists touched sleepers per step there).
    #[doc(hidden)]
    pub fn debug_copy_binding(&self, binding: usize) -> wgpu::Buffer {
        let src = &self.bufs[binding];
        let copy = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("debug-copy"),
            size: src.size(),
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_buffer_to_buffer(src, 0, &copy, 0, src.size());
        self.queue.submit([enc.finish()]);
        copy
    }

    /// Diagnostic: write back a [`WgpuSim::debug_copy_binding`] copy.
    #[doc(hidden)]
    pub fn debug_restore_binding(&self, binding: usize, copy: &wgpu::Buffer) {
        let dst = &self.bufs[binding];
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_buffer_to_buffer(copy, 0, dst, 0, copy.size().min(dst.size()));
        self.queue.submit([enc.finish()]);
    }

    /// Diagnostic: binding 14's word of the resting table's header (world_step.slang
    /// restBase, untagged warm hash) and the grid's heads per table (gridHashSize).
    #[doc(hidden)]
    pub fn debug_rest_layout(&self) -> (u64, u32) {
        let base = u64::from(rigid_plan::constraint_id_words(&self.capacity))
            + u64::from(self.capacity.max_bodies)
            + 1
            + rigid_plan::awake_bits_words(&self.capacity);
        (base, self.grid_hash_words())
    }

    /// The awake-indexed broadphase on the uniform split grid too
    /// (`EngineFeatures::awake_uniform`), or on hierarchical grids only.
    pub fn set_awake_uniform(&mut self, on: bool) {
        self.awake_uniform = on;
    }

    /// Force the hierarchical grid on or off (`None`: convex scenes use it), as
    /// `ENGINE_GRID_LEVELS=on|off` does.
    pub fn set_grid_levels(&mut self, mode: Option<bool>) {
        self.grid_levels_mode = mode;
        self.grid_cache = None;
        self.uniform_cell = None;
        self.uniform_cell = None;
    }

    /// Size the broadphase grid for a moving collider of radius `radius` (m) even while
    /// none moves on the host's mirror: colliders a GPU kernel can put on a dynamic body
    /// with no host write (a fracture's split, stress-gpu `fr_reparent`). Without it the
    /// grid's levels follow the mirror's moving colliders only, and a larger piece freed
    /// on the GPU lands in the oversized-static list, which never queries the statics.
    /// Only grows (several fracture hosts reserve their own).
    pub fn reserve_movable_radius(&mut self, radius: f32) {
        if radius > self.movable_radius {
            self.movable_radius = radius;
            self.grid_cache = None;
        self.uniform_cell = None;
            self.uniform_cell = None;
        }
    }

    pub fn step(&mut self) -> Result<StepCounters, ExecError> {
        self.step_inner(false)
    }

    /// Encode and submit one step without waiting for it (pipelined hosts and
    /// benchmarks). Previous-step counts reach the next step through GPU copies,
    /// as in the browser host; `drain` waits and refreshes the counters.
    /// Planning hints for a host that never reads the counters back (pipelined steps): the
    /// previous step's contacts (sizes the warm-start hash; the count itself is forwarded on
    /// the GPU) and its colours (how many get their own dispatch; the rest run in the
    /// sparse tail, which solves them the same way). Leaves the asleep skip's bookkeeping
    /// alone: a hint never skips a step.
    pub fn set_plan_hints(&mut self, contacts: u32, colors: u32) {
        self.last_counters.contact_count = contacts;
        self.last_counters.color_count = colors;
    }

    /// Steps run so far (`HOST_S(17)`: a moved body's generation is the step it moved in).
    pub fn steps_done(&self) -> u32 {
        self.steps_done
    }

    pub fn step_submit(&mut self) -> Result<(), ExecError> {
        self.step_core(false, false).map(|_| ())
    }

    /// Wait for every submitted step and refresh the counters (overflow check).
    pub fn drain(&mut self) -> Result<StepCounters, ExecError> {
        let counters = self.read_counters();
        self.drained(counters)
    }

    /// `drain` with the counters (`counters_buffer`) read by the host along with other
    /// reads, after every submitted step finished: one round trip for the host's frame.
    pub fn drained(&mut self, counters: StepCounters) -> Result<StepCounters, ExecError> {
        self.last_counters = counters;
        self.counted_steps = self.steps_done;
        // Wheel queries walk this step's broadphase grid, so vehicle worlds
        // never reuse a whole step's manifolds.
        self.manifolds_valid =
            counters.overflow_flags == 0 && self.vehicle_count() == 0 && self.characters.is_empty();
        if counters.overflow_flags != 0 {
            return Err(ExecError::Overflow(counters.overflow_flags));
        }
        Ok(counters)
    }

    /// three-avbd `reuseManifolds`: skip bounds, broadphase and narrowphase and
    /// carry every previous manifold forward (persistence re-evaluates C0). Falls
    /// back to a full step when the scene changed since the last step.
    pub fn step_reuse_manifolds(&mut self) -> Result<StepCounters, ExecError> {
        // CCD scenes re-run collision every step: a reused step would keep last
        // step's time-of-impact contacts and skip ccd_register (stale TOI slots).
        let reuse = self.manifolds_valid && !self.has_ccd;
        self.step_inner(reuse)
    }

    fn step_inner(&mut self, reuse_manifolds: bool) -> Result<StepCounters, ExecError> {
        self.step_core(reuse_manifolds, true)
    }

    fn step_core(&mut self, reuse_manifolds: bool, read: bool) -> Result<StepCounters, ExecError> {
        self.build_all_bounds_if_dirty();
        let wall = web_time::Instant::now();
        // Skip only when the counters describe the latest step: pipelined steps
        // leave them stale until `drain`.
        let vehicles_dirty = self.vehicles.as_ref().is_some_and(|v| v.dirty);
        if self.steps_done > 0
            && self.counted_steps == self.steps_done
            && self.last_counters.awake_count == 0
            && self.command_count == 0
            && self.body_count > 0
            && !self.wake_pending
            && !vehicles_dirty
            && !self.has_kinematic
            && self.projectile_count == 0
        {
            self.steps_done += 1;
            self.counted_steps = self.steps_done;
            self.last_timings.total_gpu = 0.0;
            self.last_step_ran = false;
            self.timed_segments.clear();
            self.pre_segments.clear();
            return Ok(self.last_counters);
        }
        let host_t = std::env::var("RUBBLE_HOST_TIMING")
            .is_ok()
            .then(web_time::Instant::now);
        self.refresh_cell();
        self.ensure_rest_tables().map_err(|e| ExecError::Capacity(e.to_string()))?;
        let t_cell = host_t.map(|t| t.elapsed().as_secs_f64() * 1e3);
        self.last_step_ran = true;
        self.flush_commands();
        self.upload_impulses();
        self.write_host_uniforms_ex(!read);
        self.write_guide_params();
        if let (Some(t), Some(c)) = (host_t, t_cell) {
            eprintln!(
                "rubble host: grid cell {c:.2} ms, uniforms {:.2} ms",
                t.elapsed().as_secs_f64() * 1e3 - c
            );
        }
        self.wake_pending = false;
        self.last_contact_offset = if self.contacts_parity == 0 {
            0
        } else {
            self.capacity.max_contacts
        };
        let prof = std::env::var("RUBBLE_STEP_PROFILE")
            .is_ok()
            .then(web_time::Instant::now);
        let modes = self.step_modes();
        let inputs = self.step_inputs();
        let cmds = rigid_plan::encode_step(&modes, &inputs, reuse_manifolds, !read);
        // A step that kept the resting table leaves it valid for the next.
        self.rest_stale = reuse_manifolds || !rigid_plan::awake_broadphase(&modes, &inputs);
        if let Some(t) = prof {
            eprintln!(
                "rubble step profile: inputs+plan {:.3} ms since start {:.3}",
                t.elapsed().as_secs_f64() * 1e3,
                wall.elapsed().as_secs_f64() * 1e3
            );
        }
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("step"),
            });
        for c in &cmds {
            if let rigid_plan::Cmd::Copy {
                src,
                src_offset,
                dst,
                dst_offset,
                size,
            } = *c
            {
                let from = if src == rigid_plan::COUNTER_UPLOAD {
                    &self.counter_upload
                } else {
                    &self.bufs[src as usize]
                };
                enc.copy_buffer_to_buffer(
                    from,
                    u64::from(src_offset),
                    &self.bufs[dst as usize],
                    u64::from(dst_offset),
                    u64::from(size),
                );
            }
        }
        // `RUBBLE_GPU_TIMING=1` (diagnostic): a timestamped pass per phase of the plan,
        // each phase's GPU time printed after the step (waits for it).
        let timing = std::env::var("RUBBLE_GPU_TIMING").is_ok_and(|v| v == "1")
            && self
                .device
                .features()
                .contains(wgpu::Features::TIMESTAMP_QUERY);
        if timing {
            // A phase marker follows its commands: segment k is the k-th phase.
            let mut names: Vec<&str> = Vec::new();
            for c in &cmds {
                if let rigid_plan::Cmd::Phase { name } = *c {
                    names.push(name);
                }
            }
            names.push("tail");
            let queries = self.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("step phases"),
                ty: wgpu::QueryType::Timestamp,
                count: 2 * names.len() as u32,
            });
            let mut segment = 0u32;
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("step"),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: &queries,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
            });
            for c in &cmds {
                match *c {
                    rigid_plan::Cmd::Copy { .. } => {}
                    rigid_plan::Cmd::Phase { .. } => {
                        drop(pass);
                        segment += 1;
                        pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("step"),
                            timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                                query_set: &queries,
                                beginning_of_pass_write_index: Some(2 * segment),
                                end_of_pass_write_index: Some(2 * segment + 1),
                            }),
                        });
                    }
                    rigid_plan::Cmd::Dispatch {
                        kernel,
                        threads,
                        pass: p,
                    } => self.disp(&mut pass, kernel, threads, Some(p)),
                    rigid_plan::Cmd::Indirect {
                        kernel,
                        slot,
                        pass: p,
                    } => {
                        if kernel.starts_with("solve_primal_color") {
                            self.disp_indirect(&mut pass, slot);
                        } else {
                            self.disp_work(&mut pass, kernel, slot, Some(p));
                        }
                    }
                }
            }
            drop(pass);
            let resolve = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("step phases"),
                size: 16 * names.len() as u64,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("step phases read"),
                size: 16 * names.len() as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            enc.resolve_query_set(&queries, 0..2 * names.len() as u32, &resolve, 0);
            enc.copy_buffer_to_buffer(&resolve, 0, &staging, 0, 16 * names.len() as u64);
            self.queue.submit([enc.finish()]);
            let slice = staging.slice(..);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let t: Vec<u64> =
                bytemuck::cast_slice(&slice.get_mapped_range().expect("mapped")).to_vec();
            let period = self.queue.get_timestamp_period() as f64 * 1e-6;
            let parts: Vec<String> = names
                .iter()
                .enumerate()
                .map(|(i, n)| {
                    format!(
                        "{n} {:.2}",
                        t[2 * i + 1].saturating_sub(t[2 * i]) as f64 * period
                    )
                })
                .collect();
            let begin = t
                .iter()
                .step_by(2)
                .copied()
                .filter(|&x| x > 0)
                .min()
                .unwrap_or(0);
            let end = t.iter().skip(1).step_by(2).copied().max().unwrap_or(0);
            let span = end.saturating_sub(begin) as f64 * period;
            eprintln!("rubble step GPU ms: span {span:.2}, {}", parts.join(", "));
            return self.finish_step(read, wall);
        }
        self.encode_dispatches(&mut enc, &cmds);
        let t_enc = host_t.map(|t| t.elapsed().as_secs_f64() * 1e3);
        self.queue.submit([enc.finish()]);
        if let (Some(t), Some(e)) = (host_t, t_enc) {
            let submitted = t.elapsed().as_secs_f64() * 1e3;
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            eprintln!("rubble host: encoded {e:.2} ms, submitted {submitted:.2} ms, done {:.2} ms ({} commands)", t.elapsed().as_secs_f64() * 1e3, cmds.len());
        }
        self.finish_step(read, wall)
    }

    /// Keep resting contacts through sleep (`world_step.slang` archiveMeta): a pair
    /// that falls asleep keeps its contact rows, and when it forms again its body
    /// restarts them warm, with the impulses and stiffness it fell asleep with, instead
    /// of from rest. Turns the resting-pair carry off (the archive replaces it).
    /// Room for `rows` archived rows (in blocks of 8 a body; an archive
    /// that would hold more fails the step, `OVERFLOW_SLEEP_ARCHIVE`). Canonical or
    /// persistent contacts (not compact ones; persistent ones need the touch query,
    /// `EngineFeatures::archive_touch_query`). The contact and scratch buffers grow
    /// (their contents kept): hosts holding them bind them again.
    pub fn enable_sleep_archive(&mut self, rows: u32) -> anyhow::Result<()> {
        if self.sleep_archive_blocks > 0 {
            return Ok(());
        }
        anyhow::ensure!(
            !self.compact_contacts || self.persistent_contacts,
            "the sleep archive keeps canonical or persistent contact rows (not ContactStorage::Compact)"
        );
        anyhow::ensure!(
            !self.persistent_contacts || self.archive_touch_query,
            "the sleep archive's persistent rows need its touch query (EngineFeatures::archive_touch_query)"
        );
        // world_step.slang ARCHIVE_ROWS: a sleeping body's rows, in blocks of 8.
        const ROWS: u32 = 8;
        let max_c = self.capacity.max_contacts;
        let blocks = (rows / ROWS).max(1);
        let mb = self.capacity.max_bodies;
        // Canonical rows (128 B, binding 4), or persistent ones: 32 B of pair data
        // (binding 4) and a 64 B solver point (binding 27) a row.
        let rows = 2 * u64::from(max_c) + u64::from(blocks * ROWS);
        let mut grow = Vec::new();
        // Cold wakes with the touch query read no archived rows (rigid_plan::archive_rows):
        // the contact buffers keep their size (growing them doubled the largest buffers
        // while the old ones waited for collection: gables506k 2.4 -> 3.6 GB).
        if self.sleep_archive_keeps_rows() {
            grow.push((
                4usize,
                rows * if self.persistent_contacts {
                    32
                } else {
                    std::mem::size_of::<engine_schema::Contact>() as u64
                },
            ));
            if self.persistent_contacts {
                grow.push((27, rows * 64));
            }
        }
        let meta = engine_schema::SCRATCH_WORDS;
        // ... [touched list] x maxBodies [spread step] x maxBodies (archiveMeta). An archive
        // that keeps no rows (cold wakes with the touch query: its rows, blocks and per-body
        // row records are never read) holds only the touch query's three per-body words
        // (archiveCompact).
        let compact = !self.sleep_archive_keeps_rows();
        let record_words = if compact { 3 * mb } else { 7 * mb + 2 * blocks };
        let scratch_words = u64::from(meta) + 4 + u64::from(record_words);
        let limits = self.device.limits();
        grow.push((21, 4 * scratch_words));
        for &(binding, bytes) in &grow {
            check_limits(&limits, binding, bytes)?;
        }
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sleep archive"),
            });
        let mut replaced = Vec::new();
        for &(binding, bytes) in &grow {
            let old = &self.bufs[binding];
            let new = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("b{binding}")),
                size: bytes,
                usage: old.usage(),
                mapped_at_creation: false,
            });
            enc.copy_buffer_to_buffer(old, 0, &new, 0, old.size().min(bytes));
            replaced.push(std::mem::replace(&mut self.bufs[binding], new));
        }
        self.queue.submit([enc.finish()]);
        // Free the old buffers now (the copy above still completes), not whenever the
        // browser collects them.
        for b in replaced {
            b.destroy();
        }
        // The records: no rows, no blocks, not just asleep; every block free (compact:
        // nothing touched, nothing listed, nothing spread).
        let mut words = vec![0u32; (4 + record_words) as usize];
        if !compact {
            words[0] = blocks;
            words[1] = blocks;
            let (head, stack) = ((4 + mb) as usize, (4 + 5 * mb + blocks) as usize);
            words[head..head + mb as usize].fill(u32::MAX);
            for k in 0..blocks {
                words[stack + k as usize] = k;
            }
        }
        self.queue.write_buffer(
            &self.bufs[21],
            u64::from(meta) * 4,
            bytemuck::cast_slice(&words),
        );
        for &(binding, _) in &grow {
            self.rebind_buffer(binding as u32);
        }
        self.sleep_archive_blocks = blocks;
        self.sleep_archive_compact = compact;
        // The archive keeps resting rows through sleep, so the resting-pair carry
        // (8ep, which re-emits every resting pair each step to keep its warm start)
        // is off: a sleeping pair then costs nothing per step. city_scale drive
        // (1,024 houses, all asleep): 422k contacts solved per step -> 0.
        // `EngineFeatures::carry_with_archive` keeps it (the behaviour before, for A/B runs).
        if !self.carry_with_archive {
            self.carry_rest = false;
        }
        Ok(())
    }

    /// Whether the sleep archive would keep rows: not when woken pairs start cold and the
    /// touch query forms their pairs (`EngineFeatures::archive_cold`, `archive_touch_query`).
    pub fn sleep_archive_keeps_rows(&self) -> bool {
        !(self.archive_cold && self.archive_touch_query)
    }

    /// The sleep archive's blocks in use and in all (diagnostic read; waits for the GPU).
    pub fn sleep_archive_use(&self) -> (u32, u32) {
        // A compact archive has no blocks.
        if self.sleep_archive_blocks == 0 || self.sleep_archive_compact {
            return (0, 0);
        }
        let free =
            self.read_buffer_range::<u32>(21, u64::from(engine_schema::SCRATCH_WORDS) * 4, 1)[0];
        (
            self.sleep_archive_blocks.saturating_sub(free),
            self.sleep_archive_blocks,
        )
    }

    /// The sleepers the last step listed for the sleep archive (`archiveMark`: touched by
    /// a moving body, or hit since its broadphase); diagnostic read, waits for the GPU.
    pub fn sleep_archive_touched(&self) -> Vec<u32> {
        if self.sleep_archive_blocks == 0 || self.steps_done == 0 {
            return Vec::new();
        }
        let meta = u64::from(engine_schema::SCRATCH_WORDS);
        let step = self.steps_done - 1;
        let n = self.read_buffer_range::<u32>(21, (meta + 2 + u64::from(step & 1)) * 4, 1)[0]
            .min(self.capacity.max_bodies);
        if n == 0 {
            return Vec::new();
        }
        let mb = u64::from(self.capacity.max_bodies);
        let list = if self.sleep_archive_compact {
            meta + 4 + mb
        } else {
            meta + 4 + 5 * mb + 2 * u64::from(self.sleep_archive_blocks)
        };
        self.read_buffer_range::<u32>(21, list * 4, n as usize)
    }

    /// `body`'s archived resting rows (`world_step.slang` archiveRowOf; diagnostic read,
    /// waits for the GPU).
    pub fn sleep_archive_rows(&self, body: u32) -> Vec<engine_schema::Contact> {
        if self.sleep_archive_blocks == 0 || self.persistent_contacts || self.sleep_archive_compact {
            return Vec::new();
        }
        let meta = u64::from(engine_schema::SCRATCH_WORDS);
        let mb = u64::from(self.capacity.max_bodies);
        let word = |at: u64| self.read_buffer_range::<u32>(21, at * 4, 1)[0];
        let n = word(meta + 4 + u64::from(body));
        let mut k = word(meta + 4 + mb + u64::from(body));
        let row = std::mem::size_of::<engine_schema::Contact>() as u64;
        let mut out = Vec::new();
        for slot in 0..n.min(4096) {
            if k == u32::MAX {
                break;
            }
            if slot > 0 && slot % 8 == 0 {
                k = word(meta + 4 + 5 * mb + u64::from(k));
            }
            let at = 2 * u64::from(self.capacity.max_contacts) + u64::from(k) * 8 + u64::from(slot % 8);
            out.extend(self.read_buffer_range::<engine_schema::Contact>(4, at * row, 1));
        }
        out
    }

    /// Mark every phase of the steps encoded from now on (`None`: stop): diagnostic GPU
    /// timing a host reads with its own marks around the step.
    pub fn set_marks(&mut self, marks: Option<std::sync::Arc<crate::gpu_marks::GpuMarks>>) {
        self.marks = marks;
    }

    /// The marks [`Self::set_marks`] set (hosts' own passes mark into the same timeline).
    /// Name the step's GPU work after the plan (`gpu_labels`): passes `step:<phase>` and a
    /// debug group `phase/kernel` around every dispatch. The same work either way.
    pub fn set_debug_labels(&mut self, on: bool) {
        self.debug_labels = on;
    }

    pub fn debug_labels(&self) -> bool {
        self.debug_labels
    }

    pub fn marks(&self) -> Option<&std::sync::Arc<crate::gpu_marks::GpuMarks>> {
        self.marks.as_ref()
    }

    /// The plan's dispatches in one compute pass of `enc` (its copies are encoded before).
    fn encode_dispatches(&mut self, enc: &mut wgpu::CommandEncoder, cmds: &[rigid_plan::Cmd]) {
        self.encode_dispatches_hooked(enc, cmds, None);
    }

    /// [`Self::encode_dispatches`], with `hook` encoded into `enc` where the plan marks
    /// the end of phase `hook.0` (the step's pass ends before it and resumes after).
    fn encode_dispatches_hooked(&mut self, enc: &mut wgpu::CommandEncoder, cmds: &[rigid_plan::Cmd], hook: Option<(&str, &mut dyn FnMut(&mut wgpu::CommandEncoder))>) {
        let segments = self.encode_passes(enc, cmds, hook);
        self.timed_segments = segments;
        self.pre_segments.clear();
    }

    /// The plan's dispatches in compute passes of `enc`; returns the segments
    /// it timed (see [`WgpuSim::set_gpu_timing`]).
    fn encode_passes(&self, enc: &mut wgpu::CommandEncoder, cmds: &[rigid_plan::Cmd], mut hook: Option<(&str, &mut dyn FnMut(&mut wgpu::CommandEncoder))>) -> Vec<&'static str> {
        let split = std::env::var("RUBBLE_PASS_PER_PHASE").is_ok_and(|v| v == "1");
        let per_dispatch = std::env::var("RUBBLE_GPU_TIMING_DISPATCH").is_ok_and(|v| v == "1");
        let queries = self
            .step_queries
            .as_ref()
            .filter(|_| self.gpu_timing != crate::GpuTiming::Off);
        // A pass per phase when phases are timed, or when the pass is split
        // anyway (then the step's time is the sum of its segments).
        let per_phase = queries.is_some()
            && (self.gpu_timing == crate::GpuTiming::Phases || split || hook.is_some());
        // Host passes timed before the step come first (`host_segment_before_step`).
        let mut segments: Vec<&'static str> = if queries.is_some() { self.pre_segments.clone() } else { Vec::new() };
        // `RUBBLE_SKIP_KERNELS=a,b` (diagnostic, A/B timing): leave those out.
        let skip = std::env::var("RUBBLE_SKIP_KERNELS").unwrap_or_default();
        let skipped = |k: &str| !skip.is_empty() && skip.split(',').any(|s| s == k);
        // Timed per phase, a pass ends only at a marker after some dispatch: an
        // empty pass need not write its timestamps (Dawn and Metal leave them
        // zero), and a phase with no work has no time to report.
        let mut dispatched = false;
        // Pass labels and debug groups after the plan (`gpu_labels`): the same work, named.
        let labels = self.debug_labels;
        let phase_of = crate::gpu_labels::phase_of(cmds);
        let label_at = |k: usize| -> String {
            if labels {
                crate::gpu_labels::pass_label(phase_of.get(k).copied())
            } else {
                "step".to_string()
            }
        };
        let mut pass = Some(begin_timed_named(enc, queries, segments.len(), &label_at(0)));
        for (k, c) in cmds.iter().enumerate() {
            match *c {
                rigid_plan::Cmd::Dispatch { kernel, .. }
                | rigid_plan::Cmd::Indirect { kernel, .. }
                    if skipped(kernel) =>
                {
                    continue
                }
                _ => {}
            }
            if let (rigid_plan::Cmd::Phase { name, .. }, Some((at, f))) = (c, hook.as_mut()) {
                if name == at {
                    // Ends the step's pass (its borrow of `enc`) before the hook.
                    #[allow(unused_assignments)]
                    {
                        pass = None;
                    }
                    if let Some(m) = self.marks.as_ref() {
                        m.mark(enc, name);
                    }
                    segments.push(*name);
                    dispatched = false;
                    f(enc);
                    hook = None;
                    pass = Some(begin_timed_named(enc, queries, segments.len(), &label_at(k + 1)));
                    continue;
                }
            }
            match *c {
                // Native per-phase marks (`RUBBLE_GPU_TIMING`): a mark between passes.
                rigid_plan::Cmd::Phase { name } if self.marks.is_some() => {
                    // Ends the pass (its borrow of `enc`) before the mark.
                    #[allow(unused_assignments)]
                    {
                        pass = None;
                    }
                    self.marks.as_ref().expect("marks").mark(enc, name);
                    segments.push(name);
                    dispatched = false;
                    pass = Some(begin_timed_named(enc, queries, segments.len(), &label_at(k + 1)));
                }
                rigid_plan::Cmd::Phase { .. } if per_phase && !dispatched => {}
                rigid_plan::Cmd::Phase { name } if split || per_phase => {
                    pass = None;
                    segments.push(name);
                    dispatched = false;
                    if !(per_phase && k + 1 == cmds.len()) {
                        pass = Some(begin_timed_named(enc, queries, segments.len(), &label_at(k + 1)));
                    }
                }
                rigid_plan::Cmd::Copy { .. } | rigid_plan::Cmd::Phase { .. } => {}
                rigid_plan::Cmd::Dispatch {
                    kernel,
                    threads,
                    pass: p,
                } => {
                    dispatched = true;
                    let pass = pass.as_mut().expect("a pass");
                    if labels {
                        pass.push_debug_group(&format!("{}/{kernel}", phase_of[k]));
                    }
                    self.disp(pass, kernel, threads, Some(p));
                    if labels {
                        pass.pop_debug_group();
                    }
                }
                rigid_plan::Cmd::Indirect {
                    kernel,
                    slot,
                    pass: p,
                } => {
                    dispatched = true;
                    let pass = pass.as_mut().expect("a pass");
                    if labels {
                        pass.push_debug_group(&format!("{}/{kernel}", phase_of[k]));
                    }
                    if kernel.starts_with("solve_primal_color") {
                        self.disp_indirect(pass, slot);
                    } else {
                        self.disp_work(pass, kernel, slot, Some(p));
                    }
                    if labels {
                        pass.pop_debug_group();
                    }
                }
            }
            // `RUBBLE_GPU_TIMING_DISPATCH=1` with marks (diagnostic): a mark after every
            // dispatch, named by its kernel.
            if let (
                Some(m),
                true,
                rigid_plan::Cmd::Dispatch { kernel, .. } | rigid_plan::Cmd::Indirect { kernel, .. },
            ) = (self.marks.as_ref(), per_dispatch, c)
            {
                #[allow(unused_assignments)]
                {
                    pass = None;
                }
                m.mark(enc, kernel);
                pass = Some(begin_timed_named(enc, queries, segments.len(), &label_at(k + 1)));
            }
        }
        let pass_open = pass.is_some();
        drop(pass);
        let Some(q) = queries else {
            return Vec::new();
        };
        if !per_phase || (dispatched && pass_open) {
            segments.push(if per_phase { "tail" } else { "step" });
        }
        // Passes past the query set's capacity ran untimed (never in the shipped plans).
        segments.truncate(q.segments as usize);
        segments
    }

    /// `step_submit` encoded into the caller's `enc` instead of a submission of its own:
    /// a host that runs other work in the same frame (the stress stage) submits the frame
    /// once. The step's host writes (its uniforms) take effect at that submission, before
    /// its commands, as they would at its own.
    pub fn step_encode(&mut self, enc: &mut wgpu::CommandEncoder) -> Result<(), ExecError> {
        self.step_encode_hooked(enc, None).map(|_| ())
    }

    /// [`Self::step_encode`] with `hook` encoded into `enc` within the step, where the
    /// plan's phase `hook.0` ends (for example `"warm"`: the step's contacts are made and
    /// warm-started, nothing is solved yet; a host may change bodies and colliders there
    /// and the rest of the step sees them). Returns whether the hook was
    /// encoded: not when the step was skipped (every body asleep) or the plan has no
    /// such phase. A hook must leave the step's own buffers' layouts as they are.
    pub fn step_encode_with(&mut self, enc: &mut wgpu::CommandEncoder, phase: &str, hook: &mut dyn FnMut(&mut wgpu::CommandEncoder)) -> Result<bool, ExecError> {
        self.step_encode_hooked(enc, Some((phase, hook)))
    }

    fn step_encode_hooked(&mut self, enc: &mut wgpu::CommandEncoder, hook: Option<(&str, &mut dyn FnMut(&mut wgpu::CommandEncoder))>) -> Result<bool, ExecError> {
        // Its own submission, ahead of the caller's encoder.
        self.build_all_bounds_if_dirty();
        let wall = web_time::Instant::now();
        let vehicles_dirty = self.vehicles.as_ref().is_some_and(|v| v.dirty);
        if self.steps_done > 0
            && self.counted_steps == self.steps_done
            && self.last_counters.awake_count == 0
            && self.command_count == 0
            && self.body_count > 0
            && !self.wake_pending
            && !vehicles_dirty
            && !self.has_kinematic
            && self.projectile_count == 0
        {
            self.steps_done += 1;
            self.counted_steps = self.steps_done;
            self.last_timings.total_gpu = 0.0;
            self.last_step_ran = false;
            self.timed_segments.clear();
            self.pre_segments.clear();
            return Ok(false);
        }
        let host_t = std::env::var("RUBBLE_HOST_TIMING")
            .is_ok()
            .then(web_time::Instant::now);
        let lap = |t: &Option<web_time::Instant>, what: &str| {
            if let Some(t) = t {
                eprintln!(
                    "rubble host step_encode: {what} at {:.3} ms",
                    t.elapsed().as_secs_f64() * 1e3
                );
            }
        };
        let _span = crate::host_profile::span("sim.step_encode");
        {
            let _s = crate::host_profile::span("sim.refresh_cell");
            self.refresh_cell();
            self.ensure_rest_tables().map_err(|e| ExecError::Capacity(e.to_string()))?;
        }
        lap(&host_t, "refresh_cell");
        self.last_step_ran = true;
        let s_up = crate::host_profile::span("sim.uploads");
        self.flush_commands();
        self.upload_impulses();
        self.write_host_uniforms_ex(true);
        lap(&host_t, "uniforms");
        self.write_guide_params();
        drop(s_up);
        let s_plan = crate::host_profile::span("sim.plan");
        self.wake_pending = false;
        self.last_contact_offset = if self.contacts_parity == 0 {
            0
        } else {
            self.capacity.max_contacts
        };
        let modes = self.step_modes();
        let inputs = self.step_inputs();
        let cmds = rigid_plan::encode_step(&modes, &inputs, false, true);
        // A step that kept the resting table leaves it valid for the next.
        self.rest_stale = !rigid_plan::awake_broadphase(&modes, &inputs);
        for c in &cmds {
            if let rigid_plan::Cmd::Copy {
                src,
                src_offset,
                dst,
                dst_offset,
                size,
            } = *c
            {
                let from = if src == rigid_plan::COUNTER_UPLOAD {
                    &self.counter_upload
                } else {
                    &self.bufs[src as usize]
                };
                enc.copy_buffer_to_buffer(
                    from,
                    u64::from(src_offset),
                    &self.bufs[dst as usize],
                    u64::from(dst_offset),
                    u64::from(size),
                );
            }
        }
        lap(&host_t, "plan + copies");
        drop(s_plan);
        let s_enc = crate::host_profile::span("sim.encode_dispatches");
        let phases: Vec<&str> = cmds.iter().filter_map(|c| if let rigid_plan::Cmd::Phase { name, .. } = c { Some(*name) } else { None }).collect();
        let hooked = hook.as_ref().is_some_and(|(at, _)| phases.contains(at));
        self.encode_dispatches_hooked(enc, &cmds, hook);
        drop(s_enc);
        lap(&host_t, "dispatches");
        self.finish_step(false, wall).map(|_| hooked)
    }

    /// The step's host bookkeeping after its submission (and its counters, `read`).
    fn finish_step(
        &mut self,
        read: bool,
        wall: web_time::Instant,
    ) -> Result<StepCounters, ExecError> {
        if let Some(v) = self.vehicles.as_mut() {
            v.dirty = false;
        }
        self.impulses_this_step = false;
        self.gpu_impulses.applied();
        if !read {
            self.contacts_parity ^= 1;
            self.steps_done = self.steps_done.saturating_add(1);
            self.command_count = 0;
            self.commands_move_poses = false;
            self.explosion_count = 0;
            self.last_timings.total_gpu = wall.elapsed().as_secs_f64() * 1000.0;
            return Ok(self.last_counters);
        }
        let t_read = web_time::Instant::now();
        let counters = self.read_counters();
        if std::env::var("RUBBLE_STEP_PROFILE").is_ok() {
            eprintln!(
                "rubble step profile: read {:.3} ms, total {:.3} ms",
                t_read.elapsed().as_secs_f64() * 1e3,
                wall.elapsed().as_secs_f64() * 1e3
            );
        }
        self.contacts_parity ^= 1;
        self.steps_done = self.steps_done.saturating_add(1);
        self.command_count = 0;
        self.commands_move_poses = false;
        self.explosion_count = 0;
        self.last_timings.total_gpu = wall.elapsed().as_secs_f64() * 1000.0;
        self.last_counters = counters;
        self.counted_steps = self.steps_done;
        self.manifolds_valid =
            counters.overflow_flags == 0 && self.vehicle_count() == 0 && self.characters.is_empty();
        if counters.overflow_flags != 0 {
            return Err(ExecError::Overflow(counters.overflow_flags));
        }
        Ok(counters)
    }

    fn disp<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        name: &str,
        threads: u64,
        pass_idx: Option<u32>,
    ) {
        if !self.wg_allows(name) {
            return;
        }
        let p = self
            .pipes
            .get(name)
            .unwrap_or_else(|| panic!("missing {name}"));
        pass.set_pipeline(p.pipeline(&self.device, name));
        if p.dynamic_pass {
            let idx = pass_idx.unwrap_or(0);
            pass.set_bind_group(0, &p.bind, &[idx * PASS_ALIGN as u32]);
        } else {
            pass.set_bind_group(0, &p.bind, &[]);
        }
        let (x, y) = groups(threads);
        pass.dispatch_workgroups(x, y, 1);
    }

    fn disp_work<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        name: &str,
        slot: u32,
        pass_idx: Option<u32>,
    ) {
        let p = &self.pipes[name];
        pass.set_pipeline(p.pipeline(&self.device, name));
        if p.dynamic_pass {
            pass.set_bind_group(0, &p.bind, &[pass_idx.unwrap_or(0) * PASS_ALIGN as u32]);
        } else {
            pass.set_bind_group(0, &p.bind, &[]);
        }
        pass.dispatch_workgroups_indirect(&self.bufs[23], slot as u64 * 12);
    }

    fn disp_indirect<'a>(&'a self, pass: &mut wgpu::ComputePass<'a>, color: u32) {
        if !self.wg_allows("solve_primal_color") {
            return;
        }
        let name = if self.compact_contacts {
            "solve_primal_color_compact"
        } else {
            "solve_primal_color"
        };
        let p = &self.pipes[name];
        pass.set_pipeline(p.pipeline(&self.device, name));
        pass.set_bind_group(0, &p.bind, &[color * PASS_ALIGN as u32]);
        pass.dispatch_workgroups_indirect(&self.bufs[23], (color as u64) * 12);
    }

    /// This step's resolved modes for the shared step graph.
    fn step_modes(&self) -> rigid_plan::StepModes {
        rigid_plan::StepModes {
            sleep_archive_blocks: self.sleep_archive_blocks,
            compact_contacts: self.compact_contacts,
            persistent_contacts: self.persistent_contacts,
            manifold_persistence: self.manifold_persistence,
            fused_persistence: self.fused_persistence,
            manifold_insert: self.manifold_insert(),
            copy_reuse: self.copy_reuse(),
            split_np: self.split_np(),
            listed_persist: self.listed_persist(),
            carry_rest: self.carry_rest,
            local_repair: self.local_repair,
            grid_split: self.grid_split,
            sparse_start: self.sparse_start,
            color_headroom: self.color_headroom,
            color_round_headroom: self.color_round_headroom,
            pose_output: self.pose_output,
            contact_events: self.contact_events,
            motion_locks: self.motion_locks,
            awake_broadphase: self.awake_broadphase
                && (self.grid_levels > 0 || (self.awake_uniform && self.uniform_rest_wanted())),
            rest_uniform: self.grid_levels == 0,
            rest_incremental: self.rest_incremental,
            ccd_by_collider: self.ccd_by_collider && !self.has_colliderless_dynamic(),
            awake_body_passes: self.awake_body_passes,
            primal_tail: self.primal_tail,
            solve_loop: self.solve_loop && self.solve_loop_built(),
            // Host commands that may move statics, sleepers, kinematics or colliders
            // (apply_commands, this step): every bound, and the table rebuilt.
            rest_rebuild: self.rest_stale || self.commands_move_poses,
            full_bounds: self.rest_stale || self.commands_move_poses,
            gpu_reframes: self.gpu_reframes,
            fast_indirect: !self.fast_direct,
            archive_cold: self.archive_cold,
            archive_spread_rounds: self.archive_spread_rounds,
            archive_touch_query: self.archive_touch_query,
            archive_compact: self.sleep_archive_compact,
        }
    }

    /// Vehicles in the pool (0 = the vehicle passes are not encoded).
    fn vehicle_count(&self) -> u32 {
        self.vehicles.as_ref().map_or(0, |v| v.vehicle_count())
    }

    fn step_inputs(&self) -> rigid_plan::StepInputs {
        // Same size the uniforms publish; records clear four words per slot.
        let prev_n = self
            .last_counters
            .contact_count
            .min(self.capacity.max_contacts)
            .max(256);
        rigid_plan::StepInputs {
            body_count: self.body_count,
            collider_count: self.collider_count,
            joint_count: self.joint_count,
            joint_hash_slots: engine_schema::joint_hash_size(self.joint_count),
            has_convex: self.has_convex,
            has_height_field: self.has_height_field,
            soil: self.has_soil,
            reuse_contacts: self.reuse_on(),
            max_colors: self.capacity.max_colors,
            iterations: self.params.iterations,
            sleep_time: self.params.sleep_time,
            sleep_island_rounds: self.sleep_island_rounds,
            grid_hash_words: self.grid_hash_words(),
            warm_hash_words: u64::from(self.warm_hash_slots(prev_n))
                * if self.record_hash() { 4 } else { 1 },
            steps_done: self.steps_done,
            last: self.last_counters,
            vehicle_count: self.vehicle_count(),
            wheel_count: self.vehicles.as_ref().map_or(0, |v| v.wheel_count()),
            motion: rigid_plan::MotionInputs {
                ccd: self.has_ccd,
                kinematic: self.has_kinematic,
                look_ahead: self.params.flags & FLAG_SPEC_VELOCITY != 0,
                impulses: self.impulses_this_step,
                projectiles: self.projectile_count,
                characters: self.characters.len() as u32,
                queries: self.query_count,
                fast_list_off: self.fast_list_off,
            },
            soft: self.soft_counts(),
            command_count: self.command_count,
            guidance: self.guidance_active(),
            guide_slots: self.guide.as_ref().map_or(0, |g| g.cap.plan_budget),
            explosion_count: self.explosion_count,
            post_stabilize: self.params.flags & engine_schema::FLAG_POST_STAB != 0,
        }
    }

    /// Contact reuse (FLAG_REUSE_CONTACTS) gates every mode built on it.
    fn reuse_on(&self) -> bool {
        (self.params.flags & FLAG_REUSE_CONTACTS) != 0
    }
    fn record_hash(&self) -> bool {
        self.warm_record_hash && self.reuse_on()
    }
    fn manifold_insert(&self) -> bool {
        self.manifold_hash_insert && self.reuse_on()
    }
    fn copy_reuse(&self) -> bool {
        self.reuse_copy
    }
    fn split_np(&self) -> bool {
        self.np_split && self.copy_reuse()
    }
    /// The persist list is written by narrowphase only; convex kernels emit
    /// contacts after it, so hull and heightfield scenes take the full
    /// persistence scan.
    fn listed_persist(&self) -> bool {
        self.persist_list && !self.has_convex && !self.has_height_field
    }

    fn wg_allows(&self, name: &str) -> bool {
        self.wg_only
            .as_ref()
            .is_none_or(|l| l.iter().any(|n| n == name))
            && !self
                .wg_skip
                .as_ref()
                .is_some_and(|l| l.iter().any(|n| n == name))
    }

    /// Persist-list hosts write slots 70/71 from the reuse-copy variant (8em).
    #[cfg_attr(not(test), allow(dead_code))]
    fn work_args_entry(&self) -> &'static str {
        if self.listed_persist() {
            "write_work_args_copy_persistent"
        } else {
            "write_work_args"
        }
    }

    /// Broadphase grid heads: at least twice the colliders (three-avbd), so
    /// 506k gables avoids ~4 colliders per bucket; small scenes keep 131072.
    /// `ENGINE_GRID=fixed` keeps the fixed table as a comparison control;
    /// `ENGINE_GRID=split` (8ej) halves the cap so both split tables fit.
    fn grid_hash_words(&self) -> u32 {
        rigid_plan::grid_hash_words(
            &self.capacity,
            self.collider_count,
            self.grid_split,
            self.grid_fixed,
        )
    }

    /// Warm hash size in slots: one word per slot (heads), or four-word record
    /// slots at ~2x manifolds, never below 4x bodies, within the pre-CSR region.
    fn warm_hash_slots(&self, prev_contacts: u32) -> u32 {
        rigid_plan::warm_hash_slots(
            &self.capacity,
            self.body_count,
            prev_contacts,
            self.record_hash(),
        )
    }

    #[cfg_attr(not(test), allow(dead_code))]
    /// Bounds for every collider, sleeping ones included: the full
    /// `build_aabbs` pass step 0 runs. After step 0 the kernel keeps a
    /// sleeping body's previous AABB/OBB, and a collider added to a running
    /// world while its body sleeps has none, so rays and the broadphase never
    /// see it (a pre-fractured structure rebuilt into a running world). Run
    /// once after colliders are added past step 0; a sleeping body that
    /// already had bounds gets the same bounds again from the same pose.
    fn build_all_bounds_if_dirty(&mut self) {
        if !self.bounds_dirty {
            return;
        }
        self.bounds_dirty = false;
        let inputs = self.step_inputs();
        let mut s = rigid_plan::host_words(
            &self.capacity,
            &self.step_modes(),
            &inputs,
            &rigid_plan::HostState {
                contacts_parity: self.contacts_parity,
                grid_levels: self.grid_levels,
                has_filters: self.has_filters,
                record_hash: self.record_hash(),
                np_defer_limit: self.np_defer_limit,
                persist_list_limit: self.persist_list_limit,
            },
        );
        // The step-0 full pass: every collider, asleep or not.
        s[17] = 0;
        s[19] = 0;
        self.queue
            .write_buffer(&self.bufs[21], 0, bytemuck::cast_slice(&scratch_words(&s)));
        let host = rigid_plan::host_uniforms(&self.params, &s);
        self.queue.write_buffer(&self.bufs[6], 0, bytes_of(&host));
        // build_aabbs reads the collider count from the counter block, which
        // only a step would otherwise refresh (raycast_batch writes it too).
        // Only the body and collider counts: a pipelined step forwards the
        // contact and manifold counts the block still holds from the step
        // before, and zeroing them would restart every resting contact cold.
        let counts = rigid_plan::step_counters(&inputs);
        self.queue.write_buffer(
            &self.bufs[7],
            0,
            bytemuck::cast_slice(&[counts.body_count, counts.collider_count]),
        );
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bounds"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bounds"),
                timestamp_writes: None,
            });
            self.disp(
                &mut pass,
                "build_aabbs",
                u64::from(self.collider_count.max(1)),
                None,
            );
        }
        self.queue.submit([enc.finish()]);
    }

    fn write_host_uniforms(&self) {
        self.write_host_uniforms_ex(false);
    }

    /// `pipelined`: counters go to the upload buffer and the step's encoder
    /// forwards last step's counts before resetting them (no host readback).
    fn write_host_uniforms_ex(&self, pipelined: bool) {
        let inputs = self.step_inputs();
        let mut s = rigid_plan::host_words(
            &self.capacity,
            &self.step_modes(),
            &inputs,
            &rigid_plan::HostState {
                contacts_parity: self.contacts_parity,
                grid_levels: self.grid_levels,
                has_filters: self.has_filters,
                record_hash: self.record_hash(),
                np_defer_limit: self.np_defer_limit,
                persist_list_limit: self.persist_list_limit,
            },
        );
        // Word 31: the look-ahead contacts' reach cap (FLAG_SPEC_VELOCITY), 0: the
        // kernels' default.
        s[31] = self.spec_reach_max.to_bits();
        self.queue
            .write_buffer(&self.bufs[21], 0, bytemuck::cast_slice(&scratch_words(&s)));
        let c = rigid_plan::step_counters(&inputs);
        if pipelined {
            self.queue
                .write_buffer(&self.counter_upload, 0, bytes_of(&c));
        } else {
            self.queue.write_buffer(&self.bufs[7], 0, bytes_of(&c));
        }
        let host = rigid_plan::host_uniforms(&self.params, &s);
        self.queue.write_buffer(&self.bufs[6], 0, bytes_of(&host));
        // Colour counts (0..63) and per-colour max degrees (64..127).
        let zeros = vec![0u32; 128];
        self.queue
            .write_buffer(&self.bufs[17], 0, bytemuck::cast_slice(&zeros));
        if self.pose_output {
            // pose_pack appends from 0 and scans this step's bodies.
            self.queue.write_buffer(
                &self.bufs[POSE_HEADER_BINDING],
                0,
                bytemuck::cast_slice(&[0u32, self.body_count, 0, 0]),
            );
        }
    }

    fn refresh_cell(&mut self) {
        let mut hier = self.grid_levels_mode.unwrap_or(self.has_convex);
        // The hierarchical cache also holds the automatic grid's choice for a box scene
        // the uniform grid could not hold, until the colliders change.
        let auto = self.grid_levels_mode.is_none();
        let (cell, levels) = match (self.grid_cache, self.uniform_cell) {
            (Some((n, cell, levels)), _) if (hier || auto) && n == self.collider_count => {
                (cell, levels)
            }
            (_, Some(c)) if !hier => c,
            _ => {
                // The automatic grid takes the hierarchical one for a box scene the
                // uniform grid's large list cannot hold (the fracture lab's cuboid suburb).
                // The hierarchical grid's values come from its kept geometry, not from
                // sizing every collider again each step.
                let (cols, bodies, radius) = (&self.host_cols, &self.host_bodies, self.movable_radius);
                let geometry = &mut self.hier_geometry;
                let (cell, levels, h) = engine_exec::rigid_host::choose_grid_with(
                    cols,
                    bodies,
                    self.grid_levels_mode,
                    self.has_convex,
                    radius,
                    &mut || {
                        match geometry.get_or_insert_with(|| engine_schema::convex::HierGridGeometry::new(cols)) {
                            Some(g) => g.grid(cols, bodies, radius),
                            None => (1.0, 2),
                        }
                    },
                );
                hier = h;
                let r = (cell, levels);
                if hier {
                    self.grid_cache = Some((self.collider_count, r.0, r.1));
                } else {
                    self.uniform_cell = Some(r);
                }
                r
            }
        };
        // The resting table's cells and levels are this grid's: another one rebuilds it.
        if cell != self.params.grid_cell_size || levels != self.grid_levels {
            self.mark_rest_stale();
        }
        self.params.grid_cell_size = cell;
        self.grid_levels = levels;
    }

    fn read_counters(&self) -> StepCounters {
        let n = std::mem::size_of::<StepCounters>() as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("counters-read"),
            size: n,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_buffer_to_buffer(&self.bufs[7], 0, &staging, 0, n);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        engine_gpu_wait::recv(&rx).unwrap();
        let data = slice.get_mapped_range().expect("mapped range");
        let c: StepCounters = *bytemuck::from_bytes(&data[..n as usize]);
        drop(data);
        staging.unmap();
        c
    }

    pub fn timings_ms(&self) -> f64 {
        self.last_timings.total_gpu
    }

    /// Compile now the kernels of `groups` this world has (a world builds each
    /// kernel the first time a step runs it), so no later step pays for them.
    /// Blocks while they compile; returns how many were built by this call.
    pub fn prewarm(&self, groups: crate::KernelGroups) -> usize {
        let todo = self.unbuilt(groups);
        for (name, kernel) in &todo {
            kernel.build(&self.device, name);
        }
        todo.len()
    }

    /// [`Self::prewarm`] on background threads, several kernels at once: returns
    /// at once with a [`Prewarm`] whose progress a loading screen polls each frame.
    /// The world can step meanwhile. On wasm (no threads) it compiles inline.
    pub fn prewarm_async(&self, groups: crate::KernelGroups) -> Prewarm {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let todo = Arc::new(self.unbuilt(groups));
        let done = Arc::new(AtomicUsize::new(0));
        let failed = Arc::new(AtomicUsize::new(0));
        let errors = Arc::new(std::sync::Mutex::new(Vec::new()));
        let total = todo.len();
        #[cfg(not(target_arch = "wasm32"))]
        {
            // The platform compilers (Metal's compiler service, Vulkan and D3D drivers)
            // build pipelines in parallel; leave the host some cores.
            let threads = std::thread::available_parallelism()
                .map_or(2, |n| (n.get() / 2).clamp(1, 4))
                .min(total);
            let next = Arc::new(AtomicUsize::new(0));
            let counts = Arc::new(PrewarmCounts {
                done: done.clone(),
                failed: failed.clone(),
                errors: errors.clone(),
                compiling: AtomicUsize::new(0),
            });
            for _ in 0..threads {
                let (todo, next, counts) = (todo.clone(), next.clone(), counts.clone());
                let device = self.device.clone();
                std::thread::spawn(move || loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some((name, kernel)) = todo.get(i) else { break };
                    prewarm_one(name, kernel.wgsl.len(), || { kernel.build(&device, name); }, &counts);
                });
            }
        }
        #[cfg(target_arch = "wasm32")]
        for (name, kernel) in todo.iter() {
            kernel.build(&self.device, name);
            done.fetch_add(1, Ordering::Release);
        }
        Prewarm { done, failed, errors, total }
    }

    /// For a browser host that compiles ahead with `createComputePipelineAsync` before the
    /// first step (the pages' warm-up, `first-load-peaks.md`): every kernel of this world
    /// not built yet that is in `groups` or, with `core`, in no feature group, as (name,
    /// WGSL, bind group layout entries): the descriptor [`LazyKernel::build`] creates (one
    /// entry point, this layout), so its later synchronous creation is a cache hit.
    /// Read-only: nothing is built here.
    pub fn unbuilt_specs(&self, groups: crate::KernelGroups, core: bool) -> Vec<(String, String, Vec<wgpu::BindGroupLayoutEntry>)> {
        let any_group = crate::KernelGroups(0x1ff);
        let mut out: Vec<(String, String, Vec<wgpu::BindGroupLayoutEntry>)> = self
            .pipes
            .iter()
            .filter(|(name, p)| p.kernel.pipeline.get().is_none() && (groups.covers(name) || (core && !any_group.covers(name))))
            .map(|(name, p)| (name.clone(), p.kernel.wgsl.clone(), layout_entries(&bindings_of(&p.kernel.wgsl))))
            .collect();
        out.sort_by(|a, b| a.1.len().cmp(&b.1.len()).then(a.0.cmp(&b.0)));
        out
    }

    /// Build now (synchronously; a cache hit after [`Self::unbuilt_specs`] were compiled
    /// ahead) every kernel [`Self::unbuilt_specs`] lists. Returns how many were built.
    pub fn prewarm_specs(&self, groups: crate::KernelGroups, core: bool) -> usize {
        let any_group = crate::KernelGroups(0x1ff);
        let todo: Vec<(String, Arc<LazyKernel>)> = self
            .pipes
            .iter()
            .filter(|(name, p)| p.kernel.pipeline.get().is_none() && (groups.covers(name) || (core && !any_group.covers(name))))
            .map(|(name, p)| (name.clone(), p.kernel.clone()))
            .collect();
        for (name, kernel) in &todo {
            kernel.build(&self.device, name);
        }
        todo.len()
    }

    /// The kernels of `groups` not built yet, slowest first (the largest WGSL), so
    /// parallel threads finish together.
    fn unbuilt(&self, groups: crate::KernelGroups) -> Vec<(String, Arc<LazyKernel>)> {
        let mut todo: Vec<(String, Arc<LazyKernel>)> = self
            .pipes
            .iter()
            .filter(|(name, p)| groups.covers(name) && p.kernel.pipeline.get().is_none())
            .map(|(name, p)| (name.clone(), p.kernel.clone()))
            .collect();
        todo.sort_by(|a, b| b.1.wgsl.len().cmp(&a.1.wgsl.len()).then(a.0.cmp(&b.0)));
        todo
    }

    /// Whether `kernel`'s pipeline has been built (by a step or a prewarm).
    pub fn kernel_is_built(&self, kernel: &str) -> bool {
        self.pipes
            .get(kernel)
            .is_some_and(|p| p.kernel.pipeline.get().is_some())
    }

    /// Time the rigid step on the GPU with timestamp queries: `Step` brackets
    /// the step's compute pass, `Phases` gives each phase of the plan its own
    /// pass and pair of timestamps (the extra pass boundaries perturb the
    /// step a little). The host resolves each timed step's timestamps
    /// ([`WgpuSim::resolve_step_timestamps`]) and copies them with its
    /// readback; nothing waits. Needs `Features::TIMESTAMP_QUERY` on the device.
    pub fn set_gpu_timing(&mut self, mode: crate::GpuTiming) -> anyhow::Result<()> {
        if mode != crate::GpuTiming::Off {
            anyhow::ensure!(
                self.device.features().contains(wgpu::Features::TIMESTAMP_QUERY),
                "GPU step timing needs timestamp queries (Features::TIMESTAMP_QUERY) on the device"
            );
            if self.step_queries.is_none() {
                self.step_queries = Some(StepQueries::new(&self.device));
            }
        }
        self.gpu_timing = mode;
        Ok(())
    }

    pub fn gpu_timing(&self) -> crate::GpuTiming {
        self.gpu_timing
    }

    /// Resolve the last encoded step's timestamps into
    /// [`WgpuSim::step_timestamps`]' buffer. Encode it in a submission after
    /// the step's: on Metal a resolve in the step's own command buffer can
    /// read its last passes' samples before they are written.
    pub fn resolve_step_timestamps(&self, enc: &mut wgpu::CommandEncoder) -> Option<(&wgpu::Buffer, u64, &[&'static str])> {
        let (q, n) = (self.step_queries.as_ref()?, self.timed_segments.len() as u32);
        if !self.last_step_ran || n == 0 {
            return None;
        }
        enc.resolve_query_set(&q.set, 0..2 * n, &q.resolve, 0);
        self.step_timestamps()
    }

    /// The last encoded step's timestamps once resolved
    /// ([`WgpuSim::resolve_step_timestamps`]): the buffer (a begin and an end
    /// tick, `u64` each, per segment, from offset 0), its byte size, and the
    /// segments in pass order (each phase's name, or `"step"` for the whole
    /// step). `None` when the step was skipped or timing is off.
    pub fn step_timestamps(&self) -> Option<(&wgpu::Buffer, u64, &[&'static str])> {
        let q = self.step_queries.as_ref()?;
        if !self.last_step_ran || self.timed_segments.is_empty() {
            return None;
        }
        Some((&q.resolve, 16 * self.timed_segments.len() as u64, &self.timed_segments))
    }

    /// A host's own work timed as a segment of the step's GPU times (with
    /// [`WgpuSim::set_gpu_timing`] on), after the step's segments: encoded after
    /// [`Self::step_encode`] in the same frame. Returns the segment's index `k`: the
    /// host's first pass writes timestamp `2k` as it begins and its last `2k + 1` as it
    /// ends ([`Self::segment_writes`]). `None`: timing off, the step skipped, or no room.
    pub fn host_segment(&mut self, name: &'static str) -> Option<u32> {
        let q = self.step_queries.as_ref().filter(|_| self.gpu_timing != crate::GpuTiming::Off)?;
        let k = self.timed_segments.len() as u32;
        if !self.last_step_ran || self.timed_segments.is_empty() || k >= q.segments {
            return None;
        }
        self.timed_segments.push(name);
        Some(k)
    }

    /// [`Self::host_segment`] for work encoded before the next [`Self::step_encode`]
    /// in the same frame: its segment precedes the step's. If the step is then skipped,
    /// nothing is reported.
    pub fn host_segment_before_step(&mut self, name: &'static str) -> Option<u32> {
        let q = self.step_queries.as_ref().filter(|_| self.gpu_timing != crate::GpuTiming::Off)?;
        let k = self.pre_segments.len() as u32;
        if k + 1 >= q.segments {
            return None;
        }
        self.pre_segments.push(name);
        Some(k)
    }

    /// Timestamp writes of a pass of host segment `segment` ([`Self::host_segment`]):
    /// at its begin when `begin`, at its end when `end`.
    pub fn segment_writes(&self, segment: Option<u32>, begin: bool, end: bool) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let (q, k) = (self.step_queries.as_ref()?, segment?);
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &q.set,
            beginning_of_pass_write_index: begin.then_some(2 * k),
            end_of_pass_write_index: end.then_some(2 * k + 1),
        })
    }

    /// Room for host segments after the step's (see [`Self::host_segment`]).
    pub fn host_segments_left(&self) -> u32 {
        match self.step_queries.as_ref().filter(|_| self.gpu_timing != crate::GpuTiming::Off) {
            Some(q) if self.last_step_ran && !self.timed_segments.is_empty() => q.segments.saturating_sub(self.timed_segments.len() as u32),
            _ => 0,
        }
    }

    /// The next host segment's index ([`Self::host_segment`] returns it when called).
    pub fn next_host_segment(&self) -> u32 {
        self.timed_segments.len() as u32
    }

    /// The step's timestamp query set (with timing on).
    pub fn step_query_set(&self) -> Option<&wgpu::QuerySet> {
        self.step_queries.as_ref().filter(|_| self.gpu_timing != crate::GpuTiming::Off).map(|q| &q.set)
    }

    /// Nanoseconds per timestamp tick.
    pub fn timestamp_period_ns(&self) -> f32 {
        self.queue.get_timestamp_period()
    }

    /// Rebuild the bind groups that use `binding` after its buffer was replaced.
    fn rebind_buffer(&mut self, binding: u32) {
        for (name, pipe) in self.pipes.iter_mut() {
            if pipe.bindings.contains(&binding) {
                pipe.bind =
                    make_bind_group(&self.device, name, &pipe.layout, &pipe.bindings, &self.bufs);
            }
        }
    }

    // ---------------------------------------------------------------------
    // Directed debris (slang/kernels/guide_step.slang)
    // ---------------------------------------------------------------------

    /// Size the guidance buffers (bindings 55-59). Every body's record starts
    /// off (zeroed); `write_guide_bodies` arms the guided ones.
    fn allocate_guidance(&mut self, cap: GuidanceCapacity) -> anyhow::Result<()> {
        anyhow::ensure!(
            cap.max_zones > 0 && cap.plan_budget > 0,
            "guidance capacity needs max_zones and plan_budget above zero"
        );
        anyhow::ensure!(
            cap.plan_budget <= guidance::GUIDE_BLOCK,
            "GuidanceCapacity::plan_budget {} exceeds {} plans per step",
            cap.plan_budget,
            guidance::GUIDE_BLOCK
        );
        let max_bodies = self.capacity.max_bodies;
        let sizes = [
            (guidance::GUIDE_PARAMS_BINDING, std::mem::size_of::<GuideParamsGpu>() as u64),
            (
                guidance::GUIDE_ZONES_BINDING,
                u64::from(cap.max_zones) * std::mem::size_of::<GuideZoneGpu>() as u64,
            ),
            (
                guidance::GUIDE_BODIES_BINDING,
                u64::from(max_bodies.max(1)) * std::mem::size_of::<GuideBodyGpu>() as u64,
            ),
            (guidance::GUIDE_SCRATCH_BINDING, cap.scratch_words(max_bodies) * 4),
            (
                guidance::GUIDE_SLOTS_BINDING,
                u64::from(cap.plan_budget) * std::mem::size_of::<guidance::GuideSlotGpu>() as u64,
            ),
        ];
        for (binding, bytes) in sizes {
            self.check_buffer_fits(binding, bytes)?;
            self.bufs[binding] = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("b{binding} guide")),
                size: bytes.max(256),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.rebind_buffer(binding as u32);
        }
        self.guide = Some(GuideHost {
            cap,
            params: GuideParamsGpu::default(),
            enabled: false,
            zones: 0,
        });
        Ok(())
    }

    /// The guidance capacity this world was created with.
    pub fn guidance_capacity(&self) -> Option<GuidanceCapacity> {
        self.guide.as_ref().map(|g| g.cap)
    }

    fn guide_host(&mut self) -> anyhow::Result<&mut GuideHost> {
        self.guide.as_mut().ok_or_else(|| {
            anyhow::anyhow!("guidance was not allocated: create the world with a guidance capacity")
        })
    }

    /// Turn guidance on or off with its tuning. The host fills the per-step
    /// fields (time, dt, gravity, counts); the rest of `params` is kept.
    pub fn set_guidance(&mut self, enabled: bool, params: GuideParamsGpu) -> anyhow::Result<()> {
        let g = self.guide_host()?;
        g.enabled = enabled;
        g.params = params;
        Ok(())
    }

    /// Replace the zone list. Claims follow zone indices and are kept (see
    /// `reset_guide_claims`), so a zone list can be re-sent without
    /// refilling every quota.
    pub fn set_guide_zones(&mut self, zones: &[GuideZoneGpu]) -> anyhow::Result<()> {
        let max = self.guide_host()?.cap.max_zones;
        anyhow::ensure!(
            zones.len() <= max as usize,
            "{} guidance zones exceed GuidanceCapacity::max_zones ({max})",
            zones.len()
        );
        self.guide_host()?.zones = zones.len() as u32;
        if !zones.is_empty() {
            self.write_binding(guidance::GUIDE_ZONES_BINDING, 0, zones);
        }
        Ok(())
    }

    /// Zero every zone's claim counter.
    pub fn reset_guide_claims(&mut self) -> anyhow::Result<()> {
        let max = self.guide_host()?.cap.max_zones;
        let zeros = vec![0u32; max as usize];
        self.write_binding(
            guidance::GUIDE_SCRATCH_BINDING,
            u64::from(guidance::GUIDE_SCRATCH_CLAIMS) * 4,
            &zeros,
        );
        Ok(())
    }

    /// Write the guidance records of bodies `first..first + records.len()`.
    pub fn write_guide_bodies(&mut self, first: u32, records: &[GuideBodyGpu]) -> anyhow::Result<()> {
        self.guide_host()?;
        anyhow::ensure!(
            u64::from(first) + records.len() as u64 <= u64::from(self.capacity.max_bodies),
            "guidance records past the body capacity"
        );
        if !records.is_empty() {
            let stride = std::mem::size_of::<GuideBodyGpu>() as u64;
            self.write_binding(guidance::GUIDE_BODIES_BINDING, u64::from(first) * stride, records);
        }
        Ok(())
    }

    /// Clear a freed body slot's record so a body reusing it starts unguided.
    pub fn clear_guide_body(&mut self, index: u32) {
        if self.guide.is_some() {
            let _ = self.write_guide_bodies(index, &[GuideBodyGpu::default()]);
        }
    }

    /// Read guidance records (blocking; for tools and tests).
    pub fn read_guide_bodies(&self, first: u32, count: u32) -> Vec<GuideBodyGpu> {
        if self.guide.is_none() {
            return Vec::new();
        }
        let stride = std::mem::size_of::<GuideBodyGpu>() as u64;
        self.read_buffer_range(
            guidance::GUIDE_BODIES_BINDING,
            u64::from(first) * stride,
            count as usize,
        )
    }

    /// The guidance body records and scratch (claims from
    /// `GUIDE_SCRATCH_CLAIMS`), with the zone count: for hosts that copy them
    /// without a blocking read. `None` without guidance.
    pub fn guidance_buffers(&self) -> Option<(&wgpu::Buffer, &wgpu::Buffer, u32)> {
        let g = self.guide.as_ref()?;
        Some((
            &self.bufs[guidance::GUIDE_BODIES_BINDING],
            &self.bufs[guidance::GUIDE_SCRATCH_BINDING],
            g.zones,
        ))
    }

    /// Each zone's claimed bodies (blocking; for tools and tests).
    pub fn read_guide_claims(&self) -> Vec<u32> {
        let Some(g) = self.guide.as_ref() else {
            return Vec::new();
        };
        self.read_buffer_range(
            guidance::GUIDE_SCRATCH_BINDING,
            u64::from(guidance::GUIDE_SCRATCH_CLAIMS) * 4,
            g.zones as usize,
        )
    }

    /// The guidance passes run this step: enabled, with zones and bodies.
    fn guidance_active(&self) -> bool {
        self.guide
            .as_ref()
            .is_some_and(|g| g.enabled && g.zones > 0 && self.body_count > 0)
    }

    fn write_guide_params(&self) {
        if !self.guidance_active() {
            return;
        }
        let g = self.guide.as_ref().expect("active guidance");
        let p = g.params.for_step(
            guidance::GuideStep {
                time: self.steps_done as f32 * self.params.dt,
                dt: self.params.dt,
                gravity_y: self.params.gravity_y,
                zones: g.zones,
                bodies: self.body_count,
                joints: self.joint_count,
            },
            g.cap,
        );
        self.write_binding(guidance::GUIDE_PARAMS_BINDING, 0, std::slice::from_ref(&p));
    }

    // ---------------------------------------------------------------------
    // Soft bodies (slang/kernels/soft_step.slang)
    // ---------------------------------------------------------------------

    fn soft_counts(&self) -> rigid_plan::SoftCounts {
        let Some(h) = self.soft.as_ref() else {
            return Default::default();
        };
        let c = h.counts();
        rigid_plan::SoftCounts {
            bodies: c.bodies,
            beams: c.beams,
            colors: c.colors,
            // EngineFeatures::soft_unfused: one dispatch per particle colour (comparison control).
            max_color: if self.soft_unfused {
                c.max_color.max(rigid_plan::SOFT_FUSED_MAX_COLOR + 1)
            } else {
                c.max_color
            },
            groups: c.groups + 1,
            particles: c.particles,
            chebyshev: h.settings.chebyshev_rho > 0.0,
            particles_total: c.particles_total,
            triangles: c.triangles,
            contacts: c.contacts,
            dual: c.dual,
            sweeps: c.sweeps,
        }
    }

    /// The world was built with a soft-body arena.
    pub fn has_soft(&self) -> bool {
        self.soft.is_some()
    }

    pub fn soft_host(&self) -> &SoftHost {
        self.soft
            .as_ref()
            .expect("soft host (WgpuSim::new_with_soft)")
    }

    /// Spawn a soft vehicle (particles, node colliders, beams and, with wheels,
    /// its rigid core carrying the raycast wheels and drivetrain).
    pub fn add_soft_vehicle(
        &mut self,
        desc: &SoftVehicleDesc,
        position: [f32; 3],
        rotation: [f32; 4],
        opts: &SpawnOptions,
    ) -> Result<SoftHandle, String> {
        let mut soft = self
            .soft
            .take()
            .ok_or("soft host (WgpuSim::new_with_soft)")?;
        let mut vehicles = self.vehicles.take();
        let r = soft.add(self, vehicles.as_mut(), desc, position, rotation, opts);
        self.vehicles = vehicles;
        self.soft = Some(soft);
        self.manifolds_valid = false;
        r
    }

    pub fn set_soft_settings(&mut self, settings: SoftSettings) {
        let mut soft = self.soft.take().expect("soft host");
        soft.set_settings(self, settings);
        self.soft = Some(soft);
    }

    /// Register a thin static obstacle (sphere or capsule collider) that soft
    /// vehicle triangles collide with.
    pub fn add_soft_obstacle(&mut self, collider: u32) -> Result<(), String> {
        let mut soft = self.soft.take().expect("soft host");
        let r = soft.add_obstacle(self, collider);
        self.soft = Some(soft);
        r
    }

    /// Steering input of a soft vehicle's hydros (−1..1).
    pub fn set_soft_steer(&mut self, h: SoftHandle, steer: f32) {
        let mut soft = self.soft.take().expect("soft host");
        soft.set_steer(self, h, steer);
        self.soft = Some(soft);
    }

    /// Current beam records of a soft vehicle (GPU readback).
    pub fn read_soft_beams(&self, h: SoftHandle) -> Vec<engine_softbody::model::Beam> {
        self.soft_host().read_beams(self, h)
    }

    /// Particle states of a soft vehicle (GPU readback).
    pub fn read_soft_particles(&self, h: SoftHandle) -> Vec<BodyState> {
        let e = self.soft_host().entry(h);
        self.read_body_range(e.first_body, e.particles)
    }

    // ---------------------------------------------------------------------
    // Vehicles (slang/kernels/vehicle_step.slang)
    // ---------------------------------------------------------------------

    fn with_vehicles<R>(&mut self, f: impl FnOnce(&mut VehicleHost, &mut Self) -> R) -> R {
        let mut host = self.vehicles.take().expect("vehicle host");
        let r = f(&mut host, self);
        self.vehicles = Some(host);
        r
    }

    pub fn vehicle_host(&self) -> &VehicleHost {
        self.vehicles.as_ref().expect("vehicle host")
    }

    /// Spawn a vehicle (chassis + parked wheel/part bodies) at a chassis pose.
    pub fn add_vehicle(
        &mut self,
        desc: &VehicleDesc,
        position: [f32; 3],
        rotation: [f32; 4],
    ) -> Result<VehicleHandle, String> {
        self.with_vehicles(|h, sim| h.add_vehicle(sim, desc, position, rotation))
    }

    pub fn set_vehicle_input(&mut self, v: VehicleHandle, input: VehicleInput) {
        self.with_vehicles(|h, sim| h.set_input(sim, v, input));
    }

    pub fn set_functional_state(&mut self, v: VehicleHandle, state: FunctionalState) {
        self.with_vehicles(|h, sim| h.set_functional_state(sim, v, state));
    }

    pub fn detach_wheel(&mut self, v: VehicleHandle, wheel: u32) {
        self.with_vehicles(|h, sim| h.detach_wheel(sim, v, wheel));
    }

    pub fn disable_wheel(&mut self, v: VehicleHandle, wheel: u32) {
        self.with_vehicles(|h, sim| h.disable_wheel(sim, v, wheel));
    }

    pub fn detach_part(&mut self, v: VehicleHandle, part: u32) {
        self.with_vehicles(|h, sim| h.detach_part(sim, v, part));
    }

    pub fn disable_part(&mut self, v: VehicleHandle, part: u32) {
        self.with_vehicles(|h, sim| h.disable_part(sim, v, part));
    }

    pub fn add_wheel(&mut self, v: VehicleHandle, wheel: &WheelDesc) -> Result<u32, String> {
        self.with_vehicles(|h, sim| h.add_wheel(sim, v, wheel))
    }

    pub fn set_wheel_params(&mut self, v: VehicleHandle, wheel: u32, desc: &WheelDesc) {
        self.with_vehicles(|h, sim| h.set_wheel_params(sim, v, wheel, desc));
    }

    /// Wheel probes scan every collider instead of walking the broadphase grid
    /// (a reference oracle; the grid walk is the default).
    pub fn set_vehicle_full_scan(&mut self, on: bool) {
        self.with_vehicles(|h, sim| {
            h.full_scan_queries = on;
            let header = h.header();
            sim.write_slots(0, &header);
        });
    }

    pub fn wake_vehicle(&mut self, v: VehicleHandle) {
        self.with_vehicles(|h, sim| h.wake(sim, v));
    }

    pub fn vehicle_state(&self, v: VehicleHandle) -> VehicleState {
        self.vehicle_host().read_state(self, v)
    }

    /// The vehicle pool (binding 31), for hosts that copy vehicle state with
    /// each step ([`Self::vehicle_state_slots`]).
    pub fn vehicle_pool_buffer(&self) -> &wgpu::Buffer {
        &self.bufs[31]
    }

    /// The 16-byte pool slots `(first, count)` holding `v`'s state: its record,
    /// then its wheels.
    pub fn vehicle_state_slots(&self, v: VehicleHandle) -> [(u32, u32); 2] {
        self.vehicle_host().state_slots(v)
    }

    /// `v`'s state from copies of its [`Self::vehicle_state_slots`].
    pub fn decode_vehicle_state(
        &self,
        v: VehicleHandle,
        vehicle: &[[u32; 4]],
        wheels: &[[u32; 4]],
    ) -> VehicleState {
        self.vehicle_host().decode_state(v, vehicle, wheels)
    }

    /// Vehicle events since the previous call (severing, functional changes,
    /// contact and slide transitions).
    pub fn poll_vehicle_events(&mut self) -> Vec<VehicleEvent> {
        self.with_vehicles(|h, sim| h.poll_events(sim))
    }

    /// Joints that broke since the previous call (read from the event ring).
    pub fn poll_joint_breaks(&mut self) -> Vec<JointBreak> {
        let words: Vec<u32> = self.read_buffer_range(
            21,
            u64::from(EVENT_RING_BASE) * 4,
            (4 + 4 * EVENT_RING_CAPACITY) as usize,
        );
        let mut out = Vec::new();
        let lost = decode_joint_breaks(&words, &mut self.events_seen, &mut out);
        if lost > 0 {
            eprintln!("event ring overflow: {lost} events lost");
        }
        out
    }

    /// Vehicle part / wheel mounts that broke since the last call (event ring).
    pub fn poll_mount_breaks(&mut self) -> Vec<MountBreak> {
        let words: Vec<u32> = self.read_buffer_range(
            21,
            u64::from(EVENT_RING_BASE) * 4,
            (4 + 4 * EVENT_RING_CAPACITY) as usize,
        );
        let mut out = Vec::new();
        let lost = decode_mount_breaks(&words, &mut self.mount_events_seen, &mut out);
        if lost > 0 {
            eprintln!("event ring overflow: {lost} mount events lost");
        }
        out
    }

    /// What each part's and wheel's mount carried on the last step (`vehicle_loads`).
    pub fn vehicle_mount_loads(&self, v: VehicleHandle) -> Vec<engine_vehicle::MountLoad> {
        self.vehicle_host().read_mount_loads(self, v)
    }

    /// Soft-body beams that broke since the last call (event ring readback).
    /// Beam breaks since the last poll. Prefer [`Self::poll_soft_events`], which
    /// also reports the pieces they cut loose; use one or the other (both read
    /// the same cursor).
    pub fn poll_beam_breaks(&mut self) -> Vec<engine_softbody::BeamBreak> {
        let words: Vec<u32> = self.read_buffer_range(
            21,
            u64::from(EVENT_RING_BASE) * 4,
            (4 + 4 * EVENT_RING_CAPACITY) as usize,
        );
        let mut out = Vec::new();
        let lost = engine_softbody::decode_beam_breaks(
            &words,
            &mut self.beam_events_seen,
            EVENT_RING_CAPACITY,
            &mut out,
        );
        if lost > 0 {
            eprintln!("event ring overflow: {lost} beam events lost");
        }
        out
    }

    /// The wgpu device and queue, for integrations that draw from the
    /// simulation's buffers (`body_buffer`) without a readback.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// The event ring (binding 21 from `EVENT_RING_BASE`): buffer, byte offset and
    /// byte size, for hosts that copy it into their own readback with each step.
    pub fn event_ring_range(&self) -> (&wgpu::Buffer, u64, u64) {
        (
            &self.bufs[21],
            u64::from(EVENT_RING_BASE) * 4,
            u64::from(4 + 4 * EVENT_RING_CAPACITY) * 4,
        )
    }

    /// Every event in a copy of the event ring (`event_ring_range`) since the last
    /// poll: joint, mount and beam breaks and the soft pieces those cut loose. It
    /// advances the same cursors as `poll_joint_breaks`, `poll_mount_breaks` and
    /// `poll_soft_events`, so a host uses this or those. `lost` counts records
    /// overwritten before they were read (soft bodies are then resynchronised).
    pub fn ring_events(&mut self, words: &[u32]) -> RingEvents {
        let mut joint_breaks = Vec::new();
        let lost_joints = decode_joint_breaks(words, &mut self.events_seen, &mut joint_breaks);
        let mut mount_breaks = Vec::new();
        let lost_mounts =
            decode_mount_breaks(words, &mut self.mount_events_seen, &mut mount_breaks);
        let soft = self.soft_events_from(words);
        RingEvents {
            joint_breaks,
            mount_breaks,
            lost: lost_joints.max(lost_mounts).max(soft.lost),
            soft,
        }
    }

    fn soft_events_from(&mut self, words: &[u32]) -> SoftEvents {
        let mut breaks = Vec::new();
        let lost = engine_softbody::decode_beam_breaks(
            words,
            &mut self.beam_events_seen,
            EVENT_RING_CAPACITY,
            &mut breaks,
        );
        let mut pieces = Vec::new();
        if self.soft.is_some() {
            if lost > 0 {
                let n = self.soft.as_ref().map_or(0, |h| h.entries.len());
                for s in 0..n {
                    let h = engine_softbody::SoftHandle(s as u32);
                    let beams = self.read_soft_beams(h);
                    pieces.extend(self.soft.as_mut().unwrap().sync_broken(h, &beams));
                }
            } else {
                pieces = self.soft.as_mut().unwrap().note_breaks(&breaks);
            }
        }
        SoftEvents {
            breaks,
            pieces,
            lost,
        }
    }

    /// Soft-body destruction events since the last poll: beam breaks, and the
    /// pieces they cut loose (`SoftHost::note_breaks`). After an event-ring
    /// overflow every soft body is resynchronised from a beam readback, so no
    /// piece is missed.
    pub fn poll_soft_events(&mut self) -> SoftEvents {
        let words: Vec<u32> = self.read_buffer_range(
            21,
            u64::from(EVENT_RING_BASE) * 4,
            (4 + 4 * EVENT_RING_CAPACITY) as usize,
        );
        self.soft_events_from(&words)
    }

    /// Whether soft body `h` is in rigid mode right now (`SoftSettings::rigid_mode`):
    /// riding its core with the particle solve skipped.
    pub fn read_soft_rigid(&self, h: SoftHandle) -> bool {
        let l = self.soft_host().capacity.layout();
        let slot = l.body_base + engine_softbody::BODY_STRIDE * h.0 + 3;
        let w: Vec<u32> = self.read_buffer_range(32, u64::from(slot) * 16, 4);
        w[0] == 1
    }

    /// A soft body's damage: beams bent and broken, plastic work, and the
    /// per-node deformation from its rest shape (rigid motion removed).
    pub fn read_soft_damage(&self, h: SoftHandle) -> engine_softbody::SoftDamage {
        let beams = self.read_soft_beams(h);
        let rest: Vec<glam::Vec3> = self
            .soft_host()
            .entry(h)
            .desc
            .nodes
            .iter()
            .map(|n| glam::Vec3::from_array(n.position))
            .collect();
        let now: Vec<glam::Vec3> = self
            .read_soft_particles(h)
            .iter()
            .map(|b| glam::Vec3::from_array(b.position))
            .collect();
        let detached = self.soft_host().entry(h).detached.clone();
        engine_softbody::damage_summary(&beams, Some((&rest, &now)), Some(&detached))
    }

    /// Batched scene ray casts against the current poses.
    /// Write a batch of ray queries for [`Self::encode_ray_queries`] (no
    /// readback). At most the vehicle pool's `max_rays`.
    pub fn write_ray_queries(&mut self, rays: &[Ray]) -> anyhow::Result<()> {
        let max = self.vehicle_host().max_rays();
        anyhow::ensure!(
            rays.len() as u32 <= max,
            "{} ray queries exceed VehicleCapacity::max_rays ({max})",
            rays.len()
        );
        self.build_all_bounds_if_dirty();
        self.with_vehicles(|h, sim| h.write_rays(sim, rays));
        // The next step runs even if everything sleeps, so its frame carries
        // the hits (a step with nothing awake changes nothing).
        self.wake_pending = true;
        Ok(())
    }

    /// Trace the written rays against the current poses, into `enc` (after a
    /// step's dispatches). Hits land in [`Self::ray_query_slots`] of the pool.
    pub fn encode_ray_queries(&self, enc: &mut wgpu::CommandEncoder) {
        let rays = self.vehicle_host().ray_count();
        if rays == 0 {
            return;
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ray queries"),
            timestamp_writes: None,
        });
        self.disp(
            &mut pass,
            "build_aabbs",
            u64::from(self.collider_count.max(1)),
            None,
        );
        self.disp(&mut pass, "raycast_batch", u64::from(rays) * 64, None);
    }

    /// The pool slots `(first, count)` holding the written rays' hits.
    pub fn ray_query_slots(&self) -> (u32, u32) {
        self.vehicle_host().ray_slots()
    }

    /// Hits from a copy of [`Self::ray_query_slots`].
    pub fn decode_ray_hits(&self, slots: &[[u32; 4]]) -> Vec<Option<RayHit>> {
        self.vehicle_host().decode_ray_hits(slots)
    }

    pub fn raycast_batch(&mut self, rays: &[Ray]) -> Vec<Option<RayHit>> {
        if rays.is_empty() {
            return Vec::new();
        }
        self.build_all_bounds_if_dirty();
        self.with_vehicles(|h, sim| h.write_rays(sim, rays));
        self.write_host_uniforms();
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rays"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rays"),
                timestamp_writes: None,
            });
            self.disp(
                &mut pass,
                "build_aabbs",
                u64::from(self.collider_count.max(1)),
                None,
            );
            self.disp(&mut pass, "raycast_batch", rays.len() as u64 * 64, None);
        }
        self.queue.submit([enc.finish()]);
        self.vehicle_host().read_ray_hits(self)
    }
}

impl SoftBackend for WgpuSim {
    fn write_soft_slots(&mut self, slot: u32, data: &[[u32; 4]]) {
        if !data.is_empty() {
            self.queue.write_buffer(
                &self.bufs[32],
                u64::from(slot) * 16,
                bytemuck::cast_slice(data),
            );
        }
    }

    fn read_soft_slots(&self, slot: u32, count: u32) -> Vec<[u32; 4]> {
        self.read_buffer_range(32, u64::from(slot) * 16, count as usize)
    }

    fn host_body(&self, index: u32) -> BodyState {
        self.host_bodies[index as usize]
    }

    fn host_collider(&self, index: u32) -> Collider {
        self.host_cols[index as usize]
    }

    fn joint_from_desc(&self, desc: &JointDesc) -> Joint {
        engine_exec::rigid_host::joint_from_desc(desc, &self.host_bodies, &self.body_reach)
    }
}

impl VehicleBackend for WgpuSim {
    fn body_count(&self) -> u32 {
        self.body_count
    }

    fn body_capacity(&self) -> Option<(u32, u32)> {
        Some((self.capacity.max_bodies, self.capacity.max_colliders))
    }

    fn joint_count(&self) -> u32 {
        self.joint_count
    }

    fn append_joints(&mut self, joints: &[engine_schema::Joint]) {
        if joints.is_empty() {
            return;
        }
        assert!(
            self.joint_count + joints.len() as u32 <= self.capacity.max_joints,
            "joint capacity exhausted"
        );
        let stride = std::mem::size_of::<engine_schema::Joint>() as u64;
        self.queue.write_buffer(
            &self.bufs[5],
            u64::from(self.joint_count) * stride,
            bytemuck::cast_slice(joints),
        );
        self.joint_count += joints.len() as u32;
    }

    fn collider_count(&self) -> u32 {
        self.collider_count
    }

    fn append_bodies(&mut self, bodies: &[BodyState]) {
        self.add_bodies(bodies);
    }

    fn append_colliders(&mut self, colliders: &[Collider]) {
        self.add_colliders(colliders);
    }

    fn write_body(&mut self, index: u32, body: &BodyState) {
        self.mark_rest_stale();
        let stride = std::mem::size_of::<BodyState>() as u64;
        self.queue
            .write_buffer(&self.bufs[0], u64::from(index) * stride, bytes_of(body));
        self.queue.write_buffer(
            &self.bufs[0],
            (u64::from(self.capacity.max_bodies) + u64::from(index)) * stride,
            bytes_of(body),
        );
        self.host_bodies[index as usize] = *body;
    }

    fn write_collider(&mut self, index: u32, collider: &Collider) {
        self.mark_rest_stale();
        self.queue.write_buffer(
            &self.bufs[2],
            u64::from(index) * std::mem::size_of::<Collider>() as u64,
            bytes_of(collider),
        );
        if !same_sizes(&self.host_cols[index as usize..=index as usize], std::slice::from_ref(collider)) {
            self.hier_geometry = None;
        }
        self.host_cols[index as usize] = *collider;
    }

    fn write_slots(&mut self, slot: u32, data: &[[u32; 4]]) {
        if !data.is_empty() {
            self.queue.write_buffer(
                &self.bufs[31],
                u64::from(slot) * 16,
                bytemuck::cast_slice(data),
            );
        }
    }

    fn write_curve_points(&mut self, byte_offset: u64, points: &[[f32; 2]]) {
        self.queue
            .write_buffer(&self.bufs[31], byte_offset, bytemuck::cast_slice(points));
    }

    fn read_slots(&self, slot: u32, count: u32) -> Vec<[u32; 4]> {
        self.read_buffer_range(31, u64::from(slot) * 16, count as usize)
    }
}

#[path = "gpu_host_state.rs"]
mod host_state;
#[path = "gpu_terrain.rs"]
mod terrain;
pub use terrain::TerrainStepReport;
#[path = "gpu_terrain_watch.rs"]
mod terrain_watch;
pub(crate) use terrain::terrain_buffer;
pub use terrain_watch::{TerrainStrike, TerrainWatch};
#[path = "gpu_characters.rs"]
mod characters;
#[path = "gpu_replay.rs"]
pub mod replay;
pub use replay::{KernelReplayOptions, KernelReplayReport, ReplayedDispatch};
pub use characters::{CharacterHandle, MotionEvent};
pub use host_state::{SimSnapshot, StateMeasure};

#[cfg(test)]
#[path = "gpu_tests.rs"]
mod tests;

/// [`WgpuSim::poll_soft_events`] result.
/// Everything in the event ring since the last poll ([`WgpuSim::ring_events`]).
#[derive(Clone, Debug, Default)]
pub struct RingEvents {
    pub joint_breaks: Vec<JointBreak>,
    pub mount_breaks: Vec<MountBreak>,
    pub soft: SoftEvents,
    /// Records overwritten before they were read (the largest loss of any kind).
    pub lost: u32,
}

#[derive(Clone, Debug, Default)]
pub struct SoftEvents {
    pub breaks: Vec<engine_softbody::BeamBreak>,
    pub pieces: Vec<engine_softbody::PieceDetached>,
    /// Records overwritten in the event ring before this poll (bodies were
    /// resynchronised from a readback).
    pub lost: u32,
}

/// Whether two runs of colliders have the same shapes and sizes, one for one (what the
/// hierarchical grid's kept geometry depends on).
fn same_sizes(a: &[Collider], b: &[Collider]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.shape == y.shape && x.params == y.params)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod prewarm_tests {
    use super::{prewarm_one, PrewarmCounts};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn a_build_that_panics_counts_as_done_and_failed() {
        let (counts, tries) = (PrewarmCounts::default(), AtomicUsize::new(0));
        prewarm_one("k", 7, || { tries.fetch_add(1, Ordering::SeqCst); panic!("Compilation failed"); }, &counts);
        assert_eq!(counts.done.load(Ordering::SeqCst), 1, "a failed build still finishes");
        assert_eq!(counts.failed.load(Ordering::SeqCst), 1, "and is reported");
        assert_eq!(tries.load(Ordering::SeqCst), 2, "after one retry");
        let errors = counts.errors.lock().unwrap();
        assert_eq!(errors.len(), 2, "each attempt's error is kept");
        assert!(errors[0].contains("kernel 'k' (7 bytes of WGSL)") && errors[0].contains("attempt 1 of 2"));
        assert!(errors[1].ends_with("Compilation failed"), "with the platform's text: {}", errors[1]);
    }

    #[test]
    fn a_transient_failure_is_retried() {
        let (counts, tries) = (PrewarmCounts::default(), AtomicUsize::new(0));
        prewarm_one("k", 7, || { if tries.fetch_add(1, Ordering::SeqCst) == 0 { panic!("transient {}", 1); } }, &counts);
        assert_eq!((counts.done.load(Ordering::SeqCst), counts.failed.load(Ordering::SeqCst)), (1, 0));
        assert_eq!(counts.errors.lock().unwrap().len(), 1, "the failed attempt is still reported");
    }
}
