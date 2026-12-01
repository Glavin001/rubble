//! `MetalSim`: native Metal replay of the shared rigid step graph.
//!
//! Same buffers, host words and command list as the WebGPU host
//! (`engine_exec::rigid_plan`), with kernels compiled Slang → MSL in the
//! browser's `ENGINE_WGSL` layout (build.rs `rigid_kernels`), so a measured win
//! lands on both hosts at once. Steps are pipelined: each step's host inputs go
//! to a ring slot and reach the GPU through blit copies inside its own command
//! buffer, and last step's counts are forwarded GPU-side (no readback).

use engine_exec::rigid_plan::{
    self, Cmd, StepInputs, StepModes, BIND_COUNT, COUNTER_UPLOAD, PASS_ALIGN,
};
use engine_exec::ExecError;
use engine_schema::*;
use metal::*;
use std::collections::VecDeque;

mod table {
    pub struct RigidKernel {
        pub entry: &'static str,
        pub msl: &'static str,
        pub threads: [u32; 3],
        /// (Metal `[[buffer(n)]]`, shared `BIND(slot)`)
        pub binds: &'static [(u32, u32)],
    }
    include!(concat!(env!("OUT_DIR"), "/rigid_kernels.rs"));
}
pub(crate) use table::RigidKernel;
use table::RIGID_KERNELS;

/// Bindings a terrain-capable host allocates: the rigid plan's
/// ([`BIND_COUNT`]), the unused pose outputs (34-36), the terrain pool
/// (37-51), the look-ahead (52), the render surface (53, a placeholder) and
/// the native fast paths' scratch (54).
pub(crate) const HOST_BINDINGS: usize = engine_terrain::layout::MPM_WATCH_BINDING + 3;

/// Host-upload ring slots (steps in flight before the host waits).
const RING: usize = 4;
/// Per-slot layout: scratch words (256 B), host uniform (256 B), counters
/// (128 B), colour counts/degrees (512 B).
const SLOT_BYTES: u64 = 256 + 256 + 128 + 512;
const UP_SCRATCH: u64 = 0;
const UP_HOST: u64 = 256;
const UP_COUNTERS: u64 = 512;
const UP_COLORS: u64 = 640;

pub(crate) fn shared(device: &Device, size: u64) -> Buffer {
    let buf = device.new_buffer(size.max(4), MTLResourceOptions::StorageModeShared);
    unsafe { std::ptr::write_bytes(buf.contents() as *mut u8, 0, size.max(4) as usize) };
    buf
}

pub(crate) fn write(buf: &Buffer, offset: u64, bytes: &[u8]) {
    assert!(offset as usize + bytes.len() <= buf.length() as usize);
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            (buf.contents() as *mut u8).add(offset as usize),
            bytes.len(),
        )
    };
}

/// What a compute encoder already has bound (pipeline, (slot, offset) per index).
pub(crate) struct EncodeState {
    pub(crate) pipeline: Option<usize>,
    pub(crate) bound: [Option<(u32, u64)>; 32],
}

impl EncodeState {
    pub(crate) fn new() -> Self {
        Self { pipeline: None, bound: [None; 32] }
    }
}

/// GPU execution time of a completed command buffer (`GPUEndTime - GPUStartTime`).
#[allow(unexpected_cfgs)] // objc 0.2 msg_send! checks a cargo-clippy feature
/// A dispatch's debug-group name: the plan's kernel, its entry when another, the pass
/// and the invocations (direct dispatches).
fn dispatch_label(kernel: &str, entry: &str, pass: u32, threads: Option<u64>) -> String {
    let mut s = kernel.to_string();
    if entry != kernel {
        s.push_str(&format!(" ({entry})"));
    }
    if pass != 0 {
        s.push_str(&format!(" pass {pass}"));
    }
    match threads {
        Some(t) => s.push_str(&format!(" x{t}")),
        None => s.push_str(" indirect"),
    }
    s
}

pub(crate) fn gpu_ms(cb: &CommandBufferRef) -> f64 {
    use metal::foreign_types::ForeignTypeRef;
    use objc::{msg_send, sel, sel_impl};
    let obj = cb.as_ptr() as *mut objc::runtime::Object;
    // SAFETY: MTLCommandBuffer responds to both selectors once completed.
    let (start, end): (f64, f64) = unsafe { (msg_send![obj, GPUStartTime], msg_send![obj, GPUEndTime]) };
    (end - start) * 1000.0
}

/// Workgroup grid for `threads` invocations at 64 per group, rows of 32768
/// (must agree with Slang's dispatchIndex).
pub(crate) fn groups(threads: u64) -> (u64, u64) {
    let g = threads.max(1).div_ceil(64);
    (g.min(32768), g.div_ceil(32768))
}

pub struct MetalSim {
    pub(crate) device: Device,
    pub(crate) queue: CommandQueue,
    chip: String,
    pipes: Vec<ComputePipelineState>,
    pub(crate) bufs: Vec<Buffer>,
    upload: Buffer,
    capacity: WorldCapacity,
    params: AvbdParams,
    modes: StepModes,
    body_count: u32,
    collider_count: u32,
    host_bodies: Vec<BodyState>,
    /// CCD / kinematic bodies uploaded (the motion passes of the step graph).
    motion: rigid_plan::MotionInputs,
    pub(crate) host_cols: Vec<Collider>,
    /// Some collider is a heightfield: its pairs take the convex stages.
    has_height_field: bool,
    /// Hull-arena records binding 18 holds.
    hull_records_capacity: u32,
    grid_levels: u32,
    sleep_island_rounds: u32,
    last_counters: StepCounters,
    steps_done: u32,
    contacts_parity: u32,
    pub(crate) in_flight: VecDeque<CommandBuffer>,
    ring: usize,
    /// Per-phase command buffers of a profiled step (`step_profiled`).
    profiling: bool,
    profile_cbs: Vec<(&'static str, CommandBuffer)>,
    kernel_cache: std::cell::RefCell<std::collections::HashMap<&'static str, usize>>,
    /// Steps the counters in `last_counters` describe.
    counted_steps: u32,
    /// `RUBBLE_CAPTURE_STEP`: the step written to a `.gputrace` (crate::profile).
    capture: Option<crate::profile::CaptureRequest>,
    /// Completed command buffers' GPU intervals, while [`Self::set_gpu_log`] is on.
    gpu_log: Option<Vec<crate::profile::GpuSpan>>,
    /// The terrain pool (`terrain_enable`), its kernels and pending writes.
    pub(crate) terrain: Option<crate::terrain::MetalTerrain>,
    /// Fast math for terrain kernels (`ENGINE_FAST_MATH`, `ENGINE_STRICT_KERNELS`).
    pub(crate) fast_math: (bool, Vec<String>),
    /// The next rigid step applies impulse records the terrain appended.
    pub(crate) terrain_impulses_pending: bool,
    /// Fast paths the next `terrain_enable` builds (`ENGINE_TERRAIN_CAPS` by default).
    pub(crate) terrain_caps: crate::terrain::TerrainCaps,
}

impl MetalSim {
    /// Persistent-contact world with every default the WebGPU host ships.
    pub fn new(capacity: WorldCapacity) -> anyhow::Result<Self> {
        crate::profile::prepare_env();
        let device = Device::system_default().ok_or_else(|| anyhow::anyhow!("no Metal device"))?;
        let queue = device.new_command_queue();
        let chip = device.name().to_string();
        let sizes = rigid_plan::buffer_sizes(&capacity, true, true);
        let mut bufs: Vec<Buffer> = sizes
            .iter()
            .enumerate()
            .map(|(i, &size)| {
                let b = shared(&device, size);
                b.set_label(&format!("rigid {i}"));
                b
            })
            .collect();
        assert_eq!(bufs.len(), BIND_COUNT);
        // Placeholders until terrain_enable sizes the terrain pool.
        bufs.extend((BIND_COUNT..HOST_BINDINGS).map(|_| shared(&device, 256)));
        // Metal's default math mode, as wgpu's Metal backend compiles the same
        // kernels (MTLCompileOptions defaults): fast math on. ENGINE_FAST_MATH=off
        // compiles strict IEEE; ENGINE_STRICT_KERNELS=a,b keeps those strict.
        let fast = std::env::var("ENGINE_FAST_MATH").as_deref() != Ok("off");
        // Collision geometry stays strict IEEE by default: with fast math in the
        // narrowphase a wall-smash brick tunnelled through the ground slab.
        let strict: Vec<String> = std::env::var("ENGINE_STRICT_KERNELS")
            .unwrap_or_else(|_| "narrowphase,convex_".into())
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let pipes = RIGID_KERNELS
            .iter()
            .map(|k| {
                let fast_math = fast && !strict.iter().any(|s| k.entry.starts_with(s.as_str()));
                let lib = crate::profile::new_library(&device, k.msl, k.entry, fast_math)?;
                let func = lib
                    .get_function(k.entry, None)
                    .map_err(|e| anyhow::anyhow!("function {}: {e}", k.entry))?;
                device
                    .new_compute_pipeline_state_with_function(&func)
                    .map_err(|e| anyhow::anyhow!("pipeline {}: {e}", k.entry))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        write(&bufs[22], 0, &rigid_plan::pass_table());
        let mats = [Material {
            friction: 0.5,
            restitution: 0.0,
            contact_offset: 0.01,
            _pad: 0.0,
        }; 64];
        write(&bufs[3], 0, bytemuck::cast_slice(&mats));
        // Every arena starts with the unit cube that box-versus-hull pairs reuse.
        let arena = engine_schema::convex::HullArena::new();
        write(&bufs[18], 0, bytemuck::cast_slice(arena.records()));
        let modes = StepModes {
            compact_contacts: true,
            persistent_contacts: true,
            manifold_insert: true,
            copy_reuse: true,
            split_np: true,
            listed_persist: true,
            carry_rest: true,
            local_repair: true,
            grid_split: true,
            sparse_start: 32,
            color_headroom: Some(4),
            color_round_headroom: Some(2),
            // Off by default: `ENGINE_PRIMAL=colours[:T]` solves the colours under T
            // bodies in the single-workgroup tail (same results).
            primal_tail_below: rigid_plan::primal_tail_below_from(
                std::env::var("ENGINE_PRIMAL").ok().as_deref(),
            ),
            ..StepModes::default()
        };
        let hull_records_capacity = (sizes[18] / 16) as u32;
        let upload = shared(&device, SLOT_BYTES * RING as u64);
        Ok(Self {
            device,
            queue,
            chip,
            pipes,
            bufs,
            upload,
            capacity,
            params: AvbdParams::default(),
            modes,
            body_count: 0,
            collider_count: 0,
            host_bodies: Vec::new(),
            motion: rigid_plan::MotionInputs::default(),
            host_cols: Vec::new(),
            has_height_field: false,
            hull_records_capacity,
            grid_levels: 0,
            sleep_island_rounds: 8,
            last_counters: StepCounters::default(),
            steps_done: 0,
            contacts_parity: 0,
            in_flight: VecDeque::new(),
            ring: 0,
            profiling: false,
            profile_cbs: Vec::new(),
            kernel_cache: Default::default(),
            counted_steps: 0,
            capture: crate::profile::CaptureRequest::from_env(),
            gpu_log: None,
            terrain: None,
            fast_math: (fast, strict),
            terrain_impulses_pending: false,
            terrain_caps: crate::terrain::TerrainCaps::from_env(),
        })
    }

    pub fn chip(&self) -> &str {
        &self.chip
    }

    pub fn params(&self) -> AvbdParams {
        self.params
    }

    /// The primal tail from the first colour under `below` bodies (0: off;
    /// `StepModes::primal_tail_below`, `ENGINE_PRIMAL=colours:T`). Same results.
    pub fn set_primal_tail_below(&mut self, below: u32) {
        self.modes.primal_tail_below = below.min(0xFFFF);
    }

    /// Last step's first small colour + 1 as the next plan reads it (StepCounters byte
    /// 76; 0: not known), for a replay planned as a step after one with the tail on.
    pub fn set_plan_tail_hint(&mut self, first_plus_one: u32) {
        self.last_counters._pad3 = first_plus_one;
    }

    pub fn set_params(&mut self, params: AvbdParams) {
        self.params = params;
    }

    pub fn set_materials(&mut self, mats: &[Material]) {
        assert!(mats.len() <= 64, "the material table holds 64 entries");
        self.wait_all();
        write(&self.bufs[3], 0, bytemuck::cast_slice(mats));
    }

    /// Append bodies (current and previous halves of binding 0).
    pub fn add_bodies(&mut self, bodies: &[BodyState]) -> std::ops::Range<u32> {
        self.wait_all();
        let start = self.body_count;
        let count = bodies.len() as u32;
        assert!(
            count <= self.capacity.max_bodies - start,
            "body upload exceeds capacity"
        );
        let stride = std::mem::size_of::<BodyState>() as u64;
        let bytes = bytemuck::cast_slice(bodies);
        write(&self.bufs[0], u64::from(start) * stride, bytes);
        write(
            &self.bufs[0],
            u64::from(self.capacity.max_bodies + start) * stride,
            bytes,
        );
        self.host_bodies.extend_from_slice(bodies);
        let (ccd, kinematic) = engine_exec::rigid_host::body_motion_flags(bodies);
        self.motion.ccd |= ccd;
        self.motion.kinematic |= kinematic;
        self.body_count += count;
        start..self.body_count
    }

    pub fn add_colliders(&mut self, colliders: &[Collider]) -> std::ops::Range<u32> {
        self.wait_all();
        let start = self.collider_count;
        let count = colliders.len() as u32;
        assert!(
            count <= self.capacity.max_colliders - start,
            "collider upload exceeds capacity"
        );
        assert!(
            colliders
                .iter()
                .all(|c| c.shape != ShapeType::ConvexHull as u32),
            "MetalSim: convex hulls are not wired yet"
        );
        // Heightfield pairs take the convex stages (convex_classify); their
        // samples live in the hull arena (add_height_field, sync_hulls).
        self.has_height_field |= colliders
            .iter()
            .any(|c| c.shape == ShapeType::HeightField as u32);
        write(
            &self.bufs[2],
            u64::from(start) * std::mem::size_of::<Collider>() as u64,
            bytemuck::cast_slice(colliders),
        );
        self.host_cols.extend_from_slice(colliders);
        self.collider_count += count;
        start..self.collider_count
    }

    /// A static heightfield collider (`field`, its frame at `pos`, `rot`) on a
    /// body of its own; its samples go into `arena` and up to binding 18.
    /// Returns (body, collider).
    pub fn add_height_field(
        &mut self,
        arena: &mut engine_schema::convex::HullArena,
        field: &engine_schema::heightfield::HeightField,
        pos: glam::Vec3,
        rot: glam::Quat,
        material: u32,
    ) -> Result<(u32, u32), engine_schema::heightfield::HeightFieldError> {
        let base = arena.insert_height_field(field)?;
        let support = engine_exec::rigid_host::height_field_support(pos, rot);
        let body = self.add_bodies(std::slice::from_ref(&support)).start;
        let collider = self
            .add_colliders(&[engine_exec::rigid_host::height_field_collider(body, base, field, material)])
            .start;
        self.sync_hulls(arena);
        Ok((body, collider))
    }

    /// Upload the hull arena (binding 18), growing the buffer to the next power
    /// of two of records when it no longer fits.
    pub fn sync_hulls(&mut self, arena: &engine_schema::convex::HullArena) {
        self.wait_all();
        let needed = arena.len() as u32;
        if needed > self.hull_records_capacity {
            let records = needed.next_power_of_two();
            let grown = shared(&self.device, u64::from(records) * 16);
            grown.set_label("rigid 18");
            self.bufs[18] = grown;
            self.hull_records_capacity = records;
        }
        write(&self.bufs[18], 0, bytemuck::cast_slice(arena.records()));
    }

    /// The collider record `id` as uploaded.
    pub fn collider(&self, id: u32) -> Collider {
        self.host_cols[id as usize]
    }

    /// A static body's surface changed under its contacts (terrain activation
    /// and bake): contact reuse must not keep manifolds made against the old
    /// surface, so its generation becomes this step.
    pub(crate) fn mark_surface_moved(&mut self, body: u32) {
        let at = u64::from(body) * std::mem::size_of::<BodyState>() as u64
            + std::mem::offset_of!(BodyState, generation) as u64;
        // The rigid steps in flight read binding 0; the write lands after them.
        self.wait_all();
        write(&self.bufs[0], at, bytemuck::bytes_of(&self.steps_done));
        if let Some(b) = self.host_bodies.get_mut(body as usize) {
            b.generation = self.steps_done;
        }
    }

    /// `n` words of binding `slot` from word `first` (waits for the GPU), as
    /// `WgpuSim::read_words`.
    pub fn read_words(&mut self, slot: usize, first: u64, n: usize) -> Vec<u32> {
        self.wait_all();
        let buf = &self.bufs[slot];
        assert!(4 * (first as usize + n) <= buf.length() as usize);
        unsafe {
            std::slice::from_raw_parts((buf.contents() as *const u32).add(first as usize), n)
                .to_vec()
        }
    }

    fn reuse_on(&self) -> bool {
        (self.params.flags & FLAG_REUSE_CONTACTS) != 0
    }

    fn step_modes(&self) -> StepModes {
        let reuse = self.reuse_on();
        StepModes {
            manifold_insert: self.modes.manifold_insert && reuse,
            // Convex kernels emit heightfield contacts after narrowphase's
            // persist list: those scenes take the full persistence scan.
            listed_persist: self.modes.listed_persist && !self.has_height_field,
            ..self.modes
        }
    }

    fn record_hash(&self) -> bool {
        self.reuse_on()
    }

    fn step_inputs(&self, m: &StepModes) -> StepInputs {
        let prev_n = self
            .last_counters
            .contact_count
            .min(self.capacity.max_contacts)
            .max(256);
        StepInputs {
            body_count: self.body_count,
            collider_count: self.collider_count,
            joint_count: 0,
            joint_hash_slots: engine_schema::joint_hash_size(0),
            has_convex: false,
            has_height_field: self.has_height_field,
            // No event shapes on Metal (the World API runs on wgpu).
            soil: false,
            reuse_contacts: self.reuse_on(),
            max_colors: self.capacity.max_colors,
            iterations: self.params.iterations,
            sleep_time: self.params.sleep_time,
            sleep_island_rounds: self.sleep_island_rounds,
            grid_hash_words: rigid_plan::grid_hash_words(
                &self.capacity,
                self.collider_count,
                m.grid_split,
                false,
            ),
            warm_hash_words: u64::from(rigid_plan::warm_hash_slots(
                &self.capacity,
                self.body_count,
                prev_n,
                self.record_hash(),
            )) * if self.record_hash() { 4 } else { 1 },
            steps_done: self.steps_done,
            last: self.last_counters,
            vehicle_count: 0,
            wheel_count: 0,
            motion: rigid_plan::MotionInputs {
                look_ahead: self.params.flags & engine_schema::FLAG_SPEC_VELOCITY != 0,
                impulses: self.terrain_impulses_pending,
                ..self.motion
            },
            soft: Default::default(),
            command_count: 0,
            guidance: false,
            guide_slots: 0,
            explosion_count: 0,
            post_stabilize: self.params.flags & engine_schema::FLAG_POST_STAB != 0,
        }
    }

    /// Encode and commit one step without waiting.
    pub fn step_submit(&mut self) -> Result<(), ExecError> {
        // Skip only when the counters describe the latest step: pipelined steps
        // leave them stale until `drain`.
        if self.steps_done > 0
            && self.counted_steps == self.steps_done
            && self.last_counters.awake_count == 0
            && self.body_count > 0
            && !self.terrain_impulses_pending
        {
            self.counted_steps += 1;
            self.steps_done += 1;
            return Ok(());
        }
        let capture = self.capture.clone().filter(|c| c.step == self.steps_done);
        if let Some(c) = &capture {
            self.wait_all();
            if let Err(e) = crate::profile::begin_capture(&self.queue, &c.out) {
                eprintln!("rubble: no GPU capture: {e}");
            }
        }
        let (cmds, base) = self.prepare_step()?;
        let labels = crate::profile::labels_enabled();
        let phase_of = if labels {
            crate::profile::phases_of(&cmds, |c| match *c {
                Cmd::Phase { name } => Some(name),
                _ => None,
            })
        } else {
            Vec::new()
        };

        let mut cb = self.queue.new_command_buffer().to_owned();
        if labels {
            cb.set_label(&format!("rubble step {}", self.steps_done));
        }
        let blit = cb.new_blit_command_encoder();
        if labels {
            blit.set_label("uploads and counter copies");
        }
        // Host words and uniform first: the plan's copies then forward last
        // step's GPU counts into the uniform and reset the counters.
        blit.copy_from_buffer(&self.upload, base + UP_SCRATCH, &self.bufs[21], 0, 256);
        blit.copy_from_buffer(
            &self.upload,
            base + UP_HOST,
            &self.bufs[6],
            0,
            std::mem::size_of::<rigid_plan::HostUniforms>() as u64,
        );
        blit.copy_from_buffer(&self.upload, base + UP_COLORS, &self.bufs[17], 0, 512);
        for c in &cmds {
            if let Cmd::Copy {
                src,
                src_offset,
                dst,
                dst_offset,
                size,
            } = *c
            {
                let (from, offset) = if src == COUNTER_UPLOAD {
                    (&self.upload, base + UP_COUNTERS + u64::from(src_offset))
                } else {
                    (&self.bufs[src as usize], u64::from(src_offset))
                };
                blit.copy_from_buffer(
                    from,
                    offset,
                    &self.bufs[dst as usize],
                    u64::from(dst_offset),
                    u64::from(size),
                );
            }
        }
        blit.end_encoding();
        let begin = |cb: &CommandBufferRef| {
            let desc = ComputePassDescriptor::new();
            desc.set_dispatch_type(MTLDispatchType::Serial);
            cb.compute_command_encoder_with_descriptor(desc).to_owned()
        };
        let mut e = begin(&cb);
        let mut st = EncodeState::new();
        // Labels: the open phase group of the encoder.
        let mut group: Option<&'static str> = None;
        for (at, c) in cmds.iter().enumerate() {
            if labels && matches!(c, Cmd::Dispatch { .. } | Cmd::Indirect { .. }) && group != Some(phase_of[at]) {
                if group.is_some() {
                    e.pop_debug_group();
                }
                e.push_debug_group(phase_of[at]);
                group = Some(phase_of[at]);
            }
            match *c {
                Cmd::Copy { .. } => {}
                // Profiling: one command buffer per phase, timed by the GPU.
                Cmd::Phase { name } => {
                    if self.profiling {
                        if group.take().is_some() {
                            e.pop_debug_group();
                        }
                        e.end_encoding();
                        cb.commit();
                        self.profile_cbs.push((name, cb));
                        cb = self.queue.new_command_buffer().to_owned();
                        e = begin(&cb);
                        st = EncodeState::new();
                    }
                }
                Cmd::Dispatch {
                    kernel,
                    threads,
                    pass,
                } => {
                    let k = self.bind(&e, &mut st, kernel, pass, false)?;
                    let (x, y) = groups(threads);
                    if labels {
                        e.push_debug_group(&dispatch_label(kernel, k.entry, pass, Some(threads)));
                    }
                    e.dispatch_thread_groups(MTLSize::new(x, y, 1), Self::threads(k));
                    if labels {
                        e.pop_debug_group();
                    }
                }
                Cmd::Indirect { kernel, slot, pass } => {
                    let k = self.bind(&e, &mut st, kernel, pass, true)?;
                    if labels {
                        e.push_debug_group(&dispatch_label(kernel, k.entry, pass, None));
                    }
                    e.dispatch_thread_groups_indirect(
                        &self.bufs[23],
                        u64::from(slot) * 12,
                        Self::threads(k),
                    );
                    if labels {
                        e.pop_debug_group();
                    }
                }
            }
        }
        if group.is_some() {
            e.pop_debug_group();
        }
        e.end_encoding();
        cb.commit();
        if let Some(c) = &capture {
            cb.wait_until_completed();
            crate::profile::end_capture(&c.out);
        }
        self.in_flight.push_back(cb);
        self.terrain_impulses_pending = false;
        self.contacts_parity ^= 1;
        self.steps_done = self.steps_done.saturating_add(1);
        Ok(())
    }

    /// The step's host words into a ring slot and its command list: (commands, the
    /// slot's byte offset in the upload buffer).
    fn prepare_step(&mut self) -> Result<(Vec<Cmd>, u64), ExecError> {
        // No hulls on MetalSim (asserted at upload): the uniform grid, or the
        // hierarchical one when its large list overflows (rigid_host, as every host).
        let (cell, levels, _) = engine_exec::rigid_host::choose_grid(&self.host_cols, &self.host_bodies, None, false, 0.0);
        self.params.grid_cell_size = cell;
        self.grid_levels = levels;
        // A ring slot is reused only after the step that last used it finished.
        while self.in_flight.len() >= RING {
            let cb = self.in_flight.pop_front().unwrap();
            cb.wait_until_completed();
            self.log_gpu(&cb, "step");
        }
        let m = self.step_modes();
        let i = self.step_inputs(&m);
        let s = rigid_plan::host_words(
            &self.capacity,
            &m,
            &i,
            &rigid_plan::HostState {
                contacts_parity: self.contacts_parity,
                grid_levels: self.grid_levels,
                has_filters: false,
                record_hash: self.record_hash(),
                np_defer_limit: 0,
                persist_list_limit: 0,
            },
        );
        let base = self.ring as u64 * SLOT_BYTES;
        self.ring = (self.ring + 1) % RING;
        write(&self.upload, base + UP_SCRATCH, bytemuck::cast_slice(&s));
        let host = rigid_plan::host_uniforms(&self.params, &s);
        write(&self.upload, base + UP_HOST, bytemuck::bytes_of(&host));
        write(
            &self.upload,
            base + UP_COUNTERS,
            bytemuck::bytes_of(&rigid_plan::step_counters(&i)),
        );
        write(&self.upload, base + UP_COLORS, &[0u8; 512]);
        Ok((rigid_plan::encode_step(&m, &i, false, true), base))
    }

    fn threads(k: &RigidKernel) -> MTLSize {
        MTLSize::new(
            u64::from(k.threads[0]),
            u64::from(k.threads[1]),
            u64::from(k.threads[2]),
        )
    }

    /// Kernel table index of a logical plan name (resolved once per name).
    fn kernel_index(&self, logical: &'static str) -> Result<usize, ExecError> {
        if let Some(&idx) = self.kernel_cache.borrow().get(logical) {
            return Ok(idx);
        }
        let entry = rigid_plan::resolve_entry(logical, true);
        let idx = RIGID_KERNELS
            .iter()
            .position(|k| k.entry == entry)
            .ok_or_else(|| ExecError::Backend(format!("MetalSim: no kernel {entry}")))?;
        self.kernel_cache.borrow_mut().insert(logical, idx);
        Ok(idx)
    }

    /// Bind a kernel's pipeline and buffers, skipping whatever the encoder
    /// already holds (each objc call costs ~1 µs; a step makes hundreds).
    fn bind(
        &self,
        e: &ComputeCommandEncoderRef,
        st: &mut EncodeState,
        logical: &'static str,
        pass: u32,
        indirect: bool,
    ) -> Result<&'static RigidKernel, ExecError> {
        let idx = self.kernel_index(logical)?;
        let k = &RIGID_KERNELS[idx];
        if st.pipeline != Some(idx) {
            e.set_compute_pipeline_state(&self.pipes[idx]);
            st.pipeline = Some(idx);
        }
        for &(index, slot) in k.binds {
            let want = if slot == 22 {
                (slot, u64::from(pass) * PASS_ALIGN)
            } else if slot == 23 && indirect {
                (u32::MAX, 0)
            } else {
                (slot, 0)
            };
            let at = index as usize;
            if st.bound[at] == Some(want) {
                continue;
            }
            st.bound[at] = Some(want);
            if want.0 == u32::MAX {
                // Never bind the indirect buffer as a resource of the dispatch it sizes.
                e.set_buffer(u64::from(index), None, 0);
            } else {
                e.set_buffer(u64::from(index), Some(&self.bufs[slot as usize]), want.1);
            }
        }
        Ok(k)
    }

    pub(crate) fn wait_all(&mut self) {
        while let Some(cb) = self.in_flight.pop_front() {
            cb.wait_until_completed();
            self.log_gpu(&cb, "step");
        }
    }

    /// Keep each completed step's GPU interval ([`Self::take_gpu_log`]) from now on, or stop.
    pub fn set_gpu_log(&mut self, on: bool) {
        self.gpu_log = on.then(Vec::new);
    }

    /// The GPU intervals of the steps completed since the log was turned on or last taken.
    pub fn take_gpu_log(&mut self) -> Vec<crate::profile::GpuSpan> {
        self.gpu_log.as_mut().map(std::mem::take).unwrap_or_default()
    }

    fn log_gpu(&mut self, cb: &CommandBufferRef, label: &str) {
        if let Some(log) = &mut self.gpu_log {
            let (start_s, end_s) = crate::profile::gpu_interval(cb);
            log.push(crate::profile::GpuSpan { label: label.to_string(), start_s, end_s });
        }
    }

    /// Wait for every submitted step and read the counters in place.
    pub fn drain(&mut self) -> Result<StepCounters, ExecError> {
        self.wait_all();
        let c: StepCounters = unsafe { *(self.bufs[7].contents() as *const StepCounters) };
        self.last_counters = c;
        self.counted_steps = self.steps_done;
        if c.overflow_flags != 0 {
            return Err(ExecError::Overflow(c.overflow_flags));
        }
        Ok(c)
    }

    /// One step, waiting for it (tests, probes).
    pub fn step(&mut self) -> Result<StepCounters, ExecError> {
        self.step_submit()?;
        self.drain()
    }

    /// One step with GPU time per phase (ms, summed over the iterations' primal
    /// and dual segments). Splitting the step adds a little submission cost.
    pub fn step_profiled(&mut self) -> Result<Vec<(&'static str, f64)>, ExecError> {
        let mut out: Vec<(&'static str, f64)> = Vec::new();
        for s in self.step_profiled_spans()?.into_iter().filter(|s| s.label != "tail") {
            let ms = (s.end_s - s.start_s) * 1e3;
            match out.iter_mut().find(|(n, _)| *n == s.label) {
                Some(slot) => slot.1 += ms,
                None => out.push((s.label, ms)),
            }
        }
        Ok(out)
    }

    /// One step split into a command buffer per plan phase (as [`Self::step_profiled`]),
    /// each phase's GPU interval in order (a phase that recurs, as the solver's primal
    /// and dual per iteration, appears once per segment). The last span, `tail`, is the
    /// commands after the last phase marker.
    pub fn step_profiled_spans(&mut self) -> Result<Vec<crate::profile::PhaseSpan>, ExecError> {
        self.wait_all();
        self.profiling = true;
        self.profile_cbs.clear();
        let r = self.step_submit();
        self.profiling = false;
        r?;
        // The commands past the last marker went in the step's own command buffer.
        let tail = self.in_flight.back().cloned();
        self.drain()?;
        let mut out = Vec::new();
        for (name, cb) in self.profile_cbs.drain(..).chain(tail.map(|cb| ("tail", cb))) {
            cb.wait_until_completed();
            let (start_s, end_s) = crate::profile::gpu_interval(&cb);
            out.push(crate::profile::PhaseSpan { label: name, start_s, end_s });
        }
        Ok(out)
    }

    /// The next step as replay operations over [`Self::replay_buffers`] (measurement
    /// only: nothing is submitted and the world does not advance; the step's host
    /// words go to a free ring slot). The uploads and the plan's copies come first, as
    /// the step encodes them, then every dispatch in order. Err when every body sleeps
    /// (the step would be skipped).
    pub fn replay_ops(&mut self) -> Result<Vec<crate::profile::ReplayOp>, ExecError> {
        use crate::profile::{writable_buffers, Grid, ReplayDispatch, ReplayOp};
        self.wait_all();
        if self.last_counters.awake_count == 0 && self.steps_done > 0 && self.counted_steps == self.steps_done {
            return Err(ExecError::Backend("replay: every body sleeps; the step would be skipped".into()));
        }
        let (cmds, base) = self.prepare_step()?;
        let phase_of = crate::profile::phases_of(&cmds, |c| match *c {
            Cmd::Phase { name } => Some(name),
            _ => None,
        });
        let upload = self.bufs.len();
        let copy = |src, src_offset, dst, dst_offset, size| ReplayOp::Copy {
            src,
            src_offset,
            dst,
            dst_offset,
            size,
            phase: "upload".into(),
        };
        let mut ops = vec![
            copy(upload, base + UP_SCRATCH, 21, 0, 256),
            copy(upload, base + UP_HOST, 6, 0, std::mem::size_of::<rigid_plan::HostUniforms>() as u64),
            copy(upload, base + UP_COLORS, 17, 0, 512),
        ];
        for c in &cmds {
            if let Cmd::Copy { src, src_offset, dst, dst_offset, size } = *c {
                let (from, offset) = if src == COUNTER_UPLOAD {
                    (upload, base + UP_COUNTERS + u64::from(src_offset))
                } else {
                    (src as usize, u64::from(src_offset))
                };
                ops.push(copy(from, offset, dst as usize, u64::from(dst_offset), u64::from(size)));
            }
        }
        for (at, c) in cmds.iter().enumerate() {
            let (kernel, pass, grid) = match *c {
                Cmd::Dispatch { kernel, threads, pass } => {
                    let (x, y) = groups(threads);
                    (kernel, pass, Grid::Groups(x, y, 1))
                }
                Cmd::Indirect { kernel, slot, pass } => (kernel, pass, Grid::Indirect { buf: 23, offset: u64::from(slot) * 12 }),
                _ => continue,
            };
            let idx = self.kernel_index(kernel)?;
            let k = &RIGID_KERNELS[idx];
            let indirect = matches!(grid, Grid::Indirect { .. });
            let binds = k
                .binds
                .iter()
                .map(|&(index, slot)| {
                    let b = if slot == 22 {
                        Some((22usize, u64::from(pass) * PASS_ALIGN))
                    } else if slot == 23 && indirect {
                        None
                    } else {
                        Some((slot as usize, 0))
                    };
                    (u64::from(index), b)
                })
                .collect();
            ops.push(ReplayOp::Dispatch(Box::new(ReplayDispatch {
                kernel: kernel.to_string(),
                entry: k.entry.to_string(),
                phase: phase_of[at].to_string(),
                pso: self.pipes[idx].clone(),
                group: Self::threads(k),
                grid,
                binds,
                writable: writable_buffers(k.msl, k.entry),
            })));
        }
        Ok(ops)
    }

    /// The buffers [`Self::replay_ops`] indexes: every binding, then the upload ring.
    pub fn replay_buffers(&self) -> Vec<&Buffer> {
        self.bufs.iter().chain(std::iter::once(&self.upload)).collect()
    }

    /// The Metal device and queue (the profiler's replay runs on them).
    pub fn device_queue(&self) -> (&Device, &CommandQueue) {
        (&self.device, &self.queue)
    }

    /// Steps submitted so far.
    pub fn steps_done(&self) -> u32 {
        self.steps_done
    }

    /// Bodies uploaded.
    pub fn body_count(&self) -> u32 {
        self.body_count
    }

    pub fn download_bodies(&mut self) -> Vec<BodyState> {
        self.wait_all();
        let n = self.body_count as usize;
        unsafe {
            std::slice::from_raw_parts(self.bufs[0].contents() as *const BodyState, n).to_vec()
        }
    }
}
