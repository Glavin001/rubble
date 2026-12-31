//! The GPU-resident coupling's contact ingest (`shaders/coupling.slang`,
//! docs/stress-fracture-gpu-resident.md phase 2): an engine's solved contact rows, read
//! on the GPU where the engine left them, as contact manifolds per (GPU chunk, other
//! body), without a host round trip. The engine's buffers are bound as they are (their
//! layouts are engine-schema's `BodyState`, `Collider`, `Contact`, `StepCounters`); the
//! coupling supplies the collider table (`ColliderInfo`).

use crate::fracture::legacy_recorder;
use crate::gpu::{groups, Binding, Gpu, Kernel};
use stress_layout::plan::{self, Buf, Cmd};
use crate::shaders;

// The ingest's records and buffers as data live in stress-layout (`ingest_setup`); this
// host makes, binds and dispatches them.
pub use stress_layout::ingest_setup::{ColliderInfo, Record, KIND_BODY, KIND_SKIP, KIND_STATIC, NONE};
use stress_layout::ingest_setup::{self as setup, table, Bind, Buffer, IngestParams, BODY_BYTES};

/// The engine's buffers the ingest reads.
pub struct EngineBuffers<'a> {
    pub bodies: &'a wgpu::Buffer,
    pub colliders: &'a wgpu::Buffer,
    pub contacts: &'a wgpu::Buffer,
    pub counters: &'a wgpu::Buffer,
    /// The engine's scratch words (its sweep list).
    pub scratch: &'a wgpu::Buffer,
}

/// The coupling module's binding slots (`stress_layout::ingest_setup::BINDINGS`).
const BINDINGS: [Binding; 18] = {
    let mut out = [Binding::Uniform; 18];
    let mut i = 0;
    while i < 18 {
        out[i] = match setup::BINDINGS[i].access() {
            stress_layout::fracture_setup::Access::Uniform => Binding::Uniform,
            stress_layout::fracture_setup::Access::Read => Binding::Storage,
            stress_layout::fracture_setup::Access::ReadWrite => Binding::StorageRw,
        };
        i += 1;
    }
    out
};

pub struct EngineIngest {
    prep_rows: Kernel,
    prep_merge: Kernel,
    prep_awake: Kernel,
    copy_awake: Kernel,
    rows: Kernel,
    /// `ingest_rows_persistent` (`substep_persistent`): built only where the device allows
    /// the storage buffers it binds (9; WebGPU's default is 8).
    rows_persistent: Option<Kernel>,
    clear: Kernel,
    count: Kernel,
    scan: Kernel,
    scan_top: Kernel,
    scan_add: Kernel,
    scatter: Kernel,
    merge: Kernel,
    any: Kernel,
    gate: Kernel,
    /// `ingest_wheels`: built only for an ingest that takes wheels (`with_wheels`).
    wheel_kernel: Option<Kernel>,
    /// Raycast wheels whose loads it takes (`with_wheels`, `wheels`); 0: none.
    max_wheels: u32,
    /// Bound where a pass has no gate (`merge`).
    no_gate: wgpu::Buffer,
    /// Dummy awake list when no awake list is bound.
    no_awake: wgpu::Buffer,
    /// Indirect dispatch args (slot 0: ingest_rows, slot 1: live records, slot 2: copy_awake).
    indirect: wgpu::Buffer,
    max_rows: u32,
    max_substeps: u32,
    max_bodies: u32,
    chunk_count: u32,
    pub start_bodies: wgpu::Buffer,
    pub collider_info: wgpu::Buffer,
    pub records: wgpu::Buffer,
    pub sort: wgpu::Buffer,
    pub manifolds: wgpu::Buffer,
    counts: wgpu::Buffer,
    /// Per substep, the engine's contact rows (`ingest_rows`; `record_live`).
    row_counts: wgpu::Buffer,
    /// The parameters and bind groups of recent passes, by their parameters and the buffers
    /// they bind: a steady frame creates and uploads nothing.
    cache: std::sync::Mutex<Vec<Cached>>,
    /// Per block of 1024 chunks, the scan's block totals and starts (`ingest_scan`).
    scan_blocks: wgpu::Buffer,
}

/// One pass's parameters and bind groups (`EngineIngest::cache`).
struct Cached {
    key: [u32; 8],
    buffers: Vec<wgpu::Buffer>,
    binds: Vec<wgpu::BindGroup>,
}

/// Passes kept in the cache (substeps, and the merge).
const CACHED: usize = 16;

impl EngineIngest {
    /// An ingest for up to `max_substeps` engine substeps per frame of up to `max_rows`
    /// contact rows each, into `chunk_count` GPU chunks, for an engine of `max_bodies`
    /// bodies; `colliders` is the collider table (indexed by engine collider id).
    pub fn new(gpu: &Gpu, max_rows: u32, max_substeps: u32, max_bodies: u32, chunk_count: u32, colliders: &[ColliderInfo]) -> EngineIngest {
        EngineIngest::with_wheels(gpu, max_rows, max_substeps, max_bodies, chunk_count, colliders, 0)
    }

    /// `new`, taking the loads of up to `max_wheels` raycast wheels (the engine's wheel
    /// capacity; [`EngineIngest::wheels`]).
    pub fn with_wheels(gpu: &Gpu, max_rows: u32, max_substeps: u32, max_bodies: u32, chunk_count: u32, colliders: &[ColliderInfo], max_wheels: u32) -> EngineIngest {
        assert!(max_wheels <= max_rows, "ingest: {max_wheels} wheels, {max_rows} rows a substep");
        let k = |e: &str| gpu.compute(&shaders::COUPLING, e, &BINDINGS);
        // Every buffer as the set-up describes it, in `Buffer::ALL` order.
        let mut made: Vec<Option<wgpu::Buffer>> = setup::setup(max_rows, max_substeps, max_bodies, chunk_count, colliders).iter().map(|spec| Some(crate::fracture::make(gpu, spec))).collect();
        let mut take = |b: Buffer| made[Buffer::ALL.iter().position(|&a| a == b).expect("an ingest buffer")].take().expect("set up once");
        EngineIngest {
            prep_rows: k("ingest_prep_rows"),
            prep_merge: k("ingest_prep_merge"),
            prep_awake: k("ingest_prep_awake"),
            copy_awake: k("ingest_copy_awake"),
            rows: k("ingest_rows"),
            rows_persistent: gpu.entry_fits(&shaders::COUPLING, "ingest_rows_persistent").then(|| k("ingest_rows_persistent")),
            clear: k("ingest_clear"),
            count: k("ingest_count"),
            scan: k("ingest_scan"),
            scan_top: k("ingest_scan_blocks"),
            scan_add: k("ingest_scan_add"),
            scatter: k("ingest_scatter"),
            // The plan's merge entry, or the host's option in its place (`plan::ingest::merge_kernel`).
            merge: k(plan::ingest::merge_kernel()),
            any: k("ingest_any"),
            gate: k("ingest_gate"),
            wheel_kernel: (max_wheels > 0).then(|| k("ingest_wheels")),
            max_wheels,
            no_gate: take(Buffer::NoGate),
            no_awake: take(Buffer::NoAwake),
            indirect: take(Buffer::Indirect),
            max_rows,
            max_substeps,
            max_bodies,
            chunk_count,
            start_bodies: take(Buffer::StartBodies),
            collider_info: take(Buffer::ColliderInfo),
            records: take(Buffer::Records),
            sort: take(Buffer::Sort),
            manifolds: take(Buffer::Manifolds),
            counts: take(Buffer::Counts),
            row_counts: take(Buffer::RowCounts),
            cache: std::sync::Mutex::new(Vec::new()),
            scan_blocks: take(Buffer::ScanBlocks),
        }
    }

    /// The bind groups of `kernels` over `params` (made by `make` on a miss), cached by `key` and
    /// every buffer bound.
    #[allow(clippy::too_many_arguments)]
    fn binds(&self, gpu: &Gpu, kernels: &[&Kernel], key: [u32; 8], e: &EngineBuffers, gate: &wgpu::Buffer, awake: &wgpu::Buffer, solver_points: &wgpu::Buffer, vehicle_pool: &wgpu::Buffer, make: impl FnOnce() -> IngestParams) -> Vec<wgpu::BindGroup> {
        let buffers: Vec<wgpu::Buffer> = [e.contacts, e.colliders, e.bodies, &self.start_bodies, e.counters, &self.collider_info, &self.records, &self.sort, &self.manifolds, &self.counts, &self.row_counts, &self.scan_blocks, gate, awake, solver_points, vehicle_pool]
            .into_iter()
            .cloned()
            .collect();
        let mut cache = self.cache.lock().unwrap();
        if let Some(i) = cache.iter().position(|c| c.key == key && c.buffers == buffers) {
            let hit = cache.remove(i);
            let binds = hit.binds.clone();
            cache.insert(0, hit);
            return binds;
        }
        let params = gpu.uniform("ingest params", &make());
        let binds: Vec<wgpu::BindGroup> = kernels.iter().map(|k| self.bind(gpu, k, &params, e, gate, awake, solver_points, vehicle_pool)).collect();
        cache.insert(0, Cached { key, buffers, binds: binds.clone() });
        cache.truncate(CACHED);
        binds
    }

    pub fn chunk_count(&self) -> u32 {
        self.chunk_count
    }

    /// Diagnostic (the set-up's check, `tests/fracture_setup.rs`): every buffer the ingest
    /// owns, by its set-up id (`stress_layout::ingest_setup::Buffer::ALL` order).
    #[doc(hidden)]
    pub fn owned_buffers(&self) -> Vec<(Buffer, &wgpu::Buffer)> {
        Buffer::ALL.iter().map(|&b| (b, self.own(b))).collect()
    }

    /// The ingest's own buffer `b`.
    fn own(&self, b: Buffer) -> &wgpu::Buffer {
        match b {
            Buffer::NoGate => &self.no_gate,
            Buffer::StartBodies => &self.start_bodies,
            Buffer::ColliderInfo => &self.collider_info,
            Buffer::Records => &self.records,
            Buffer::Sort => &self.sort,
            Buffer::Manifolds => &self.manifolds,
            Buffer::Counts => &self.counts,
            Buffer::RowCounts => &self.row_counts,
            Buffer::ScanBlocks => &self.scan_blocks,
            Buffer::NoAwake => &self.no_awake,
            Buffer::Indirect => &self.indirect,
        }
    }

    /// The per-substep row counts (`ingest_rows` writes slot k's; a host writing its own
    /// records into a slot writes that slot's count).
    pub fn row_counts_buffer(&self) -> &wgpu::Buffer {
        &self.row_counts
    }

    /// The rows and bodies it was made for (`new`).
    pub fn capacity(&self) -> (u32, u32) {
        (self.max_rows, self.max_bodies)
    }

    /// Room for `max_substeps` substeps per frame: only the per-substep buffers are made
    /// anew (records, their sort and manifolds); the collider table and the rest stay.
    pub fn grow_substeps(&mut self, gpu: &Gpu, max_substeps: u32) {
        if max_substeps <= self.max_substeps {
            return;
        }
        let [records, sort, manifolds] = setup::per_substep(self.max_rows, max_substeps, self.chunk_count).map(|spec| crate::fracture::make(gpu, &spec));
        (self.records, self.sort, self.manifolds) = (records, sort, manifolds);
        self.max_substeps = max_substeps;
    }

    /// Replace the collider table (a layout change on either side).
    pub fn set_colliders(&mut self, gpu: &Gpu, colliders: &[ColliderInfo]) {
        self.collider_info = gpu.storage_into("ingest collider info", table(colliders), Some(&self.collider_info));
    }

    /// `set_colliders` into a table with room for `capacity` colliders (the GPU keeps the
    /// rest current: colliders.rs): the entries past the host's are left as they are.
    pub fn set_colliders_with_room(&mut self, gpu: &Gpu, colliders: &[ColliderInfo], capacity: u32) {
        let bytes = setup::table_bytes(colliders.len(), capacity);
        if self.collider_info.size() < bytes {
            self.collider_info = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ingest collider info"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        gpu.write_buffer(&self.collider_info, 0, bytemuck::cast_slice(table(colliders)));
    }

    #[allow(clippy::too_many_arguments)]
    fn bind(&self, gpu: &Gpu, kernel: &Kernel, params: &wgpu::Buffer, e: &EngineBuffers, gate: &wgpu::Buffer, awake: &wgpu::Buffer, solver_points: &wgpu::Buffer, vehicle_pool: &wgpu::Buffer) -> wgpu::BindGroup {
        // The slots in `stress_layout::ingest_setup::BINDINGS` order.
        let buffers: [&wgpu::Buffer; 18] = std::array::from_fn(|i| match setup::BINDINGS[i] {
            Bind::Params => params,
            Bind::Contacts | Bind::ContactMeta => e.contacts,
            Bind::Colliders => e.colliders,
            Bind::Bodies => e.bodies,
            Bind::Counters => e.counters,
            Bind::Gate => gate,
            Bind::AwakeList => awake,
            Bind::SolverPoints => solver_points,
            Bind::VehiclePool => vehicle_pool,
            b => self.own(b.own().expect("the ingest's own")),
        });
        gpu.bind(&kernel.group, &buffers)
    }

    /// What the ingest was made for (the plan's lists are sized by it).
    pub fn dims(&self) -> plan::ingest::Dims {
        plan::ingest::Dims { max_rows: self.max_rows, max_substeps: self.max_substeps, max_bodies: self.max_bodies, chunk_count: self.chunk_count }
    }

    /// The plan's commands (`stress_layout::plan::ingest`), in order. `gate`: the
    /// fracture's sizes and their indirect copy, for a merge behind the quiet gate.
    /// `awake`, `solver_points`: the engine's, for the passes that read them.
    #[allow(clippy::too_many_arguments)]
    fn replay(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, cmds: &[Cmd], e: &EngineBuffers, gate: Option<(&wgpu::Buffer, &wgpu::Buffer)>, awake: Option<&wgpu::Buffer>, solver_points: Option<&wgpu::Buffer>, vehicle_pool: Option<&wgpu::Buffer>) {
        const ENTRIES: [&str; 16] = [
            "ingest_prep_rows",
            "ingest_prep_merge",
            "ingest_prep_awake",
            "ingest_copy_awake",
            "ingest_rows",
            "ingest_rows_persistent",
            "ingest_clear",
            "ingest_count",
            "ingest_scan",
            "ingest_scan_blocks",
            "ingest_scan_add",
            "ingest_scatter",
            "ingest_merge",
            "ingest_any",
            "ingest_gate",
            "ingest_wheels",
        ];
        let kernels = [Some(&self.prep_rows), Some(&self.prep_merge), Some(&self.prep_awake), Some(&self.copy_awake), Some(&self.rows), self.rows_persistent.as_ref(), Some(&self.clear), Some(&self.count), Some(&self.scan), Some(&self.scan_top), Some(&self.scan_add), Some(&self.scatter), Some(&self.merge), Some(&self.any), Some(&self.gate), self.wheel_kernel.as_ref()];
        // The kernels this ingest built, and each entry's place among them (its bind group).
        let built: Vec<&Kernel> = kernels.iter().flatten().copied().collect();
        let mut place = [usize::MAX; 16];
        let mut n = 0;
        for (k, kernel) in kernels.iter().enumerate() {
            if kernel.is_some() {
                place[k] = n;
                n += 1;
            }
        }
        let index = |entry: &str| {
            let k = ENTRIES.iter().position(|e| *e == entry).expect("ingest entry");
            assert!(kernels[k].is_some(), "ingest: {entry} was not built (ingest_rows_persistent needs 9 storage buffers a stage, ingest_wheels an ingest with wheels)");
            k
        };
        let mut binds: Vec<wgpu::BindGroup> = Vec::new();
        let mut i = 0;
        while i < cmds.len() {
            let cmd = cmds[i];
            i += 1;
            match cmd {
                Cmd::Params { words, .. } => {
                    binds = self.binds(gpu, &built, words, e, gate.map_or(&self.no_gate, |g| g.0), awake.unwrap_or(&self.no_awake), solver_points.unwrap_or(&self.no_awake), vehicle_pool.unwrap_or(&self.no_awake), || bytemuck::cast(words));
                }
                Cmd::Copy { src, src_offset, dst, dst_offset, size } => {
                    let buffer = |b: Buf| match b {
                        Buf::EngineBodies => e.bodies,
                        Buf::StartBodies => &self.start_bodies,
                        Buf::RowCounts => &self.row_counts,
                        Buf::IngestIndirect => &self.indirect,
                        Buf::Sizes => gate.expect("a gated merge").0,
                        Buf::Args => gate.expect("a gated merge").1,
                        _ => unreachable!("{b:?}: not the ingest's"),
                    };
                    encoder.copy_buffer_to_buffer(buffer(src), src_offset, buffer(dst), dst_offset, size);
                }
                Cmd::Pass { label, .. } => {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label, timestamp_writes: None });
                    while let Some(&cmd) = cmds.get(i) {
                        let (entry, args, offset) = match cmd {
                            Cmd::Groups { entry, groups, .. } => {
                                let k = index(entry);
                                pass.set_pipeline(&built[place[k]].pipeline);
                                pass.set_bind_group(0, &binds[place[k]], &[]);
                                pass.dispatch_workgroups(groups, 1, 1);
                                i += 1;
                                continue;
                            }
                            Cmd::Indirect { entry, arg, .. } => (entry, gate.expect("a gated merge").1, 12 * arg),
                            Cmd::IndirectAt { entry, args: Buf::IngestIndirect, offset, .. } => (entry, &self.indirect, offset),
                            _ => break,
                        };
                        let k = index(entry);
                        pass.set_pipeline(&built[place[k]].pipeline);
                        pass.set_bind_group(0, &binds[place[k]], &[]);
                        pass.dispatch_workgroups_indirect(args, offset);
                        i += 1;
                    }
                }
                _ => unreachable!("not an ingest command: {cmd:?}"),
            }
        }
    }

    /// The frame's start: the engine's bodies as they are now (closing speeds use them).
    pub fn begin_frame(&self, encoder: &mut wgpu::CommandEncoder, e: &EngineBuffers) {
        self.begin_frame_live(encoder, e, self.max_bodies);
    }

    /// Snapshot only `[0, live_bodies)` into `start_bodies` (skipping unused capacity slots).
    pub fn begin_frame_live(&self, encoder: &mut wgpu::CommandEncoder, e: &EngineBuffers, live_bodies: u32) {
        if !legacy_recorder() {
            for cmd in plan::ingest::begin_frame_live(&self.dims(), live_bodies) {
                let Cmd::Copy { src_offset, dst_offset, size, .. } = cmd else { unreachable!("the frame's start is a copy") };
                encoder.copy_buffer_to_buffer(e.bodies, src_offset, &self.start_bodies, dst_offset, size);
            }
            return;
        }
        let count = live_bodies.min(self.max_bodies);
        if count > 0 {
            encoder.copy_buffer_to_buffer(e.bodies, 0, &self.start_bodies, 0, BODY_BYTES * count as u64);
        }
    }

    /// Active-scaled frame start: copies only `awake_list[0..counters[0]]` via indirect GPU
    /// dispatch when `!full_sync`, or `[0, live_bodies)` on initial/dirty/split syncs.
    pub fn begin_frame_active(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, e: &EngineBuffers, awake_list: &wgpu::Buffer, live_bodies: u32, full_sync: bool) {
        if full_sync {
            self.begin_frame_live(encoder, e, live_bodies);
            return;
        }
        if !legacy_recorder() {
            return self.replay(gpu, encoder, &plan::ingest::begin_frame_active(&self.dims()), e, None, Some(awake_list), None, None);
        }
        let binds = self.binds(gpu, &[&self.prep_awake, &self.copy_awake], [2, 0, 0, 0, 0, 0, 0, 0], e, &self.no_gate, awake_list, &self.no_awake, &self.no_awake, || self.params(0, 0, 0.0));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ingest prep awake"), timestamp_writes: None });
            pass.set_pipeline(&self.prep_awake.pipeline);
            pass.set_bind_group(0, &binds[0], &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.row_counts, 520 * 4, &self.indirect, 24, 12);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ingest copy awake"), timestamp_writes: None });
            pass.set_pipeline(&self.copy_awake.pipeline);
            pass.set_bind_group(0, &binds[1], &[]);
            pass.dispatch_workgroups_indirect(&self.indirect, 24);
        }
    }

    fn params(&self, row_offset: u32, substep: u32, h: f64) -> IngestParams {
        let p = IngestParams {
            row_offset,
            max_rows: self.max_rows,
            substep,
            chunk_count: self.chunk_count,
            record_count: 2 * self.max_rows * self.max_substeps,
            max_bodies: self.max_bodies,
            h: h as f32,
            gate: 0,
        };
        p
    }

    /// One engine substep's rows (the step just encoded or submitted before this):
    /// its records, at slot `substep`, dispatched indirectly over live `contact_count`.
    pub fn substep(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, e: &EngineBuffers, row_offset: u32, substep: u32, h: f64) {
        self.substep_inner(gpu, encoder, e, None, row_offset, substep, h);
    }

    /// Same as [`Self::substep`] for worlds using `ContactStorage::Persistent` (`e.contacts`
    /// holds 32 B `ContactMeta`, `solver_points` holds 64 B `SolverPoint`).
    pub fn substep_persistent(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, e: &EngineBuffers, solver_points: &wgpu::Buffer, row_offset: u32, substep: u32, h: f64) {
        self.substep_inner(gpu, encoder, e, Some(solver_points), row_offset, substep, h);
    }

    fn substep_inner(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, e: &EngineBuffers, solver_points: Option<&wgpu::Buffer>, row_offset: u32, substep: u32, h: f64) {
        assert!(substep < self.max_substeps, "ingest: {substep} substeps, room for {}", self.max_substeps);
        if !legacy_recorder() {
            return self.replay(gpu, encoder, &plan::ingest::substep(&self.dims(), row_offset, substep, h as f32, solver_points.is_some()), e, None, None, solver_points, None);
        }
        let (rows_kernel, mode_key, sp_buf) = match solver_points {
            Some(sp) => (self.rows_persistent.as_ref().expect("ingest: ingest_rows_persistent needs 9 storage buffers a stage; this device allows fewer"), 3u32, sp),
            None => (&self.rows, 0u32, &self.no_awake),
        };
        let key = [mode_key, row_offset, substep, (h as f32).to_bits(), 0, 0, 0, 0];
        let binds = self.binds(gpu, &[&self.prep_rows, rows_kernel], key, e, &self.no_gate, &self.no_awake, sp_buf, &self.no_awake, || self.params(row_offset, substep, h));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ingest prep rows"), timestamp_writes: None });
            pass.set_pipeline(&self.prep_rows.pipeline);
            pass.set_bind_group(0, &binds[0], &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.row_counts, 512 * 4, &self.indirect, 0, 12);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ingest rows"), timestamp_writes: None });
            pass.set_pipeline(&rows_kernel.pipeline);
            pass.set_bind_group(0, &binds[1], &[]);
            pass.dispatch_workgroups_indirect(&self.indirect, 0);
        }
    }

    /// The loads of the engine's raycast wheels over its step of `h` s (W5,
    /// `ingest_wheels`), from `vehicle_pool` (the engine's, engine-schema `vehicle.rs`), as
    /// substep slot `slot`'s records: a merge of `slot + 1` substeps takes them. Nothing
    /// without wheels (`with_wheels`).
    pub fn wheels(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, e: &EngineBuffers, vehicle_pool: &wgpu::Buffer, slot: u32, h: f64) {
        if self.max_wheels == 0 {
            return;
        }
        let cmds = plan::ingest::wheels(&self.dims(), slot, h as f32, self.max_wheels);
        if !legacy_recorder() {
            return self.replay(gpu, encoder, &cmds, e, None, None, None, Some(vehicle_pool));
        }
        let key = [4, 0, slot, (h as f32).to_bits(), 0, 0, 0, 0];
        let wheel_kernel = self.wheel_kernel.as_ref().expect("an ingest with wheels");
        let binds = self.binds(gpu, &[wheel_kernel], key, e, &self.no_gate, &self.no_awake, &self.no_awake, vehicle_pool, || self.params(0, slot, h));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ingest wheels"), timestamp_writes: None });
        pass.set_pipeline(&wheel_kernel.pipeline);
        pass.set_bind_group(0, &binds[0], &[]);
        pass.dispatch_workgroups(groups(self.max_wheels as usize, 64), 1, 1);
    }

    /// The wheels it takes (`with_wheels`).
    pub fn max_wheels(&self) -> u32 {
        self.max_wheels
    }

    /// [`Self::merge`] of substep 0 and the first `rows` rows of substep 1 (a host's own
    /// records there, at most `rows`): the dispatches cover only those records.
    pub fn merge_with_rows(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, e: &EngineBuffers, rows: u32) {
        assert!(self.max_substeps >= 2, "ingest: no second substep slot");
        self.merge_records(gpu, encoder, e, 2 * self.max_rows + 2 * rows.min(self.max_rows), 2 + rows, None);
    }

    /// The frame's manifolds, from the records of `substeps` substeps (the rest of the
    /// slots cleared).
    pub fn merge(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, e: &EngineBuffers, substeps: u32) {
        let records = if substeps == 0 { 0 } else { 2 * self.max_rows * substeps };
        self.merge_records(gpu, encoder, e, records, substeps, None);
    }

    /// [`Self::merge`] (or, with `rows`, [`Self::merge_with_rows`]) behind the quiet gate
    /// (`coupling.slang` `ingest_gate`): `sizes` is the fracture's indirect sizes with the
    /// gate's slots from `slot`, `args` their copy the dispatches read. On a quiet frame the
    /// merge dispatches no group: what it would write is already there.
    #[allow(clippy::too_many_arguments)]
    pub fn merge_gated(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, e: &EngineBuffers, substeps: u32, rows: Option<u32>, sizes: &wgpu::Buffer, args: &wgpu::Buffer, slot: u32) {
        let gate = Some((sizes, args, slot));
        match rows {
            Some(rows) => {
                assert!(self.max_substeps >= 2, "ingest: no second substep slot");
                self.merge_records(gpu, encoder, e, 2 * self.max_rows + 2 * rows.min(self.max_rows), 2 + rows, gate);
            }
            None => {
                let records = if substeps == 0 { 0 } else { 2 * self.max_rows * substeps };
                self.merge_records(gpu, encoder, e, records, substeps, gate);
            }
        }
    }

    fn merge_records(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, e: &EngineBuffers, record_count: u32, key: u32, gate: Option<(&wgpu::Buffer, &wgpu::Buffer, u32)>) {
        if !legacy_recorder() {
            let cmds = plan::ingest::merge(&self.dims(), record_count, gate.map(|g| g.2));
            return self.replay(gpu, encoder, &cmds, e, gate.map(|g| (g.0, g.1)), None, None, None);
        }
        let substeps = key;
        // Only the substeps run are merged, and in each only its rows (`record_live`): the
        // rest of the records is never read, so nothing is cleared.
        let params = IngestParams {
            row_offset: 0,
            max_rows: self.max_rows,
            substep: 0,
            chunk_count: self.chunk_count,
            record_count,
            max_bodies: self.max_bodies,
            h: 0.0,
            gate: gate.map_or(0, |g| g.2),
        };
        let n = self.chunk_count as usize;
        let kernels = [&self.clear, &self.count, &self.scan, &self.scan_top, &self.scan_add, &self.scatter, &self.merge, &self.any, &self.gate, &self.prep_merge];
        let sizes = [groups(2 * n, 64), 0, groups(n, 1024), 1, groups(n, 64), 0, groups(n, 64)];
        // The gate's slots of each pass (`coupling.slang` `GATE_IG_*`).
        let slots = [2u64, 3, 4, 5, 6, 3, 6];
        let binds = self.binds(gpu, &kernels, [1, gate.map_or(0, |g| 1 + g.2), record_count, 0, substeps, 0, 0, 0], e, gate.map_or(&self.no_gate, |g| g.0), &self.no_awake, &self.no_awake, &self.no_awake, || params);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ingest prep merge"), timestamp_writes: None });
            pass.set_pipeline(&self.prep_merge.pipeline);
            pass.set_bind_group(0, &binds[9], &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.row_counts, 516 * 4, &self.indirect, 12, 12);
        if let Some((sizes, args, _)) = gate {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ingest gate"), timestamp_writes: None });
                pass.set_pipeline(&self.any.pipeline);
                pass.set_bind_group(0, &binds[7], &[]);
                pass.dispatch_workgroups_indirect(&self.indirect, 12);
                pass.set_pipeline(&self.gate.pipeline);
                pass.set_bind_group(0, &binds[8], &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(sizes, 0, args, 0, args.size());
        }
        // All 7 merge passes run inside a single compute pass (WebGPU inserts storage barriers).
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ingest merge"), timestamp_writes: None });
        for i in 0..7 {
            pass.set_pipeline(&kernels[i].pipeline);
            pass.set_bind_group(0, &binds[i], &[]);
            match gate {
                Some((_, args, slot)) => pass.dispatch_workgroups_indirect(args, 12 * (slot as u64 + slots[i])),
                None if i == 1 || i == 5 => pass.dispatch_workgroups_indirect(&self.indirect, 12),
                None => pass.dispatch_workgroups(sizes[i], 1, 1),
            }
        }
    }

    /// Diagnostic read-back (waits on the GPU): the words a merge writes per chunk (segment
    /// starts and the total, manifold counts, record counts and cursors) that are not zero.
    pub fn merged_nonzero(&self, gpu: &Gpu) -> usize {
        let n = self.chunk_count as usize;
        let sort: Vec<u32> = gpu.read_range(&self.sort, 0, 2 * n + 1);
        let counts: Vec<u32> = gpu.read_range(&self.counts, 0, 2 * n);
        sort.iter().chain(&counts).filter(|&&w| w != 0).count()
    }

    /// Diagnostic read-back: each chunk's manifolds, in their order.
    pub fn read_manifolds(&self, gpu: &Gpu) -> Vec<Vec<Record>> {
        let n = self.chunk_count as usize;
        let sort: Vec<u32> = gpu.read_range(&self.sort, 0, 2 * n + 1);
        let man: Vec<Record> = gpu.read(&self.manifolds);
        (0..n).map(|k| man[sort[k] as usize..sort[k] as usize + sort[n + 1 + k] as usize].to_vec()).collect()
    }
}
