//! The GPU-resident coupling's contact ingest (`shaders/coupling.slang`,
//! docs/stress-fracture-gpu-resident.md phase 2): an engine's solved contact rows, read
//! on the GPU where the engine left them, as contact manifolds per (GPU chunk, other
//! body), without a host round trip. The engine's buffers are bound as they are (their
//! layouts are engine-schema's `BodyState`, `Collider`, `Contact`, `StepCounters`); the
//! coupling supplies the collider table (`ColliderInfo`).

use crate::gpu::{groups, Binding, Gpu, Kernel};
use crate::shaders;

/// What the coupling knows of an engine collider (coupling.slang `ColliderInfo`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ColliderInfo {
    /// (GPU chunk or `NONE`, body code, kind, chunk side taken (0/1)).
    pub a: [u32; 4],
    /// (mass (inf: anchored or static), Young's modulus, radius, -) as the other side of
    /// a contact sees this collider's body.
    pub b: [f32; 4],
}

pub const NONE: u32 = u32::MAX;
pub const KIND_SKIP: u32 = 0;
pub const KIND_STATIC: u32 = 1;
pub const KIND_BODY: u32 = 2;

/// A chunk-side record or a manifold (coupling.slang `Record`): `ids` = (GPU chunk,
/// other body code, slot, valid); `point` (w: |impulse| summed); `impulse` (w: closing
/// speed, impulse-weighted); `other` (mass, modulus, radius).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Record {
    pub ids: [u32; 4],
    pub point: [f32; 4],
    pub impulse: [f32; 4],
    pub other: [f32; 4],
    /// The contact's identity (coupling.slang `Record::key`): substep, this side's
    /// collider, the other's, feature id * 2 + side.
    pub key: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct IngestParams {
    row_offset: u32,
    max_rows: u32,
    substep: u32,
    chunk_count: u32,
    record_count: u32,
    max_bodies: u32,
    h: f32,
    gate: u32,
}

/// The engine's buffers the ingest reads.
pub struct EngineBuffers<'a> {
    pub bodies: &'a wgpu::Buffer,
    pub colliders: &'a wgpu::Buffer,
    pub contacts: &'a wgpu::Buffer,
    pub counters: &'a wgpu::Buffer,
}

const BINDINGS: [Binding; 17] = [
    Binding::Uniform,   // params
    Binding::Storage,   // contacts (canonical)
    Binding::Storage,   // colliders
    Binding::Storage,   // bodies (substep end)
    Binding::StorageRw, // start bodies
    Binding::Storage,   // counters
    Binding::Storage,   // collider info
    Binding::StorageRw, // records
    Binding::StorageRw, // sort
    Binding::StorageRw, // manifolds
    Binding::StorageRw, // counts
    Binding::StorageRw, // row counts (per substep + indirect slots)
    Binding::StorageRw, // scan blocks (per 1024 chunks)
    Binding::StorageRw, // the quiet gate's sizes (`merge_gated`: the fracture's)
    Binding::Storage,   // awake body indices (`gAwakeList`)
    Binding::Storage,   // persistent contact meta (`e.contacts`)
    Binding::Storage,   // persistent solver points (`gSolverPoints`)
];

const BODY_BYTES: u64 = 112;
const EMPTY_TABLE: [ColliderInfo; 1] = [ColliderInfo { a: [NONE, NONE, KIND_SKIP, 0], b: [0.0; 4] }];

fn table(colliders: &[ColliderInfo]) -> &[ColliderInfo] {
    if colliders.is_empty() {
        &EMPTY_TABLE
    } else {
        colliders
    }
}

pub struct EngineIngest {
    prep_rows: Kernel,
    prep_merge: Kernel,
    prep_awake: Kernel,
    copy_awake: Kernel,
    rows: Kernel,
    rows_persistent: Kernel,
    clear: Kernel,
    count: Kernel,
    scan: Kernel,
    scan_top: Kernel,
    scan_add: Kernel,
    scatter: Kernel,
    merge: Kernel,
    any: Kernel,
    gate: Kernel,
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
    key: [u32; 5],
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
        let k = |e: &str| gpu.compute(&shaders::COUPLING, e, &BINDINGS);
        let records = (2 * max_rows as u64 * max_substeps as u64).max(1);
        let storage = |label: &str, bytes: u64| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(16),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let indirect = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ingest indirect"),
            size: 48,
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let n = chunk_count as u64;
        EngineIngest {
            prep_rows: k("ingest_prep_rows"),
            prep_merge: k("ingest_prep_merge"),
            prep_awake: k("ingest_prep_awake"),
            copy_awake: k("ingest_copy_awake"),
            rows: k("ingest_rows"),
            rows_persistent: k("ingest_rows_persistent"),
            clear: k("ingest_clear"),
            count: k("ingest_count"),
            scan: k("ingest_scan"),
            scan_top: k("ingest_scan_blocks"),
            scan_add: k("ingest_scan_add"),
            scatter: k("ingest_scatter"),
            merge: k("ingest_merge"),
            any: k("ingest_any"),
            gate: k("ingest_gate"),
            no_gate: storage("ingest no gate", 16),
            no_awake: storage("ingest no awake", 16),
            indirect,
            max_rows,
            max_substeps,
            max_bodies,
            chunk_count,
            start_bodies: storage("ingest start bodies", BODY_BYTES * max_bodies as u64),
            collider_info: gpu.storage("ingest collider info", table(colliders)),
            records: storage("ingest records", std::mem::size_of::<Record>() as u64 * records),
            sort: storage("ingest sort", 4 * (2 * n + 1 + records)),
            manifolds: storage("ingest manifolds", std::mem::size_of::<Record>() as u64 * records),
            counts: storage("ingest counts", 4 * (2 * n + 1)),
            row_counts: storage("ingest row counts", 4 * 1024),
            cache: std::sync::Mutex::new(Vec::new()),
            scan_blocks: storage("ingest scan blocks", 4 * n.div_ceil(1024)),
        }
    }

    /// The bind groups of `kernels` over `params` (made by `make` on a miss), cached by `key` and
    /// every buffer bound.
    fn binds(&self, gpu: &Gpu, kernels: &[&Kernel], key: [u32; 5], e: &EngineBuffers, gate: &wgpu::Buffer, awake: &wgpu::Buffer, solver_points: &wgpu::Buffer, make: impl FnOnce() -> IngestParams) -> Vec<wgpu::BindGroup> {
        let buffers: Vec<wgpu::Buffer> = [e.contacts, e.colliders, e.bodies, &self.start_bodies, e.counters, &self.collider_info, &self.records, &self.sort, &self.manifolds, &self.counts, &self.row_counts, &self.scan_blocks, gate, awake, solver_points]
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
        let binds: Vec<wgpu::BindGroup> = kernels.iter().map(|k| self.bind(gpu, k, &params, e, gate, awake, solver_points)).collect();
        cache.insert(0, Cached { key, buffers, binds: binds.clone() });
        cache.truncate(CACHED);
        binds
    }

    pub fn chunk_count(&self) -> u32 {
        self.chunk_count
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
        let records = (2 * self.max_rows as u64 * max_substeps as u64).max(1);
        let storage = |label: &str, bytes: u64| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(16),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let n = self.chunk_count as u64;
        self.records = storage("ingest records", std::mem::size_of::<Record>() as u64 * records);
        self.sort = storage("ingest sort", 4 * (2 * n + 1 + records));
        self.manifolds = storage("ingest manifolds", std::mem::size_of::<Record>() as u64 * records);
        self.max_substeps = max_substeps;
    }

    /// Replace the collider table (a layout change on either side).
    pub fn set_colliders(&mut self, gpu: &Gpu, colliders: &[ColliderInfo]) {
        self.collider_info = gpu.storage_into("ingest collider info", table(colliders), Some(&self.collider_info));
    }

    /// `set_colliders` into a table with room for `capacity` colliders (the GPU keeps the
    /// rest current: colliders.rs): the entries past the host's are left as they are.
    pub fn set_colliders_with_room(&mut self, gpu: &Gpu, colliders: &[ColliderInfo], capacity: u32) {
        let bytes = (std::mem::size_of::<ColliderInfo>() * colliders.len().max(capacity as usize).max(1)) as u64;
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

    fn bind(&self, gpu: &Gpu, kernel: &Kernel, params: &wgpu::Buffer, e: &EngineBuffers, gate: &wgpu::Buffer, awake: &wgpu::Buffer, solver_points: &wgpu::Buffer) -> wgpu::BindGroup {
        gpu.bind(&kernel.group, &[params, e.contacts, e.colliders, e.bodies, &self.start_bodies, e.counters, &self.collider_info, &self.records, &self.sort, &self.manifolds, &self.counts, &self.row_counts, &self.scan_blocks, gate, awake, e.contacts, solver_points])
    }

    /// The frame's start: the engine's bodies as they are now (closing speeds use them).
    pub fn begin_frame(&self, encoder: &mut wgpu::CommandEncoder, e: &EngineBuffers) {
        self.begin_frame_live(encoder, e, self.max_bodies);
    }

    /// Snapshot only `[0, live_bodies)` into `start_bodies` (skipping unused capacity slots).
    pub fn begin_frame_live(&self, encoder: &mut wgpu::CommandEncoder, e: &EngineBuffers, live_bodies: u32) {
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
        let binds = self.binds(gpu, &[&self.prep_awake, &self.copy_awake], [2, 0, 0, 0, 0], e, &self.no_gate, awake_list, &self.no_awake, || self.params(0, 0, 0.0));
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
        let (rows_kernel, mode_key, sp_buf) = match solver_points {
            Some(sp) => (&self.rows_persistent, 3u32, sp),
            None => (&self.rows, 0u32, &self.no_awake),
        };
        let key = [mode_key, row_offset, substep, (h as f32).to_bits(), 0];
        let binds = self.binds(gpu, &[&self.prep_rows, rows_kernel], key, e, &self.no_gate, &self.no_awake, sp_buf, || self.params(row_offset, substep, h));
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
        let binds = self.binds(gpu, &kernels, [1, gate.map_or(0, |g| 1 + g.2), record_count, 0, substeps], e, gate.map_or(&self.no_gate, |g| g.0), &self.no_awake, &self.no_awake, || params);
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
