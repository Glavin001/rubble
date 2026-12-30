//! `CudaFracture`: the fracture world's GPU stage on CUDA (feature `stress`): the contact
//! ingest (`coupling.slang`), the fracture frame with its split and in-step contact
//! fracture (`fracture.slang`) and its change log (`fracture_log.slang`), in [`CudaSim`]'s
//! context on its stream (engine/docs/world-on-cuda.md, C6 step 4).
//!
//! Everything it knows comes from the GPU-free helpers in `stress-layout`: the buffers
//! (sizes, kinds, first contents) from the set-ups (`fracture_setup`, `ingest_setup`,
//! `fracture_log_setup`), which buffer each binding slot takes from their binding tables,
//! the commands from `plan`, the host's writes and its frame state from `fracture_writes`.
//! This file only allocates, fills each kernel's `SLANG_globalParams` bank from those tables
//! and replays the commands: `Indirect` through `{entry}_gs` (no host wait), the ingest's
//! `Params` as a write queued on the stream before the launches that read it.

use crate::fracture::{FractureCudaKernel, CUDA_FRACTURE_KERNELS};
use crate::CudaSim;
use cudarc::driver::{result, sys};
use engine_exec::rigid_host::{BODIES_BINDING, COLLIDERS_BINDING, CONTACTS_BINDING, SCRATCH_BINDING};
use engine_exec::rigid_plan::COUNTERS_BINDING;
use engine_exec::ExecError;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use stress_layout::blast_setup::{self as solver_setup, Params as SolverParams};
use stress_layout::fracture::{Counters, Layout, COUNTER_WORDS};
use stress_layout::fracture_log_setup as log_setup;
use stress_layout::fracture_setup::{self as setup, BufferSpec, Setup};
use stress_layout::fracture_writes::{self as writes, FrameHost, FrameState, Write};
use stress_layout::ingest_setup::{self, IngestParams};
use stress_layout::plan::{self, ingest::Dims, Buf, Cmd, Module};
use stress_layout::portable::world::SolverRecord;

fn backend(e: cudarc::driver::DriverError) -> ExecError {
    ExecError::Backend(format!("CUDA: {e:?}"))
}

fn err(msg: String) -> ExecError {
    ExecError::Backend(msg)
}

#[path = "fracture_host_variant.rs"]
mod variant;
pub use variant::Variant;

/// A device buffer and its bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DevBuf {
    pub ptr: sys::CUdeviceptr,
    pub bytes: u64,
}

/// The bank of `SLANG_globalParams` (`bytes` long) of a kernel whose globals are `binds`
/// (byte offset, field bytes 8|16, the module's binding): each field the device pointer
/// `source(binding)` gives, and for a 16-byte field (a structured buffer) its count of
/// 4-byte words after it, as `CudaSim` and `CudaWorld` write them (no stress kernel asks a
/// buffer for its dimensions: `tests/fracture_host.rs`).
pub fn fill_bank(
    bytes: usize,
    binds: &[(u32, u32, u32)],
    source: &dyn Fn(u32) -> Option<DevBuf>,
) -> Result<Vec<u8>, String> {
    let mut bank = vec![0u8; bytes];
    for &(offset, size, binding) in binds {
        let b = source(binding).ok_or_else(|| format!("binding {binding}: no buffer for it"))?;
        let o = offset as usize;
        if o + size as usize > bytes {
            return Err(format!(
                "binding {binding}: field at {o} of {size} bytes past a bank of {bytes}"
            ));
        }
        bank[o..o + 8].copy_from_slice(&b.ptr.to_le_bytes());
        match size {
            8 => {}
            16 => bank[o + 8..o + 16].copy_from_slice(&(b.bytes / 4).to_le_bytes()),
            s => return Err(format!("binding {binding}: a field of {s} bytes")),
        }
    }
    Ok(bank)
}

/// The grid of a direct launch, as the wgpu host dispatches it (`threads`: the entry's
/// workgroup): `Dispatch` over `ceil(items / workgroup)` groups (one at least),
/// `DispatchRows` in rows of `row` along x and as many rows as they take along y, `Groups`
/// as given (none: nothing to launch). `None` for every other command.
pub fn grid(cmd: &Cmd, threads: [u32; 3]) -> Option<(u32, u32, u32)> {
    match *cmd {
        Cmd::Dispatch { items, .. } => Some(((items as u32).div_ceil(threads[0]).max(1), 1, 1)),
        Cmd::DispatchRows { groups, row, .. } => {
            let g = groups.max(1);
            Some((g.min(row), g.div_ceil(row), 1))
        }
        Cmd::Groups { groups, .. } => Some((groups, 1, 1)),
        _ => None,
    }
}

struct Kernel {
    module: sys::CUmodule,
    function: sys::CUfunction,
    /// The indirect entry (`{entry}_gs`) and the blocks a launch of it runs.
    gs: sys::CUfunction,
    blocks: u32,
    threads: [u32; 3],
}

/// The engine's buffers the stage binds (the rigid plan's).
#[derive(Clone, Copy, Debug)]
pub struct Engine {
    pub bodies: DevBuf,
    pub colliders: DevBuf,
    pub contacts: DevBuf,
    pub counters: DevBuf,
    /// The step's scratch words (its sweep list).
    pub scratch: DevBuf,
}

/// Every buffer the stage's kernels bind.
#[derive(Clone, Debug)]
pub struct Buffers {
    /// The fracture's, the log's and the ingest's, each in its set-up's `ALL` order.
    pub fracture: Vec<DevBuf>,
    pub log: Vec<DevBuf>,
    pub ingest: Vec<DevBuf>,
    /// The ingest's parameter block (`Cmd::Params`, written in stream order).
    pub ingest_params: DevBuf,
    pub engine: Engine,
    /// The stress solver's (`blast_setup::Buffer::ALL` order; `None`: one it does not make),
    /// when the fracture's frame has it.
    pub solver: Option<Vec<Option<DevBuf>>>,
}

impl Buffers {
    fn own(&self, b: setup::Buffer) -> DevBuf {
        self.fracture[index_of(&setup::Buffer::ALL, b)]
    }

    fn ingest_own(&self, b: ingest_setup::Buffer) -> DevBuf {
        self.ingest[index_of(&ingest_setup::Buffer::ALL, b)]
    }

    /// The buffer binding `binding` of `module`'s kernels takes in bank `v`, from the
    /// module's binding table.
    pub fn source(&self, module: Module, v: Variant, binding: u32) -> Option<DevBuf> {
        let i = binding as usize;
        Some(match module {
            Module::Fracture => match *setup::BINDINGS.get(i)? {
                setup::Bind::Scan => self.own(v.scan()),
                setup::Bind::EngineScratch => self.engine.scratch,
                setup::Bind::EngineBodies => self.engine.bodies,
                setup::Bind::EngineColliders => self.engine.colliders,
                setup::Bind::EngineContacts => self.engine.contacts,
                setup::Bind::IngestColliderInfo => {
                    self.ingest_own(ingest_setup::Buffer::ColliderInfo)
                }
                setup::Bind::IngestManifolds => self.ingest_own(ingest_setup::Buffer::Manifolds),
                setup::Bind::IngestSort => self.ingest_own(ingest_setup::Buffer::Sort),
                b => self.own(b.own()?),
            },
            Module::FractureLog => match *log_setup::BINDINGS.get(i)? {
                log_setup::Bind::FractureWork => self.own(setup::Buffer::Work),
                log_setup::Bind::FractureFrames => self.own(setup::Buffer::Frames),
                b => self.log[index_of(&log_setup::Buffer::ALL, b.own()?)],
            },
            Module::Coupling => match *ingest_setup::BINDINGS.get(i)? {
                ingest_setup::Bind::Params => self.ingest_params,
                ingest_setup::Bind::Contacts | ingest_setup::Bind::ContactMeta => {
                    self.engine.contacts
                }
                ingest_setup::Bind::Colliders => self.engine.colliders,
                ingest_setup::Bind::Bodies => self.engine.bodies,
                ingest_setup::Bind::Counters => self.engine.counters,
                ingest_setup::Bind::Gate if v == Variant::Gated => self.own(setup::Buffer::Sizes),
                b => self.ingest_own(b.own()?),
            },
            m => {
                let solver = self.solver.as_ref()?;
                match solver_setup::table(m)?.get(i)?.0 {
                    solver_setup::Slot::Own(b) => solver[index_of(&solver_setup::Buffer::ALL, b)]?,
                    solver_setup::Slot::FractureWork => self.own(setup::Buffer::Work),
                    solver_setup::Slot::FractureAtom => self.own(setup::Buffer::Atom),
                    solver_setup::Slot::FractureFrames => self.own(setup::Buffer::Frames),
                    solver_setup::Slot::EngineBodies => self.engine.bodies,
                    solver_setup::Slot::FractureLoads => self.own(setup::Buffer::Loads),
                    solver_setup::Slot::CrushRw => self.own(setup::Buffer::CrushRw),
                }
            }
        })
    }

    /// Every bank the stage fills ([`stage_entries`]), from these buffers: the first
    /// global no table resolves is the error. The banks' count.
    pub fn banks(&self, solver: Option<&plan::solver::Opts>) -> Result<usize, String> {
        let mut n = 0;
        for (module, entries) in stage_entries(solver) {
            for (entry, variants) in entries {
                let t = crate::fracture::kernel(module.name(), entry)
                    .ok_or_else(|| format!("{}.{entry}: not built", module.name()))?;
                for v in variants {
                    fill_bank(t.params_bytes as usize, t.binds, &|b| {
                        self.source(module, v, b)
                    })
                    .map_err(|e| format!("{}.{entry} ({v:?}): {e}", module.name()))?;
                    n += 1;
                }
            }
        }
        Ok(n)
    }
}

/// The stress solver's frame in the fracture's (`blast_gpu`): its parameters cold and
/// warm (its first frame's, and every later one's), those last written, its list's options.
pub struct SolverState {
    pub params: [SolverParams; 2],
    pub written: Option<SolverParams>,
    pub has_warm_start: bool,
    pub opts: plan::solver::Opts,
}

pub struct CudaFracture {
    stream: sys::CUstream,
    bufs: Buffers,
    pub solver: Option<SolverState>,
    kernels: HashMap<(Module, &'static str, Variant), Kernel>,
    pub layout: Layout,
    /// The host's records of the fracture's uniforms (`fracture_writes` keeps them current).
    pub params: stress_layout::fracture::FractureParams,
    pub crush: stress_layout::fracture::CrushParams,
    pub state: FrameState,
    pub dims: Dims,
    /// Launches queued.
    pub launches: u64,
    /// `ENGINE_CUDA_SYNC=1`: wait after every launch so a fault names its kernel.
    sync_each: bool,
    /// Set: each launch timed between two events (a measurement; `fracture_profile`).
    pub profile: Option<crate::fracture_profile::LaunchTimes>,
    /// Set: what each launch leaves, read back (`fracture_trace`).
    pub(crate) tracing: Option<crate::fracture_trace::Trace>,
}

fn alloc<B>(spec: &BufferSpec<B>) -> Result<DevBuf, ExecError> {
    let bytes = spec.size.max(16);
    let ptr = unsafe { result::malloc_sync(bytes as usize) }.map_err(backend)?;
    unsafe { result::memset_d8_sync(ptr, 0, bytes as usize) }.map_err(backend)?;
    if let setup::Init::Bytes(b) = &spec.init {
        if b.len() as u64 > spec.size {
            return Err(err(format!(
                "{}: {} bytes of contents for {}",
                spec.label,
                b.len(),
                spec.size
            )));
        }
        if !b.is_empty() {
            unsafe { result::memcpy_htod_sync(ptr, b) }.map_err(backend)?;
        }
    }
    Ok(DevBuf { ptr, bytes })
}

fn index_of<B: PartialEq>(all: &[B], b: B) -> usize {
    all.iter().position(|a| *a == b).expect("a set-up buffer")
}

/// The specs in `all` order (a set-up lists every buffer once).
fn ordered<B: Copy + PartialEq + std::fmt::Debug>(
    specs: &[BufferSpec<B>],
    all: &[B],
) -> Result<Vec<DevBuf>, ExecError> {
    all.iter()
        .map(|&b| {
            let s = specs
                .iter()
                .find(|s| s.buf == b)
                .ok_or_else(|| err(format!("set-up: no buffer {b:?}")))?;
            alloc(s)
        })
        .collect()
}

impl CudaFracture {
    /// The stage over `sim`'s buffers: the fracture of set-up `s`, its log's buffers
    /// (`log`), and an ingest of `dims` whose buffers are `ingest`.
    pub fn new(
        sim: &CudaSim,
        s: &Setup,
        log: &[BufferSpec<log_setup::Buffer>],
        dims: Dims,
        ingest: &[BufferSpec<ingest_setup::Buffer>],
        solver: Option<(
            &[BufferSpec<solver_setup::Buffer>],
            [SolverParams; 2],
            SolverRecord,
        )>,
    ) -> Result<CudaFracture, ExecError> {
        anyhow_ctx(sim)?;
        if sim.modes.persistent_contacts {
            return Err(err("the fracture stage reads the rigid step's contact rows as engine-schema `Contact` records: make the CudaSim with the canonical contact storage (`CudaSim::with_storage(capacity, true)`)".into()));
        }
        // The stress solver's buffers, those it makes.
        let solver_bufs = match solver {
            Some((specs, ..)) => Some(
                solver_setup::Buffer::ALL
                    .iter()
                    .map(|&b| specs.iter().find(|s| s.buf == b).map(alloc).transpose())
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            None => None,
        };
        let fracture = ordered(&s.buffers, &setup::Buffer::ALL)?;
        let log = ordered(log, &log_setup::Buffer::ALL)?;
        let ingest = ordered(ingest, &ingest_setup::Buffer::ALL)?;
        let ingest_params = alloc(&BufferSpec {
            buf: (),
            label: "ingest params",
            size: std::mem::size_of::<IngestParams>() as u64,
            kind: setup::Kind::Uniform,
            init: setup::Init::Zeroed,
        })?;
        let rigid = |slot: u32| {
            let (ptr, bytes) = sim.buffer(slot as usize);
            DevBuf { ptr, bytes }
        };
        let engine = Engine {
            bodies: rigid(BODIES_BINDING),
            colliders: rigid(COLLIDERS_BINDING),
            contacts: rigid(CONTACTS_BINDING),
            counters: rigid(COUNTERS_BINDING),
            scratch: rigid(SCRATCH_BINDING),
        };
        let mut f = CudaFracture {
            stream: sim.stream,
            bufs: Buffers {
                fracture,
                log,
                ingest,
                ingest_params,
                engine,
                solver: solver_bufs,
            },
            solver: match solver {
                Some((specs, params, r)) => Some(SolverState {
                    params,
                    written: None,
                    has_warm_start: false,
                    opts: r.opts_of(specs, &params).map_err(err)?,
                }),
                None => None,
            },
            kernels: HashMap::new(),
            layout: s.layout,
            params: s.params,
            crush: s.crush,
            state: FrameState::of_setup(s),
            dims,
            launches: 0,
            sync_each: std::env::var("ENGINE_CUDA_SYNC").as_deref() == Ok("1"),
            profile: None,
            tracing: None,
        };
        f.load()?;
        Ok(f)
    }

    pub(crate) fn own(&self, b: setup::Buffer) -> DevBuf {
        self.bufs.own(b)
    }

    fn ingest_own(&self, b: ingest_setup::Buffer) -> DevBuf {
        self.bufs.ingest_own(b)
    }

    /// Every entry of the three modules, each bank it is launched with.
    fn load(&mut self) -> Result<(), ExecError> {
        let dev = result::device::get(0).map_err(backend)?;
        let sms = unsafe {
            result::device::get_attribute(
                dev,
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            )
        }
        .map_err(backend)? as u32;
        let opts = self.solver.as_ref().map(|s| s.opts);
        for (module, entries) in stage_entries(opts.as_ref()) {
            for (entry, variants) in entries {
                // The merge's kernel is the host's choice (`plan::ingest::merge_kernel`),
                // launched wherever the lists name the merge.
                let built = if module == Module::Coupling && entry == plan::ingest::MERGE {
                    plan::ingest::merge_kernel()
                } else {
                    entry
                };
                let t = crate::fracture::kernel(module.name(), built)
                    .ok_or_else(|| err(format!("{}.{built}: not built for CUDA", module.name())))?;
                for v in variants {
                    let k = self.load_one(module, t, v, sms)?;
                    self.kernels.insert((module, entry, v), k);
                }
            }
        }
        Ok(())
    }

    fn load_one(
        &self,
        module: Module,
        t: &'static FractureCudaKernel,
        v: Variant,
        sms: u32,
    ) -> Result<Kernel, ExecError> {
        let name = format!("{}.{}", t.module, t.entry);
        if t.image.is_empty() {
            return Err(err(format!(
                "{name}: no device code (engine-cuda was built without nvcc)"
            )));
        }
        let e = |what: &str, x: cudarc::driver::DriverError| {
            err(format!("CUDA: {name}: {what}: {x:?}"))
        };
        let other = crate::fracture_trace::other_kernel(&name);
        let image: &[u8] = other.as_deref().unwrap_or(t.image);
        let m = unsafe { result::module::load_data(image.as_ptr() as *const c_void) }
            .map_err(|x| e("load", x))?;
        let c = |s: String| CString::new(s).expect("an entry name");
        let function = unsafe { result::module::get_function(m, c(t.entry.to_string())) }
            .map_err(|x| e("function", x))?;
        let gs = unsafe { result::module::get_function(m, c(format!("{}_gs", t.entry))) }
            .map_err(|x| e("function _gs", x))?;
        let threads = t.threads;
        let per_sm = unsafe {
            result::occupancy::max_active_block_per_multiprocessor(
                gs,
                (threads[0] * threads[1] * threads[2]) as i32,
                0,
            )
        }
        .map_err(|x| e("occupancy", x))?;
        let (globals, bytes) =
            unsafe { result::module::get_global(m, c("SLANG_globalParams".into())) }
                .map_err(|x| e("SLANG_globalParams", x))?;
        if bytes < t.params_bytes as usize {
            return Err(err(format!(
                "{name}: SLANG_globalParams is {bytes} bytes, reflection says {}",
                t.params_bytes
            )));
        }
        let bank = fill_bank(bytes, t.binds, &|b| self.bufs.source(module, v, b))
            .map_err(|x| err(format!("{name}: {x}")))?;
        unsafe { result::memcpy_htod_sync(globals, &bank) }.map_err(backend)?;
        Ok(Kernel {
            module: m,
            function,
            gs,
            blocks: per_sm.max(1) as u32 * sms.max(1),
            threads,
        })
    }

    /// A plan buffer the commands copy between.
    fn buf(&self, b: Buf) -> Result<DevBuf, ExecError> {
        Ok(match b {
            Buf::Sizes => self.own(setup::Buffer::Sizes),
            Buf::Args => self.own(setup::Buffer::Args),
            Buf::Work => self.own(setup::Buffer::Work),
            Buf::EngineCounters => self.bufs.engine.counters,
            Buf::EngineBodies => self.bufs.engine.bodies,
            Buf::StartBodies => self.ingest_own(ingest_setup::Buffer::StartBodies),
            Buf::RowCounts => self.ingest_own(ingest_setup::Buffer::RowCounts),
            Buf::IngestIndirect => self.ingest_own(ingest_setup::Buffer::Indirect),
            Buf::SolverArgs => self.solver_buf(solver_setup::Buffer::Args)?,
            Buf::SolverDispatch => self.solver_buf(solver_setup::Buffer::Dispatch)?,
            Buf::WideMeta => self.solver_buf(solver_setup::Buffer::WideMeta)?,
            Buf::WideDispatch => self.solver_buf(solver_setup::Buffer::WideDispatch)?,
        })
    }

    fn solver_buf(&self, b: solver_setup::Buffer) -> Result<DevBuf, ExecError> {
        self.bufs
            .solver
            .as_ref()
            .and_then(|s| s[index_of(&solver_setup::Buffer::ALL, b)])
            .ok_or_else(|| err(format!("the stress solver's {b:?}: none made")))
    }

    fn launch(
        &mut self,
        module: Module,
        entry: &'static str,
        v: Variant,
        how: Launch,
    ) -> Result<(), ExecError> {
        let k = self.kernels.get(&(module, entry, v)).ok_or_else(|| {
            err(format!(
                "CUDA: {}.{entry} ({v:?}) not loaded",
                module.name()
            ))
        })?;
        let (function, gs, blocks, threads) = (k.function, k.gs, k.blocks, k.threads);
        if matches!(how, Launch::Grid(g) if g.0 == 0 || g.1 == 0 || g.2 == 0) {
            return Ok(());
        }
        let before = match self.profile.as_mut() {
            Some(p) => Some(p.mark(self.stream)?),
            None => None,
        };
        let r = match how {
            Launch::Grid(g) => {
                unsafe {
                    result::launch_kernel(
                        function,
                        g,
                        (threads[0], threads[1], threads[2]),
                        0,
                        self.stream,
                        &mut [],
                    )
                }
            }
            Launch::Indirect(mut counts) => {
                // The workgroup counts the GPU wrote, read by `{entry}_gs` on the GPU.
                let mut params = [&mut counts as *mut sys::CUdeviceptr as *mut c_void];
                unsafe {
                    result::launch_kernel(
                        gs,
                        (blocks, 1, 1),
                        (threads[0], threads[1], threads[2]),
                        0,
                        self.stream,
                        &mut params,
                    )
                }
            }
        };
        r.map_err(|e| err(format!("CUDA: launch {}.{entry}: {e:?}", module.name())))?;
        if let (Some(p), Some(a)) = (self.profile.as_mut(), before) {
            let b = p.mark(self.stream)?;
            p.launched(module, entry, a, b);
        }
        if before.is_some() && self.launched_nothing(how)? {
            self.profile.as_mut().map(|p| p.last_was_empty());
        }
        self.launches += 1;
        if self.sync_each {
            // `ENGINE_CUDA_SYNC=1` (as `CudaSim`'s): a fault names its kernel.
            unsafe { result::stream::synchronize(self.stream) }.map_err(|e| {
                err(format!(
                    "CUDA: {}.{entry} ({v:?}, {how:?}): {e:?}",
                    module.name()
                ))
            })?;
        }
        if self.tracing.is_some() {
            self.traced(entry)?;
        }
        Ok(())
    }

    pub(crate) fn engine(&self) -> Engine {
        self.bufs.engine
    }

    /// Apply a host write (`fracture_writes`) in stream order.
    pub fn apply(&self, w: &Write) -> Result<(), ExecError> {
        let b = self.own(w.buf);
        if w.offset + w.bytes.len() as u64 > b.bytes {
            return Err(err(format!(
                "a write of {} bytes at {} past {:?}'s {}",
                w.bytes.len(),
                w.offset,
                w.buf,
                b.bytes
            )));
        }
        // Pageable sources are staged before the call returns.
        unsafe { result::memcpy_htod_async(b.ptr + w.offset, &w.bytes, self.stream) }
            .map_err(backend)
    }

    /// Replay `cmds` on the stream. `merge`: the substeps and own rows of the ingest merge a
    /// gated frame's list places (`Cmd::IngestMerge`).
    pub fn replay(
        &mut self,
        cmds: &[Cmd],
        merge: Option<(u32, Option<u32>)>,
    ) -> Result<(), ExecError> {
        self.replay_in(cmds, merge, false)
    }

    fn replay_in(
        &mut self,
        cmds: &[Cmd],
        merge: Option<(u32, Option<u32>)>,
        gated: bool,
    ) -> Result<(), ExecError> {
        for c in cmds {
            match *c {
                Cmd::Pass { .. } => {}
                Cmd::Copy {
                    src,
                    src_offset,
                    dst,
                    dst_offset,
                    size,
                } => {
                    let (s, d) = (self.buf(src)?, self.buf(dst)?);
                    if src_offset + size > s.bytes || dst_offset + size > d.bytes {
                        return Err(err(format!("a copy of {size} bytes {src:?}+{src_offset} -> {dst:?}+{dst_offset} past a buffer")));
                    }
                    unsafe {
                        result::memcpy_dtod_async(
                            d.ptr + dst_offset,
                            s.ptr + src_offset,
                            size as usize,
                            self.stream,
                        )
                    }
                    .map_err(backend)?;
                }
                Cmd::Dispatch { module, entry, .. }
                | Cmd::DispatchRows { module, entry, .. }
                | Cmd::Groups { module, entry, .. } => {
                    let v = if gated && module == Module::Coupling {
                        Variant::Gated
                    } else {
                        Variant::Base
                    };
                    let threads = self
                        .kernels
                        .get(&(module, entry, v))
                        .map(|k| k.threads)
                        .ok_or_else(|| {
                            err(format!("CUDA: {}.{entry} not loaded", module.name()))
                        })?;
                    let g = grid(c, threads).expect("a direct launch");
                    self.launch(module, entry, v, Launch::Grid(g))?;
                }
                Cmd::Indirect {
                    module,
                    entry,
                    arg,
                    scan,
                } => {
                    let v = match (scan, module) {
                        (Some(s), _) => Variant::of_scan(s),
                        (None, Module::Coupling) if gated => Variant::Gated,
                        _ => Variant::Base,
                    };
                    let args = self.own(setup::Buffer::Args);
                    if 12 * arg + 12 > args.bytes {
                        return Err(err(format!(
                            "{entry}: indirect triple {arg} past the arguments"
                        )));
                    }
                    self.launch(module, entry, v, Launch::Indirect(args.ptr + 12 * arg))?;
                }
                Cmd::Params {
                    module: Module::Coupling,
                    words,
                } => unsafe {
                    result::memcpy_htod_async(
                        self.bufs.ingest_params.ptr,
                        bytemuck::cast_slice::<u32, u8>(&words),
                        self.stream,
                    )
                    .map_err(backend)?;
                },
                Cmd::Params { module, .. } => {
                    return Err(err(format!(
                        "parameters of {}: only the ingest's are the plan's",
                        module.name()
                    )))
                }
                Cmd::IngestMerge => {
                    let (substeps, rows) = merge
                        .ok_or_else(|| err("a gated frame without its ingest merge".into()))?;
                    let count = plan::ingest::record_count(&self.dims, substeps, rows);
                    let cmds =
                        plan::ingest::merge(&self.dims, count, Some(plan::arg::Q_CHUNKS as u32));
                    self.replay_in(&cmds, None, true)?;
                }
                Cmd::IndirectAt {
                    module,
                    entry,
                    args,
                    offset,
                } => {
                    let a = self.buf(args)?;
                    if offset + 12 > a.bytes {
                        return Err(err(format!(
                            "{entry}: indirect arguments at {offset} past {args:?}"
                        )));
                    }
                    let v = if gated && module == Module::Coupling {
                        Variant::Gated
                    } else {
                        Variant::Base
                    };
                    self.launch(module, entry, v, Launch::Indirect(a.ptr + offset))?;
                }
                Cmd::Solver => {
                    // The solve's parameters (written when they changed), its frame, and the
                    // next frame's solve warm from this one (stress-gpu `BlastFrame::record`).
                    let st = self.solver.as_mut().ok_or_else(|| {
                        err("a frame with the stress solver, and none set up".into())
                    })?;
                    let p = st.params[st.has_warm_start as usize];
                    let w = solver_setup_write(&mut st.written, &p);
                    let cmds = plan::solver::frame(&st.opts);
                    st.has_warm_start = true;
                    if let Some(w) = w {
                        let b = self.solver_buf(w.buf)?;
                        unsafe {
                            result::memcpy_htod_async(b.ptr + w.offset, &w.bytes, self.stream)
                        }
                        .map_err(backend)?;
                    }
                    self.replay_in(&cmds, None, false)?;
                }
            }
        }
        Ok(())
    }

    /// The writes a frame at `step` makes before its launches (its frame state off the
    /// sequence, the quiet gate's streak, the host's breaks), applied, and the frame's
    /// list (as stress-gpu `GpuFracture::encode_frame{,_merged}`).
    pub fn frame(&mut self, step: u32, gated: bool) -> Result<Vec<Cmd>, ExecError> {
        if let Some(w) = self.state.sync_frame(&self.layout, step, None, true) {
            self.apply(&w)?;
        }
        if let Some(w) = self.state.quiet(gated) {
            self.apply(&w)?;
        }
        let (w, host_breaks) = self.state.host_breaks(&self.layout);
        if let Some(w) = w {
            self.apply(&w)?;
        }
        let (ws, host_events) = self.state.host_frame(&self.layout);
        for w in &ws {
            self.apply(w)?;
        }
        let events = self.state.frame_events(&self.layout);
        let host = FrameHost {
            gated,
            solver: self.solver.is_some(),
            stress_view: false,
            force_view: false,
            events,
            host_breaks: host_breaks as u64,
            timed: false,
            split: true,
            host: host_events,
        };
        Ok(plan::frame(&writes::frame_opts(
            &self.params,
            &self.layout,
            &self.crush,
            host,
        )))
    }

    /// The in-step contact fracture's list (`None` without one), its rows at `rows` of the
    /// engine's contacts (the params written when they moved).
    pub fn contact_fracture(&mut self, rows: u32) -> Result<Option<Vec<Cmd>>, ExecError> {
        if self.params.cs_sweeps == 0 {
            return Ok(None);
        }
        if let Some(w) = writes::contact_rows(&mut self.params, rows) {
            self.apply(&w)?;
        }
        let events = self.state.contact_events(&self.layout);
        Ok(
            writes::contact_opts(&self.params, &self.layout, events, false, true)
                .map(|o| plan::contact_fracture(&o)),
        )
    }

    /// Break `bonds` with the next frame (its `fr_host_breaks`), as stress-gpu
    /// `GpuFracture::break_bonds_sparse`.
    pub fn break_bonds_sparse(&mut self, bonds: &[u32]) {
        self.state.break_bonds_sparse(&self.layout, bonds);
    }

    /// Whether the fracture crushes chunks, and where a frame's crush events are
    /// (`crush_rw`, bytes: `CrushParams::events_range`).
    pub fn crush_events_at(&self) -> Option<(DevBuf, u64, u64)> {
        (self.crush.enabled != 0).then(|| {
            let (at, bytes) = self.crush.events_range();
            (self.own(setup::Buffer::CrushRw), at, bytes)
        })
    }

    /// Whether the quiet gate skipped the last frame's merge, loads and breaks (`fr_quiet`'s
    /// word in `Sizes`, as `GpuFracture::quiet_frame` reads it; waits).
    pub fn quiet_skipped(&self) -> Result<bool, ExecError> {
        let w = self.read_words(self.own(setup::Buffer::Sizes), 3 * plan::arg::Q_STATE + 2, 1)?;
        Ok(w[0] != 0)
    }

    /// The fracture's own buffer (diagnostic reads, the status ring).
    pub fn buffer(&self, b: setup::Buffer) -> DevBuf {
        self.own(b)
    }

    /// The ingest's own buffer (diagnostic reads).
    pub fn ingest_buffer(&self, b: ingest_setup::Buffer) -> DevBuf {
        self.ingest_own(b)
    }

    /// Bytes of the counters and where they are in `atom`.
    pub fn counters_at(&self) -> (DevBuf, u64, usize) {
        (
            self.own(setup::Buffer::Atom),
            4 * self.layout.a_counters() as u64,
            4 * COUNTER_WORDS,
        )
    }

    /// Read `words` words of `b` from word `at` (waits for the stream: diagnostics).
    pub fn read_words(&self, b: DevBuf, at: u64, words: usize) -> Result<Vec<u32>, ExecError> {
        if 4 * (at + words as u64) > b.bytes {
            return Err(err("a read past a buffer".into()));
        }
        let mut out = vec![0u32; words];
        unsafe {
            result::memcpy_dtoh_async(
                bytemuck::cast_slice_mut::<u32, u8>(&mut out),
                b.ptr + 4 * at,
                self.stream,
            )
            .map_err(backend)?;
            result::stream::synchronize(self.stream).map_err(backend)?;
        }
        Ok(out)
    }

    /// The counters now (waits).
    pub fn counters(&self) -> Result<Counters, ExecError> {
        let (atom, at, bytes) = self.counters_at();
        Ok(Counters::from_words(&self.read_words(
            atom,
            at / 4,
            bytes / 4,
        )?))
    }

    /// Every bond's alive word (waits).
    pub fn alive_words(&self) -> Result<Vec<u32>, ExecError> {
        self.read_words(
            self.own(setup::Buffer::Work),
            self.layout.w_alive() as u64,
            self.layout.e as usize,
        )
    }

    /// Every chunk's engine body (waits).
    pub fn chunk_bodies(&self) -> Result<Vec<u32>, ExecError> {
        self.read_words(
            self.own(setup::Buffer::Work),
            self.layout.w_body() as u64,
            self.layout.n as usize,
        )
    }
}

/// The solve's parameters when they changed (`blast_writes::params_if_changed`).
fn solver_setup_write(
    written: &mut Option<SolverParams>,
    p: &SolverParams,
) -> Option<Write<solver_setup::Buffer>> {
    stress_layout::blast_writes::params_if_changed(written, p)
}

fn anyhow_ctx(sim: &CudaSim) -> Result<(), ExecError> {
    unsafe { result::ctx::set_current(sim.ctx) }.map_err(backend)
}

#[derive(Clone, Copy, Debug)]
enum Launch {
    Grid((u32, u32, u32)),
    Indirect(sys::CUdeviceptr),
}

/// The entries the stage launches, by module, each with the banks it is launched with:
/// every entry of the fracture (the free slots' scan also with [`Variant::ScanFree`], the
/// strike window's substep with its [`Variant::Window`]s), of the log, of the ingest (also [`Variant::Gated`]).
pub fn stage_entries(
    solver: Option<&plan::solver::Opts>,
) -> Vec<(Module, Vec<(&'static str, Vec<Variant>)>)> {
    let of = |m: Module,
              extra: &dyn Fn(&str) -> bool,
              v: Variant|
     -> (Module, Vec<(&'static str, Vec<Variant>)>) {
        let entries = CUDA_FRACTURE_KERNELS
            .iter()
            .filter(|k| k.module == m.name())
            .map(|k| {
                (
                    k.entry,
                    if extra(k.entry) {
                        vec![Variant::Base, v]
                    } else {
                        vec![Variant::Base]
                    },
                )
            })
            .collect();
        (m, entries)
    };
    // The scan kernels the split's free-slot scan runs (`plan::split`'s `scan: Some(_)`).
    let mut scans: Vec<&str> = Vec::new();
    let mut list = Vec::new();
    plan::split(&mut list, true);
    for c in &list {
        if let Cmd::Indirect {
            entry,
            scan: Some(_),
            ..
        } = c
        {
            scans.push(entry);
        }
    }
    let mut fracture = of(Module::Fracture, &|e| scans.contains(&e), Variant::ScanFree);
    for (_, banks) in fracture.1.iter_mut().filter(|(e, _)| *e == "fr_sw_step") {
        *banks = (0..stress_layout::fracture::WINDOW_ROUND as u8).map(Variant::Window).collect();
    }
    let mut out = vec![
        fracture,
        of(Module::FractureLog, &|_| false, Variant::Base),
        of(Module::Coupling, &|_| true, Variant::Gated),
    ];
    // The stress solver's: the entries its frame's list launches.
    if let Some(o) = solver {
        let mut seen: Vec<(Module, &'static str)> = Vec::new();
        for c in plan::solver::frame(o) {
            if let Cmd::Dispatch { module, entry, .. }
            | Cmd::Groups { module, entry, .. }
            | Cmd::IndirectAt { module, entry, .. } = c
            {
                if !seen.contains(&(module, entry)) {
                    seen.push((module, entry));
                }
            }
        }
        let mut modules: Vec<Module> = seen.iter().map(|x| x.0).collect();
        modules.dedup();
        for m in modules {
            let entries = seen
                .iter()
                .filter(|x| x.0 == m)
                .map(|x| (x.1, vec![Variant::Base]))
                .collect();
            if let Some(e) = out.iter_mut().find(|e| e.0 == m) {
                e.1 = entries;
            } else {
                out.push((m, entries));
            }
        }
    }
    out
}

impl Drop for CudaFracture {
    fn drop(&mut self) {
        unsafe {
            let _ = result::stream::synchronize(self.stream);
            for k in self.kernels.values() {
                let _ = result::module::unload(k.module);
            }
            for b in self
                .bufs
                .fracture
                .iter()
                .chain(&self.bufs.log)
                .chain(&self.bufs.ingest)
                .chain(std::iter::once(&self.bufs.ingest_params))
                .chain(self.bufs.solver.iter().flatten().flatten())
            {
                let _ = result::free_sync(b.ptr);
            }
        }
    }
}

#[path = "fracture_host_floor.rs"]
mod floor;

#[path = "fracture_host_events.rs"]
mod host_events;
pub use floor::LaunchFloor;

#[cfg(test)]
#[path = "fracture_host_tests.rs"]
mod tests;
