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
use engine_exec::rigid_host::{BODIES_BINDING, COLLIDERS_BINDING, CONTACTS_BINDING};
use engine_exec::rigid_plan::COUNTERS_BINDING;
use engine_exec::ExecError;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use stress_layout::fracture::{Counters, Layout, COUNTER_WORDS};
use stress_layout::fracture_log_setup as log_setup;
use stress_layout::fracture_setup::{self as setup, BufferSpec, Setup};
use stress_layout::fracture_writes::{self as writes, FrameHost, FrameState, Write};
use stress_layout::ingest_setup::{self, IngestParams};
use stress_layout::plan::{self, ingest::Dims, Buf, Cmd, Module};

fn backend(e: cudarc::driver::DriverError) -> ExecError {
    ExecError::Backend(format!("CUDA: {e:?}"))
}

fn err(msg: String) -> ExecError {
    ExecError::Backend(msg)
}

/// Which bank of an entry: its own, the free slots' scan (`Cmd::Indirect::scan`), or the
/// ingest's behind the quiet gate (its gate slot bound to the fracture's sizes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Variant {
    Base,
    ScanFree,
    Gated,
}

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
                setup::Bind::Scan if v == Variant::ScanFree => self.own(setup::Buffer::ScanFree),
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
                ingest_setup::Bind::Contacts => self.engine.contacts,
                ingest_setup::Bind::Colliders => self.engine.colliders,
                ingest_setup::Bind::Bodies => self.engine.bodies,
                ingest_setup::Bind::Counters => self.engine.counters,
                ingest_setup::Bind::Gate if v == Variant::Gated => self.own(setup::Buffer::Sizes),
                b => self.ingest_own(b.own()?),
            },
            _ => return None,
        })
    }

    /// Every bank the stage fills ([`stage_entries`]), from these buffers: the first
    /// global no table resolves is the error. The banks' count.
    pub fn banks(&self) -> Result<usize, String> {
        let mut n = 0;
        for (module, entries) in stage_entries() {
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

pub struct CudaFracture {
    stream: sys::CUstream,
    bufs: Buffers,
    kernels: HashMap<(Module, &'static str, Variant), Kernel>,
    pub layout: Layout,
    /// The host's records of the fracture's uniforms (`fracture_writes` keeps them current).
    pub params: stress_layout::fracture::FractureParams,
    pub crush: stress_layout::fracture::CrushParams,
    pub state: FrameState,
    pub dims: Dims,
    /// Launches queued.
    pub launches: u64,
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
    ) -> Result<CudaFracture, ExecError> {
        anyhow_ctx(sim)?;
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
        };
        let mut f = CudaFracture {
            stream: sim.stream,
            bufs: Buffers {
                fracture,
                log,
                ingest,
                ingest_params,
                engine,
            },
            kernels: HashMap::new(),
            layout: s.layout,
            params: s.params,
            crush: s.crush,
            state: FrameState::default(),
            dims,
            launches: 0,
        };
        f.load()?;
        Ok(f)
    }

    fn own(&self, b: setup::Buffer) -> DevBuf {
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
        for (module, entries) in stage_entries() {
            for (entry, variants) in entries {
                let t = crate::fracture::kernel(module.name(), entry)
                    .ok_or_else(|| err(format!("{}.{entry}: not built for CUDA", module.name())))?;
                for v in variants {
                    let k = self.load_one(module, t, v, sms)?;
                    self.kernels.insert((module, t.entry, v), k);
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
        let m = unsafe { result::module::load_data(t.image.as_ptr() as *const c_void) }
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
            Buf::SolverArgs | Buf::SolverDispatch | Buf::WideMeta | Buf::WideDispatch => {
                return Err(err(
                    "CUDA: the stress solver's frame is not on CUDA yet".into()
                ))
            }
        })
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
        let r = match how {
            Launch::Grid(g) => {
                if g.0 == 0 || g.1 == 0 || g.2 == 0 {
                    return Ok(());
                }
                unsafe {
                    result::launch_kernel(
                        k.function,
                        g,
                        (k.threads[0], k.threads[1], k.threads[2]),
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
                        k.gs,
                        (k.blocks, 1, 1),
                        (k.threads[0], k.threads[1], k.threads[2]),
                        0,
                        self.stream,
                        &mut params,
                    )
                }
            }
        };
        r.map_err(|e| err(format!("CUDA: launch {}.{entry}: {e:?}", module.name())))?;
        self.launches += 1;
        Ok(())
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
                        (Some(_), _) => Variant::ScanFree,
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
                Cmd::IndirectAt { .. } | Cmd::Solver => {
                    return Err(err(
                        "CUDA: the stress solver's frame is not on CUDA yet".into()
                    ))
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
        let events = self.state.frame_events(&self.layout);
        let host = FrameHost {
            gated,
            solver: false,
            stress_view: false,
            events,
            host_breaks: host_breaks as u64,
            timed: false,
            split: true,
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

    /// The fracture's own buffer (diagnostic reads, the status ring).
    pub fn buffer(&self, b: setup::Buffer) -> DevBuf {
        self.own(b)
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

fn anyhow_ctx(sim: &CudaSim) -> Result<(), ExecError> {
    unsafe { result::ctx::set_current(sim.ctx) }.map_err(backend)
}

#[derive(Clone, Copy)]
enum Launch {
    Grid((u32, u32, u32)),
    Indirect(sys::CUdeviceptr),
}

/// The entries the stage launches, by module, each with the banks it is launched with:
/// every entry of the fracture (the free slots' scan also with [`Variant::ScanFree`]), of the
/// log, of the ingest (also [`Variant::Gated`]).
pub fn stage_entries() -> Vec<(Module, Vec<(&'static str, Vec<Variant>)>)> {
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
    vec![
        of(Module::Fracture, &|e| scans.contains(&e), Variant::ScanFree),
        of(Module::FractureLog, &|_| false, Variant::Base),
        of(Module::Coupling, &|_| true, Variant::Gated),
    ]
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
            {
                let _ = result::free_sync(b.ptr);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev(ptr: u64, bytes: u64) -> DevBuf {
        DevBuf { ptr, bytes }
    }

    /// Each field takes its binding's pointer; a structured buffer's count is its words.
    #[test]
    fn a_bank_is_its_bindings_pointers() {
        let binds = [(0, 8, 0), (8, 16, 3), (24, 16, 1)];
        let src = |b: u32| Some(dev(0x1000 * (b as u64 + 1), 64 * (b as u64 + 1)));
        let bank = fill_bank(40, &binds, &src).expect("a bank");
        let word = |o: usize| u64::from_le_bytes(bank[o..o + 8].try_into().unwrap());
        assert_eq!(word(0), 0x1000);
        assert_eq!((word(8), word(16)), (0x4000, 64));
        assert_eq!((word(24), word(32)), (0x2000, 32));
        assert!(fill_bank(40, &[(0, 8, 9)], &|_| None).is_err());
        assert!(fill_bank(16, &[(8, 16, 0)], &src).is_err());
    }

    /// The wgpu host's grids: `ceil(items / workgroup)` (one at least), rows along x then y.
    #[test]
    fn grids_are_the_wgpu_host_s() {
        let d = |items| Cmd::Dispatch {
            module: Module::Fracture,
            entry: "fr_loads",
            items,
        };
        assert_eq!(grid(&d(0), [64, 1, 1]), Some((1, 1, 1)));
        assert_eq!(grid(&d(64), [64, 1, 1]), Some((1, 1, 1)));
        assert_eq!(grid(&d(65), [64, 1, 1]), Some((2, 1, 1)));
        assert_eq!(grid(&d(1000), [256, 1, 1]), Some((4, 1, 1)));
        let rows = |groups| Cmd::DispatchRows {
            module: Module::Fracture,
            entry: "fr_il_run",
            groups,
            row: plan::RUN_ROW,
        };
        assert_eq!(grid(&rows(0), [64, 1, 1]), Some((1, 1, 1)));
        assert_eq!(grid(&rows(70_000), [64, 1, 1]), Some((65_535, 2, 1)));
        assert_eq!(
            grid(
                &Cmd::Groups {
                    module: Module::Coupling,
                    entry: "ingest_gate",
                    groups: 3
                },
                [64, 1, 1]
            ),
            Some((3, 1, 1))
        );
        assert_eq!(
            grid(
                &Cmd::Pass {
                    label: None,
                    stamp: None
                },
                [64, 1, 1]
            ),
            None
        );
    }

    /// The stage loads every entry its lists launch, in the bank each is launched with.
    #[test]
    fn the_stage_loads_what_its_lists_launch() {
        let loaded: std::collections::HashSet<(Module, &str, Variant)> = stage_entries()
            .into_iter()
            .flat_map(|(m, es)| {
                es.into_iter()
                    .flat_map(move |(e, vs)| vs.into_iter().map(move |v| (m, e, v)))
            })
            .collect();
        let d = Dims {
            max_rows: 4096,
            max_substeps: 2,
            max_bodies: 1000,
            chunk_count: 500,
        };
        let mut lists = vec![
            plan::frame(&plan::FrameOpts {
                gated: false,
                chunks: 10,
                bonds: 20,
                bodies: 10,
                table_chunks: 10,
                crush: true,
                solver: false,
                load_path: Some(4),
                strike: plan::Strike::Analytic,
                response: true,
                shots: 2,
                stress_view: true,
                events: true,
                host_breaks: 3,
                timed: false,
                split: true,
            }),
            plan::contact_fracture(&plan::ContactOpts {
                events: true,
                rows_word: 0,
                load_path: false,
                analytic: true,
                response: false,
                timed: false,
                split: true,
            }),
            plan::ingest::substep(&d, 0, 0, 0.01),
            plan::ingest::merge(&d, 100, None),
        ];
        lists.push(plan::split_only(1, Some(true), 10, 20, true));
        for list in &lists {
            for c in list {
                let (m, e, v) = match *c {
                    Cmd::Dispatch { module, entry, .. }
                    | Cmd::DispatchRows { module, entry, .. }
                    | Cmd::Groups { module, entry, .. } => (module, entry, Variant::Base),
                    Cmd::Indirect {
                        module,
                        entry,
                        scan,
                        ..
                    } => (
                        module,
                        entry,
                        if scan.is_some() {
                            Variant::ScanFree
                        } else {
                            Variant::Base
                        },
                    ),
                    _ => continue,
                };
                assert!(
                    loaded.contains(&(m, e, v)),
                    "{}.{e} ({v:?}) is launched and not loaded",
                    m.name()
                );
            }
        }
        for c in plan::ingest::merge(&d, 100, Some(plan::arg::Q_CHUNKS as u32)) {
            if let Cmd::Indirect { module, entry, .. } | Cmd::Groups { module, entry, .. } = c {
                assert!(
                    loaded.contains(&(module, entry, Variant::Gated)),
                    "{entry} gated"
                );
            }
        }
    }

    /// Every global of every entry the stage launches, in each bank, resolves to a buffer
    /// through the helpers' binding tables (each buffer at its own address).
    #[test]
    fn every_bank_resolves() {
        let mut at = 0u64;
        let mut next = |bytes: u64| {
            at += 0x1_0000;
            dev(at, bytes)
        };
        let fracture = setup::Buffer::ALL.iter().map(|_| next(256)).collect();
        let log = log_setup::Buffer::ALL.iter().map(|_| next(256)).collect();
        let ingest = ingest_setup::Buffer::ALL
            .iter()
            .map(|_| next(256))
            .collect();
        let b = Buffers {
            fracture,
            log,
            ingest,
            ingest_params: next(32),
            engine: Engine {
                bodies: next(1024),
                colliders: next(1024),
                contacts: next(1024),
                counters: next(64),
            },
        };
        let banks = b.banks().expect("every bank");
        // 96 fracture entries and 3 more for the free slots' scan, 3 log, 10 + 10 ingest.
        assert_eq!(banks, 96 + 3 + 3 + 20);
        // The free slots' scan and the gated ingest take their own buffer in that slot.
        let scan = setup::BINDINGS
            .iter()
            .position(|&x| x == setup::Bind::Scan)
            .unwrap() as u32;
        assert_ne!(
            b.source(Module::Fracture, Variant::Base, scan),
            b.source(Module::Fracture, Variant::ScanFree, scan)
        );
        let gate = ingest_setup::BINDINGS
            .iter()
            .position(|&x| x == ingest_setup::Bind::Gate)
            .unwrap() as u32;
        assert_eq!(
            b.source(Module::Coupling, Variant::Gated, gate),
            Some(b.own(setup::Buffer::Sizes))
        );
        assert_eq!(
            b.source(Module::Coupling, Variant::Base, gate),
            Some(b.ingest_own(ingest_setup::Buffer::NoGate))
        );
    }

    /// No stress kernel asks a structured buffer for its count, so the count written after
    /// each pointer ([`fill_bank`]) cannot change a result.
    #[test]
    fn no_kernel_reads_a_buffer_count() {
        let dir = concat!(env!("OUT_DIR"), "/cuda_fracture");
        let mut seen = 0;
        for e in std::fs::read_dir(dir).expect("the build's CUDA sources") {
            let path = e.expect("an entry").path();
            if path.extension().is_some_and(|x| x == "cu") {
                let text = std::fs::read_to_string(&path).expect("a CUDA source");
                assert!(
                    !text.contains(".count") && !text.contains("GetDimensions"),
                    "{}: reads a buffer's count",
                    path.display()
                );
                seen += 1;
            }
        }
        assert_eq!(seen, CUDA_FRACTURE_KERNELS.len());
    }
}
