//! What the device needs of NVIDIA's driver: one context, one in-order stream, memory,
//! kernels and events. Everything submitted runs on the stream in order, as WebGPU's queue
//! does.

use crate::library::{Entry, Library};
use anyhow::{anyhow, Context as _, Result};
use cudarc::driver::{
    result::{self, event, DriverError},
    sys,
};
use std::collections::{HashMap, VecDeque};
use std::ffi::{c_void, CString};
use std::sync::{Arc, Mutex, MutexGuard};

pub type Ptr = sys::CUdeviceptr;

/// A driver handle: plain numbers to us, valid on any thread the context is current on.
#[derive(Clone, Copy, Debug)]
pub struct Raw<T>(pub T);
unsafe impl<T> Send for Raw<T> {}
unsafe impl<T> Sync for Raw<T> {}

pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What a kernel runs, loaded once a device.
#[derive(Debug)]
pub struct Kernel {
    pub name: String,
    pub threads: [u32; 3],
    module: Raw<sys::CUmodule>,
    function: Raw<sys::CUfunction>,
    /// The entry that reads its workgroup counts on the GPU, and the blocks a launch of it
    /// runs (as many as the GPU holds at once).
    indirect: Raw<sys::CUfunction>,
    blocks: u32,
    /// `SLANG_globalParams`: where, how long, and what the stream last put there.
    globals: Ptr,
    pub globals_bytes: usize,
    bound: Mutex<Vec<u8>>,
}

pub enum Memory {
    Device(Ptr),
    /// Page-locked host memory the GPU also reaches (buffers the host maps).
    Host(Raw<*mut c_void>),
}

/// Work the driver has not finished: a buffer to free, a callback to call, an event.
#[derive(Default)]
struct Pending {
    /// The last submission made and the last one known complete.
    submitted: u64,
    completed: u64,
    events: VecDeque<(u64, Raw<sys::CUevent>)>,
    spare: Vec<Raw<sys::CUevent>>,
    callbacks: VecDeque<(u64, Box<dyn FnOnce() + Send>)>,
    freed: Vec<(u64, Memory)>,
}

pub struct Driver {
    context: Raw<sys::CUcontext>,
    device: sys::CUdevice,
    stream: Raw<sys::CUstream>,
    multiprocessors: u32,
    pub memory_bytes: u64,
    pub name: String,
    pub version: String,
    pub library: &'static Library,
    /// `ENGINE_CUDA_SYNC=1`: wait after every launch, so that a fault names its kernel, and so
    /// does a loop that never ends.
    sync_each: bool,
    /// `RUBBLE_CUDA_INDIRECT=host`: an indirect dispatch reads its counts back to the host
    /// (the plain way; the default lets the GPU read them, [`Kernel::indirect`]).
    counts_on_host: bool,
    profile: Option<Mutex<Profile>>,
    kernels: Mutex<HashMap<(String, String), Arc<Kernel>>>,
    pending: Mutex<Pending>,
}

/// `RUBBLE_CUDA_PROFILE=1`: the GPU time of every launch, by kernel, printed when the device
/// closes. (The events around each launch are in it: about a microsecond a launch.)
#[derive(Default)]
struct Profile {
    open: Vec<(String, [Raw<sys::CUevent>; 2])>,
    spare: Vec<[Raw<sys::CUevent>; 2]>,
    /// Launches and milliseconds.
    kernels: HashMap<String, (u64, f64)>,
}

impl std::fmt::Debug for Driver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CUDA {}", self.name)
    }
}

fn said(what: &str) -> impl Fn(DriverError) -> anyhow::Error + '_ {
    move |e| anyhow!("CUDA: {what}: {e:?}")
}

impl Driver {
    pub fn open() -> Result<Driver> {
        // SAFETY: a lookup of the driver's library.
        anyhow::ensure!(unsafe { sys::is_culib_present() }, "CUDA: no NVIDIA driver (libcuda) on this machine");
        let library = Library::get()?;
        result::init().map_err(said("the driver"))?;
        let device = result::device::get(0).map_err(said("no device"))?;
        // SAFETY: `device` is the driver's; the context stays retained while this lives.
        unsafe {
            let context = result::primary_ctx::retain(device).map_err(said("context"))?;
            result::ctx::set_current(context).map_err(said("context"))?;
            let stream = result::stream::create(result::stream::StreamKind::NonBlocking).map_err(said("stream"))?;
            let sms = result::device::get_attribute(device, sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).map_err(said("attribute"))?;
            let mut version = 0;
            let _ = sys::cuDriverGetVersion(&mut version);
            Ok(Driver {
                context: Raw(context),
                device,
                stream: Raw(stream),
                multiprocessors: sms.max(1) as u32,
                memory_bytes: result::device::total_mem(device).map_err(said("memory"))? as u64,
                name: result::device::get_name(device).map_err(said("name"))?,
                version: format!("{}.{}", version / 1000, version % 1000 / 10),
                library,
                sync_each: std::env::var("ENGINE_CUDA_SYNC").is_ok_and(|v| v == "1"),
                counts_on_host: std::env::var("RUBBLE_CUDA_INDIRECT").is_ok_and(|v| v == "host"),
                profile: std::env::var("RUBBLE_CUDA_PROFILE").is_ok_and(|v| v == "1").then(Default::default),
                kernels: Default::default(),
                pending: Default::default(),
            })
        }
    }

    /// Makes the context current on this thread.
    fn enter(&self) {
        // SAFETY: the context is retained while `self` lives.
        unsafe { result::ctx::set_current(self.context.0) }.expect("the CUDA context");
    }

    pub fn kernel(&self, module: &str, name: &str, e: &Entry) -> Result<Arc<Kernel>> {
        let key = (module.to_string(), name.to_string());
        if let Some(k) = lock(&self.kernels).get(&key) {
            return Ok(k.clone());
        }
        self.enter();
        let full = format!("{module}.{name}");
        let code = self.library.code(e);
        anyhow::ensure!(!code.is_empty(), "{full}: no device code (the library was built without nvcc)");
        // SAFETY: a fatbin nvcc wrote, whose entry and globals the library names.
        let k = unsafe {
            let module = result::module::load_data(code.as_ptr() as *const c_void).map_err(said("load")).context(full.clone())?;
            let function = |n: String| result::module::get_function(module, CString::new(n).expect("a name")).map_err(said("entry")).context(full.clone());
            let (direct, indirect) = (function(name.to_string())?, function(format!("{name}_gs"))?);
            let per = result::occupancy::max_active_block_per_multiprocessor(indirect, e.threads.iter().product::<u32>() as i32, 0).map_err(said("occupancy"))?;
            // A kernel without buffers has none.
            let (globals, bytes) = match e.fields.is_empty() {
                true => (0, 0),
                false => result::module::get_global(module, CString::new("SLANG_globalParams").expect("a name")).map_err(said("SLANG_globalParams")).context(full.clone())?,
            };
            Kernel {
                name: full,
                threads: e.threads,
                module: Raw(module),
                function: Raw(direct),
                indirect: Raw(indirect),
                blocks: per.max(1) as u32 * self.multiprocessors,
                globals,
                globals_bytes: bytes,
                bound: Default::default(),
            }
        };
        Ok(lock(&self.kernels).entry(key).or_insert(Arc::new(k)).clone())
    }

    /// Memory of `bytes`, zeroed (WebGPU's rule).
    pub fn alloc(&self, bytes: usize, host: bool) -> Result<Memory> {
        self.enter();
        // SAFETY: fresh memory of that size, freed once (`free`).
        unsafe {
            if host {
                let p = result::malloc_host(bytes, 0).map_err(said("host memory"))?;
                std::ptr::write_bytes(p as *mut u8, 0, bytes);
                return Ok(Memory::Host(Raw(p)));
            }
            let p = result::malloc_sync(bytes).or_else(|_| {
                // Buffers let go but not yet given back, first.
                result::stream::synchronize(self.stream.0)?;
                let freed = std::mem::take(&mut lock(&self.pending).freed);
                freed.into_iter().for_each(|f| self.free_now(f.1));
                result::malloc_sync(bytes)
            });
            let p = p.map_err(said("memory")).with_context(|| format!("{bytes} bytes"))?;
            result::memset_d8_async(p, 0, bytes, self.stream.0).map_err(said("zeroing"))?;
            Ok(Memory::Device(p))
        }
    }

    /// Gives memory back once the work made so far is done.
    pub fn free(&self, m: Memory) {
        let mut p = lock(&self.pending);
        let after = p.submitted + 1;
        p.freed.push((after, m));
    }

    fn free_now(&self, m: Memory) {
        // SAFETY: allocated by `alloc`, used by no pending work.
        let _ = match m {
            Memory::Device(p) => unsafe { result::free_sync(p) },
            Memory::Host(p) => unsafe { result::free_host(p.0) },
        };
    }

    /// The host's bytes into memory, after the work queued so far.
    pub fn write(&self, to: Ptr, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        self.enter();
        // SAFETY: in bounds (the caller's check); the driver copies pageable memory before
        // it returns.
        unsafe { result::memcpy_htod_async(to, data, self.stream.0) }.map_err(said("write"))
    }

    pub fn copy(&self, to: Ptr, from: Ptr, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.enter();
        // SAFETY: in bounds (the caller's check); device or page-locked memory both sides.
        unsafe { sys::cuMemcpyAsync(to, from, bytes, self.stream.0) }.result().map_err(said("copy"))
    }

    pub fn clear(&self, at: Ptr, bytes: usize) -> Result<()> {
        self.enter();
        // SAFETY: in bounds (the caller's check).
        unsafe { result::memset_d8_async(at, 0, bytes, self.stream.0) }.map_err(said("clear"))
    }

    /// Runs `k` over `grid` workgroups with `bank` as its buffers.
    pub fn launch(&self, k: &Kernel, bank: &[u8], grid: &Grid) -> Result<()> {
        let Some(p) = &self.profile else { return self.launch_now(k, bank, grid) };
        let mut p = lock(p);
        let [mut a, mut b] = p.spare.pop().map_or([None; 2], |e| e.map(Some));
        self.stamp(&mut a)?;
        self.launch_now(k, bank, grid)?;
        self.stamp(&mut b)?;
        p.open.push((k.name.clone(), [a.expect("stamped"), b.expect("stamped")]));
        if p.open.len() == 4096 {
            self.sum_up(&mut p)?;
        }
        Ok(())
    }

    /// Waits for the launches timed so far and adds them to their kernels.
    fn sum_up(&self, p: &mut Profile) -> Result<()> {
        self.enter();
        // SAFETY: this device's stream.
        unsafe { result::stream::synchronize(self.stream.0) }.map_err(said("the GPU work failed"))?;
        for (name, e) in std::mem::take(&mut p.open) {
            let k = p.kernels.entry(name).or_default();
            *k = (k.0 + 1, k.1 + self.between(e[0], e[1])? * 1e-6);
            p.spare.push(e);
        }
        Ok(())
    }

    fn print_profile(&self) -> Result<()> {
        let Some(p) = &self.profile else { return Ok(()) };
        let mut p = lock(p);
        self.sum_up(&mut p)?;
        p.spare.drain(..).flatten().for_each(|e| self.drop_event(e));
        let mut rows: Vec<_> = p.kernels.drain().collect();
        rows.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
        eprintln!("RUBBLE_CUDA_PROFILE: {:.2} ms in {} launches\n{:>10} {:>9} {:>9}  kernel", rows.iter().map(|r| r.1 .1).sum::<f64>(), rows.iter().map(|r| r.1 .0).sum::<u64>(), "ms", "launches", "us each");
        for (name, (n, ms)) in rows {
            eprintln!("{ms:>10.3} {n:>9} {:>9.2}  {name}", ms * 1e3 / n as f64);
        }
        Ok(())
    }

    fn launch_now(&self, k: &Kernel, bank: &[u8], grid: &Grid) -> Result<()> {
        self.enter();
        let mut groups = match *grid {
            Grid::Groups(g) => Some(g),
            Grid::Counts(_) => None,
        };
        // SAFETY: the bank's pointers are the bound buffers', alive until the submission
        // completes; `bank` is copied before the call returns.
        unsafe {
            {
                let mut bound = lock(&k.bound);
                if *bound != bank {
                    result::memcpy_htod_async(k.globals, bank, self.stream.0).map_err(said("globals"))?;
                    bound.clear();
                    bound.extend_from_slice(bank);
                }
            }
            if let (Grid::Counts(at), true) = (grid, self.counts_on_host) {
                let mut counts = [0u32; 3];
                result::memcpy_dtoh_async(&mut counts, *at, self.stream.0).map_err(said("counts"))?;
                result::stream::synchronize(self.stream.0).map_err(said("counts"))?;
                groups = Some(if counts.iter().any(|&n| n > crate::objects::MAX_GROUPS) { [0; 3] } else { counts });
            }
            let threads = (k.threads[0], k.threads[1], k.threads[2]);
            match (groups, grid) {
                (Some([x, y, z]), _) if x == 0 || y == 0 || z == 0 => return Ok(()),
                (Some([x, y, z]), _) => result::launch_kernel(k.function.0, (x, y, z), threads, 0, self.stream.0, &mut []),
                (None, Grid::Counts(at)) => {
                    let mut at = *at;
                    result::launch_kernel(k.indirect.0, (k.blocks, 1, 1), threads, 0, self.stream.0, &mut [&mut at as *mut Ptr as *mut c_void])
                }
                (None, Grid::Groups(_)) => unreachable!("groups given"),
            }
            .map_err(said("launch"))
            .with_context(|| k.name.clone())?;
            if self.sync_each {
                let (start, mut said_so) = (std::time::Instant::now(), false);
                // A kernel whose loop never ends says nothing by itself.
                while sys::cuStreamQuery(self.stream.0) == sys::CUresult::CUDA_ERROR_NOT_READY {
                    if start.elapsed().as_secs() >= 5 && !std::mem::replace(&mut said_so, true) {
                        eprintln!("CUDA: {} has run for 5 s and has not ended", k.name);
                    }
                }
                result::stream::synchronize(self.stream.0).map_err(said("it failed")).with_context(|| k.name.clone())?;
            }
        }
        Ok(())
    }

    /// An event on the stream now (a timestamp).
    pub fn stamp(&self, e: &mut Option<Raw<sys::CUevent>>) -> Result<()> {
        self.enter();
        if e.is_none() {
            *e = Some(Raw(event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).map_err(said("event"))?));
        }
        // SAFETY: a live event.
        unsafe { event::record(e.expect("made above").0, self.stream.0) }.map_err(said("event"))
    }

    /// Nanoseconds from `a` to `b`, both reached.
    pub fn between(&self, a: Raw<sys::CUevent>, b: Raw<sys::CUevent>) -> Result<f64> {
        self.enter();
        // SAFETY: recorded events of this stream, waited for.
        Ok(unsafe { event::elapsed(a.0, b.0) }.map_err(said("timestamps"))? as f64 * 1e6)
    }

    pub fn drop_event(&self, e: Raw<sys::CUevent>) {
        self.enter();
        // SAFETY: created by `stamp`, dropped once.
        let _ = unsafe { event::destroy(e.0) };
    }

    /// Everything so far, done. An error here is a kernel that failed.
    pub fn sync(&self) -> Result<()> {
        self.enter();
        // SAFETY: this device's stream.
        unsafe { result::stream::synchronize(self.stream.0) }.map_err(said("the GPU work failed (ENGINE_CUDA_SYNC=1 names the kernel)"))
    }

    /// Ends a submission: its number.
    pub fn submitted(&self) -> Result<u64> {
        self.enter();
        let mut p = lock(&self.pending);
        let e = match p.spare.pop() {
            Some(e) => e,
            None => Raw(event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(said("event"))?),
        };
        // SAFETY: a live event.
        unsafe { event::record(e.0, self.stream.0) }.map_err(said("event"))?;
        p.submitted += 1;
        let n = p.submitted;
        p.events.push_back((n, e));
        Ok(n)
    }

    /// Calls `f` once the submissions made so far are done, from [`Driver::poll`] or
    /// [`Driver::wait`].
    pub fn when_done(&self, f: Box<dyn FnOnce() + Send>) {
        let mut p = lock(&self.pending);
        let at = p.submitted;
        p.callbacks.push_back((at, f));
    }

    /// Waits for submission `n` (every one, without a number), then what [`Driver::poll`] does.
    pub fn wait(&self, n: Option<u64>) -> Result<bool> {
        self.enter();
        let e = {
            let p = lock(&self.pending);
            let n = n.unwrap_or(p.submitted);
            anyhow::ensure!(n <= p.submitted, "submission {n} was never made (the last is {})", p.submitted);
            p.events.iter().find(|e| e.0 >= n).map(|e| e.1)
        };
        if let Some(e) = e {
            // SAFETY: a recorded event.
            unsafe { event::synchronize(e.0) }.map_err(said("the GPU work failed (ENGINE_CUDA_SYNC=1 names the kernel)"))?;
        }
        self.poll()
    }

    /// Calls the callbacks and frees the buffers whose work is done; whether none is left.
    pub fn poll(&self) -> Result<bool> {
        self.enter();
        let (mut calls, mut frees) = (Vec::new(), Vec::new());
        let empty = {
            let mut p = lock(&self.pending);
            while let Some(&(n, e)) = p.events.front() {
                // SAFETY: a recorded event.
                match unsafe { event::query(e.0) } {
                    Ok(()) => {}
                    Err(DriverError(sys::CUresult::CUDA_ERROR_NOT_READY)) => break,
                    Err(x) => return Err(said("the GPU work failed (ENGINE_CUDA_SYNC=1 names the kernel)")(x)),
                }
                p.completed = n;
                p.events.pop_front();
                p.spare.push(e);
            }
            let done = p.completed;
            while p.callbacks.front().is_some_and(|c| c.0 <= done) {
                calls.push(p.callbacks.pop_front().expect("checked").1);
            }
            let (free, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut p.freed).into_iter().partition(|f| f.0 <= done);
            p.freed = keep;
            frees.extend(free);
            p.events.is_empty()
        };
        frees.into_iter().for_each(|f| self.free_now(f.1));
        calls.into_iter().for_each(|f| f());
        Ok(empty)
    }
}

impl Drop for Driver {
    fn drop(&mut self) {
        if let Err(e) = self.print_profile() {
            eprintln!("RUBBLE_CUDA_PROFILE: {e:#}");
        }
        // SAFETY: nothing of this device is used after it; every handle here is its own.
        unsafe {
            if result::ctx::set_current(self.context.0).is_err() {
                return;
            }
            let _ = result::stream::synchronize(self.stream.0);
            let mut p = std::mem::take(&mut *lock(&self.pending));
            p.freed.drain(..).for_each(|f| self.free_now(f.1));
            p.events.iter().map(|e| e.1).chain(p.spare).for_each(|e| _ = event::destroy(e.0));
            lock(&self.kernels).drain().for_each(|(_, k)| _ = result::module::unload(k.module.0));
            let _ = result::stream::destroy(self.stream.0);
            let _ = result::primary_ctx::release(self.device);
        }
    }
}

/// The workgroups of a launch: given, or three numbers in GPU memory.
#[derive(Clone, Copy, Debug)]
pub enum Grid {
    Groups([u32; 3]),
    Counts(Ptr),
}
