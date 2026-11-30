//! Measurements of the fracture stage's launches themselves (feature `stress`): whether an
//! indirect launch ran any workgroup ([`crate::fracture_profile::LaunchTimes::empty_check`]),
//! and the T4's floor for a launch ([`CudaFracture::launch_floor`]). Waits on the stream;
//! never in a timed run.

use super::{backend, err, CudaFracture, Launch};
use cudarc::driver::{result, sys};
use engine_exec::ExecError;
use stress_layout::plan::Module;

/// GPU microseconds a launch, each the mean over a run of launches between two events.
#[derive(Clone, Copy, Debug)]
pub struct LaunchFloor {
    /// `{entry}_gs` over its blocks, reading workgroup counts of zero (every block returns).
    pub indirect_empty_us: f64,
    /// The plain entry, one block.
    pub direct_one_block_us: f64,
    /// Two events with nothing between (what the profile's event pairs add).
    pub event_pair_us: f64,
    /// The blocks the `_gs` launch runs.
    pub gs_blocks: u32,
    /// The same launches captured once into a CUDA graph of `n` nodes and the graph
    /// launched (warm): its time over `n`.
    pub graph_indirect_empty_us: f64,
    pub graph_direct_one_block_us: f64,
}

impl CudaFracture {
    /// With the profile's empty check on: wait for the stream and read the counts an
    /// indirect launch read; whether they were zero.
    pub(super) fn launched_nothing(&self, how: Launch) -> Result<bool, ExecError> {
        let (Launch::Indirect(ptr), Some(true)) =
            (how, self.profile.as_ref().map(|p| p.empty_check))
        else {
            return Ok(false);
        };
        let mut w = [0u32; 3];
        unsafe {
            result::stream::synchronize(self.stream).map_err(backend)?;
            result::memcpy_dtoh_async(
                bytemuck::cast_slice_mut::<u32, u8>(&mut w),
                ptr,
                self.stream,
            )
            .map_err(backend)?;
            result::stream::synchronize(self.stream).map_err(backend)?;
        }
        Ok(w[0] == 0 || w[1] == 0 || w[2] == 0)
    }

    /// `n` launches of `module.entry` each way, timed by events around each run of them
    /// (the stage must be idle; its buffers are the loaded world's: the one-block launch
    /// does that block's work, so call this after the frames being measured).
    pub fn launch_floor(
        &mut self,
        module: Module,
        entry: &'static str,
        n: u32,
    ) -> Result<LaunchFloor, ExecError> {
        let k = self
            .kernels
            .iter()
            .find(|((m, e, _), _)| *m == module && *e == entry)
            .map(|(_, k)| k)
            .ok_or_else(|| err(format!("{}.{entry}: not loaded", module.name())))?;
        let (function, gs, blocks, threads) = (k.function, k.gs, k.blocks, k.threads);
        let zero = unsafe { result::malloc_sync(16) }.map_err(backend)?;
        unsafe { result::memset_d8_sync(zero, 0, 16) }.map_err(backend)?;
        let ev =
            |_: ()| result::event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).map_err(backend);
        let (a, b) = (ev(())?, ev(())?);
        let stream = self.stream;
        let time = |launch: &dyn Fn() -> Result<(), ExecError>| -> Result<f64, ExecError> {
            unsafe { result::event::record(a, stream) }.map_err(backend)?;
            for _ in 0..n {
                launch()?;
            }
            unsafe { result::event::record(b, stream) }.map_err(backend)?;
            unsafe { result::stream::synchronize(stream) }.map_err(backend)?;
            Ok(
                1e3 * f64::from(unsafe { result::event::elapsed(a, b) }.map_err(backend)?)
                    / f64::from(n.max(1)),
            )
        };
        let t = (threads[0], threads[1], threads[2]);
        let indirect = || -> Result<(), ExecError> {
            let mut ptr = zero;
            let mut params = [&mut ptr as *mut sys::CUdeviceptr as *mut std::ffi::c_void];
            unsafe { result::launch_kernel(gs, (blocks, 1, 1), t, 0, stream, &mut params) }
                .map_err(backend)
        };
        let direct = || -> Result<(), ExecError> {
            unsafe { result::launch_kernel(function, (1, 1, 1), t, 0, stream, &mut []) }
                .map_err(backend)
        };
        // `n` launches captured into a graph, the graph launched twice (the first warms it),
        // the second timed.
        let graph = |launch: &dyn Fn() -> Result<(), ExecError>| -> Result<f64, ExecError> {
            unsafe {
                result::stream::begin_capture(
                    stream,
                    sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
                )
            }
            .map_err(backend)?;
            for _ in 0..n {
                launch()?;
            }
            let g = unsafe { result::stream::end_capture(stream) }.map_err(backend)?;
            let exec = unsafe { result::graph::instantiate(g, sys::CUgraphInstantiate_flags(0)) }
                .map_err(backend)?;
            unsafe { result::graph::launch(exec, stream) }.map_err(backend)?;
            unsafe { result::event::record(a, stream) }.map_err(backend)?;
            unsafe { result::graph::launch(exec, stream) }.map_err(backend)?;
            unsafe { result::event::record(b, stream) }.map_err(backend)?;
            unsafe { result::stream::synchronize(stream) }.map_err(backend)?;
            let ms = f64::from(unsafe { result::event::elapsed(a, b) }.map_err(backend)?);
            unsafe {
                let _ = result::graph::exec_destroy(exec);
                let _ = result::graph::destroy(g);
            }
            Ok(1e3 * ms / f64::from(n.max(1)))
        };
        // Once each first (a launch's first use loads its code).
        time(&indirect)?;
        time(&direct)?;
        let out = LaunchFloor {
            indirect_empty_us: time(&indirect)?,
            direct_one_block_us: time(&direct)?,
            // No launch between: the pair's own time (the mean times n).
            event_pair_us: time(&|| Ok(()))? * f64::from(n.max(1)),
            gs_blocks: blocks,
            graph_indirect_empty_us: graph(&indirect)?,
            graph_direct_one_block_us: graph(&direct)?,
        };
        unsafe {
            let _ = result::event::destroy(a);
            let _ = result::event::destroy(b);
            let _ = result::free_sync(zero);
        }
        Ok(out)
    }
}
