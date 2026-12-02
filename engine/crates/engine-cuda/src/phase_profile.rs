//! GPU time per phase of a step: events recorded at each `Cmd::Phase` of a profiled step.

use crate::{backend, CudaSim};
use cudarc::driver::{result, sys};
use engine_exec::ExecError;

impl CudaSim {
    /// One step with GPU time per phase (ms, summed over the iterations'
    /// segments), from events recorded at each `Cmd::Phase`.
    pub fn step_profiled(&mut self) -> Result<Vec<(&'static str, f64)>, ExecError> {
        self.bind_ctx()?;
        let start = result::event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).map_err(backend)?;
        unsafe { result::event::record(start, self.stream) }.map_err(backend)?;
        self.profiling = true;
        let r = self.step_submit();
        self.profiling = false;
        r?;
        self.drain()?;
        let out = self.phase_ms(start)?;
        self.last_timings.total_gpu = out.iter().map(|(_, ms)| ms).sum();
        Ok(out)
    }

    /// Record an event at each `Cmd::Phase` of the steps queued from now (read by
    /// [`Self::phase_ms`]; [`Self::step_profiled`] for one step).
    pub fn set_profiling(&mut self, on: bool) {
        self.profiling = on;
    }

    /// GPU ms of each phase since `start` (an event recorded on the stream before the
    /// profiled steps; destroyed here), summed by name. The stream must be done.
    pub fn phase_ms(&mut self, start: sys::CUevent) -> Result<Vec<(&'static str, f64)>, ExecError> {
        let mut out: Vec<(&'static str, f64)> = Vec::new();
        let mut prev = start;
        for (name, ev) in std::mem::take(&mut self.phase_events) {
            let ms = f64::from(unsafe { result::event::elapsed(prev, ev) }.map_err(backend)?);
            match out.iter_mut().find(|(n, _)| *n == name) {
                Some(slot) => slot.1 += ms,
                None => out.push((name, ms)),
            }
            unsafe { result::event::destroy(prev) }.map_err(backend)?;
            prev = ev;
        }
        unsafe { result::event::destroy(prev) }.map_err(backend)?;
        Ok(out)
    }
}
