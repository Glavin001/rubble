//! Measurement tools for same-input rigid A/Bs on CUDA (`examples/rigid_replay.rs`): a
//! device-side snapshot of every binding and of the host's step state, the step modes
//! as a mutable value, and an event pair around every launch. Nothing here runs unless a
//! tool calls it; a step without them is unchanged.

use crate::{backend, CudaSim};
use cudarc::driver::{result, sys};
use engine_exec::rigid_plan::StepModes;
use engine_exec::ExecError;
use engine_schema::StepCounters;

/// Every binding's bytes on the device and the host state a step reads.
pub struct RigidSnapshot {
    bufs: Vec<(sys::CUdeviceptr, u64)>,
    last_counters: StepCounters,
    steps_done: u32,
    counted_steps: u32,
    contacts_parity: u32,
    wake_pending: bool,
}

impl CudaSim {
    /// The step modes the next step plans with (measurement: flip one and time it).
    pub fn modes_mut(&mut self) -> &mut StepModes {
        &mut self.modes
    }

    /// Copy every binding to new device memory, with the host's step state.
    pub fn save_snapshot(&mut self) -> Result<RigidSnapshot, ExecError> {
        self.bind_ctx()?;
        unsafe { result::stream::synchronize(self.stream) }.map_err(backend)?;
        let mut bufs = Vec::new();
        for (i, &b) in self.bufs.iter().enumerate() {
            let bytes = self.sizes[i].max(16);
            let ptr = unsafe { result::malloc_sync(bytes as usize) }.map_err(backend)?;
            unsafe { result::memcpy_dtod_async(ptr, b, bytes as usize, self.stream) }
                .map_err(backend)?;
            bufs.push((ptr, bytes));
        }
        unsafe { result::stream::synchronize(self.stream) }.map_err(backend)?;
        Ok(RigidSnapshot {
            bufs,
            last_counters: self.last_counters,
            steps_done: self.steps_done,
            counted_steps: self.counted_steps,
            contacts_parity: self.contacts_parity,
            wake_pending: self.wake_pending,
        })
    }

    /// Put a snapshot back (device bindings and host step state).
    pub fn restore_snapshot(&mut self, s: &RigidSnapshot) -> Result<(), ExecError> {
        self.bind_ctx()?;
        for (i, &(ptr, bytes)) in s.bufs.iter().enumerate() {
            unsafe { result::memcpy_dtod_async(self.bufs[i], ptr, bytes as usize, self.stream) }
                .map_err(backend)?;
        }
        unsafe { result::stream::synchronize(self.stream) }.map_err(backend)?;
        self.last_counters = s.last_counters;
        self.steps_done = s.steps_done;
        self.counted_steps = s.counted_steps;
        self.contacts_parity = s.contacts_parity;
        self.wake_pending = s.wake_pending;
        self.indirect_dirty = true;
        Ok(())
    }

    /// Free a snapshot's device memory.
    pub fn free_snapshot(&mut self, s: RigidSnapshot) {
        if self.bind_ctx().is_ok() {
            for (ptr, _) in s.bufs {
                let _ = unsafe { result::free_sync(ptr) };
            }
        }
    }

    /// One step timed on the GPU (event to event, ms), waiting for it.
    pub fn step_timed(&mut self) -> Result<(f64, StepCounters), ExecError> {
        self.bind_ctx()?;
        let a = result::event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).map_err(backend)?;
        let b = result::event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).map_err(backend)?;
        unsafe { result::event::record(a, self.stream) }.map_err(backend)?;
        self.step_submit()?;
        unsafe { result::event::record(b, self.stream) }.map_err(backend)?;
        let c = self.drain()?;
        let ms = f64::from(unsafe { result::event::elapsed(a, b) }.map_err(backend)?);
        unsafe {
            let _ = result::event::destroy(a);
            let _ = result::event::destroy(b);
        }
        Ok((ms, c))
    }

    /// One step with every launch timed: `(kernel, ms)` in launch order.
    pub fn step_kernels(&mut self) -> Result<Vec<(&'static str, f64)>, ExecError> {
        self.kernel_events = Some(Vec::new());
        let r = self.step_submit().and_then(|()| self.drain());
        let events = self.kernel_events.take().unwrap_or_default();
        r?;
        let mut out = Vec::with_capacity(events.len());
        for (name, a, b) in events {
            let ms = f64::from(unsafe { result::event::elapsed(a, b) }.map_err(backend)?);
            unsafe {
                let _ = result::event::destroy(a);
                let _ = result::event::destroy(b);
            }
            out.push((name, ms));
        }
        Ok(out)
    }

    /// The first `count` words of binding `slot` from word `first` (diagnostics).
    pub fn read_words_at(&mut self, slot: usize, first: usize, count: usize) -> Vec<u32> {
        let all = self.download_words(slot, first + count);
        all[first.min(all.len())..].to_vec()
    }
}
