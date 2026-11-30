//! The fracture stage's GPU time launch by launch (feature `stress`): an event before and
//! after each launch [`crate::fracture_host::CudaFracture`] queues while a [`LaunchTimes`]
//! is set, summed by the group the host named (the in-step contact fracture, the ingest,
//! the frame) and the kernel. A measurement only: the events sit between launches on the
//! one stream, so they change no result, and they cost a little GPU time of their own
//! (the frame's total is read without them: `CudaFractureWorld::frame_ms`).

use cudarc::driver::{result, sys};
use engine_exec::ExecError;
use stress_layout::plan::Module;

fn backend(e: cudarc::driver::DriverError) -> ExecError {
    ExecError::Backend(format!("CUDA: {e:?}"))
}

/// One kernel's launches in a group: launches and GPU milliseconds, summed.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelTime {
    pub group: &'static str,
    pub kernel: String,
    pub launches: u32,
    pub ms: f64,
}

pub struct LaunchTimes {
    /// Events made so far, reused frame to frame.
    pool: Vec<sys::CUevent>,
    used: usize,
    /// Each launch (or copy): its group, its name and its two events' places in `pool`.
    marks: Vec<(&'static str, String, usize, usize)>,
    /// The group the next launches belong to.
    pub group: &'static str,
    /// `FRACTURE_PROFILE_EMPTY=1`: after each indirect launch the stream is waited for and
    /// its workgroup counts read; a launch of no workgroups is named `kernel [empty]` (a
    /// measurement of launches that do no work; the waits change no result).
    pub empty_check: bool,
}

impl LaunchTimes {
    pub fn new() -> LaunchTimes {
        LaunchTimes {
            pool: Vec::new(),
            used: 0,
            marks: Vec::new(),
            group: "fracture",
            empty_check: std::env::var("FRACTURE_PROFILE_EMPTY").as_deref() == Ok("1"),
        }
    }

    /// An event recorded on `stream` now (its place in the pool).
    pub fn mark(&mut self, stream: sys::CUstream) -> Result<usize, ExecError> {
        if self.used == self.pool.len() {
            self.pool.push(
                result::event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).map_err(backend)?,
            );
        }
        let k = self.used;
        unsafe { result::event::record(self.pool[k], stream) }.map_err(backend)?;
        self.used += 1;
        Ok(k)
    }

    /// The launch between events `a` and `b` (from [`Self::mark`]).
    pub fn launched(&mut self, module: Module, entry: &'static str, a: usize, b: usize) {
        self.marks
            .push((self.group, format!("{}.{entry}", module.name()), a, b));
    }

    /// The last launch ran no workgroups ([`Self::empty_check`]).
    pub fn last_was_empty(&mut self) {
        if let Some(m) = self.marks.last_mut() {
            m.1.push_str(" [empty]");
        }
    }

    /// A copy between events `a` and `b` (the status ring's readback), named `what`.
    pub fn copied(&mut self, what: &'static str, a: usize, b: usize) {
        self.marks.push((self.group, what.to_string(), a, b));
    }

    /// The launches since the last call, summed by group and kernel in their first
    /// launch's order; the events are kept for the next frame. The stream must be done.
    pub fn take(&mut self) -> Result<Vec<KernelTime>, ExecError> {
        let mut out: Vec<KernelTime> = Vec::new();
        for (group, kernel, a, b) in std::mem::take(&mut self.marks) {
            let ms = f64::from(
                unsafe { result::event::elapsed(self.pool[a], self.pool[b]) }.map_err(backend)?,
            );
            match out
                .iter_mut()
                .find(|t| t.group == group && t.kernel == kernel)
            {
                Some(t) => {
                    t.launches += 1;
                    t.ms += ms;
                }
                None => out.push(KernelTime {
                    group,
                    kernel,
                    launches: 1,
                    ms,
                }),
            }
        }
        self.used = 0;
        Ok(out)
    }
}

impl Drop for LaunchTimes {
    fn drop(&mut self) {
        for e in &self.pool {
            unsafe {
                let _ = result::event::destroy(*e);
            }
        }
    }
}
