//! Measurement and tests: the coupling plan and emit passes alone on a [`CudaWorld`]
//! (`examples/plan_cost.rs`).

use super::CudaWorld;
use crate::backend;
use cudarc::driver::result;
use engine_exec::explicit_plan as plan;
use engine_exec::explicit_plan::coupling::world as cw;
use engine_exec::ExecError;

impl CudaWorld {
    /// Measurement and tests: the plan alone from the current state, as a window of
    /// `steps` explicit steps. The clears and `cpl_bounds` once; then, `reps` times, the
    /// proxied list's count cleared, with `cands` (per vehicle) its candidates written as
    /// `cpl_query` would leave them (the plan's mode 1; `None`: mode 0, the scan of every
    /// collider), and `cpl_plan` alone, timed by events around its launch. `serial`: its
    /// lane-0 walk. Returns each launch's GPU ms and, after the last, the plan's records
    /// (every vehicle's region of gMisc) and the work buffer's cleared words (status,
    /// share counts). The share counts add up over the reps.
    #[doc(hidden)]
    pub fn debug_plan(
        &mut self,
        steps: u32,
        cands: Option<&[Vec<u32>]>,
        serial: bool,
        reps: u32,
    ) -> Result<(Vec<f64>, Vec<u32>, Vec<u32>), ExecError> {
        unsafe { result::ctx::set_current(self.sim.ctx) }.map_err(backend)?;
        self.wait()?;
        let mut p = self.params_now(steps);
        p.serial_plan = u32::from(serial);
        if cands.is_some() {
            p.mode = 1;
        }
        self.write_params_block(&p)?;
        // The records zeroed first: a run's words are its own (none left by an earlier one).
        let l = self.layout;
        let (misc, _) = self.explicit.buffer(plan::BIND_MISC);
        unsafe {
            result::memset_d8_async(
                misc + 16 * u64::from(l.misc_base),
                0,
                16 * l.misc_words() as usize,
                self.stream,
            )
            .map_err(backend)?;
        }
        let nv = self.work_layout.vehicles;
        let wl = self.work_layout;
        // The clears and the bounds: the plan-alone commands up to the plan.
        let cmds: Vec<cw::Cmd> = cw::plan_alone(&wl, false, "plan-time")
            .into_iter()
            .take_while(|c| {
                !matches!(
                    c,
                    cw::Cmd::Dispatch {
                        entry: cw::Entry::Plan,
                        ..
                    }
                )
            })
            .collect();
        self.replay(&cmds, 0, &mut None)?;
        let mut times = Vec::new();
        for _ in 0..reps.max(1) {
            unsafe {
                result::memset_d8_async(self.work + 4 * wl.list_word, 0, 4, self.stream)
                    .map_err(backend)?;
            }
            if let Some(c) = cands {
                for (v, list) in c.iter().enumerate().take(nv as usize) {
                    let n = (list.len() as u32).min(wl.cand_cap) as usize;
                    let at =
                        4 * (wl.extra_word + 9 * u64::from(nv) + u64::from(wl.cand_cap) * v as u64);
                    unsafe {
                        if n > 0 {
                            result::memcpy_htod_async(
                                self.work + at,
                                bytemuck::cast_slice::<u32, u8>(&list[..n]),
                                self.stream,
                            )
                            .map_err(backend)?;
                        }
                        result::memcpy_htod_async(
                            self.work + wl.cand_counts() + 4 * v as u64,
                            bytemuck::bytes_of(&(list.len() as u32)),
                            self.stream,
                        )
                        .map_err(backend)?;
                    }
                }
            }
            let mut ev = Some(Vec::new());
            self.stamp(&mut ev)?;
            self.launch(cw::Entry::Plan, Some(nv))?;
            self.stamp(&mut ev)?;
            let ev = ev.unwrap();
            unsafe { result::stream::synchronize(self.stream) }.map_err(backend)?;
            let ms = unsafe { result::event::elapsed(ev[0], ev[1]) }.map_err(backend)?;
            times.push(f64::from(ms));
            for e in ev {
                unsafe {
                    let _ = result::event::destroy(e);
                }
            }
        }
        let misc = self.explicit.download_words(plan::BIND_MISC)?;
        let a = 4 * l.misc_base as usize;
        let records = misc[a..a + 4 * l.misc_words() as usize].to_vec();
        let work = self.read_work(0, (wl.cleared / 4) as usize)?;
        // The next step writes its own parameters.
        Ok((times, records, work))
    }

    /// Measurement: `cpl_emit` alone over the proxied list the last [`Self::debug_plan`]
    /// left (its records' impulses as they stand), `reps` launches, each timed by events.
    #[doc(hidden)]
    pub fn debug_emit(&mut self, reps: u32) -> Result<Vec<f64>, ExecError> {
        unsafe { result::ctx::set_current(self.sim.ctx) }.map_err(backend)?;
        let wl = self.work_layout;
        unsafe {
            result::memcpy_dtod_async(self.list_args, self.work + 4 * wl.list_word, 4, self.stream)
                .map_err(backend)?;
        }
        let mut times = Vec::new();
        for _ in 0..reps.max(1) {
            let mut ev = Some(Vec::new());
            self.stamp(&mut ev)?;
            self.launch(cw::Entry::Emit, None)?;
            self.stamp(&mut ev)?;
            let ev = ev.unwrap();
            unsafe { result::stream::synchronize(self.stream) }.map_err(backend)?;
            times.push(f64::from(
                unsafe { result::event::elapsed(ev[0], ev[1]) }.map_err(backend)?,
            ));
            for e in ev {
                unsafe {
                    let _ = result::event::destroy(e);
                }
            }
        }
        Ok(times)
    }
}
