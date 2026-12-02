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
    /// collider), and `cpl_plan` alone, timed by events around its launch. `wide` (with
    /// `cands` `None`): `cpl_scan` then the plan (mode 2), timed together. `serial`: its
    /// lane-0 walk. Returns each launch's GPU ms and, after the last, the plan's records
    /// (every vehicle's region of gMisc) and the work buffer's cleared words (status,
    /// share counts). The share counts add up over the reps.
    #[doc(hidden)]
    pub fn debug_plan(
        &mut self,
        steps: u32,
        cands: Option<&[Vec<u32>]>,
        wide: bool,
        serial: bool,
        reps: u32,
    ) -> Result<(Vec<f64>, Vec<u32>, Vec<u32>), ExecError> {
        unsafe { result::ctx::set_current(self.sim.ctx) }.map_err(backend)?;
        self.wait()?;
        let mut p = self.params_now(steps);
        p.serial_plan = u32::from(serial);
        let wide = wide && cands.is_none();
        p.mode = if cands.is_some() {
            1
        } else if wide {
            2
        } else {
            0
        };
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
        let cmds: Vec<cw::Cmd> = cw::plan_alone(&wl, false, 0, "plan-time")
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
                // cpl_scan appends: each rep's candidates from none (cpl_bounds clears
                // them in a window).
                if wide {
                    result::memset_d8_async(self.work + wl.cand_counts(), 0, 4 * nv as usize, self.stream)
                        .map_err(backend)?;
                }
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
            if wide {
                let groups = self.sim.collider_count.div_ceil(256).max(1);
                self.launch(cw::Entry::Scan, Some(groups))?;
            }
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

    /// Measurement and tests: `cpl_emit` alone over the proxied list the last
    /// [`Self::debug_plan`] left (a plan of `steps` steps), as `walk` 0 (the emit), 1 (its
    /// reference walk on one lane) or 2 (that walk on every lane). `test`: the plan's
    /// records first given test impulses (`engine_exec`'s
    /// `coupling::world::emit_test_records`, seed and how), put back after. `reps`
    /// launches from the same impulse list, each timed by events. Returns the times, the
    /// last launch's records sorted by key, and the status word; the impulse list's
    /// count is put back.
    #[doc(hidden)]
    #[allow(clippy::type_complexity)]
    pub fn debug_emit_records(
        &mut self,
        steps: u32,
        walk: u32,
        test: Option<(u64, u32)>,
        reps: u32,
    ) -> Result<(Vec<f64>, Vec<[u32; 8]>, u32), ExecError> {
        use engine_schema::{IMPULSE_BASE, IMPULSE_CAP, IMPULSE_COUNT};
        self.wait()?;
        let mut p = self.params_now(steps);
        p.serial_plan = walk;
        self.write_params_block(&p)?;
        let l = self.layout;
        let (misc, _) = self.explicit.buffer(plan::BIND_MISC);
        let misc_at = misc + 16 * u64::from(l.misc_base);
        let kept = match test {
            Some((seed, how)) => {
                let all = self.explicit.download_words(plan::BIND_MISC)?;
                let a = 4 * l.misc_base as usize;
                let words = all[a..a + 4 * l.misc_words() as usize].to_vec();
                let mut t = words.clone();
                for v in 0..l.vehicles {
                    cw::emit_test_records(&l, &mut t, v, seed, how);
                }
                unsafe {
                    result::memcpy_htod_async(misc_at, bytemuck::cast_slice::<u32, u8>(&t), self.stream)
                        .map_err(backend)?;
                    result::stream::synchronize(self.stream).map_err(backend)?;
                }
                Some(words)
            }
            None => None,
        };
        let wl = self.work_layout;
        let (scratch, _) = self.sim.buffer(21);
        let count_at = scratch + 4 * u64::from(IMPULSE_COUNT);
        let stream = self.stream;
        let read = |at: u64, words: usize| -> Result<Vec<u32>, ExecError> {
            let mut out = vec![0u32; words];
            unsafe {
                result::memcpy_dtoh_async(bytemuck::cast_slice_mut::<u32, u8>(&mut out), at, stream)
                    .map_err(backend)?;
                result::stream::synchronize(stream).map_err(backend)?;
            }
            Ok(out)
        };
        let count0 = read(count_at, 1)?[0];
        unsafe {
            result::memcpy_dtod_async(self.list_args, self.work + 4 * wl.list_word, 4, self.stream)
                .map_err(backend)?;
        }
        let mut times = Vec::new();
        for _ in 0..reps.max(1) {
            unsafe {
                result::memcpy_htod_async(count_at, bytemuck::bytes_of(&count0), self.stream)
                    .map_err(backend)?;
            }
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
        let count1 = read(count_at, 1)?[0].min(IMPULSE_CAP);
        let n = count1.saturating_sub(count0) as usize;
        let words = read(scratch + 4 * u64::from(IMPULSE_BASE + 8 * count0), 8 * n.max(1))?;
        let mut recs: Vec<[u32; 8]> = words
            .chunks_exact(8)
            .take(n)
            .map(|c| c.try_into().unwrap())
            .collect();
        recs.sort_by_key(|r| (r[1], r[0]));
        unsafe {
            result::memcpy_htod_async(count_at, bytemuck::bytes_of(&count0), self.stream)
                .map_err(backend)?;
            if let Some(w) = &kept {
                result::memcpy_htod_async(misc_at, bytemuck::cast_slice::<u32, u8>(w), self.stream)
                    .map_err(backend)?;
            }
            result::stream::synchronize(self.stream).map_err(backend)?;
        }
        let status = self.read_work(0, 2)?[1];
        Ok((times, recs, status))
    }
}
