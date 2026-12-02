//! Measurement only: per step, what the rigid plan was given and chose (the counters it
//! planned from, how old they were, whether the solve loop and the colour headrooms were
//! used). Off unless a host turns it on ([`set_enabled`]); read with [`drain`]. A
//! pipelined host (the browser) plans from the last counters that came back, so this
//! shows how stale they were at each step (`first-load-peaks.md`).

use engine_exec::rigid_plan::{self, StepInputs, StepModes};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

static ON: AtomicBool = AtomicBool::new(false);
static LOG: Mutex<Vec<[u32; 8]>> = Mutex::new(Vec::new());
const CAP: usize = 100_000;

/// Record from now on (`true`) or stop; either way the log is cleared.
pub fn set_enabled(on: bool) {
    ON.store(on, Ordering::Relaxed);
    LOG.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// Rows since the last drain: `[step, awake, contacts, colours, counted_steps, loop,
/// colour headroom, colour-round headroom]` (the counters as the plan saw them;
/// `counted_steps`: the step count when the awake count was last drained; flags 0/1).
pub fn drain() -> Vec<[u32; 8]> {
    std::mem::take(&mut *LOG.lock().unwrap_or_else(|e| e.into_inner()))
}

pub(super) fn record(m: &StepModes, i: &StepInputs, counted_steps: u32) {
    if !ON.load(Ordering::Relaxed) {
        return;
    }
    let mut log = LOG.lock().unwrap_or_else(|e| e.into_inner());
    if log.len() < CAP {
        log.push([
            i.steps_done,
            i.last.awake_count,
            i.last.contact_count,
            i.last.color_count,
            counted_steps,
            u32::from(rigid_plan::solve_loop(m, i)),
            u32::from(m.color_headroom.is_some()),
            u32::from(m.color_round_headroom.is_some()),
        ]);
    }
}
