//! `--kernel-profile FILE` (with `--from-fixture ROW.fx --ab-switch SWITCH`): the scenario
//! matrix's Metal profile mode (`tools/scenario-matrix/metal_profile.py`). Measurement
//! only: it runs instead of the A/B and exits.
//!
//! The frame profiled is the CUDA profile mode's: the first frame of 34 steps from the
//! saved state with the switch on (after one untimed frame from it, so every pipeline is
//! built). `KP_REPS` (default 7) repetitions, each from the state, of three ways of
//! running it (`engine_webgpu::LaunchTiming`):
//!
//! - `frame_wall_ms`: as it runs, untimed: submit to finish on the host's clock (the
//!   scenario matrix's own frame time; it includes the submit and the wake-up, tens of
//!   µs). GPU timestamps around a whole frame are not used: on this backend a long
//!   pass's stamps came back stale or reversed in about half the frames.
//! - `passes`: every launch in its own timed compute pass, one command buffer
//!   (`ExplicitBeamsGpu::profile_launches`): each kernel's time in the frame. Apple GPUs
//!   sample timestamps only at pass boundaries, so this is the finest in-frame split.
//! - `alone`: the same with every launch in its own command buffer, waited for first:
//!   each dispatch alone on an idle GPU (engine-metal's kernel replay's conditions).
//!
//! `KP_WARM_MS` (default 300): frames from the state first, so the GPU leaves its idle clock.
//! Writes FILE (JSON): the adapter, the frames' wall ms, then for `passes` and `alone`
//! per repetition the span, busy time and each launch's kernel entry and ms (null: an
//! empty indirect dispatch, nothing stamped).

use engine_webgpu::{ExplicitBeamsGpu, GpuSnapshot, LaunchProfile, LaunchTiming};
use serde_json::{json, Value};

const STEPS: u32 = 34;

fn env_u(k: &str, d: u32) -> u32 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// From the state with the switch on, one untimed frame, then the state again.
fn from_state(x: &mut ExplicitBeamsGpu, snap: &GpuSnapshot, on: &dyn Fn(&mut ExplicitBeamsGpu, bool)) {
    x.restore(snap);
    on(x, true);
    x.frame(STEPS);
    x.wait();
    // (The snapshot holds the planner's words, a perf switch among them: set it again.)
    x.restore(snap);
    on(x, true);
    x.wait();
}

fn launches_json(p: &LaunchProfile) -> Value {
    json!({
        "span_ms": p.span_ms,
        "busy_ms": p.busy_ms,
        "launches": p.launches.iter().map(|(k, ms)| json!([k, ms])).collect::<Vec<_>>(),
    })
}

/// `--kernel-profile FILE`: profile, write FILE, exit. Nothing without the option.
pub(super) fn run(
    x: &mut ExplicitBeamsGpu,
    snap: &GpuSnapshot,
    t: f64,
    on: &dyn Fn(&mut ExplicitBeamsGpu, bool),
) -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let Some(file) = args.iter().position(|a| a == "--kernel-profile").and_then(|i| args.get(i + 1)) else {
        return Ok(());
    };
    let reps = env_u("KP_REPS", 7).max(1);
    let warm = f64::from(env_u("KP_WARM_MS", 300));
    let w = std::time::Instant::now();
    while w.elapsed().as_secs_f64() * 1e3 < warm {
        from_state(x, snap, on);
        for _ in 0..3 {
            x.frame(STEPS);
        }
        x.wait();
    }
    let (mut frame, mut out): (Vec<f64>, [Vec<Value>; 2]) = Default::default();
    // (Repetition 0 is not kept: the first profiled frame of each kind pays for its query
    // set and pipelines' first use.)
    for rep in 0..=reps {
        from_state(x, snap, on);
        let w = std::time::Instant::now();
        x.frame(STEPS);
        x.wait();
        if rep > 0 {
            frame.push(w.elapsed().as_secs_f64() * 1e3);
        }
        for (k, how) in [LaunchTiming::Passes, LaunchTiming::Alone].into_iter().enumerate() {
            from_state(x, snap, on);
            let p = x
                .profile_launches(STEPS, how)
                .ok_or_else(|| anyhow::anyhow!("--kernel-profile: no timestamps, or past 2,048 passes"))?;
            if rep > 0 {
                out[k].push(launches_json(&p));
            }
        }
    }
    let [passes, alone] = out;
    let doc = json!({
        "t": t,
        "adapter": x.adapter_summary(),
        "steps": STEPS,
        "reps": reps,
        "frame_wall_ms": frame,
        "passes": passes,
        "alone": alone,
    });
    std::fs::write(file, serde_json::to_vec(&doc)?)?;
    println!("kernel profile at t {t:.2}: {reps} repetitions -> {file}");
    println!("  {}", engine_webgpu::PER_DISPATCH_NOTE);
    std::process::exit(0);
}
