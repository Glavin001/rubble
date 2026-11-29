//! How fast the fracture world's load path takes up a lost support's load (a measurement):
//! a `--set lost_supports` scene in the fracture world with its scheduled events
//! (`host_events::SceneEvents`, as stress_bench applies them), each frame waited for, and per
//! frame the load path's largest failure index over every intact bond (its `C_LP_PEAK`
//! counter, zeroed before each frame: a diagnostic write to that counter alone), the bonds
//! broken (without a removal's own cuts) and the chunks down 0.1 m.
//!
//! The load path relaxes a fixed number of sweeps a frame (16) from the last frame's state,
//! so after a sudden loss the failure index climbs frame by frame to the new equilibrium: the
//! frames it takes are the same at any frame rate, their seconds are not. `--frame-dt S`
//! runs the scene at that frame (its events at the same times).
//!
//!   cargo run --release -p stress-rubble --example lost_support_shed -- \
//!     --scene b8_frame_sudden [--profile load_path] [--frame-dt 0.0166667] [--frames N] [--every K]
//!
//! Prints one line per `--every` frames (default 1) and a JSON summary last: the event's
//! frame, the steady index before it, the first break's frame, the window's largest index
//! and the frames from the event to 50 %, 90 % and 98 % of it.

use stress_rubble::host_events::SceneEvents;
use stress_rubble::threshold::ThresholdWorld;

fn arg(name: &str) -> Option<String> {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned())
}

fn main() {
    let name = arg("--scene").unwrap_or_else(|| "b8_frame_sudden".into());
    let profile_name = arg("--profile").unwrap_or_else(|| "load_path".into());
    let profile = stress_ref::capability::Profile::parse(&profile_name).unwrap_or_else(|| panic!("--profile {profile_name}"));
    let every: usize = arg("--every").and_then(|v| v.parse().ok()).unwrap_or(1);
    let (_, scene) = stress_rubble::lost_supports::lost_supports().into_iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("--scene {name}: not a lost_supports scene"));
    let (mut scene, _) = stress_rubble::bench_sets::prepare(scene, &profile_name, &[], &[]);
    if let Some(dt) = arg("--frame-dt").and_then(|v| v.parse::<f64>().ok()) {
        scene.sim.frame_dt = dt;
    }
    let frames: usize = arg("--frames").and_then(|v| v.parse().ok()).unwrap_or((scene.sim.duration / scene.sim.frame_dt).round() as usize);
    let gpu = stress_gpu::gpu::Gpu::new().expect("GPU");
    let mut w = ThresholdWorld::with_impactors_host(&gpu, &scene, profile, Default::default(), false, Some(Default::default())).unwrap_or_else(|e| panic!("fracture world: {e}"));
    let mut events = SceneEvents::new(&w).unwrap_or_else(|e| panic!("scene events: {e}"));
    events.start(&gpu, &mut w).unwrap_or_else(|e| panic!("scene loads: {e}"));
    let peak_at = 4 * (w.fracture.layout.a_counters() as u64 + 15);
    let event = stress_rubble::lost_supports::first_event(&scene);
    let dt = scene.sim.frame_dt;
    let mut series: Vec<(usize, f32, f64)> = Vec::new();
    let mut first_break = None;
    let mut event_frame = None;
    println!("frame time peak_index broken (scene {name}, {profile_name}, frame {:.4} s, {frames} frames)", dt);
    for f in 0..frames {
        let logged = events.log.len();
        events.before_frame(&gpu, &mut w, f).unwrap_or_else(|e| panic!("scene events: {e}"));
        if events.log.len() > logged && event_frame.is_none() {
            // The event's changes are made at this frame's end: the next step is the first
            // without the support.
            event_frame = Some(f);
        }
        gpu.write_buffer(&w.fracture.atom, peak_at, &0u32.to_le_bytes());
        w.step_frame(&gpu).unwrap_or_else(|e| panic!("frame {f}: {e}"));
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let c = w.fracture.counters(&gpu);
        let broken = c.broken as f64 - w.fracture.host_counts(&gpu).2 as f64;
        if broken > 0.0 && first_break.is_none() {
            first_break = Some(f);
        }
        series.push((f, c.peak_utilization, broken));
        if f % every == 0 {
            println!("{f} {:.4} {:.4} {broken}", (f + 1) as f64 * dt, c.peak_utilization);
        }
    }
    let e = event_frame.unwrap_or(0);
    let steady = series.iter().take(e + 1).map(|s| s.1).fold(0.0f32, f32::max);
    // The window after the event up to the first break (the structure changes after it).
    let end = first_break.unwrap_or(frames - 1);
    let after: Vec<(usize, f32)> = series.iter().filter(|s| s.0 > e && s.0 <= end).map(|s| (s.0, s.1)).collect();
    let top = after.iter().map(|s| s.1).fold(0.0f32, f32::max);
    let reach = |q: f32| after.iter().find(|s| s.1 >= steady + q * (top - steady)).map(|s| s.0 - e);
    println!(
        "{}",
        serde_json::json!({
            "scene": name, "profile": profile_name, "frame_dt": dt, "event_s": event, "event_frame": e,
            "steady_index": steady, "first_break_frame": first_break, "frames_to_first_break": first_break.map(|b| b as i64 - e as i64),
            "window_peak_index": top, "frames_to_50": reach(0.5), "frames_to_90": reach(0.9), "frames_to_98": reach(0.98),
            "error": w.fracture.counters(&gpu).error,
        })
    );
}
