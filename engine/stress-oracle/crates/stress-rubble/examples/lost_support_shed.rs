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
//! `--trace FILE` also writes every frame's largest failure index of each chunk's joints, a
//! joint about to break included, and which joints are intact (`scripts/shed_compare.py` puts
//! two of them side by side: two platforms, or one with `--gravity F`, gravity times F).
//! `--shift K`: the structure stands K times (1.3, 0.7) mm to the side. Nothing physical
//! changes, but pieces that only share an edge (a contact at an overlap of exactly 0) round to
//! the other side: how far a scene goes on that alone.
//! `--inside FRAME` (with `--trace` and `--window`) also writes what the solver does within that
//! step, every 8 of its substeps, in FILE.inside: per moment the time, each piece's motion and
//! velocity, and each joint's load over its strength (2 and more: it let go); and in
//! FILE.contacts the engine's contact rows of the step (colliders, feature, normal, penetration
//! and the point from A's body, sorted).
//! `--window`: hits by the strike window, as the scorecard runs.
//!
//! Prints one line per `--every` frames (default 1) and a JSON summary last: the event's
//! frame, the steady index before it, the first break's frame, the window's largest index
//! and the frames from the event to 50 %, 90 % and 98 % of it.

use stress_rubble::host_events::SceneEvents;
use stress_ref::capability::{ImpactResponse, PulseModel};
use stress_rubble::threshold::{FractureOptions, ThresholdWorld};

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
    if let Some(f) = arg("--gravity").and_then(|v| v.parse::<f64>().ok()) {
        scene.gravity = scene.gravity.map(|x| x * f);
    }
    if let Some(k) = arg("--shift").and_then(|v| v.parse::<f64>().ok()) {
        assert!(scene.impactors.is_empty(), "--shift moves the structures only");
        for b in &mut scene.bodies {
            b.position[0] += 0.0013 * k;
            b.position[1] += 0.0007 * k;
        }
    }
    let frames: usize = arg("--frames").and_then(|v| v.parse().ok()).unwrap_or((scene.sim.duration / scene.sim.frame_dt).round() as usize);
    let mut options = FractureOptions::default();
    if std::env::args().any(|a| a == "--window") {
        options.impact_response = Some(ImpactResponse { pulse: PulseModel::Window, scale_pct: 100 });
    }
    let gpu = stress_gpu::gpu::Gpu::new().expect("GPU");
    let mut w = ThresholdWorld::with_impactors_host(&gpu, &scene, profile, options, false, Some(Default::default())).unwrap_or_else(|e| panic!("fracture world: {e}"));
    let mut events = SceneEvents::new(&w).unwrap_or_else(|e| panic!("scene events: {e}"));
    events.start(&gpu, &mut w).unwrap_or_else(|e| panic!("scene loads: {e}"));
    let mut trace = arg("--trace").map(|p| std::io::BufWriter::new(std::fs::File::create(&p).unwrap_or_else(|e| panic!("--trace {p}: {e}"))));
    w.fracture.stress_view = trace.is_some();
    println!("{}", gpu.device_line());
    let inside: Option<usize> = arg("--inside").map(|v| v.parse().expect("--inside FRAME"));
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
        if inside == Some(f) {
            w.fracture.film_window(&gpu, 8, 2048, 24_576).unwrap_or_else(|e| panic!("--inside: {e}"));
        }
        w.step_frame(&gpu).unwrap_or_else(|e| panic!("frame {f}: {e}"));
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        if inside == Some(f) {
            use std::io::Write;
            let film = w.fracture.window_film(&gpu).unwrap_or_else(|e| panic!("--inside: {e}"));
            let to = format!("{}.inside", arg("--trace").expect("--inside goes with --trace"));
            let mut out = std::io::BufWriter::new(std::fs::File::create(&to).unwrap_or_else(|e| panic!("{to}: {e}")));
            for m in &film {
                write!(out, "{:.7e}", m.time).expect("the film");
                for p in &m.pieces {
                    write!(out, "\tp{}", p.chunk).expect("the film");
                    p.motion.moved.iter().chain(&p.motion.velocity).for_each(|x| write!(out, " {x:.7e}").expect("the film"));
                }
                m.joints.iter().for_each(|j| write!(out, "\tj{} {:.7e}", j.bond, j.load + if j.broken { 2.0 } else { 0.0 }).expect("the film"));
                writeln!(out).expect("the film");
            }
            let mut rows: Vec<String> = w.engine.sim.last_contacts().expect("the contacts").iter().filter(|c| c.alive != 0).map(|c| format!("{:5} {:5} {:10} {:.5?} {:.7} {:.5?}", c.collider_a, c.collider_b, c.feature_id, c.normal, c.penetration, c.anchor_a)).collect();
            rows.sort();
            std::fs::write(to.replace(".inside", ".contacts"), rows.join("\n") + "\n").expect("the contacts");
        }
        let c = w.fracture.counters(&gpu);
        let broken = c.broken as f64 - w.fracture.host_counts(&gpu).2 as f64;
        if broken > 0.0 && first_break.is_none() {
            first_break = Some(f);
        }
        series.push((f, c.peak_utilization, broken));
        if let Some(t) = &mut trace {
            use std::io::Write;
            let n = w.fracture.layout.n as usize;
            let worst: Vec<[f32; 4]> = gpu.read_range(&w.fracture.lp, w.fracture.layout.lp_view() as usize, n);
            let intact = w.fracture.bonds_intact(&gpu);
            let worst = worst.iter().map(|x| format!("{:.7e}", x.iter().fold(0.0f32, |a, b| a.max(*b)))).collect::<Vec<_>>().join(" ");
            let gone = intact.iter().enumerate().filter(|(_, a)| !**a).map(|(i, _)| i.to_string()).collect::<Vec<_>>().join(" ");
            writeln!(t, "{f}\t{worst}\t{gone}").expect("the trace");
        }
        if f % every == 0 {
            let hit = w.fracture.strike_window(&gpu).filter(|_| trace.is_some()).map_or(String::new(), |h| format!(" strikes {} breaks {} {h}", c.contact_strikes, c.contact_breaks));
            println!("{f} {:.4} {:.7} {broken}{hit}", (f + 1) as f64 * dt, c.peak_utilization);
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
