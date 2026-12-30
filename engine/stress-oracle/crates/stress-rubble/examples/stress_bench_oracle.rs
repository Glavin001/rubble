//! `stress_bench --solver oracle` on stress-ref alone: the same scene sets (`regimes`,
//! `accuracy`, `shots`), configurations and JSON line, with no GPU crate linked. It
//! compiles `src/scenes.rs` and `src/bench_sets.rs` into itself, so it also builds outside
//! this crate with stress-ref and serde_json only: engine/tools/modal/cpu_run.py builds it
//! that way on Modal's CPUs (no GPU, no Slang) for the destruction scorecard's reference.
//!
//!   cargo run --release -p stress-rubble --example stress_bench_oracle -- \
//!       --set shots|accuracy|realtime|standing|impacts|holdouts [--only REGIME] [--config realtime] [--seconds 0.25]
//!       [--repeats 1] [--feature NAME=on|off ...] [--method NAME=on|off ...]
//!
//! A line matches `stress_bench --solver oracle`'s for the same arguments (its digest the
//! same), without `engine_ms` (rubble's engine timers: no engine here).

#[path = "../src/bench_sets.rs"]
#[allow(dead_code)]
mod bench_sets;
#[path = "../src/scenes.rs"]
#[allow(dead_code)]
mod scenes;
#[path = "../src/lost_supports.rs"]
#[allow(dead_code)]
mod lost_supports;

use stress_ref::scene::Scene;

fn main() {
    let mut only: Option<String> = None;
    let mut seconds = 0.25;
    let mut repeats = 1usize;
    let mut set = "realtime".to_string();
    let mut config = "realtime".to_string();
    let mut overrides: Vec<(String, bool)> = Vec::new();
    let mut methods: Vec<(String, bool)> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--only" => only = args.next(),
            "--set" => set = args.next().expect("--set realtime|accuracy|shots|standing"),
            "--config" => config = args.next().expect("--config LADDER-RUNG"),
            "--feature" => {
                let v = args.next().expect("--feature NAME=on|off");
                let (n, on) = v.split_once('=').expect("--feature NAME=on|off");
                overrides.push((n.to_string(), on == "on"));
            }
            "--method" => {
                let v = args.next().expect("--method NAME=on|off");
                let (n, on) = v.split_once('=').expect("--method NAME=on|off");
                methods.push((n.to_string(), on == "on"));
            }
            "--seconds" => seconds = args.next().and_then(|v| v.parse().ok()).expect("--seconds S"),
            "--repeats" => repeats = args.next().and_then(|v| v.parse().ok()).expect("--repeats N"),
            other => panic!("unknown argument {other} (stress_bench_oracle: --set, --only, --config, --seconds, --repeats, --feature, --method)"),
        }
    }
    let list: Vec<(&'static str, Scene)> = match set.as_str() {
        "accuracy" => bench_sets::accuracy(seconds),
        "shots" => bench_sets::shots(seconds),
        "standing" => scenes::standing(seconds),
        "impacts" => scenes::impacts(seconds),
        "holdouts" => scenes::holdouts(seconds),
        "realtime" => bench_sets::regimes(seconds),
        // Each scene at its own duration (`--seconds` does not apply).
        "lost_supports" => lost_supports::lost_supports(),
        other => panic!("--set {other}: stress_bench_oracle runs realtime, accuracy, shots or standing (the others need stress_bench)"),
    };
    let solver = "oracle";
    for (name, scene) in list {
        if only.as_ref().is_some_and(|o| *o != name) {
            continue;
        }
        let (scene, _) = bench_sets::prepare(scene, &config, &overrides, &methods);
        for repeat in 0..repeats.max(1) {
            let sampled = set == "lost_supports";
            let run = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| bench_sets::run_oracle_sampled(&scene, sampled))) {
                Ok(run) => run,
                Err(e) => {
                    let why = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                    println!("{}", serde_json::json!({"solver": solver, "config": config, "regime": name, "repeat": repeat, "failed": why}));
                    continue;
                }
            };
            let mut line = serde_json::json!({"solver": solver, "config": config, "features": overrides.iter().map(|(n, on)| format!("{n}={}", if *on { "on" } else { "off" })).collect::<Vec<_>>(), "regime": name, "repeat": repeat, "seconds": seconds, "frame_dt": scene.sim.frame_dt,
                    "frame_ms": run.frames, "frame_wait_ms": Vec::<f64>::new(), "ram": run.ram, "shot_v0": bench_sets::shot_v0(&scene), "shot_v": run.shot_v, "shot_depth": run.shot_p.and_then(|p| bench_sets::shot_depth(&scene, p)), "fragments": run.fragments, "broken_bonds": run.broken, "redone_frames": run.redone, "unverified_fractures": 0, "profile": serde_json::Value::Null, "metrics": run.metrics, "damage": run.damage, "digest": run.digest});
            // The lost-support record only on its set's lines (every other line as before).
            if let Some(lost) = run.lost {
                line["lost"] = lost;
            }
            println!("{line}");
        }
    }
}
