//! The reference's side of rubble's end-to-end hits (`scenes::world_hits`; engine-world
//! tests/strike_through.rs): stress-ref on each scene, at the scorecard's step and at a half
//! and a quarter of it (its own spread), frame by frame: the ball's velocity, the joints
//! broken, and the whole scene's momentum and energy. JSON lines.
//!
//!   cargo run --release -p stress-rubble --example world_hits [-- SCENE,...]
//!
//! Its output is engine-world's tests/data/strike_through.jsonl.

use stress_ref::scene::Scene;

fn run(name: &str, mut scene: Scene, safety: f64) -> serde_json::Value {
    scene.sim.scale_safety(safety);
    let (scene, _) = stress_rubble::bench_sets::prepare(scene, "realtime", &[], &[]);
    let mut w = stress_ref::world::World::new(&scene);
    let frames = (scene.sim.duration / scene.sim.frame_dt).round() as usize;
    let round = |x: f64| (x * 1e4).round() / 1e4;
    let (mut ball, mut broken) = (Vec::new(), Vec::new());
    for _ in 0..frames {
        let t = std::time::Instant::now();
        w.step_frame();
        eprintln!("{name} at {safety}: {:.2} s", t.elapsed().as_secs_f64());
        ball.push(w.impactors[0].velocity.to_array().map(round));
        broken.push(w.solver.broken_bond_count());
    }
    let shot = &scene.impactors[0];
    serde_json::json!({ "scene": name, "safety": safety, "frame_dt": scene.sim.frame_dt, "mass": shot.mass, "v0": shot.velocity, "ball": ball, "broken": broken })
}

fn main() {
    let only: Option<Vec<String>> = std::env::args().nth(1).map(|a| a.split(',').map(str::to_string).collect());
    let scenes = stress_rubble::scenes::world_hits(0.25);
    // Coarse steps first; four at a time, a line as each ends.
    let jobs: Vec<(&str, Scene, f64)> = [1.0, 0.5, 0.25].iter().flat_map(|f| scenes.iter().map(move |(n, s)| (*n, s.clone(), *f))).filter(|(n, _, _)| only.as_ref().is_none_or(|o| o.iter().any(|x| x == n))).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                while let Some((n, s, f)) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    println!("{}", run(n, s.clone(), *f));
                }
            });
        }
    });
}
