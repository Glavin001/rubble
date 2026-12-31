//! The reference's side of rubble's end-to-end hits (`scenes::world_hits`; engine-world
//! tests/strike_through.rs): stress-ref on each scene, at the scorecard's step and at a half
//! and a quarter of it (its own spread), frame by frame: the ball's velocity, the joints
//! broken, and the whole scene's momentum and energy. JSON lines.
//!
//!   cargo run --release -p stress-rubble --example world_hits [-- SCENE,...]
//!
//! Its output is engine-world's tests/data/strike_through.jsonl.

use stress_ref::scene::Scene;

/// The striker's velocity and mass: the impactor, or all of the last body's pieces.
fn striker(w: &stress_ref::world::World) -> (stress_ref::math::Vec3, f64) {
    if let Some(k) = w.impactors.first() {
        return (k.velocity, k.mass);
    }
    let s = w.solver.structures.len() - 1;
    let chunks = &w.solver.structures[s].chunks;
    let mass: f64 = chunks.iter().map(|c| c.mass).sum();
    let p = (0..chunks.len()).fold(stress_ref::math::Vec3::ZERO, |p, c| p + w.solver.chunk_velocity(s, c).0 * chunks[c].mass);
    (p * (1.0 / mass), mass)
}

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
        ball.push(striker(&w).0.to_array().map(round));
        broken.push(w.solver.broken_bond_count());
    }
    let v0 = scene.impactors.first().map_or_else(|| scene.bodies.last().unwrap().linear_velocity, |s| s.velocity);
    serde_json::json!({ "scene": name, "safety": safety, "frame_dt": scene.sim.frame_dt, "mass": striker(&w).1, "v0": v0, "ball": ball, "broken": broken })
}

/// `WORLD_HITS_TRACE=MS`: the first scene named, frame by frame of that long: the ball's speed,
/// each body's momentum and the joints broken.
fn trace(mut scene: Scene, ms: f64) {
    scene.sim.frame_dt = ms * 1e-3;
    let (scene, _) = stress_rubble::bench_sets::prepare(scene, "realtime", &[], &[]);
    let mut w = stress_ref::world::World::new(&scene);
    let v0 = stress_ref::math::Vec3::from_array(scene.impactors[0].velocity).normalized();
    for f in 1..=(0.036 / scene.sim.frame_dt) as usize {
        w.step_frame();
        let p: Vec<String> = (0..w.solver.structures.len()).map(|s| {
            let st = &w.solver.structures[s];
            format!("{:.0}", (0..st.chunks.len()).map(|c| st.chunks[c].mass * w.solver.chunk_velocity(s, c).0.dot(v0)).sum::<f64>())
        }).collect();
        if let Some(at) = std::env::var("WORLD_HITS_RING").ok().and_then(|v| v.parse::<f64>().ok()) {
            if (f as f64 * ms - at).abs() < 0.5 * ms {
                let x0 = w.impactors[0].pose.position;
                for s in 0..w.solver.structures.len() {
                    let st = &w.solver.structures[s];
                    for c in 0..st.chunks.len() {
                        let p = st.initial_position + st.chunks[c].center;
                        let (v, sp) = w.solver.chunk_velocity(s, c);
                        if ((p.x - x0.x).powi(2) + (p.z - x0.z).powi(2)).sqrt() < 0.45 {
                            println!("ring {:.2} {:.2} {:.2} v {:.2} {:.2} {:.2} spin {:.0}", p.x - x0.x, p.y, p.z - x0.z, v.x, v.y, v.z, sp.norm());
                        }
                    }
                }
            }
        }
        println!("  {:.2} ms: striker {:.2} m/s, the bodies' momenta {} N s, {} joints", f as f64 * ms, w.impactors[0].velocity.dot(v0), p.join(" "), w.solver.broken_bond_count());
    }
}

fn main() {
    let only: Option<Vec<String>> = std::env::args().nth(1).map(|a| a.split(',').map(str::to_string).collect());
    let scenes = stress_rubble::scenes::world_hits(0.25);
    if let Some(ms) = std::env::var("WORLD_HITS_TRACE").ok().and_then(|v| v.parse().ok()) {
        let (_, scene) = scenes.into_iter().find(|(n, _)| only.as_ref().is_some_and(|o| o[0] == *n)).expect("a scene's name");
        return trace(scene, ms);
    }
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
