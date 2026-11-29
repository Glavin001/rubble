//! `stress_bench`'s scene sets and its reference (oracle) run, on stress-ref alone: the
//! regimes, accuracy and shots sets, the fidelity ladder (`--config`), and the CPU
//! reference's run of a scene with its JSON line. Moved here unchanged from
//! examples/stress_bench.rs so that `examples/stress_bench_oracle.rs` (and
//! engine/tools/modal/cpu_run.py, which builds that example on a machine with no GPU and
//! no Slang) runs the same scenes: this file and `scenes.rs` need nothing but stress-ref
//! and serde_json (`cpu_run.py` compiles them with only those).

use std::time::Instant;

use stress_ref::scene::{Scene, SolveMode};

use crate::scenes::{house, later, realtime as configure, wall_ram, wall_ram_late, wall_row_late};

/// The fidelity ladder (`--config`): from the Blast-equivalent configuration to the full
/// real-time one, one switch per rung (each rung keeps every switch of the rungs before).
/// What each configuration changes on top of `configure`, and whether impact islands run.
///   blast         quasi-static equilibrium every frame with same-step cascade, threshold
///                 bonds (no softening, Weibull, crack contact, rate, fatigue, buckling,
///                 rebar, dashpots), the engine drives every body (contacts only as loads):
///                 what the Blast ExtStressSolver computes, solved to convergence
///   adaptive      + explicit dynamics while loaded (adaptive mode), still no islands
///   islands       + impact islands routed before the step
///   softening, weibull, crack_contact, rate_effects, static_fatigue, buckling, rebar,
///   damping       + that model feature, in this order
///   realtime      the full real-time configuration (= damping, every feature on)
///   qs            realtime's features, quasi-static everywhere, impacts included
///                 (no islands), budgeted static solves (`STRESS_QS_BUDGET`)
///   tiered        realtime's features, quasi-static outside impact islands (the
///                 tiered coupling, `GpuWorld::set_tiered`)
pub const LADDER: [&str; 12] = ["blast", "adaptive", "islands", "softening", "weibull", "crack_contact", "rate_effects", "static_fatigue", "buckling", "rebar", "damping", "realtime"];
const LADDER_FEATURES: [&str; 8] = ["softening", "weibull", "crack_contact", "rate_effects", "static_fatigue", "buckling", "rebar", "damping"];

/// `scene` (already `configure`d) under ladder configuration `config`; whether islands run.
pub fn ladder(mut s: Scene, config: &str) -> (Scene, bool) {
    if let Some(p) = stress_ref::capability::Profile::parse(config) {
        p.apply_scene(&mut s);
        return (s, p.impact_islands());
    }
    if config == "realtime" {
        return (s, true);
    }
    if config == "qs" {
        // Quasi-static impacts: realtime's features, every body the engine's, the frame's
        // static solve for every structure (Blast's model; STRESS_QS_BUDGET=newton,cg).
        s.sim.solve_mode = SolveMode::QuasiStatic;
        return (s, false);
    }
    if config == "tiered" {
        // The tiered coupling: impact islands explicit, everything else quasi-static.
        s.sim.solve_mode = SolveMode::QuasiStatic;
        return (s, true);
    }
    let rung = LADDER.iter().position(|&c| c == config).unwrap_or_else(|| panic!("unknown --config {config} (known: {})", LADDER.join(", ")));
    for (i, f) in LADDER_FEATURES.iter().enumerate() {
        // Feature i is on from rung 3 + i.
        s.sim.features.set(f, rung >= 3 + i).unwrap();
    }
    if rung == 0 {
        s.sim.solve_mode = SolveMode::QuasiStatic;
    }
    (s, rung >= 2)
}

/// A set's scene as the bench runs it: `ladder(scene, config)`, then the bench's
/// measurement overrides (`STRESS_BENCH_FRAME_DT`, `STRESS_BENCH_STRESS_SAFETY`), the
/// `--feature` and the `--method` switches. Whether impact islands run.
pub fn prepare(scene: Scene, config: &str, features: &[(String, bool)], methods: &[(String, bool)]) -> (Scene, bool) {
    let (mut scene, islands) = ladder(scene, config);
    // STRESS_BENCH_FRAME_DT=s: the frame's duration (a measurement: how the quasi-static
    // loads' averaging window bears on an impact).
    if let Some(dt) = std::env::var("STRESS_BENCH_FRAME_DT").ok().and_then(|v| v.parse().ok()) {
        scene.sim.frame_dt = dt;
    }
    // STRESS_BENCH_STRESS_SAFETY=x: the bond network's step safety (a measurement).
    if let Some(x) = std::env::var("STRESS_BENCH_STRESS_SAFETY").ok().and_then(|v| v.parse().ok()) {
        scene.sim.stress_courant_safety = Some(x);
    }
    for (n, on) in features {
        scene.sim.features.set(n, *on).unwrap_or_else(|e| panic!("--feature: {e}"));
    }
    for (n, on) in methods {
        scene.sim.methods.set(n, *on).unwrap_or_else(|e| panic!("--method: {e}"));
    }
    (scene, islands)
}

/// The accuracy set: the realtime regimes plus the oracle's gate cases, each in the same
/// real-time configuration (so solvers differ only by pipeline).
pub fn accuracy(seconds: f64) -> Vec<(&'static str, Scene)> {
    let named = |n: &str| {
        stress_ref::builders::catalog().into_iter().chain(stress_ref::showcases::catalog()).find(|s| s.name == n).unwrap_or_else(|| panic!("no scene {n}"))
    };
    let mut out = regimes(seconds);
    for (label, v) in [("b5_v10", 10.0), ("b5_v15", 15.0), ("b5_v30", 30.0), ("b5_v40", 40.0)] {
        out.push((label, configure(stress_ref::builders::wall_impact(v, label), seconds)));
    }
    for (label, n) in [("b8_sudden", "b8_frame_sudden"), ("b4_sudden", "b4_support_loss_sudden"), ("house_car", "s_house_car"), ("floor_drop", "s_floor_drop")] {
        let mut s = configure(named(n), seconds);
        s.name = label.into();
        out.push((label, s));
    }
    out
}

pub use crate::scenes::shots;

pub fn regimes(seconds: f64) -> Vec<(&'static str, Scene)> {
    let mut idle = configure(house(), seconds);
    idle.name = "house_idle".into();
    let mut house_ram = configure(stress_ref::scenes::rammed(house()), seconds);
    house_ram.name = "house_ram".into();
    let b5 = configure(stress_ref::builders::wall_impact(20.0, "b5_v20"), seconds);
    vec![("house_idle", idle), ("wall_ram", configure(wall_ram(), seconds)), ("wall_ram_late", configure(wall_ram_late(), seconds)), ("wall_row2_late", configure(wall_row_late(2), seconds)), ("wall_ram_late2", configure(later(wall_ram_late(), 2), seconds)), ("wall_row2_late2", configure(later(wall_row_late(2), 2), seconds)), ("house_ram", house_ram), ("b5_v20", b5)]
}

/// FNV-1a of the end state (cluster motion and membership, chunk hidden states,
/// impactors), so a lossless change is checked bit for bit.
pub fn digest(m: &stress_ref::solver::ReferenceSolver, impactors: &[stress_ref::world::Impactor]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut eat = |s: String| {
        for b in s.bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    };
    for cl in &m.clusters {
        eat(format!("{} {:?} {:?} {:?} {:?}", cl.id, cl.chunks, cl.pose, cl.velocity, cl.angular_velocity));
    }
    for st in m.chunks.iter().flatten() {
        eat(format!("{:?} {:?} {:?} {:?} {}", st.u, st.th, st.v, st.w, st.removed));
    }
    for i in impactors {
        eat(format!("{:?} {:?} {:?}", i.pose, i.velocity, i.angular_velocity));
    }
    format!("{h:016x}")
}

/// The scene's own metrics (b5: failure mode hole / push_over, hole area, speed lost).
pub fn metrics(scene: &Scene, o: &stress_ref::observation::Observation) -> serde_json::Value {
    let mut out = serde_json::Map::new();
    for m in &scene.metrics {
        if let Ok(v) = stress_ref::metrics::evaluate(scene, m, o) {
            out.insert(m.name.clone(), serde_json::to_value(v).unwrap_or(serde_json::Value::Null));
        }
    }
    serde_json::Value::Object(out)
}

/// The damage class of a struck scene, from each chunk's fragment at the end (`fragment[s][c]`:
/// structure `s`'s chunk `c`, chunks with one id moved as one body; -1 removed), the same
/// function for the reference and every real-time row (engine/stress-oracle/scripts/
/// destruction_score.py scores it). Per structure, as stress-ref's own `failure_mode`
/// (metrics.rs, b5's hole / push_over) but with the striker's path for its impact region:
/// - main piece: the fragments holding a supported chunk; for a structure without supports,
///   the heaviest fragment (stress-ref observation.rs's "main piece");
/// - path chunks: the chunks whose starting centre lies ahead of the striker's starting
///   centre and within its radius plus the chunk's bounding radius of its starting line;
/// - **toppled** when the main piece keeps less than half the structure's mass (for an
///   unsupported structure: no piece kept half), else **holed** when a path chunk is off
///   the main piece, else **held**.
/// Chunk mass: 8 x the product of its half extents x its material's density (stress-ref
/// `metrics::chunk_mass`). The scene's class joins its structures' with "+". `None`
/// without a striker or when `fragment` does not match the scene's chunks.
pub fn damage(scene: &Scene, fragment: &[Vec<i64>]) -> Option<serde_json::Value> {
    let shot = scene.impactors.first()?;
    let v = shot.velocity;
    let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if speed < 1e-9 || fragment.len() != scene.bodies.len() || scene.bodies.iter().zip(fragment).any(|(b, f)| b.chunks.len() != f.len()) {
        return None;
    }
    let d = [v[0] / speed, v[1] / speed, v[2] / speed];
    let radius = match shot.shape {
        stress_ref::scene::ImpactorShape::Sphere { radius } => radius,
        stress_ref::scene::ImpactorShape::Box { half_extents } => (half_extents[0].powi(2) + half_extents[1].powi(2) + half_extents[2].powi(2)).sqrt(),
    };
    let p0 = shot.position;
    let frames = crate::scenes::chunk_frames(scene);
    let mut classes = Vec::new();
    let mut parts = Vec::new();
    for (s, b) in scene.bodies.iter().enumerate() {
        let mass = |c: usize| {
            let ch = &b.chunks[c];
            8.0 * ch.half_extents.iter().product::<f64>() * scene.material(&ch.material).density
        };
        let total: f64 = (0..b.chunks.len()).filter(|&c| fragment[s][c] >= 0).map(mass).sum();
        let supported = b.chunks.iter().any(|c| c.support != stress_ref::scene::Support::None);
        let mut by_fragment: std::collections::BTreeMap<i64, f64> = std::collections::BTreeMap::new();
        for c in 0..b.chunks.len() {
            if fragment[s][c] >= 0 {
                *by_fragment.entry(fragment[s][c]).or_default() += mass(c);
            }
        }
        let main: std::collections::BTreeSet<i64> = if supported {
            (0..b.chunks.len()).filter(|&c| fragment[s][c] >= 0 && b.chunks[c].support != stress_ref::scene::Support::None).map(|c| fragment[s][c]).collect()
        } else {
            // The heaviest; on a tie, the lowest id (ids differ between solvers, so a tie
            // can classify differently: only an exact split in two, not seen here).
            by_fragment.iter().fold(None::<(i64, f64)>, |best, (&id, &m)| if best.is_none_or(|(_, bm)| m > bm) { Some((id, m)) } else { best }).map(|(id, _)| id).into_iter().collect()
        };
        let main_mass: f64 = main.iter().map(|id| by_fragment.get(id).copied().unwrap_or(0.0)).sum();
        let (mut path, mut path_off) = (0usize, 0usize);
        for (c, (centre, _, h, hull, _)) in frames[s].iter().enumerate() {
            let r = [centre[0] - p0[0], centre[1] - p0[1], centre[2] - p0[2]];
            let t = r[0] * d[0] + r[1] * d[1] + r[2] * d[2];
            let perp = [r[0] - t * d[0], r[1] - t * d[1], r[2] - t * d[2]];
            let bound = hull.unwrap_or_else(|| (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt());
            if t >= 0.0 && (perp[0] * perp[0] + perp[1] * perp[1] + perp[2] * perp[2]).sqrt() <= radius + bound {
                path += 1;
                if fragment[s][c] < 0 || !main.contains(&fragment[s][c]) {
                    path_off += 1;
                }
            }
        }
        let fraction = if total > 0.0 { main_mass / total } else { 0.0 };
        let class = if fraction < 0.5 {
            "toppled"
        } else if path_off > 0 {
            "holed"
        } else {
            "held"
        };
        classes.push(class);
        parts.push(serde_json::json!({"structure": b.name, "class": class, "main_mass_fraction": fraction, "supported": supported, "fragments": by_fragment.len(), "path_chunks": path, "path_chunks_off": path_off}));
    }
    Some(serde_json::json!({"class": classes.join("+"), "structures": parts}))
}

/// The reference's chunk fragments (`damage`'s input) from its observation.
pub fn oracle_fragments(scene: &Scene, o: &stress_ref::observation::Observation) -> Option<Vec<Vec<i64>>> {
    scene.bodies.iter().map(|b| o.bodies.get(&b.name).map(|cs| cs.iter().map(|c| if c.removed { -1 } else { c.fragment }).collect())).collect()
}

/// The reference's run of a scene (`run_oracle`).
pub struct OracleRun {
    pub frames: Vec<f64>,
    /// The first impactor's speed at the end (0 without one).
    pub ram: f64,
    /// The first impactor's velocity and position at the end.
    pub shot_v: Option<[f64; 3]>,
    pub shot_p: Option<[f64; 3]>,
    pub fragments: f64,
    pub broken: f64,
    pub redone: u64,
    pub metrics: serde_json::Value,
    pub digest: String,
    /// The damage class (`damage`), `None` without a striker.
    pub damage: Option<serde_json::Value>,
    /// The lost-support record (`crate::lost_supports::Sampler`), when sampled.
    pub lost: Option<serde_json::Value>,
}

/// The stress-ref standalone world (CPU f64, its own rigid bodies) through `scene`, each
/// frame timed.
pub fn run_oracle(scene: &Scene) -> OracleRun {
    run_oracle_sampled(scene, false)
}

/// [`run_oracle`], with the lost-support record when `lost` (each frame sampled after its
/// time is taken: the frame times are the same work).
pub fn run_oracle_sampled(scene: &Scene, lost: bool) -> OracleRun {
    let mut w = stress_ref::world::World::new(scene);
    let n = (scene.sim.duration / scene.sim.frame_dt).round() as usize;
    let mut frames = Vec::with_capacity(n);
    let mut sampler = lost.then(|| {
        let (z, mass) = crate::lost_supports::reference_chunks(&w);
        crate::lost_supports::Sampler::new(z.iter().map(|h| h.unwrap_or(0.0)).collect(), mass)
    });
    for f in 0..n {
        let t = Instant::now();
        w.step_frame();
        frames.push(t.elapsed().as_secs_f64() * 1e3);
        if let Some(s) = sampler.as_mut() {
            let (z, _) = crate::lost_supports::reference_chunks(&w);
            s.sample((f + 1) as f64 * scene.sim.frame_dt, w.solver.broken_bond_count() as f64, &z);
        }
    }
    let o = w.observation();
    let ram = w.impactors.first().map_or(0.0, |i| i.velocity.norm());
    let shot_v = w.impactors.first().map(|i| i.velocity.to_array());
    let shot_p = w.impactors.first().map(|i| i.pose.position.to_array());
    let digest = digest(&w.solver, &w.impactors);
    let metrics = metrics(scene, &o);
    let damage = oracle_fragments(scene, &o).and_then(|f| damage(scene, &f));
    let lost = sampler.map(|s| s.finish(scene));
    OracleRun { frames, ram, shot_v, shot_p, fragments: o.values["fragments"], broken: o.values["broken_bonds"], redone: w.redone_frames, metrics, digest, damage, lost }
}

/// The scene's first impactor's velocity at the start (the scorecard's initial speed and
/// direction: engine/stress-oracle/scripts/destruction_score.py).
pub fn shot_v0(scene: &Scene) -> Option<[f64; 3]> {
    scene.impactors.first().map(|i| i.velocity)
}

/// How far the shot ended beyond every structure along its initial direction (m): its
/// centre's distance along that direction past the structures' far side, each chunk
/// bounded by its sphere (hull or box corners) at its starting place. Positive: the shot
/// went through everything; negative: it is still in front of or inside a structure.
/// `None` without a moving shot or a structure. The scorecard's through/stops class
/// (engine/stress-oracle/scripts/destruction_score.py).
pub fn shot_depth(scene: &Scene, position: [f64; 3]) -> Option<f64> {
    let v0 = shot_v0(scene)?;
    let n = (v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2]).sqrt();
    if n < 1e-9 {
        return None;
    }
    let d = [v0[0] / n, v0[1] / n, v0[2] / n];
    let dot = |a: [f64; 3]| a[0] * d[0] + a[1] * d[1] + a[2] * d[2];
    // q = [w, x, y, z] rotating v: v + 2w (q x v) + 2 q x (q x v).
    let rotate = |q: [f64; 4], v: [f64; 3]| {
        let (w, u) = (q[0], [q[1], q[2], q[3]]);
        let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let t = cross(u, v);
        let t2 = cross(u, t);
        [v[0] + 2.0 * (w * t[0] + t2[0]), v[1] + 2.0 * (w * t[1] + t2[1]), v[2] + 2.0 * (w * t[2] + t2[2])]
    };
    let mut far = f64::NEG_INFINITY;
    for b in &scene.bodies {
        for c in &b.chunks {
            let p = rotate(b.orientation, c.center);
            let centre = [b.position[0] + p[0], b.position[1] + p[1], b.position[2] + p[2]];
            let r = match &c.hull {
                Some(h) => h.iter().map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()).fold(0.0, f64::max),
                None => (c.half_extents[0].powi(2) + c.half_extents[1].powi(2) + c.half_extents[2].powi(2)).sqrt(),
            };
            far = far.max(dot(centre) + r);
        }
    }
    far.is_finite().then(|| dot(position) - far)
}
