//! The strike window (`stress_ref::strike_window`) against the reference, scene by scene.
//!
//!   cargo run --release -p stress-ref --example strike_window -- SCENE[,SCENE...]|all|impacts|shots|holdouts
//!       [--ms 5] [--safety 0.9] [--target US] [--ref DIR] [--score DIR] [--out DIR]
//!
//! Runs each scene's first touch as a window of `--ms` milliseconds from the standing state,
//! at `--safety` of the intact structure's own stable step, and prints what broke, the
//! striker's velocity, the scorecard's impact score against `--score` (the committed
//! reference records) and, with `--ref` (output of `strike_demand SCENE --out DIR/SCENE`),
//! the agreement joint by joint.

#[path = "../../stress-rubble/src/bench_sets.rs"]
#[allow(dead_code)]
mod bench_sets;
#[path = "../../stress-rubble/src/scenes.rs"]
#[allow(dead_code)]
mod scenes;
#[path = "../../stress-rubble/src/lost_supports.rs"]
#[allow(dead_code)]
mod lost_supports;

use std::fmt::Write as _;

use stress_ref::math::Vec3;
use stress_ref::scene::{ImpactorShape, Scene, Support};
use stress_ref::strike_window::{contact_damping, Motion, Piece, Striker, Tie, Window, F};
use stress_ref::world::World;

fn arg<T: std::str::FromStr>(args: &[String], name: &str) -> Option<T> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok())
}

fn v(x: Vec3) -> [F; 3] {
    [x.x as F, x.y as F, x.z as F]
}

struct Setup {
    window: Window,
    /// The intact structures' stable substep (s), before any safety.
    stable: f64,
    /// Each structure's first piece.
    first: Vec<usize>,
    /// Inertia added to the smallest pieces, over the structures' mass.
    added: f64,
    toward: Vec3,
    speed: f64,
}

/// The scene at its striker's first touch: every structure's pieces at their standing
/// displacements, the striker just short of contact.
fn setup(scene: &Scene, target: Option<f64>) -> Setup {
    let w = World::new(scene);
    let shot = &scene.impactors[0];
    // A box travels to its first touch by its overlap with the pieces, a sphere by its distance.
    let (radius, cube) = match shot.shape {
        ImpactorShape::Sphere { radius } => (radius, None),
        ImpactorShape::Box { half_extents } => (0.0, Some(Vec3::from_array(half_extents))),
    };
    let turned = stress_ref::math::Quat::from_wxyz(shot.orientation).to_mat3();
    let sm = scene.material(&shot.material);
    let zeta = contact_damping(scene.sim.contact_restitution);
    let g = Vec3::from_array(scene.gravity);
    let (mut pieces, mut ties, mut motions, mut load, mut first) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (s, st) in w.solver.structures.iter().enumerate() {
        let base = pieces.len();
        first.push(base);
        let rot = st.initial_rotation.to_mat3();
        assert!((rot.col(0) - Vec3::X).norm() < 1e-9 && (rot.col(1) - Vec3::Y).norm() < 1e-9, "structures at the identity");
        let anchored = st.chunks.iter().any(|c| c.support != Support::None);
        for (c, ch) in st.chunks.iter().enumerate() {
            pieces.push(Piece::new(ch, st.initial_position, scene.sim.stiffness_scale));
            let state = &w.solver.chunks[s][c];
            let t = state.th * 0.5;
            let n = (1.0 + t.norm2()).sqrt();
            motions.push(Motion { u: v(state.u), q: [(t.x / n) as F, (t.y / n) as F, (t.z / n) as F, (1.0 / n) as F], ..Motion::default() });
            // A free structure falls as a whole: its weight strains nothing.
            load.push(if anchored { v(g * ch.mass) } else { [0.0; 3] });
        }
        for b in &st.bonds {
            let mut t = Tie::of(b, st, zeta);
            t.a += base as u32;
            t.b += base as u32;
            ties.push(t);
        }
    }
    let v0 = Vec3::from_array(shot.velocity);
    let speed = v0.norm();
    let d = v0 * (1.0 / speed);
    // The travel to the first touch, by the pieces' boxes, less a hair.
    let start = Vec3::from_array(shot.position);
    let mut travel = f64::INFINITY;
    let met = |b: &stress_ref::contact::OBox, at: Vec3| match cube {
        None => b.sphere_contact(at, radius).is_some(),
        Some(half) => {
            let own = stress_ref::contact::OBox { center: at, rotation: turned, half, hull: None, parts: None };
            !b.points_inside(&own).is_empty() || !own.points_inside(b).is_empty()
        }
    };
    for (s, st) in w.solver.structures.iter().enumerate() {
        for ch in &st.chunks {
            let b = stress_ref::contact::OBox { center: st.initial_position + ch.center, rotation: ch.rotation, half: ch.half_extents, hull: ch.hull.clone(), parts: ch.parts.clone() };
            let _ = s;
            let (mut lo, mut hi, n) = (0.0, f64::INFINITY, 4000);
            for i in 0..=n {
                let t = i as f64 * 0.01;
                if met(&b, start + d * t) {
                    hi = t;
                    break;
                }
                lo = t;
            }
            if hi.is_finite() {
                for _ in 0..40 {
                    let mid = 0.5 * (lo + hi);
                    if met(&b, start + d * mid) { hi = mid } else { lo = mid }
                }
                travel = travel.min(lo);
            }
        }
    }
    assert!(travel.is_finite(), "{}: the striker never touches", scene.name);
    // The fall on the way there.
    let t = travel / speed;
    let v1 = v0 + g * t;
    let striker = Striker {
        radius: radius as F,
        mass: shot.mass as F,
        inertia: (0.4 * shot.mass * radius * radius) as F,
        modulus: (sm.youngs_modulus * scene.sim.stiffness_scale / (1.0 - sm.poisson_ratio * sm.poisson_ratio)) as F,
        friction: scene.sim.contact_friction.unwrap_or_else(|| sm.friction.min(0.6)) as F,
        damping: zeta as F,
        x: v(start + d * travel + g * (0.5 * t * t)),
        v: v(v1),
        w: [0.0; 3],
        cube: cube.map(|h| Piece {
            centre: [0.0; 3],
            half: v(h),
            axes: [v(turned.col(0)), v(turned.col(1)), v(turned.col(2))],
            inv_mass: (1.0 / shot.mass) as F,
            inv_inertia: v(Vec3::new(h.y * h.y + h.z * h.z, h.x * h.x + h.z * h.z, h.x * h.x + h.y * h.y) * (shot.mass / 3.0)).map(|i| 1.0 / i),
            modulus: (sm.youngs_modulus * scene.sim.stiffness_scale / (1.0 - sm.poisson_ratio * sm.poisson_ratio)) as F,
        }),
        q: [0.0, 0.0, 0.0, 1.0],
    };
    let mut window = Window::new(pieces, ties, motions, load, striker);
    // The smallest pieces' extra inertia, where the structure's own step is short of `target`.
    let added = target.map_or(0.0, |t| window.ease(t));
    let stable = window.stable_step();
    Setup { window, stable, first, added, toward: d, speed }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let which = args.first().cloned().expect("strike_window SCENE");
    let ms: f64 = arg(&args, "--ms").unwrap_or(5.0);
    let safety: f64 = arg(&args, "--safety").unwrap_or(0.9);
    let refs: Option<String> = arg(&args, "--ref");
    let score: Option<String> = arg(&args, "--score");
    let all: Vec<(&'static str, Scene)> = scenes::shots(0.5).into_iter().filter(|(n, _)| n.contains("shot")).chain(scenes::impacts(0.5)).chain(scenes::holdouts(0.5)).collect();
    // The end-to-end tests' hits (engine-world tests/strike_through.rs), by name.
    let world = scenes::world_hits(0.25).into_iter().filter(|(n, _)| which.split(',').any(|x| x == *n));
    let list: Vec<(&'static str, Scene)> = all.into_iter().filter(|(n, _)| match which.as_str() { "all" => !n.starts_with("ho_"), "holdouts" => n.starts_with("ho_"), "impacts" => !n.starts_with("ho_") && !n.contains("shot"), "shots" => !n.starts_with("ho_") && n.contains("shot"), w => w.split(',').any(|x| x == *n) }).chain(world).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let rows: Vec<String> = std::thread::scope(|scope| {
        let (next, list, refs, score) = (&next, &list, &refs, &score);
        let hands: Vec<_> = (0..4).map(|_| scope.spawn(move || {
            let mut out = Vec::new();
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= list.len() { break out }
                out.push((i, run(list[i].0, &list[i].1, ms, safety, refs.as_deref(), score.as_deref())));
            }
        })).collect();
        let mut all: Vec<(usize, String)> = hands.into_iter().flat_map(|h| h.join().unwrap()).collect();
        all.sort_by_key(|r| r.0);
        all.into_iter().map(|r| r.1).collect()
    });
    println!("{}", rows.join("\n"));
}

fn run(name: &str, scene: &Scene, ms: f64, safety: f64, refs: Option<&str>, score: Option<&str>) -> String {
    let (scene, _) = bench_sets::prepare(scene.clone(), "realtime", &[], &[]);
    let scene = scene.with_derived();
    let t0 = std::time::Instant::now();
    let every: Vec<String> = std::env::args().collect();
    let Setup { mut window, stable, first, added, toward, speed } = setup(&scene, arg::<f64>(&every, "--target").map(|us| us * 1e-6));
    let made = t0.elapsed().as_secs_f64();
    let dt = stable * safety;
    let steps = (ms * 1e-3 / dt).ceil() as usize;
    let along = |x: [F; 3]| x[0] as f64 * toward.x + x[1] as f64 * toward.y + x[2] as f64 * toward.z;
    let e0 = window.kinetic();
    let p0 = window.momentum();
    let mut peak = 0.0f64;
    // The largest rise of motion plus stored energy between two instants: what the steps
    // create (weight's work aside, millijoules here).
    let (mut low, mut made_up) = (f64::INFINITY, 0.0f64);
    let mut force = Vec::with_capacity(steps);
    for i in 0..steps {
        let k = window.kinetic();
        force.push((window.time, along(window.striker.v)));
        window.step(dt as F);
        peak = peak.max(window.kinetic());
        if i > 0 {
            let e = k + window.stored;
            low = low.min(e);
            made_up = made_up.max(e - low);
        }
    }
    let p1 = window.momentum();
    let broke = window.tears.iter().filter(|s| s.damage >= 1.0).count();
    let exit = along(window.striker.v);
    let ram = (window.striker.v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>()).sqrt();
    let f = window.fragments();
    let mut per: Vec<Vec<i64>> = first.iter().enumerate().map(|(s, &a)| { let b = first.get(s + 1).copied().unwrap_or(f.len()); f[a..b].to_vec() }).collect();
    let pieces: std::collections::BTreeSet<i64> = f.iter().copied().collect();
    let class = bench_sets::damage(&scene, &per).map(|d| d["class"].as_str().unwrap().to_string()).unwrap_or_default();
    per.clear();
    let mut line = format!("{name:20} dt {:.2} us {steps:5} steps | broke {broke:4} exit {exit:7.2} ({ram:6.2}) {class:16} frags {:4} added {added:.3} | KE {:.3e} -> {:.3e} (peak {:.4}, made {:.4})", dt * 1e6, pieces.len(), e0, window.kinetic(), peak / e0, made_up / e0);
    let _ = write!(line, " dp {:.1e}", { let d: f64 = (0..3).map(|i| (p1[i] - p0[i]).powi(2)).sum(); d.sqrt() / (window.striker.mass as f64 * speed) });
    if let Some(dir) = score {
        for stem in ["impacts", "shots"] {
            for key in ["d00e954e", "default"] {
                let Ok(text) = std::fs::read_to_string(format!("{dir}/{stem}__{name}__{key}.json")) else { continue };
                let json: serde_json::Value = serde_json::from_str(&text).unwrap();
                let r = &json["line"];
                let bonds = r["broken_bonds"].as_f64().unwrap();
                let rram = r["ram"].as_f64().unwrap();
                let depth = r["shot_depth"].as_f64().unwrap();
                let rclass = r["damage"]["class"].as_str().unwrap();
                // After the window the striker is still at the structure: it goes through if it
                // still moves on faster than the scorecard's own floor.
                let through = exit > (0.05 * speed).max(2.0);
                let hit = (through == (depth > 0.0)) && class == rclass;
                let l2 = ((broke as f64 + 1.0) / (bonds + 1.0)).log2();
                let s = 100.0 * (0.5 * hit as u8 as f64 + 0.25 * (1.0 - (ram - rram).abs() / speed).max(0.0) + 0.25 * (1.0 - l2.abs() / 3.0).max(0.0));
                let _ = write!(line, " | ref {bonds:4} {rram:6.2} {rclass} {} score {s:5.1}{}", if depth > 0.0 { "through" } else { "stops" }, if hit { "" } else { " CLASS" });
            }
        }
    }
    if let Some(dir) = arg::<String>(&every, "--out") {
        // Each joint's time of break, for a side-by-side with the reference's.
        let _ = std::fs::create_dir_all(&dir);
        let rows: String = window.broke.iter().zip(&window.ties).enumerate().map(|(i, (t, b))| format!("{i},{},{},{t:.7}\n", b.a, b.b)).collect();
        std::fs::write(format!("{dir}/{name}.csv"), format!("bond,a,b,t\n{rows}")).unwrap();
        std::fs::write(format!("{dir}/{name}_force.csv"), force.iter().map(|(t, v)| format!("{t:.7},{v:.4}\n")).collect::<String>()).unwrap();
    }
    if let Some(dir) = refs {
        if let Ok(text) = std::fs::read_to_string(format!("{dir}/{name}/bonds.csv")) {
            let mut rows = text.lines();
            let head: Vec<&str> = rows.next().unwrap().split(',').collect();
            let col = |n: &str| head.iter().position(|h| *h == n).unwrap();
            let (bi, bt) = (col("bond"), col("ref_break_t"));
            let t_hit = std::fs::read_to_string(format!("{dir}/{name}/force.csv")).unwrap().lines().skip(1).filter_map(|l| l.split_once(',').map(|(a, b)| (a.parse::<f64>().unwrap(), b.parse::<f64>().unwrap()))).find(|x| x.1 > 0.0).map_or(0.0, |x| x.0);
            let (mut both, mut only, mut early, mut hit_early) = (0, 0, 0, 0);
            let mut n = 0;
            for r in rows {
                let c: Vec<&str> = r.split(',').collect();
                let i: usize = c[bi].parse().unwrap();
                let t: f64 = c[bt].parse().unwrap();
                let mine = window.tears[i].damage >= 1.0;
                if t.is_finite() {
                    n += 1;
                    both += mine as usize;
                    if t - t_hit <= ms * 1e-3 {
                        early += 1;
                        hit_early += mine as usize;
                    }
                } else {
                    only += mine as usize;
                }
            }
            // The reference's striker at the window's end, by its impulse so far.
            let text = std::fs::read_to_string(format!("{dir}/{name}/force.csv")).unwrap();
            let f: Vec<(f64, f64)> = text.lines().skip(1).filter_map(|l| l.split_once(',').map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap()))).collect();
            let j: f64 = f.windows(2).filter(|w| w[1].0 - t_hit <= ms * 1e-3).map(|w| w[1].1 * (w[1].0 - w[0].0)).sum();
            let _ = write!(line, " | then ref {:.2}", speed - j / window.striker.mass as f64);
            let _ = write!(line, " | joints: ref {n} (in window {early}) both {both} (in window {hit_early}) extra {only}");
        }
    }
    let _ = write!(line, " | {made:.1}+{:.1} s", t0.elapsed().as_secs_f64() - made);
    line
}
