//! The brick ring drive (`rubble::brick_ring_drive`) natively: the ring alone (the rigid
//! baseline) or with cars on raycast wheels driven at the wall; each quarter second the
//! first car's centroid, speed and broken beams and the awake bodies; then the GPU ms per
//! World step (with `BR_PHASES=1` per segment: the rigid step against the vehicles').
//!
//! cargo run --release -p engine-world-lab --example brick_ring_drive_probe
//! (one at a time on a quiet GPU; bounded: run it under `perl -e 'alarm 600; exec @ARGV'`).
//! Environment:
//! - BR_CAR: none (default, the ring alone), etk (a converted vehicle folder, BR_MOD and
//!   BR_PC: default engine-webgpu/__mods/etkk_tex, etkk/kc6.pc) or sedan (the procedural sedan);
//! - BR_N cars (1 or 2), BR_SPEED (m/s at spawn), BR_RUNUP (m from the wall), BR_THROTTLE
//!   (0..1, held), BR_SECS, BR_SHAPES (coupling room per car);
//! - the ring: BR_SCALE, BR_RADIUS, BR_COURSES, BR_TIER, BR_ROWS, BR_DENSITY, BR_BALL
//!   (default: the demo's ring110k with its ball when there is no car); BR_SLEEP=1 sleep on.
//! - BR_CAR=gen: the generated sedan (BR_MOD default out/gen/sedan_new, BR_PC sedan/sedan.pc);
//!   BR_OFFSET (m, the start's x); BR_AUTO, BR_LOG, BR_SAVE: `brick_ring_probe/impact.rs`.

use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, JbeamWheels};
use engine_softbody::explicit_drive::DriveInput;
use rubble::brick_ring_drive::{brick_ring_drive, car_starts, ring_coupling, RingSpec};
use rubble::showcase_scene::jbeam_vehicle_on;
use rubble::*;

#[path = "brick_ring_probe/impact.rs"]
mod impact;
#[path = "brick_ring_probe/self_census.rs"]
mod self_census;

fn env_f(k: &str, d: f32) -> f32 {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn main() -> anyhow::Result<()> {
    let car = std::env::var("BR_CAR").unwrap_or_else(|_| "none".into());
    let settings = ExplicitBeamsSettings {
        fast_inv_sqrt: true,
        drag: std::env::var("BR_DRAG").as_deref() != Ok("0"),
        turbulence: std::env::var("BR_DRAG").as_deref() != Ok("0"),
        ..Default::default()
    };
    let template: Option<ExplicitBeams> = match car.as_str() {
        "none" => None,
        "showcase" => {
            // The page's ?car=sedan: the authored showcase sedan (showcaseCar, low).
            use engine_softbody_authoring::authoring::{build, style, BuildParams, Resolution};
            let def = style("sedan").ok_or_else(|| anyhow::anyhow!("no sedan style"))?;
            let b = build(
                &def,
                &BuildParams {
                    resolution: Resolution::Low,
                    ..BuildParams::default()
                },
            )
            .map_err(anyhow::Error::msg)?;
            let (s, notes) = ExplicitBeams::from_truck_raycast(
                &b.truck,
                None,
                glam::Vec3::ZERO,
                0.0,
                glam::Vec3::ZERO,
                settings,
            )
            .map_err(anyhow::Error::msg)?;
            println!(
                "showcase sedan: {} nodes, {} beams; {notes:?}",
                s.nodes.len(),
                s.beams.len()
            );
            Some(s)
        }
        "sedan" => {
            // The explicit solver's procedural sedan (explicitSedanTruck).
            let text =
                engine_softbody::procedural::car_truck(&engine_softbody::procedural::CarParams {
                    minimass: 10.0,
                    ..engine_softbody::procedural::CarParams::sedan()
                });
            let (s, notes) = ExplicitBeams::from_truck_raycast(
                &text,
                None,
                glam::Vec3::ZERO,
                0.0,
                glam::Vec3::ZERO,
                settings,
            )
            .map_err(anyhow::Error::msg)?;
            println!(
                "sedan: {} nodes, {} beams; {notes:?}",
                s.nodes.len(),
                s.beams.len()
            );
            Some(s)
        }
        _ => {
            let dir = std::env::var("BR_MOD").unwrap_or_else(|_| match car.as_str() {
                "gen" => concat!(env!("CARGO_MANIFEST_DIR"), "/../../out/gen/sedan_new").into(),
                _ => concat!(env!("CARGO_MANIFEST_DIR"), "/../engine-webgpu/__mods/etkk_tex").into(),
            });
            let dir = std::path::Path::new(&dir);
            let list: Vec<String> =
                serde_json::from_str(&std::fs::read_to_string(dir.join("files.json"))?)?;
            let mut files = Vec::new();
            for f in list.iter().filter(|f| f.ends_with(".jbeam")) {
                files.push((f.clone(), std::fs::read_to_string(dir.join(f))?));
            }
            let pc = std::fs::read_to_string(
                dir.join(std::env::var("BR_PC").unwrap_or_else(|_| if car == "gen" { "sedan/sedan.pc" } else { "etkk/kc6.pc" }.into())),
            )?;
            let refs: Vec<(&str, &str)> = files
                .iter()
                .map(|(n, t)| (n.as_str(), t.as_str()))
                .collect();
            let (s, w) = jbeam_vehicle_on(&refs, Some(&pc), settings, JbeamWheels::Raycast)?;
            println!(
                "{car}: {} nodes, {} beams, {} triangles, drive {}; {} warnings",
                s.nodes.len(),
                s.beams.len(),
                s.triangles.len(),
                s.drive.is_some(),
                w.len()
            );
            Some(s)
        }
    };
    if let (Ok("1"), Some(t)) = (std::env::var("BR_SELF_CENSUS").as_deref(), template.as_ref()) {
        return self_census::run(t);
    }
    // BR_CPU=1: the car alone on the CPU reference (no World, no GPU).
    if std::env::var("BR_CPU").as_deref() == Ok("1") {
        return cpu_run(template.as_ref());
    }
    let demo = RingSpec::demo();
    let ring = RingSpec {
        scale: env_f("BR_SCALE", demo.scale),
        radius: env_f("BR_RADIUS", demo.radius),
        courses: env_f("BR_COURSES", demo.courses as f32) as u32,
        tier: env_f("BR_TIER", demo.tier as f32) as u32,
        rows: env_f("BR_ROWS", demo.rows as f32) as u32,
        density: env_f(
            "BR_DENSITY",
            if template.is_some() {
                rubble::brick_ring_drive::drive_ring().density
            } else {
                demo.density
            },
        ),
        ball: env_f("BR_BALL", if template.is_some() { 0.0 } else { 1.0 }) > 0.0,
        rest_depth: 0.0,
    };
    let n = env_f("BR_N", 1.0) as usize;
    let mut cars = car_starts(&ring, n, env_f("BR_RUNUP", 30.0), env_f("BR_SPEED", 0.0));
    for c in &mut cars {
        c.front[0] += env_f("BR_OFFSET", 0.0);
    }
    let phases = std::env::var("BR_PHASES").as_deref() == Ok("1");
    let t0 = std::time::Instant::now();
    let mut s = brick_ring_drive(
        GpuContext::Default,
        ring,
        |d| {
            d.gpu_timing = if phases {
                GpuTiming::Phases
            } else {
                GpuTiming::Step
            };
            env_warm_hash(&mut d.features);
            // BR_SLEEP=1: demo.html's ?sleep=on (bodies sleep after 0.5 s still).
            if std::env::var("BR_SLEEP").as_deref() == Ok("1") {
                d.solver.sleep_time = 0.5;
            }
        },
        template.as_slice(),
        &cars,
        &ring_coupling(env_f("BR_SHAPES", 1024.0) as u32),
    )?;
    println!(
        "{} bricks, wall at {:.1} m, {:.1} m high; built in {:.1} s",
        s.bricks,
        ring.inner(),
        ring.height(),
        t0.elapsed().as_secs_f32()
    );
    let w = &mut s.world;
    let mut x = Extras::setup(w, &s.brick_ids)?;
    let mut imp = impact::Impact::setup(w, ring.inner(), s.vehicles.first());
    let throttle = env_f("BR_THROTTLE", 1.0);
    if let Some(x) = w.explicit_vehicles_mut() {
        for v in 0..x.vehicle_count() {
            x.set_drive_input(
                v,
                DriveInput {
                    forward: throttle,
                    ..Default::default()
                },
            );
        }
    }
    let dt = w.solver().dt;
    let steps = (env_f("BR_SECS", 4.0) / dt).round() as u32;
    let mut ms = Vec::new();
    let mut seg: std::collections::BTreeMap<&'static str, (f64, u32)> = Default::default();
    let mut awake = 0u32;
    // Windows whose proxies came from a scan of every collider (the resting table stale).
    let (mut scans, mut windows) = (0u32, 0u32);
    let mut wall = std::time::Instant::now();
    let mut k = 0;
    while k < steps {
        k += 1;
        imp.drive(w, k as f32 * dt);
        // `RUBBLE_KERNEL_REPLAY_AT=N`: the rigid step's kernels timed alone, once (docs/profiling-webgpu.md).
        engine_webgpu::replay::env_hook(w.sim_mut());
        let ts = std::time::Instant::now();
        w.step()?;
        if let Some(q) = w.explicit_plan_used_broadphase() {
            windows += 1;
            scans += u32::from(!q);
        }
        let frames = x.poll(w, k, steps)?;
        imp.log(w, k, k as f32 * dt, frames.last(), frames.last().and_then(|f| f.counters).map_or(awake, |c| c.awake_count));
        for f in frames {
            for (n, t) in f.gpu_time.iter().flat_map(|t| t.segments.iter()) {
                let e = seg.entry(n).or_default();
                e.0 += t;
                e.1 += 1;
            }
            if let (Some(t), true) = (&f.gpu_time, k > 30) {
                ms.push(t.total_ms);
            }
            if let Some(c) = f.counters {
                awake = c.awake_count;
                x.last_c = c;
            }
        }
        // Guards (a GPU run must never hang the machine): a slow step is printed at once;
        // every step the cars' nodes are checked, and the run stops at the first
        // non-finite one, or when car 0's node 0 nears the origin rebase radius (100 m)
        // unless BR_FAR=1.
        let step_ms = ts.elapsed().as_secs_f64() * 1e3;
        if step_ms > 250.0 {
            println!("step {k}: {step_ms:.0} ms wall");
        }
        if let Some(x) = w.explicit_vehicles() {
            let pos = x.positions();
            let bad = pos.iter().flatten().filter(|p| !p.is_finite()).count();
            // The explicit frame's loop-cap flag (a loop that reached its cap or the
            // frame's loop budget): the frame's results are not to be trusted.
            if let Err(e) = x.kernel_status() {
                println!("step {k}: explicit kernel status: {e}; stopping");
                break;
            }
            if bad > 0 {
                println!("step {k}: {bad} non-finite nodes; stopping");
                break;
            }
            if std::env::var("BR_FAR").as_deref() != Ok("1") && pos[0][0].length() > 95.0 {
                println!("step {k}: car 0 node 0 at {:.1} m from the origin; stopping (BR_FAR=1 to go on)", pos[0][0].length());
                break;
            }
        }
        x.hits(w, k);
        imp.ab(w, k);
        imp.profile(w, k);
            imp.bound(w, k);
        k += imp.save(w, k, k as f32 * dt, &format!("ring, car {car}"))?;
        if k % 15 == 0 {
            x.hits_window(k);
            // Each car's proxy shapes in its last window (the coupling's room per car).
            let shapes: Vec<usize> = w
                .explicit_window_impulses()
                .iter()
                .map(|v| v.len())
                .collect();
            let line = match w.explicit_vehicles() {
                Some(g) => {
                    let (pos, vel, beams) = (g.positions(), g.velocities(), g.beams());

                    let broken: Vec<usize> = beams
                        .iter()
                        .map(|b| b.iter().filter(|b| b.broken).count())
                        .collect();
                    let c = pos[0].iter().copied().sum::<glam::Vec3>() / pos[0].len() as f32;
                    let v = vel[0].iter().copied().sum::<glam::Vec3>() / vel[0].len() as f32;
                    let bad = pos.iter().flatten().filter(|p| !p.is_finite()).count();
                    format!(
                        "car 0 at ({:.2}, {:.2}, {:.2}) {:.1} m/s; beams broken {:?}; proxy shapes {:?}{}",
                        c.x,
                        c.y,
                        c.z,
                        v.length(),
                        broken,
                        shapes,
                        if bad > 0 {
                            format!(" NON-FINITE {bad}")
                        } else {
                            String::new()
                        }
                    )
                }
                None => String::new(),
            };
            println!(
                "t {:.2} s ({:.0} ms/step wall): awake {awake}, scans {scans}/{windows}, contacts {}, manifolds {}; {line}",
                k as f32 * dt,
                wall.elapsed().as_secs_f64() * 1e3 / 15.0,
                x.last_c.contact_count,
                x.last_c.manifold_count
            );
            wall = std::time::Instant::now();
            (scans, windows) = (0, 0);
            for e in w
                .explicit_vehicles_mut()
                .map(|g| g.take_contact_errors())
                .unwrap_or_default()
            {
                println!("  error: {e}");
            }
        }
    }
    if phases {
        let mut v: Vec<(&str, f64)> = seg
            .iter()
            .map(|(n, (t, _))| (*n, t / f64::from(steps)))
            .collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        let list: Vec<String> = v
            .iter()
            .take(14)
            .map(|(n, t)| format!("{n} {t:.2}"))
            .collect();
        println!("segments (mean ms per step): {}", list.join(", "));
    }
    x.finish(steps);
    ms.sort_by(f64::total_cmp);
    if !ms.is_empty() {
        println!(
            "GPU per World step (after the first 30): median {:.2} ms, p95 {:.2} ({} steps)",
            ms[ms.len() / 2],
            ms[ms.len() * 95 / 100],
            ms.len()
        );
    }
    Ok(())
}

/// BR_CPU=1: the car alone on the CPU reference (no World, no GPU): from z = 60 at
/// BR_SPEED on full throttle across the origin rebase radius (100 m), each frame checked
/// for non-finite nodes.
fn cpu_run(template: Option<&ExplicitBeams>) -> anyhow::Result<()> {
    let t = template.ok_or_else(|| anyhow::anyhow!("BR_CPU needs BR_CAR"))?;
    let speed = env_f("BR_SPEED", 20.0);
    let mut sim = rubble::explicit_scene::place_vehicle(
        t,
        glam::Vec3::new(0.0, 0.5, 60.0),
        0,
        speed,
        0.5,
    );
    if let Some(d) = sim.drive.as_mut() {
        d.roll(speed);
    }
    sim.set_drive_input(DriveInput {
        forward: 1.0,
        ..Default::default()
    });
    for f in 1..=(env_f("BR_SECS", 4.0) * 60.0) as u32 {
        let o0 = sim.origin;
        sim.frame();
        let bad = sim
            .nodes
            .iter()
            .filter(|n| !n.pos.is_finite() || !n.vel.is_finite())
            .count();
        let c = sim.nodes.iter().map(|n| n.pos).sum::<glam::Vec3>() / sim.nodes.len() as f32
            + sim.origin;
        if f % 15 == 0 || bad > 0 || sim.origin != o0 {
            println!(
                "frame {f}: centroid ({:.2}, {:.2}, {:.2}), origin {:?}{}{}",
                c.x,
                c.y,
                c.z,
                sim.origin,
                if sim.origin != o0 { " REBASED" } else { "" },
                if bad > 0 {
                    format!(" {bad} NON-FINITE")
                } else {
                    String::new()
                }
            );
        }
        if bad > 0 {
            break;
        }
    }
    Ok(())
}

/// BR_HASH=contact|manifold|record: the page's ?hashInsert (the warm-start hash).
fn env_warm_hash(f: &mut engine_webgpu::EngineFeatures) {
    match std::env::var("BR_HASH").as_deref() {
        Ok("contact") => f.warm_hash = engine_webgpu::WarmHash::Contact,
        Ok("manifold") => f.warm_hash = engine_webgpu::WarmHash::Manifold,
        Ok("record") => f.warm_hash = engine_webgpu::WarmHash::Record,
        _ => {}
    }
}

/// The probe's measurement options around the run (BR_MOVES, BR_SCHED, BR_HITS, BR_POLL,
/// RUBBLE_HOST_PROFILE) and what they collect.
#[derive(Default)]
struct Extras {
    hits_on: bool,
    hits_window: u64,
    hits_total: u64,
    hit_steps: u32,
    poll_like_page: bool,
    moved_total: u64,
    last_c: engine_schema::StepCounters,
    host_spans: std::collections::BTreeMap<&'static str, Vec<f64>>,
}

impl Extras {
    fn setup(w: &mut World, brick_ids: &[BodyId]) -> anyhow::Result<Self> {
        // BR_MOVES=none: the bricks report no moves (the page's `bricksReportMoves: false`).
        if std::env::var("BR_MOVES").as_deref() == Ok("none") {
            for id in brick_ids {
                w.set_body_move_reports(*id, MoveReports::None)?;
            }
            println!("moves off for {} bricks", brick_ids.len());
        }
        // BR_SCHED=lab: the vehicle lab's lossless frame schedule (self split, group split,
        // the wide passes with the reused pair list, fused), as the ring page's `sched=lab`.
        if std::env::var("BR_SCHED").as_deref() == Ok("lab") {
            if let Some(x) = w.explicit_vehicles_mut() {
                x.set_self_split(true);
                x.set_group_split(true);
                x.set_wide_list(true);
                x.set_wide_fused(true);
                let wide = x.set_wide(true);
                println!("schedule: lab (wide passes {wide})");
            }
        }
        Ok(Self {
            // BR_HITS=1: car 0's self-collision hits each step (a blocking read; measurement).
            hits_on: std::env::var("BR_HITS").as_deref() == Ok("1"),
            poll_like_page: std::env::var("BR_POLL").as_deref() == Ok("1"),
            ..Self::default()
        })
    }

    /// The step's frames. BR_POLL=1: the page's per-frame call (`poll_coalesced`, never
    /// waits; with RUBBLE_HOST_PROFILE=1 the host spans print at the end) instead of a
    /// blocking poll.
    fn poll(&mut self, w: &mut World, k: u32, steps: u32) -> anyhow::Result<Vec<Frame>> {
        let frames = if self.poll_like_page {
            let c = w.poll_coalesced()?;
            self.moved_total += c.moves.len() as u64;
            Vec::new()
        } else {
            let c = self.last_c;
            w.poll_blocking().inspect_err(|e| {
                println!(
                    "step {k}: {e}; last counters: contacts {}, manifolds {}, candidates {}, colors {}",
                    c.contact_count, c.manifold_count, c.candidate_count, c.color_count
                )
            })?
        };
        // Drain every step (the buffer is bounded); the first tenth of the run is skipped.
        for sp in engine_webgpu::host_profile::drain() {
            if k > steps / 10 {
                self.host_spans.entry(sp.name).or_default().push(sp.dur_ms);
            }
        }
        Ok(frames)
    }

    /// BR_HITS=1, each step: car 0's hits, its nodes' sum (bits) and broken beams, for a
    /// step-by-step comparison of two runs.
    fn hits(&mut self, w: &World, k: u32) {
        let Some(x) = w.explicit_vehicles().filter(|_| self.hits_on) else { return };
        let h = u64::from(x.self_hit_counts().first().copied().unwrap_or(0));
        let pos = x.positions();
        let sum = pos[0].iter().copied().sum::<glam::Vec3>();
        let broken = x.beams()[0].iter().filter(|b| b.broken).count();
        println!(
            "hitstep {k}: hits {h} sum {:08x} {:08x} {:08x} broken {broken}",
            sum.x.to_bits(),
            sum.y.to_bits(),
            sum.z.to_bits()
        );
        self.hits_window += h;
        self.hits_total += h;
        self.hit_steps += u32::from(h > 0);
    }

    fn hits_window(&mut self, k: u32) {
        if self.hits_on {
            println!(
                "step {k}: car 0 self-collision hits {} in the last 15 steps ({} in all, {} steps with any)",
                self.hits_window, self.hits_total, self.hit_steps
            );
            self.hits_window = 0;
        }
    }

    fn finish(self, steps: u32) {
        if self.poll_like_page {
            println!(
                "moved bodies reported per step (mean): {:.0}",
                self.moved_total as f64 / f64::from(steps)
            );
        }
        // Host spans (RUBBLE_HOST_PROFILE=1): per name, count, median, mean and max ms (the
        // first tenth of the run skipped).
        if !self.host_spans.is_empty() {
            println!("host spans (name: n, median, mean, max ms):");
            for (n, mut v) in self.host_spans {
                v.sort_by(f64::total_cmp);
                let mean = v.iter().sum::<f64>() / v.len() as f64;
                println!("  {n}: {} {:.3} {:.3} {:.3}", v.len(), v[v.len() / 2], mean, v[v.len() - 1]);
            }
        }
    }
}
