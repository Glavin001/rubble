//! The probe's impact log (`ring-impact.md`): per step what could explain the car's frame
//! cost, the page's scripted drive, and portable states for CUDA.
//!
//! - `BR_AUTO=1`: the page's `?auto=1` drive (full throttle from 0.3 s, the brakes once the
//!   car's centroid is `BR_BRAKE_AFTER` m, default 9, past the wall's inner face).
//! - `BR_LOG=1`: one `L` line a step: GPU ms of the step, the car's frame, the rigid step
//!   and the coupling's passes; the frame's paths and launches; car 0's proxy shapes (all,
//!   touching: a nonzero impulse, on an awake body), the coupling's candidates; the
//!   self-collision hits of the last substep, the pair lists built and reused; broken beams
//!   and pieces; the awake bodies; the car's speed and distance past the wall. With
//!   `BR_PHASES=1` each step's five largest frame segments follow as a `P` line.
//! - `BR_SAVE=K1,K2,...` (after step K): the World as a portable World
//!   (`BR_SAVE_DIR`, default `out/ring-impact`, `ring_K.wfx`, with `BR_SAVE_INPUTS` steps of
//!   inputs, default 30, which it runs) and the explicit frame's portable fixture
//!   (`ring_K.pfx`) at the same moment.

use rubble::*;

const BODY_SLEEPING: u32 = 4;

fn on(k: &str) -> bool {
    std::env::var(k).as_deref() == Ok("1")
}

pub struct Impact {
    pub auto: bool,
    log: bool,
    phases: bool,
    brake_after: f32,
    inner: f32,
    save_at: Vec<u32>,
    save_dir: std::path::PathBuf,
    beams: Vec<(u32, u32)>,
    nodes: usize,
    /// Collider slot → body slot (the ring's colliders never change).
    collider_body: Vec<u32>,
}

impl Impact {
    pub fn setup(w: &World, inner: f32, car: Option<&engine_softbody::explicit_beams::ExplicitBeams>) -> Self {
        // BR_WALL_CAP=S: the process ends S seconds after the World is built (the GPU lock
        // held), whatever it is doing: a run's own kill timer, apart from its lock wait.
        if let Some(cap) = std::env::var("BR_WALL_CAP").ok().and_then(|v| v.parse::<u64>().ok()) {
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(cap));
                println!("BR_WALL_CAP: {cap} s reached; stopping");
                std::process::exit(9);
            });
        }
        let log = on("BR_LOG");
        let collider_body = if log {
            let sim = w.sim();
            let size = std::mem::size_of::<engine_schema::Collider>() as u64;
            let words = engine_webgpu::explicit_coupling::read_words(
                sim.device(),
                sim.queue(),
                sim.collider_buffer(),
                0,
                u64::from(sim.collider_count()) * size,
            );
            words.chunks_exact((size / 4) as usize).map(|c| c[0]).collect()
        } else {
            Vec::new()
        };
        Self {
            auto: on("BR_AUTO"),
            log,
            phases: on("BR_PHASES"),
            brake_after: std::env::var("BR_BRAKE_AFTER").ok().and_then(|v| v.parse().ok()).unwrap_or(9.0),
            inner,
            save_at: std::env::var("BR_SAVE")
                .unwrap_or_default()
                .split(',')
                .filter_map(|s| s.trim().parse().ok())
                .collect(),
            save_dir: std::env::var("BR_SAVE_DIR").unwrap_or_else(|_| "out/ring-impact".into()).into(),
            beams: car.map(|c| c.beams.iter().map(|b| (b.a, b.b)).collect()).unwrap_or_default(),
            nodes: car.map_or(0, |c| c.nodes.len()),
            collider_body,
        }
    }

    /// The page's scripted input for car `i` at time `t` (`brick-ring-drive.html` autoInput).
    fn input(&self, w: &World, t: f32, i: usize) -> engine_softbody::explicit_drive::DriveInput {
        use engine_softbody::explicit_drive::DriveInput;
        if t < 0.3 + 0.25 * i as f32 {
            return DriveInput::default();
        }
        let past = w.explicit_vehicles().map_or(0.0, |g| {
            let p = &g.positions()[i];
            let c = p.iter().copied().sum::<glam::Vec3>() / p.len() as f32;
            (c.x * c.x + c.z * c.z).sqrt() - self.inner
        });
        if past > self.brake_after {
            DriveInput { brake: 1.0, ..Default::default() }
        } else {
            DriveInput { forward: 1.0, ..Default::default() }
        }
    }

    /// BR_AUTO=1: set every car's scripted input before the step at time `t`.
    pub fn drive(&self, w: &mut World, t: f32) {
        if !self.auto {
            return;
        }
        let n = w.explicit_vehicles().map_or(0, |g| g.vehicle_count());
        let inputs: Vec<_> = (0..n).map(|i| self.input(w, t, i)).collect();
        if let Some(x) = w.explicit_vehicles_mut() {
            for (i, inp) in inputs.into_iter().enumerate() {
                x.set_drive_input(i, inp);
            }
        }
    }

    /// Pieces of car 0: connected parts of its nodes over the unbroken beams.
    fn pieces(&self, broken: &[bool]) -> usize {
        let mut up: Vec<u32> = (0..self.nodes as u32).collect();
        fn find(up: &mut [u32], mut a: u32) -> u32 {
            while up[a as usize] != a {
                up[a as usize] = up[up[a as usize] as usize];
                a = up[a as usize];
            }
            a
        }
        for (&(a, b), &gone) in self.beams.iter().zip(broken) {
            if !gone {
                let (ra, rb) = (find(&mut up, a), find(&mut up, b));
                up[ra as usize] = rb;
            }
        }
        (0..self.nodes as u32).filter(|&a| find(&mut up, a) == a).count()
    }

    /// BR_LOG=1: step `k`'s line (after its poll), `frame` its frame.
    pub fn log(&mut self, w: &mut World, k: u32, t: f32, frame: Option<&Frame>, awake: u32) {
        if !self.log {
            return;
        }
        let total = frame.and_then(|f| f.gpu_time.as_ref()).map_or(0.0, |g| g.total_ms);
        // In order: the emit, the rigid step (one segment, or its phases), the plan and
        // share, the car's frame (one segment, or its dispatches), the loads.
        let (mut rigid, mut cpl, mut in_frame) = (0.0, 0.0, false);
        let mut car = Vec::new();
        let mut parts = String::new();
        for (n, t) in frame.and_then(|f| f.gpu_time.as_ref()).map(|g| g.segments.as_slice()).unwrap_or(&[]) {
            if n.starts_with("cpl") {
                cpl += t;
                parts += &format!(" {}={t:.2}", &n[4..]);
                in_frame = *n == "cpl_share";
            } else if in_frame {
                car.push((*n, *t));
            } else {
                rigid += t;
            }
        }
        let frame_ms: f64 = car.iter().map(|(_, t)| t).sum();
        let shapes = w.explicit_window_impulses().into_iter().next().unwrap_or_default();
        let cand = w.explicit_candidate_counts().first().copied().unwrap_or(0);
        // Bodies' sleep flags (one read of the body records).
        let sim = w.sim();
        let bsize = std::mem::size_of::<engine_schema::BodyState>();
        let bodies = engine_webgpu::explicit_coupling::read_words(
            sim.device(),
            sim.queue(),
            sim.body_buffer(),
            0,
            (sim.body_count() as usize * bsize) as u64,
        );
        let flags_at = std::mem::offset_of!(engine_schema::BodyState, flags) / 4;
        let asleep = |body: u32| bodies.get(body as usize * bsize / 4 + flags_at).is_some_and(|f| f & BODY_SLEEPING != 0);
        let (mut touch, mut touch_awake, mut proxy_awake) = (0, 0, 0);
        for (c, j, _, _) in &shapes {
            let body = self.collider_body.get(*c as usize).copied().unwrap_or(u32::MAX);
            let awake_b = !asleep(body);
            proxy_awake += u32::from(awake_b);
            if j.iter().any(|v| *v != 0.0) {
                touch += 1;
                touch_awake += u32::from(awake_b);
            }
        }
        // Car 0's node–proxy pairs now (engine_exec's census of the buffers).
        let cen = w
            .explicit_vehicles()
            .and_then(|g| {
                let c = g.layout().coupling?;
                let (dev, q) = (w.sim().device(), w.sim().queue());
                let read = |b: &wgpu::Buffer| engine_webgpu::explicit_coupling::read_words(dev, q, b, 0, b.size());
                let (misc, nodes) = (read(g.misc_buffer()), read(g.nodes_buffer()));
                Some(engine_exec::explicit_plan::coupling::census::census(&c, &g.layout().spans, &misc, &nodes).remove(0))
            })
            .unwrap_or_default();
        let Some(g) = w.explicit_vehicles_mut() else { return };
        let (kind, launches) = g.last_frame();
        let path = format!(
            "{}{}{}{}{}",
            if g.is_wide() { "W" } else { "w" },
            if kind.wide_list > 0 { "L" } else { "-" },
            if kind.self_split > 0 || kind.self_split_vv { "S" } else { "-" },
            if kind.group_split { "G" } else { "-" },
            if kind.vv_wide { "V" } else { "-" },
        );
        let hits = g.self_hit_counts().first().copied().unwrap_or(0);
        let reuse = g.take_pair_reuse_stats();
        let beams = g.beams();
        let broken: Vec<bool> = beams[0].iter().map(|b| b.broken).collect();
        let nbroken = broken.iter().filter(|b| **b).count();
        let pos = g.positions();
        let vel = g.velocities();
        let c = pos[0].iter().copied().sum::<glam::Vec3>() / pos[0].len() as f32;
        let v = vel[0].iter().copied().sum::<glam::Vec3>() / vel[0].len() as f32;
        let past = (c.x * c.x + c.z * c.z).sqrt() - self.inner;
        println!(
            "L {k} t {t:.3} total {total:.3} frame {frame_ms:.3} rigid {rigid:.3} cpl {cpl:.3} path {path} launches {launches} \
             shapes {} awake {proxy_awake} touch {touch} touch_awake {touch_awake} cand {cand} hits {hits} lists {} reused {} pairs {} maxpairs {} \
             broken {nbroken} pieces {} awake_bodies {awake} speed {:.2} past {past:.2} sphere_pairs {} inside {} nodes_in {} shapes_in {} most {} |{parts}",
            shapes.len(),
            reuse[0],
            reuse[1],
            reuse[2],
            reuse[3],
            self.pieces(&broken),
            v.length(),
            cen.sphere_pairs,
            cen.inside_pairs,
            cen.nodes_inside,
            cen.shapes_touched,
            cen.most_in_one,
        );
        if self.phases {
            car.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top: Vec<String> = car.iter().take(6).map(|(n, t)| format!("{n}={t:.3}")).collect();
            println!("P {k} {}", top.join(" "));
        }
    }

    /// `BR_AB=K1,K2`: after step K, the car's frame alone from that state (its proxies as
    /// the window left them), 10 frames of `BR_AB_STEPS` (33) under each ablation mask of
    /// `BR_AB_MASKS` (time only; 0 the shipped kernel, 2147483648 the ablation kernel with
    /// nothing skipped), two rounds, the GPU ms a frame (median of each, the lower round).
    /// The state is put back after: the run goes on as without it.
    pub fn ab(&self, w: &mut World, k: u32) {
        let at: Vec<u32> = std::env::var("BR_AB").unwrap_or_default().split(',').filter_map(|s| s.trim().parse().ok()).collect();
        if !at.contains(&k) {
            return;
        }
        let masks: Vec<u32> = std::env::var("BR_AB_MASKS")
            .unwrap_or_else(|_| "0,2147483648,57344,122880,1,256,128".into())
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect();
        let steps: u32 = std::env::var("BR_AB_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(33);
        let Some(x) = w.explicit_vehicles_mut() else { return };
        x.wait();
        let snap = x.snapshot();
        let mut best = vec![f64::MAX; masks.len()];
        for _round in 0..2 {
            for (i, &m) in masks.iter().enumerate() {
                x.restore(&snap);
                x.set_ablation(m);
                for _ in 0..2 {
                    x.frame(steps);
                }
                x.wait();
                x.enable_frame_timing(10);
                for _ in 0..10 {
                    x.frame(steps);
                }
                let mut t = x.frame_times_ms();
                t.sort_by(f64::total_cmp);
                if let Some(m) = t.get(t.len() / 2) {
                    best[i] = best[i].min(*m);
                }
            }
        }
        x.set_ablation(0);
        x.restore(&snap);
        x.wait();
        let line: Vec<String> = masks.iter().zip(&best).map(|(m, t)| format!("{m}: {t:.3}")).collect();
        println!("AB {k} (GPU ms a frame of {steps} steps, the car alone): {}", line.join(", "));
    }

    /// BR_BOUND=K1,K2,...: after step K, whole car frames (GPU ms, `steps` = 34, the median
    /// of 10 frames each from the state, best of 2 rounds) with one switch changed each
    /// (time only: the off variants change results): base; the coupling off; the wheels'
    /// pass off; no throttle; brakes on; base again (or the BR_BOUND_A2 set). Also the self
    /// census and the coupling lists at the state (ring-impact-wide.md).
    pub fn bound(&self, w: &mut World, k: u32) {
        let at: Vec<u32> = std::env::var("BR_BOUND").unwrap_or_default().split(',').filter_map(|s| s.trim().parse().ok()).collect();
        if !at.contains(&k) {
            return;
        }
        let steps: u32 = std::env::var("BR_AB_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(34);
        let Some(x) = w.explicit_vehicles_mut() else { return };
        x.wait();
        let snap = x.snapshot();
        // (name, coupling off, ablation mask, second mask, drive: 0 as scripted, 1 the wheels'
        // pass off, 2 no throttle, 3 brakes on, 4 the coupling's candidate list off). An
        // ablation build's own baseline is mask 2^29 (changes nothing). BR_BOUND_A2=m1,...:
        // instead, base, the second mask
        // (`set_ablation2`, the beam order's pad word) at each value, base again: for a
        // measurement kernel build that reads those bits (time only). BR_BOUND_P2=m1,...: the
        // same with the callers' second perf word's bits m toggled (drive code 5; lossless
        // switches: each such frame's state is compared with base's, bit for bit).
        let p2: Vec<u32> = std::env::var("BR_BOUND_P2").unwrap_or_default().split(',').filter_map(|s| s.trim().parse().ok()).collect();
        let flags2 = x.perf_flags2();
        let a2: Vec<u32> = std::env::var("BR_BOUND_A2").unwrap_or_default().split(',').filter_map(|s| s.trim().parse().ok()).collect();
        let a2_names: Vec<String> = a2.iter().map(|m| format!("a2={m}")).chain(p2.iter().map(|m| format!("p2={m}"))).collect();
        let vars: Vec<(&str, bool, u32, u32, u8)> = if a2.is_empty() && p2.is_empty() {
            vec![
                ("base", false, 0, 0, 0),
                ("cpl_off", true, 0, 0, 0),
                ("drive_off", false, 0, 0, 1),
                ("no_throttle", false, 0, 0, 2),
                ("brake", false, 0, 0, 3),
                ("base2", false, 0, 0, 0),
            ]
        } else {
            let mut v = vec![("base", false, 0, 0, 0)];
            v.extend(a2.iter().chain(&p2).zip(&a2_names).enumerate().map(|(j, (&m, n))| (n.as_str(), false, 0, m, if j < a2.len() { 0 } else { 5 })));
            v.push(("cpl_off", true, 0, 0, 0));
            v.push(("cpl_list_off", false, 0, 0, 4));
            v.push(("base2", false, 0, 0, 0));
            v
        };
        let names: Vec<&str> = vars.iter().map(|v| v.0).collect();
        let wheels = x.wheels_see_bodies();
        let c = x.self_pair_census();
        println!(
            "CN {k} (self census at the state): tested triangles {} of {}, pairs a build would list {}, listed pairs of tested triangles {}, last step hits {}, step-box pairs {}, cheap survivors {}",
            c[1], c[0], c[2], c[15], c[13], c[5], c[9]
        );
        // The coupling's candidate lists as the frame's last step left them: nodes with a
        // list holding a shape, nodes with more than CPL_LIST_CAP (16) shapes in reach (no
        // list: they scan every shape and rebuild every step).
        println!("CL {k} (coupling lists at the state, car 0: listed, over the cap): {:?} of {} nodes", x.coupling_list_stats().first(), x.layout().spans.first().map_or(0, |s| s.nodes));
        let mut passes = vec![String::new(); names.len()];
        let mut best = vec![f64::MAX; names.len()];
        let mut built = vec![[0u64; 4]; names.len()];
        let mut base_words = Vec::new();
        for round in 0..2 {
            for i in 0..names.len() {
                let (_, cpl_off, abl, abl2, drive) = vars[i];
                // (The switches that live in the buffers, the coupling's header and the
                // drive's, after every restore: a restore puts the saved words back.)
                let apply = |x: &mut engine_webgpu::ExplicitBeamsGpu| {
                    x.restore(&snap);
                    if cpl_off {
                        x.set_coupling_on(false);
                    }
                    match drive {
                        1 => x.set_drive_pass_for_timing(false),
                        2 => x.set_drive_input(0, engine_softbody::explicit_drive::DriveInput::default()),
                        3 => x.set_drive_input(0, engine_softbody::explicit_drive::DriveInput { brake: 1.0, ..Default::default() }),
                        4 => x.set_coupling_candidate_list(false),
                        _ => {}
                    }
                    x.set_perf_flags2(if drive == 5 { flags2 ^ abl2 } else { flags2 });
                };
                apply(x);
                x.set_ablation(abl);
                x.set_ablation2(if drive == 5 { 0 } else { abl2 });
                x.take_pair_reuse_stats();
                x.take_piece_stats();
                let la = x.layout().coupling.as_ref().map(|c| c.list_acc as usize);
                let before = if round == 0 && std::env::var("BR_BOUND_REBUILDS").is_ok() { la.map(|_| x.read_acc_words()) } else { None };
                x.frame(steps);
                x.wait();
                if round == 0 && !p2.is_empty() {
                    // (The perf word set back first: it is one of the words compared.)
                    x.set_perf_flags2(flags2);
                    let words = x.state_words();
                    x.set_perf_flags2(if drive == 5 { flags2 ^ abl2 } else { flags2 });
                    if i == 0 {
                        base_words = words;
                    } else if drive == 5 {
                        let diff: usize = base_words.iter().zip(&words).map(|((_, a), (_, b))| a.iter().zip(b).filter(|(p, q)| p != q).count()).sum();
                        println!("BITS {k} {}: {diff} state words differ from base after a frame", names[i]);
                    }
                }
                if let (Some(a), Some(la)) = (before, la) {
                    // (A measurement kernel build's words after list_acc: 2 the nodes that rebuilt
                    // their candidate list past the frame's first step, 3 node-steps counted,
                    // 4 builds over the cap, 5 shapes listed at builds, 6 the skin's speed
                    // bound, 7 listed shapes tested by kept lists, 8 most listed, 9 builds.)
                    let b = x.read_acc_words();
                    let d = |j: usize| b[la + j].wrapping_sub(a[la + j]);
                    let builds = d(9).max(1);
                    println!(
                        "RB {k} {}: coupling list rebuilds {} of {} node-steps past the first; builds {} (over the cap {}), shapes a build mean {:.2} max {}; kept-list tests {} ({:.2} a node-step); builds at a level {},",
                        names[i], d(2), d(3), d(9), d(4), d(5) as f64 / builds as f64, b[la + 8], d(7),
                        d(7) as f64 / d(3).max(1) as f64, d(6)
                    );
                }
                if round == 0 {
                    let b = x.take_pair_reuse_stats();
                    built[i] = [b[0], b[1], b[2], x.take_piece_stats()];
                    // Each pass timed apart (3 frames from the state, median): list, walk, pairs, hits.
                    let mut runs = Vec::new();
                    for _ in 0..3 {
                        apply(x);
                        runs.push(x.profile_wide_frame(steps));
                    }
                    let mut out = Vec::new();
                    for want in ["nodes", "beams", "list", "walk", "pairs", "hits"] {
                        let mut v: Vec<f64> = runs.iter().filter_map(|r| r.iter().find(|p| p.0 == want).map(|p| p.1)).collect();
                        v.sort_by(f64::total_cmp);
                        if let Some(m) = v.get(v.len() / 2) {
                            out.push(format!("{want} {m:.2}"));
                        }
                    }
                    passes[i] = out.join(" ");
                }
                x.enable_frame_timing(10);
                for _ in 0..10 {
                    apply(x);
                    x.frame(steps);
                }
                let mut t = x.frame_times_ms();
                t.sort_by(f64::total_cmp);
                if let Some(m) = t.get(t.len() / 2) {
                    best[i] = best[i].min(*m);
                }
                if cpl_off {
                    x.set_coupling_on(true);
                }
                if drive == 1 {
                    x.set_drive_pass_for_timing(true);
                }
                if drive == 4 {
                    x.set_coupling_candidate_list(true);
                }
                if drive == 2 || drive == 3 {
                    x.set_drive_input(0, engine_softbody::explicit_drive::DriveInput { forward: 1.0, ..Default::default() });
                }
                x.set_ablation2(0);
                x.set_ablation(0);
                x.set_perf_flags2(flags2);
            }
        }
        x.restore(&snap);
        x.take_pair_reuse_stats();
        x.wait();
        let line: Vec<String> = names
            .iter()
            .zip(&best)
            .zip(&built)
            .zip(&passes)
            .map(|(((n, t), b), p)| format!("{n} {t:.3} (built {} listed {}; {p})", b[0], b[2]))
            .collect();
        println!("BD {k} (GPU ms a car frame of {steps} steps, from the state; wheels see bodies {wheels}): {}", line.join(" | "));
    }

    /// BR_PROFILE=K1,K2,...: after step K, the car's frame alone from that state (its proxies as
    /// the window left them), each dispatch in its own timed pass (`profile_wide_frame`, 34
    /// steps, BR_PROFILE_REPS times from the state, default 5): GPU ms a frame per pass kind,
    /// the median of the repetitions, and the pair lists built in one such frame.
    pub fn profile(&self, w: &mut World, k: u32) {
        let at: Vec<u32> = std::env::var("BR_PROFILE").unwrap_or_default().split(',').filter_map(|s| s.trim().parse().ok()).collect();
        if !at.contains(&k) {
            return;
        }
        let reps: usize = std::env::var("BR_PROFILE_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
        let Some(x) = w.explicit_vehicles_mut() else { return };
        x.wait();
        let snap = x.snapshot();
        x.take_pair_reuse_stats();
        x.frame(34);
        x.wait();
        let built = x.take_pair_reuse_stats();
        let mut runs: Vec<Vec<(&'static str, f64)>> = Vec::new();
        for _ in 0..reps {
            x.restore(&snap);
            runs.push(x.profile_wide_frame(34));
        }
        x.restore(&snap);
        x.take_pair_reuse_stats();
        x.wait();
        let Some(first) = runs.first() else { return };
        let mut line = Vec::new();
        let mut sum = 0.0;
        for (i, (name, _)) in first.iter().enumerate() {
            let mut v: Vec<f64> = runs.iter().filter_map(|r| r.get(i).map(|p| p.1)).collect();
            v.sort_by(f64::total_cmp);
            let m = v[v.len() / 2];
            sum += m;
            if m >= 0.005 {
                line.push(format!("{name} {m:.3}"));
            }
        }
        println!("PR {k} (car alone, 34 steps, each dispatch timed apart, ms a frame): {}; sum {sum:.3}; lists built {} listed {} reused {}",
            line.join(", "), built[0], built[2], built[1]);
    }

    /// BR_SAVE: after step `k` (time `t`), the portable World and frame fixture. Returns the
    /// World steps it ran (the inputs recorded with it).
    pub fn save(&mut self, w: &mut World, k: u32, t: f32, note: &str) -> anyhow::Result<u32> {
        if !self.save_at.contains(&k) {
            return Ok(0);
        }
        std::fs::create_dir_all(&self.save_dir)?;
        let n: usize = std::env::var("BR_SAVE_INPUTS").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
        let note = format!("{note}, step {k}");
        if let Some(g) = w.explicit_vehicles() {
            g.wait();
            let pfx = g.portable(f64::from(t), &note).to_bytes();
            let path = self.save_dir.join(format!("ring_{k}.pfx"));
            std::fs::write(&path, &pfx)?;
            println!("frame portable {} ({:.1} MB)", path.display(), pfx.len() as f64 / 1e6);
        }
        let dt = w.solver().dt;
        let mut s = 0u32;
        let me = &*self;
        let bytes = w.save_explicit_world(f64::from(t), &note, n, &mut |w| {
            me.drive(w, t + dt * s as f32);
            s += 1;
            Ok(())
        })?;
        let path = self.save_dir.join(format!("ring_{k}.wfx"));
        std::fs::write(&path, &bytes)?;
        println!("world portable {} ({:.1} MB, {n} steps of inputs)", path.display(), bytes.len() as f64 / 1e6);
        Ok(n as u32)
    }
}
