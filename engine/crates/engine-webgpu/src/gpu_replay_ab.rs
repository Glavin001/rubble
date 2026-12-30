//! Whole-step A/B by replay (measurement only, never in the sim loop): the next rigid step
//! replayed from one captured state under several variants, in interleaved rounds, each
//! timed as one pass (begin/end timestamps of the whole step) and by the host's wall clock
//! from submission to completion. A variant may
//!
//! - change a step mode (`set=primal_tail` / `unset=solve_loop`, the [`WgpuSim`] fields
//!   listed in [`set_mode`]): the plan, host words and copies are made again for it, so
//!   it is the step the host would run with that mode, and its end state is compared with
//!   the base's, binding by binding;
//! - leave dispatches out (`skip=KERNEL,@PHASE`) or run them twice in a row
//!   (`twice=KERNEL,@PHASE`): time-only bounds (a skip changes what follows; a second run
//!   of an idempotent pass changes nothing).
//!
//! `RUBBLE_REPLAY_AB_AT=K1,K2,..` with `RUBBLE_REPLAY_AB="base;tail:set=primal_tail;
//! nopose:skip=pose_pack"` (`;` between variants, `&` between a variant's operations),
//! `RUBBLE_REPLAY_AB_ROUNDS` (default 9): [`env_ab_hook`], called by the World between
//! its emit and its rigid step.

use super::*;

/// One variant: a name, modes to set or clear, dispatches to leave out or double.
#[derive(Clone, Debug, Default)]
pub struct AbVariant {
    pub name: String,
    pub set: Vec<(String, bool)>,
    pub skip: Vec<String>,
    pub twice: Vec<String>,
}

impl AbVariant {
    /// `name[:op=a,b[&op=c]]`, op one of set, unset, skip, twice.
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        let (name, ops) = s.split_once(':').unwrap_or((s, ""));
        let mut v = AbVariant {
            name: name.trim().to_string(),
            ..Default::default()
        };
        for op in ops.split('&').filter(|o| !o.is_empty()) {
            let (k, list) = op
                .split_once('=')
                .ok_or_else(|| anyhow::anyhow!("variant op {op}: want op=a,b"))?;
            let items = list
                .split(',')
                .map(|x| x.trim().to_string())
                .filter(|x| !x.is_empty());
            match k.trim() {
                "set" => v.set.extend(items.map(|x| (x, true))),
                "unset" => v.set.extend(items.map(|x| (x, false))),
                "skip" => v.skip.extend(items),
                "twice" => v.twice.extend(items),
                _ => anyhow::bail!("variant op {k}: set, unset, skip or twice"),
            }
        }
        Ok(v)
    }
}

/// One variant's samples (ms) and its plan.
#[derive(Clone, Debug, Default)]
pub struct AbTimes {
    pub name: String,
    pub gpu_ms: Vec<f64>,
    pub wall_ms: Vec<f64>,
    pub dispatches: u32,
    /// Bindings whose end state differs from the base's (the first variant), after one run.
    pub differs: Vec<usize>,
    /// The body records' digest after one run.
    pub bodies: u64,
    pub counters: StepCounters,
}

/// [`WgpuSim::replay_ab`]'s result.
#[derive(Clone, Debug, Default)]
pub struct AbReport {
    pub step: u32,
    pub rounds: u32,
    pub variants: Vec<AbTimes>,
}

impl AbReport {
    pub fn table(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        let base_g = self.variants.first().map_or(0.0, |v| median(&v.gpu_ms));
        let base_w = self.variants.first().map_or(0.0, |v| median(&v.wall_ms));
        let _ = writeln!(
            out,
            "replay A/B at step {} ({} interleaved rounds; ms: median, min)",
            self.step, self.rounds
        );
        for v in &self.variants {
            let (g, w) = (median(&v.gpu_ms), median(&v.wall_ms));
            let c = &v.counters;
            let _ = writeln!(
                out,
                "  {:<14} gpu {g:7.3} ({:.3}) {:+.3}  wall {w:7.3} ({:.3}) {:+.3}  dispatches {:3}  awake {} contacts {} manifolds {} colours {}  bodies {:016x}  {}",
                v.name,
                quantile(&v.gpu_ms, 0.0),
                g - base_g,
                quantile(&v.wall_ms, 0.0),
                w - base_w,
                v.dispatches,
                c.awake_count,
                c.contact_count,
                c.manifold_count,
                c.color_count,
                v.bodies,
                if v.differs.is_empty() { "same state as base".to_string() } else { format!("differs in bindings {:?}", v.differs) }
            );
        }
        out
    }
}

/// The step-mode switches a variant may flip. Returns the previous value.
fn set_mode(sim: &mut WgpuSim, name: &str, on: bool) -> anyhow::Result<bool> {
    let f = match name {
        "primal_tail" => &mut sim.primal_tail,
        "solve_loop" => &mut sim.solve_loop,
        "awake_body_passes" => &mut sim.awake_body_passes,
        "gate_quiet_rounds" => &mut sim.gate_quiet_rounds,
        "rest_query_lanes" => &mut sim.rest_query_lanes,
        "awake_broadphase" => &mut sim.awake_broadphase,
        _ => anyhow::bail!("unknown mode {name}"),
    };
    Ok(std::mem::replace(f, on))
}

fn matches(list: &[String], it: &Item) -> bool {
    list.iter().any(|s| {
        s.strip_prefix('@')
            .map_or(s == it.kernel, |p| p == it.phase)
    })
}

impl WgpuSim {
    /// Whole-step replays of the next step under `variants` (see the module docs), `rounds`
    /// interleaved rounds after one warm-up round. The sim is left exactly as it was.
    pub fn replay_ab(&mut self, variants: &[AbVariant], rounds: u32) -> anyhow::Result<AbReport> {
        anyhow::ensure!(
            self.device
                .features()
                .contains(wgpu::Features::TIMESTAMP_QUERY),
            "replay A/B needs timestamp queries"
        );
        anyhow::ensure!(
            self.pending_commands.is_empty() && self.impulse_queue.is_empty(),
            "replay A/B runs between steps: host commands are pending"
        );
        anyhow::ensure!(
            !variants.is_empty() && (1..=64).contains(&rounds),
            "variants and 1..=64 rounds"
        );
        self.build_all_bounds_if_dirty();
        let (device, queue) = (self.device.clone(), self.queue.clone());
        let mut timer = Timer::new(&device, &queue);
        let copyable = |b: &wgpu::Buffer| {
            b.usage()
                .contains(wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST)
        };
        let saved: Vec<Option<wgpu::Buffer>> = self
            .bufs
            .iter()
            .map(|b| {
                copyable(b).then(|| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("replay ab saved"),
                        size: b.size(),
                        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                })
            })
            .collect();
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("replay ab save"),
            });
            for (i, b) in saved.iter().enumerate() {
                if let Some(b) = b {
                    enc.copy_buffer_to_buffer(&self.bufs[i], 0, b, 0, b.size());
                }
            }
            queue.submit([enc.finish()]);
            wait_idle(&device, &queue);
        }
        // GPU-appended impulse records (the coupling's emit, already on the GPU) are this
        // step's, as `upload_impulses` would say.
        let impulses_before = self.impulses_this_step;
        self.impulses_this_step = self.gpu_impulses.this_step(0);
        self.refresh_cell();
        self.ensure_rest_tables()?;
        let step = self.steps_done;
        // Each variant's plan, made with its modes.
        let mut plans: Vec<(Vec<rigid_plan::Cmd>, Vec<Item>)> = Vec::new();
        for v in variants {
            let old: Vec<(String, bool)> = v
                .set
                .iter()
                .map(|(n, on)| Ok((n.clone(), set_mode(self, n, *on)?)))
                .collect::<anyhow::Result<_>>()?;
            let cmds =
                rigid_plan::encode_step(&self.step_modes(), &self.step_inputs(), false, true);
            let phase_of = crate::gpu_labels::phase_of(&cmds);
            let mut items = Vec::new();
            for (k, c) in cmds.iter().enumerate() {
                if let rigid_plan::Cmd::Dispatch { kernel, .. }
                | rigid_plan::Cmd::Indirect { kernel, .. } = *c
                {
                    let allowed = if kernel.starts_with("solve_primal_color") {
                        self.wg_allows("solve_primal_color")
                    } else {
                        self.wg_allows(kernel)
                    };
                    let it = Item {
                        cmd: *c,
                        phase: phase_of[k],
                        kernel,
                    };
                    if allowed && !matches(&v.skip, &it) {
                        items.push(it);
                        if matches(&v.twice, &it) {
                            items.push(it);
                        }
                    }
                }
            }
            for (n, on) in old.iter().rev() {
                set_mode(self, n, *on)?;
            }
            plans.push((cmds, items));
        }
        let body_binding = (0..self.bufs.len())
            .find(|&i| std::ptr::eq(&self.bufs[i], self.body_buffer()))
            .unwrap_or(0);
        let mut report = AbReport {
            step,
            rounds,
            variants: variants
                .iter()
                .map(|v| AbTimes {
                    name: v.name.clone(),
                    ..Default::default()
                })
                .collect(),
        };
        let mut base_digests: Vec<(usize, u64, u64)> = Vec::new();
        for round in 0..=rounds {
            for (vi, v) in variants.iter().enumerate() {
                let old: Vec<(String, bool)> = v
                    .set
                    .iter()
                    .map(|(n, on)| Ok((n.clone(), set_mode(self, n, *on)?)))
                    .collect::<anyhow::Result<_>>()?;
                // The state before the step's host writes, then this variant's host words and
                // copies (their own submission, finished before the timed one).
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("replay ab restore"),
                });
                restore_all(&mut enc, self, &saved);
                queue.submit([enc.finish()]);
                self.write_host_uniforms_ex(true);
                self.write_guide_params();
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("replay ab copies"),
                });
                self.encode_plan_copies(&mut enc, &plans[vi].0);
                queue.submit([enc.finish()]);
                wait_idle(&device, &queue);
                timer.room(&device, &queue, 1);
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("replay ab step"),
                });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("replay:ab"),
                        timestamp_writes: Some(timer.writes(0)),
                    });
                    for it in &plans[vi].1 {
                        self.replay_one(&mut pass, it);
                    }
                }
                let t0 = std::time::Instant::now();
                queue.submit([enc.finish()]);
                wait_idle(&device, &queue);
                let wall = t0.elapsed().as_secs_f64() * 1e3;
                let enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("replay ab resolve"),
                });
                let t = timer.finish(&device, &queue, enc, 1);
                for (n, on) in old.iter().rev() {
                    set_mode(self, n, *on)?;
                }
                let r = &mut report.variants[vi];
                if round == 0 {
                    // The warm-up run's end state: the comparison with the base.
                    let d = self.buffer_digests();
                    r.bodies = d.iter().find(|x| x.0 == body_binding).map_or(0, |x| x.2);
                    r.counters = self.read_counters();
                    r.dispatches = plans[vi].1.len() as u32;
                    if vi == 0 {
                        base_digests = d;
                    } else {
                        r.differs = d
                            .iter()
                            .zip(&base_digests)
                            .filter(|(a, b)| a.2 != b.2)
                            .map(|(a, _)| a.0)
                            .collect();
                    }
                    continue;
                }
                r.gpu_ms.push(timer.ms(t[0]));
                r.wall_ms.push(wall);
            }
        }
        // Everything back as it was.
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("replay ab restore"),
        });
        restore_all(&mut enc, self, &saved);
        queue.submit([enc.finish()]);
        wait_idle(&device, &queue);
        self.impulses_this_step = impulses_before;
        Ok(report)
    }
}

/// `RUBBLE_REPLAY_AB_AT` / `RUBBLE_REPLAY_AB` / `RUBBLE_REPLAY_AB_ROUNDS` (module docs): runs
/// [`WgpuSim::replay_ab`] when the next step is one listed, prints its table. With
/// `RUBBLE_REPLAY_AB_KERNELS=1` the per-dispatch replay ([`WgpuSim::kernel_replay`], workgroups
/// and in-sequence times; a first look only: GPU marks misattribute on Metal) runs first.
pub fn env_ab_hook(sim: &mut WgpuSim) {
    let Some(at) = std::env::var("RUBBLE_REPLAY_AB_AT").ok() else {
        return;
    };
    if !at
        .split(',')
        .filter_map(|s| s.trim().parse::<u32>().ok())
        .any(|k| k == sim.steps_done)
    {
        return;
    }
    if std::env::var("RUBBLE_REPLAY_AB_KERNELS").as_deref() == Ok("1") {
        let reps = std::env::var("RUBBLE_KERNEL_REPLAY_REPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5);
        let pending = sim.gpu_impulses.pending();
        let before = sim.impulses_this_step;
        // (kernel_replay refuses pending GPU impulses; they are this step's input here.)
        sim.gpu_impulses.applied();
        sim.impulses_this_step = pending;
        let r = sim.kernel_replay(KernelReplayOptions {
            reps,
            whole_step_only: false,
        });
        if pending {
            sim.gpu_impulses.mark();
        }
        sim.impulses_this_step = before;
        match r {
            Ok(r) => println!("{}", r.table(0)),
            Err(e) => println!("kernel replay at step {}: {e:#}", sim.steps_done),
        }
    }
    let spec = std::env::var("RUBBLE_REPLAY_AB").unwrap_or_else(|_| "base;base2".into());
    let variants: anyhow::Result<Vec<AbVariant>> = spec
        .split(';')
        .filter(|s| !s.trim().is_empty())
        .map(AbVariant::parse)
        .collect();
    let rounds = std::env::var("RUBBLE_REPLAY_AB_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(9);
    match variants.and_then(|v| sim.replay_ab(&v, rounds)) {
        Ok(r) => println!("{}", r.table()),
        Err(e) => println!("replay A/B at step {}: {e:#}", sim.steps_done),
    }
}
