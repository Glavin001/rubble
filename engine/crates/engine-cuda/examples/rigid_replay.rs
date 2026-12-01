//! Same-input rigid A/Bs on CUDA (Modal): a scene of `engine-scenes` stepped to a moment,
//! saved on the device, then the next step replayed from that one input with each
//! variant's step modes, in interleaved rounds: whole-step GPU ms and the bodies' hash
//! after each run (equal hashes across variants: the switch changed no result), and with
//! `--kernels` each kernel's ms. Measurement only.
//!
//! ```bash
//! engine/tools/modal/gpu_run.sh --build modal --cpus 1 --mem 4 -- -p engine-cuda \
//!   --example rigid_replay -- --scene "Brick Ring (110k)" --warm 120 \
//!   --variant off: --variant tail:primal_tail=1 --kernels
//! ```
//!
//! Options: `--scene NAME` (repeatable; default the ring), `--sleep on|off` (default off:
//! every body awake), `--warm N` steps before the measured one (default 120), `--reps R`
//! runs a variant a round (default 9), `--rounds K` (default 3), `--variant
//! NAME:field=v,field=v` (repeatable; `NAME:` keeps the host's modes; fields of
//! `StepModes`, see [`set`]), `--kernels` (per-kernel table of the first variant and
//! each other variant's differences).
use engine_cuda::CudaSim;
use engine_exec::rigid_plan::StepModes;
use engine_schema::{BodyState, WorldCapacity};

fn set(m: &mut StepModes, field: &str, v: &str) -> anyhow::Result<()> {
    let b = matches!(v, "1" | "true" | "on");
    let n = || v.parse::<u32>();
    match field {
        "primal_tail" => m.primal_tail = b,
        "copy_reuse" => m.copy_reuse = b,
        "split_np" => m.split_np = b,
        "listed_persist" => m.listed_persist = b,
        "local_repair" => m.local_repair = b,
        "sparse_start" => m.sparse_start = n()?,
        "color_headroom" => m.color_headroom = Some(n()?),
        "awake_body_passes" => m.awake_body_passes = b,
        "colour_degree_first" => m.colour_degree_first = b,
        "colour_from_scratch" => m.colour_from_scratch = b,
        "gate_quiet_rounds" => m.gate_quiet_rounds = b,
        other => anyhow::bail!("unknown StepModes field {other}"),
    }
    Ok(())
}

struct Args {
    scenes: Vec<String>,
    sleep: bool,
    warm: u32,
    reps: u32,
    rounds: u32,
    variants: Vec<(String, Vec<(String, String)>)>,
    kernels: bool,
}

fn parse() -> anyhow::Result<Args> {
    let mut a = Args {
        scenes: Vec::new(),
        sleep: false,
        warm: 120,
        reps: 9,
        rounds: 3,
        variants: Vec::new(),
        kernels: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut v = || {
            it.next()
                .ok_or_else(|| anyhow::anyhow!("{k} needs a value"))
        };
        match k.as_str() {
            "--scene" => a.scenes.push(v()?),
            "--sleep" => a.sleep = v()? == "on",
            "--warm" => a.warm = v()?.parse()?,
            "--reps" => a.reps = v()?.parse()?,
            "--rounds" => a.rounds = v()?.parse()?,
            "--kernels" => a.kernels = true,
            "--variant" => {
                let s = v()?;
                let (name, rest) = s.split_once(':').unwrap_or((s.as_str(), ""));
                let fields = rest
                    .split(',')
                    .filter(|f| !f.is_empty())
                    .map(|f| {
                        let (k, v) = f.split_once('=').unwrap_or((f, "1"));
                        (k.to_string(), v.to_string())
                    })
                    .collect();
                a.variants.push((name.to_string(), fields));
            }
            other => anyhow::bail!("unknown option {other}"),
        }
    }
    if a.scenes.is_empty() {
        a.scenes.push("Brick Ring (110k)".into());
    }
    if a.variants.is_empty() {
        a.variants.push(("off".into(), Vec::new()));
    }
    Ok(a)
}

fn fnv(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn run_scene(name: &str, a: &Args) -> anyhow::Result<()> {
    let (host, info) = engine_scenes::build_host(name)?;
    anyhow::ensure!(host.joints.is_empty(), "{name}: CudaSim has no joints yet");
    let c = info.capacity.clone();
    let mut sim = CudaSim::new(WorldCapacity {
        max_bodies: c.max_bodies.max(host.bodies.len() as u32 + 8),
        ..c
    })?;
    let mut params = host.params;
    params.iterations = info.iterations;
    if !a.sleep {
        params.sleep_time = 1.0e6;
    }
    sim.set_params(params);
    sim.set_materials(&host.materials)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    sim.add_bodies(&host.bodies);
    sim.add_colliders(&host.colliders);
    let t0 = std::time::Instant::now();
    let mut last = Default::default();
    for _ in 0..a.warm {
        last = sim.step().map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    let lc: engine_schema::StepCounters = last;
    println!(
        "{name} on {}: sleep {}, step {} (warm-up {:.1} s): awake {}, contacts {}, manifolds {}, colours {}",
        sim.device_name(),
        a.sleep,
        a.warm,
        t0.elapsed().as_secs_f32(),
        lc.awake_count,
        lc.contact_count,
        lc.manifold_count,
        lc.color_count
    );
    let base = *sim.modes_mut();
    let snap = sim.save_snapshot().map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut kernel_rows: Vec<(String, Vec<(&'static str, f64)>)> = Vec::new();
    // One unrecorded run first: a GPU's first work runs slow.
    sim.step_timed().map_err(|e| anyhow::anyhow!("{e}"))?;
    sim.restore_snapshot(&snap)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut all: Vec<Vec<f64>> = vec![Vec::new(); a.variants.len()];
    let mut hashes: Vec<std::collections::BTreeSet<u64>> =
        vec![Default::default(); a.variants.len()];
    for round in 0..a.rounds {
        for (vi, (vname, fields)) in a.variants.iter().enumerate() {
            let mut m = base;
            for (k, v) in fields {
                set(&mut m, k, v)?;
            }
            *sim.modes_mut() = m;
            let mut ms = Vec::new();
            for _ in 0..a.reps {
                sim.restore_snapshot(&snap)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let (t, _) = sim.step_timed().map_err(|e| anyhow::anyhow!("{e}"))?;
                ms.push(t);
                let b: Vec<BodyState> = sim.download_bodies();
                hashes[vi].insert(fnv(bytemuck::cast_slice(&b)));
            }
            all[vi].extend(&ms);
            let mut s = ms.clone();
            println!(
                "{name} | {vname:>14} round {round}: whole step {:.3} ms median (min {:.3}, max {:.3})",
                median(&mut s),
                s[0],
                s[s.len() - 1]
            );
            if a.kernels && round == 0 {
                sim.restore_snapshot(&snap)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let k = sim.step_kernels().map_err(|e| anyhow::anyhow!("{e}"))?;
                kernel_rows.push((vname.clone(), k));
            }
        }
    }
    for (vi, (vname, _)) in a.variants.iter().enumerate() {
        let mut v = all[vi].clone();
        println!(
            "{name} | {vname:>14} all rounds: median {:.3} ms over {} runs; body hashes {:?}",
            median(&mut v),
            v.len(),
            hashes[vi]
                .iter()
                .map(|h| format!("{h:016x}"))
                .collect::<Vec<_>>()
        );
    }
    let same = hashes.iter().all(|h| h == &hashes[0]) && hashes[0].len() == 1;
    println!("{name}: every variant ended bit for bit the same: {same}");
    for (vname, k) in &kernel_rows {
        let mut by: Vec<(&str, f64, u32)> = Vec::new();
        for &(n, ms) in k {
            match by.iter_mut().find(|r| r.0 == n) {
                Some(r) => {
                    r.1 += ms;
                    r.2 += 1
                }
                None => by.push((n, ms, 1)),
            }
        }
        by.sort_by(|x, y| y.1.total_cmp(&x.1));
        let total: f64 = by.iter().map(|r| r.1).sum();
        println!("{name} | kernels of {vname} (one run, events around each launch, sum {total:.3} ms, {} launches):", k.len());
        for r in by.iter().take(25) {
            println!("  {:<44} {:>8.3} ms {:>4}x", r.0, r.1, r.2);
        }
    }
    *sim.modes_mut() = base;
    sim.free_snapshot(snap);
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let a = parse()?;
    anyhow::ensure!(CudaSim::available(), "no CUDA device or no device code");
    for s in &a.scenes {
        if let Err(e) = run_scene(s, &a) {
            println!("{s}: {e:#}");
        }
    }
    Ok(())
}
