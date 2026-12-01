//! Rigid scenes with many bodies awake, for bounding and A/B-ing the awake step's cost
//! (`docs/measurements/rigid-awake-cost.md`). Measurement only: nothing here changes a
//! result. One scene per run, a `World` like `rigid_gate`'s, `ENGINE_*` switches applied.
//!
//! ```bash
//! PROBE_SCENE="Brick Ring (110k)" PROBE_SLEEP=off PROBE_AT=120 PROBE_GRAPH=1 \
//!   PROBE_AB=off,colour_ldf engine/scripts/gpu-lock.sh --limit 300 -- \
//!   target/release/examples/rigid_awake_probe
//! ```
//!
//! - `PROBE_SCENE` (an `engine_scenes` name), `PROBE_SLEEP=on|off` (default off: every
//!   body awake), `PROBE_AT` (the step measured, default 120).
//! - `PROBE_GRAPH=1`: at that step, the contact graph the colouring saw (the CSR of the
//!   last step) and its colours, then the colour counts other orders would give on the
//!   same graph (CPU), with a cost model of the primal solve.
//! - `PROBE_AB=spec,spec,..`: whole-step kernel replays of the next step from this one
//!   state with each spec's switches (`off` = the defaults; see [`apply`]), three rounds
//!   of `PROBE_REPS` (9) runs.
//! - `RUBBLE_KERNEL_REPLAY_AT=N` as everywhere: the per-kernel table.
use rubble::*;

fn env_u32(k: &str, d: u32) -> u32 {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn world(name: &str, sleep: bool) -> anyhow::Result<World> {
    let (host, info) = engine_scenes::build_host(name)?;
    let snap = host.snapshot();
    let c = info.capacity.clone();
    let def = WorldDef {
        capacity: WorldCapacity {
            max_bodies: c.max_bodies.max(snap.bodies.len() as u32 + 8),
            max_colliders: c.max_colliders + 8,
            ..c
        },
        enable_sleep: sleep,
        env_overrides: true,
        gpu_timing: GpuTiming::Step,
        ..WorldDef::default()
    };
    let mut w = World::new(GpuContext::Default, &def)?;
    w.import_snapshot(&snap)?;
    let mut solver = w.solver();
    solver.sleep_time = if sleep { 0.5 } else { 1.0e6 };
    w.set_solver(solver);
    Ok(w)
}

/// One A/B side: `off` keeps the world's switches; any other name sets its switch on.
fn apply(sim: &mut engine_webgpu::WgpuSim, spec: &str, base: &engine_webgpu::EngineFeatures) {
    sim.set_primal_tail(base.primal_tail);
    sim.set_colour_degree_first(base.colour_degree_first);
    sim.set_colour_from_scratch(base.colour_from_scratch);
    sim.set_gate_quiet_rounds(base.gate_quiet_rounds);
    for part in spec.split('+') {
        match part {
            "off" | "" => {}
            "tail" => sim.set_primal_tail(true),
            "degree" => sim.set_colour_degree_first(true),
            "scratch" => sim.set_colour_from_scratch(true),
            "quiet" => sim.set_gate_quiet_rounds(true),
            other => eprintln!("unknown A/B switch {other}; ignored"),
        }
    }
}

fn main() -> anyhow::Result<()> {
    let name = std::env::var("PROBE_SCENE").unwrap_or_else(|_| "Brick Ring (110k)".into());
    let sleep = std::env::var("PROBE_SLEEP").as_deref() == Ok("on");
    let at = env_u32("PROBE_AT", 120);
    let reps = env_u32("PROBE_REPS", 9);
    let mut w = world(&name, sleep)?;
    let base = engine_webgpu::EngineFeatures::from_env();
    println!("{name}: sleep {sleep}, measuring at step {at}");
    let mut last = engine_schema::StepCounters::default();
    let mut ms = Vec::new();
    for k in 1..=at {
        engine_webgpu::replay::env_hook(w.sim_mut());
        if k == at {
            println!(
                "step {k}: awake {}, contacts {}, manifolds {}, colours {}",
                last.awake_count, last.contact_count, last.manifold_count, last.color_count
            );
            if std::env::var("PROBE_GRAPH").as_deref() == Ok("1") {
                graph::study(w.sim());
            }
            if let Ok(list) = std::env::var("PROBE_AB") {
                let specs: Vec<&str> = list.split(',').collect();
                for round in 0..3 {
                    for spec in &specs {
                        apply(w.sim_mut(), spec, &base);
                        let r = w.sim_mut().kernel_replay(
                            engine_webgpu::replay::KernelReplayOptions {
                                reps,
                                whole_step_only: true,
                            },
                        )?;
                        let mut v = r.whole_step_ms.clone();
                        v.sort_by(f64::total_cmp);
                        println!(
                            "ab {spec:>16} round {round}: whole step {:.3} ms median (min {:.3}, max {:.3})",
                            v[v.len() / 2],
                            v[0],
                            v[v.len() - 1]
                        );
                    }
                }
                apply(w.sim_mut(), "off", &base);
            }
        }
        w.step()?;
        for f in w.poll_blocking()? {
            if let Some(c) = f.counters {
                last = c;
            }
            if let (Some(t), true) = (&f.gpu_time, k > at.saturating_sub(30)) {
                ms.push(t.total_ms);
            }
        }
    }
    // `RUBBLE_KERNEL_REPLAY_AT=PROBE_AT`: the replay runs between steps, so once more here.
    engine_webgpu::replay::env_hook(w.sim_mut());
    if !ms.is_empty() {
        ms.sort_by(f64::total_cmp);
        println!(
            "lockstep GPU ms over the last {} steps: median {:.3}, max {:.3}",
            ms.len(),
            ms[ms.len() / 2],
            ms[ms.len() - 1]
        );
    }
    Ok(())
}

mod graph {
    //! The colouring's graph and what other vertex orders would give on it (CPU).
    use engine_schema::{BodyFlags, BodyState};
    const BODY_DYNAMIC: u32 = BodyFlags::Dynamic as u32;
    const BODY_SLEEPING: u32 = BodyFlags::Sleeping as u32;
    use engine_webgpu::WgpuSim;

    /// The GPU's `jpPriority` (`world_step_csr.slang`).
    pub fn jp_priority(body: u32) -> u32 {
        let mut x = body.wrapping_add(0x9e37_79b9);
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^= x >> 16;
        x
    }

    pub struct Graph {
        /// Vertices: awake dynamic bodies with an edge (body ids).
        pub nodes: Vec<u32>,
        /// Adjacency among `nodes` (indices into `nodes`), dynamic-dynamic edges only.
        pub adj: Vec<Vec<u32>>,
        /// CSR degree including static partners (what the GPU's CINDEX holds).
        pub csr_degree: Vec<u32>,
    }

    pub fn read(sim: &WgpuSim) -> (Graph, Vec<u32>) {
        let bodies: Vec<BodyState> = sim.download_bodies();
        let n = bodies.len();
        let cap = sim.capacity();
        let base = engine_exec::rigid_plan::constraint_id_words(&cap) as u64;
        let index = sim.read_words(14, base, n + 1);
        let edges = index[n] as usize;
        let partner = sim.read_words(10, 0, edges);
        let colour = sim.read_words(12, 0, n);
        let dynamic = |b: u32| {
            bodies[b as usize].flags & BODY_DYNAMIC != 0 && bodies[b as usize].inv_mass > 0.0
        };
        let awake = |b: u32| bodies[b as usize].flags & BODY_SLEEPING == 0;
        let mut id = vec![u32::MAX; n];
        let mut nodes = Vec::new();
        for b in 0..n as u32 {
            if dynamic(b) && awake(b) && index[b as usize + 1] > index[b as usize] {
                id[b as usize] = nodes.len() as u32;
                nodes.push(b);
            }
        }
        let mut adj = vec![Vec::new(); nodes.len()];
        let mut csr_degree = vec![0; nodes.len()];
        for (v, &b) in nodes.iter().enumerate() {
            let (lo, hi) = (index[b as usize] as usize, index[b as usize + 1] as usize);
            csr_degree[v] = (hi - lo) as u32;
            for &o in &partner[lo..hi] {
                if (o as usize) < n && id[o as usize] != u32::MAX && o != b {
                    adj[v].push(id[o as usize]);
                }
            }
            adj[v].sort_unstable();
            adj[v].dedup();
        }
        let gpu: Vec<u32> = nodes.iter().map(|&b| colour[b as usize]).collect();
        (
            Graph {
                nodes,
                adj,
                csr_degree,
            },
            gpu,
        )
    }

    /// Greedy smallest-free colouring in `order` (= Jones-Plassmann with priorities that
    /// order the vertices: a vertex colours once every higher-priority neighbour has).
    pub fn greedy(g: &Graph, order: &[u32]) -> Vec<u32> {
        let mut c = vec![u32::MAX; g.nodes.len()];
        for &v in order {
            let mut used = 0u64;
            for &o in &g.adj[v as usize] {
                let oc = c[o as usize];
                if oc < 64 {
                    used |= 1 << oc;
                }
            }
            c[v as usize] = (!used).trailing_zeros();
        }
        c
    }

    /// Smallest-last order (repeatedly remove a minimum-degree vertex; colour in reverse).
    pub fn smallest_last(g: &Graph) -> Vec<u32> {
        let n = g.nodes.len();
        let mut deg: Vec<usize> = g.adj.iter().map(|a| a.len()).collect();
        let maxd = deg.iter().copied().max().unwrap_or(0);
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); maxd + 1];
        for v in 0..n {
            buckets[deg[v]].push(v as u32);
        }
        let mut removed = vec![false; n];
        let mut out = Vec::with_capacity(n);
        let mut d = 0;
        while out.len() < n {
            d = d.min(maxd);
            while buckets[d].is_empty() {
                d += 1;
            }
            let v = buckets[d].pop().unwrap() as usize;
            if removed[v] || deg[v] != d {
                continue;
            }
            removed[v] = true;
            out.push(v as u32);
            for &o in &g.adj[v] {
                let o = o as usize;
                if !removed[o] {
                    deg[o] -= 1;
                    buckets[deg[o]].push(o as u32);
                }
            }
            d = d.saturating_sub(1);
        }
        out.reverse();
        out
    }

    /// DSatur (sequential; a strong reference for what a colouring can reach).
    pub fn dsatur(g: &Graph) -> Vec<u32> {
        use std::collections::BTreeSet;
        let n = g.nodes.len();
        let mut c = vec![u32::MAX; n];
        let mut sat = vec![0u64; n];
        let deg: Vec<u32> = g.adj.iter().map(|a| a.len() as u32).collect();
        // (saturation, degree, !id) max first.
        let mut q: BTreeSet<(u32, u32, u32)> = (0..n as u32)
            .map(|v| (0, deg[v as usize], u32::MAX - v))
            .collect();
        while let Some(&top) = q.iter().next_back() {
            q.remove(&top);
            let v = (u32::MAX - top.2) as usize;
            let col = (!sat[v]).trailing_zeros();
            c[v] = col;
            for &o in &g.adj[v] {
                let o = o as usize;
                if c[o] == u32::MAX && col < 64 && sat[o] & (1 << col) == 0 {
                    q.remove(&(sat[o].count_ones(), deg[o], u32::MAX - o as u32));
                    sat[o] |= 1 << col;
                    q.insert((sat[o].count_ones(), deg[o], u32::MAX - o as u32));
                }
            }
        }
        c
    }

    pub fn sizes(c: &[u32]) -> Vec<u32> {
        let k = c
            .iter()
            .filter(|&&x| x < 64)
            .map(|&x| x + 1)
            .max()
            .unwrap_or(0) as usize;
        let mut s = vec![0; k];
        for &x in c {
            if x < 64 {
                s[x as usize] += 1;
            }
        }
        s
    }

    /// The primal's cost a step: `iterations` × Σ over colours of the larger of one body's
    /// latency (`lat_us`) and its bodies' throughput (`ns_body` each).
    pub fn model(s: &[u32], iterations: f64, lat_us: f64, ns_body: f64) -> f64 {
        iterations
            * s.iter()
                .map(|&n| (lat_us * 1e-3).max(n as f64 * ns_body * 1e-6))
                .sum::<f64>()
    }

    pub fn study(sim: &WgpuSim) {
        let t = std::time::Instant::now();
        let (g, gpu) = read(sim);
        let edges: usize = g.adj.iter().map(|a| a.len()).sum::<usize>() / 2;
        let maxd = g.adj.iter().map(|a| a.len()).max().unwrap_or(0);
        println!(
            "graph: {} vertices, {edges} dynamic edges, max degree {maxd} (read in {:.1} s)",
            g.nodes.len(),
            t.elapsed().as_secs_f32()
        );
        // Every GPU colour must be proper on this graph (validation of the read).
        let bad = (0..g.nodes.len())
            .filter(|&v| g.adj[v].iter().any(|&o| gpu[o as usize] == gpu[v]))
            .count();
        let n = g.nodes.len() as u32;
        let by = |key: &dyn Fn(u32) -> (u32, u32)| {
            let mut o: Vec<u32> = (0..n).collect();
            o.sort_by_key(|&v| std::cmp::Reverse(key(v)));
            o
        };
        let hash = |v: u32| jp_priority(g.nodes[v as usize]);
        let dyn_deg = |v: u32| g.adj[v as usize].len() as u32;
        let rows: Vec<(&str, Vec<u32>)> = vec![
            ("gpu (incremental JP, as run)", gpu.clone()),
            (
                "JP hash priority, from scratch",
                greedy(&g, &by(&|v| (hash(v), v))),
            ),
            (
                "JP largest dynamic degree first",
                greedy(&g, &by(&|v| (dyn_deg(v), hash(v)))),
            ),
            (
                "JP largest CSR degree first",
                greedy(&g, &by(&|v| (g.csr_degree[v as usize], hash(v)))),
            ),
            ("greedy smallest-last", greedy(&g, &smallest_last(&g))),
            ("DSatur", dsatur(&g)),
        ];
        // Chrome: 31 us a latency-bound colour, 0.142 ms per 1000 workgroups of 16 bodies;
        // native wgpu (naga) 41 us, 0.19 ms (rigid-backend-gap.md).
        for (label, c) in &rows {
            let s = sizes(c);
            println!(
                "colours {:>2} {label}: {:?}; primal model Chrome {:.2} ms, native {:.2} ms",
                s.len(),
                s,
                model(&s, 4.0, 31.0, 0.142e3 / 16.0),
                model(&s, 4.0, 41.0, 0.19e3 / 16.0),
            );
        }
        println!("gpu colouring conflicts on the read graph: {bad}");
    }
}
