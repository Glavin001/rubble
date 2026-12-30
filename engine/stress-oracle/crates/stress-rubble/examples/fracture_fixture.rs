//! A portable fracture world written on this machine's GPU, then the same world stepped on
//! wgpu as the reference trace (engine/docs/world-on-cuda.md C6; engine-cuda's
//! `fracture_replay` steps the file on CUDA).
//!
//! The world is stress_bench's `--solver fracture-gpu` world of a `--set shots` scene
//! (`ThresholdWorld::with_first_shot`: the scene's first impactor launched at the start)
//! under `--profile` (default `threshold`). At that moment, before any frame, the file
//! (`stress_layout::portable`) takes the rigid scene (`WgpuSim::portable_rigid`), the
//! engine's per-frame parameters and planning hints, and the fracture's, its log's and the
//! ingest's buffers: each spec's size and kind from the set-up helpers
//! (`fracture_setup::setup` on the world's tables and room, `fracture_log_setup::setup`,
//! `ingest_setup::setup`), its contents read back from the GPU (the uniforms from the
//! host's records, which it last wrote; the indirect arguments as set up: no frame has
//! written them). Then `--frames N` frames (default 60) on wgpu, each waited for, printed
//! as `fracture_replay` prints them and saved beside the file (`FILE.wgpu.txt`).
//!
//! `--scene`: a `--set shots` scene, `crush_wall` (the crush tests' punch-through wall and
//! ball, chunk crushing on) or `shot_grid` (the scale scene, `--grid NXxNY` walls, default
//! 8x6: 10,560 chunks, a shot into each front wall). Every impactor of the scene is launched
//! at the start; or an `impacts` or `holdouts` scene. `--window`: its hits by the strike window
//! (`--impact-response window`), what each did to its striker printed under its frame.
//! `--crush`: chunk crushing (`FractureOptions::crush`). `--gated`: each
//! frame's merge and fracture behind the quiet gate (`ThresholdWorld::gated`, the World's
//! path; the file's `world.drive`). `--delay N`: the shots N frames further back
//! (`scenes::later`: quiet frames before the strike). `--host-breaks F:FIRST:COUNT[,...]`:
//! before frame F the host breaks bonds FIRST.. (COUNT of them; `break_bonds_sparse`, the
//! frame's `fr_host_breaks`; the file's `world.host_breaks`). A `--set lost_supports` scene
//! (`lost_supports::lost_supports`) runs with the host's events: its scheduled removals,
//! support changes and loads made by `host_events::SceneEvents` before each frame, as
//! stress_bench makes them, recorded in the file's `world.host_calls` (the load path
//! settled under the scene's loads before the moment).
//!
//! Each trace line also holds the chunks crushed in all, this frame's crush events and the
//! FNV-1a of their words, and whether the quiet gate skipped the frame (`quiet`).
//!
//!   cargo run --release -p stress-rubble --features gpu --example fracture_fixture -- \
//!     --scene wall_shot_spall --profile threshold --frames 60 --out out/fracture/wall_shot_spall.ffx
//!
//! The fixtures of engine-cuda's destruction matrix (engine/tools/destruction-matrix) and
//! their commands: engine/docs/measurements/destruction-cuda-profile.md.

use std::time::Instant;
use stress_layout::fracture_setup::{self as setup, BufferSpec, Init, Kind};
use stress_layout::portable::{fnv1a, world as names, Portable, FNV_START};
use stress_layout::{fracture_log_setup as log_setup, ingest_setup};
use stress_rubble::threshold::{ThresholdWorld, CONTACT_PHASE};

fn arg(name: &str) -> Option<String> {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned())
}

/// The specs' contents as the GPU holds them now: every storage buffer read back (its size
/// checked against the helper's; trailing zeros left out); uniforms and indirect arguments
/// keep the given contents.
fn read_back<B: Copy + PartialEq + std::fmt::Debug>(gpu: &stress_gpu::gpu::Gpu, specs: &mut [BufferSpec<B>], owned: &[(B, &wgpu::Buffer)]) {
    for (b, buf) in owned {
        let s = specs.iter_mut().find(|s| s.buf == *b).unwrap_or_else(|| panic!("{b:?}: not in the set-up"));
        assert_eq!(s.size, buf.size(), "{b:?}: the host's buffer is not the set-up's size");
        if s.kind == Kind::Storage {
            // Trailing zeros left out: a spec's contents shorter than its size are zero past them.
            let mut b: Vec<u8> = gpu.read(buf);
            b.truncate(b.iter().rposition(|&x| x != 0).map_or(0, |k| k + 1));
            s.init = if b.is_empty() { Init::Zeroed } else { Init::Bytes(b) };
        }
    }
}

fn main() {
    let name = arg("--scene").unwrap_or_else(|| "wall_shot_spall".into());
    let profile_name = arg("--profile").unwrap_or_else(|| "threshold".into());
    let profile = stress_ref::capability::Profile::parse(&profile_name).unwrap_or_else(|| panic!("--profile {profile_name}: not a profile"));
    let frames: u32 = arg("--frames").and_then(|v| v.parse().ok()).unwrap_or(60);
    let out = arg("--out").unwrap_or_else(|| format!("out/fracture/{name}.{profile_name}.ffx"));
    let flag = |n: &str| std::env::args().any(|a| a == n);
    let seconds = frames as f64 / 60.0;
    let mut crush = flag("--crush");
    let window = flag("--window");
    let scene = match name.as_str() {
        "crush_wall" => {
            crush = true;
            stress_rubble::scenes::crush_wall(profile)
        }
        "shot_grid" => {
            let g = arg("--grid").unwrap_or_else(|| "8x6".into());
            let (nx, ny) = g.split_once('x').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))).unwrap_or_else(|| panic!("--grid {g}: NXxNY"));
            stress_rubble::scenes::shot_grid(nx, ny, 100.0, seconds)
        }
        _ => match stress_rubble::lost_supports::lost_supports().into_iter().find(|(n, _)| *n == name) {
            Some((_, s)) => stress_rubble::bench_sets::prepare(s, &profile_name, &[], &[]).0,
            None => {
                use stress_rubble::scenes::{holdouts, impacts, shots};
                let (_, mut s) = shots(seconds).into_iter().chain(impacts(seconds)).chain(holdouts(seconds)).find(|(n, _)| *n == name).unwrap_or_else(|| panic!("--scene {name}: not a shots, impacts, holdouts or lost_supports scene, crush_wall or shot_grid"));
                if window {
                    // As stress_bench prepares a scene for `--config load_path`.
                    s = stress_rubble::bench_sets::prepare(s, &profile_name, &[], &[]).0;
                }
                s
            }
        },
    };
    let host = !(scene.loads.is_empty() && scene.events.is_empty());
    // A measurement: how far the scene's answer moves when its impactors start this much to the
    // side (m). Two devices' roundings differ by no less.
    let mut scene = scene;
    if let Some(d) = arg("--nudge").and_then(|v| v.parse::<f64>().ok()) {
        scene.impactors.iter_mut().for_each(|i| i.position[0] += d);
    }
    let scene = match arg("--delay").and_then(|v| v.parse::<usize>().ok()) {
        Some(n) if n > 0 => stress_rubble::scenes::later(scene, n),
        _ => scene,
    };
    let drive = names::Drive { gated: flag("--gated") as u32, ..Default::default() };
    let gpu = stress_gpu::gpu::Gpu::new().expect("GPU");
    let options = stress_rubble::threshold::FractureOptions { crush, impact_response: window.then_some(stress_ref::capability::ImpactResponse { pulse: stress_ref::capability::PulseModel::Window, scale_pct: 100 }), ..Default::default() };
    let mut w = ThresholdWorld::with_impactors_host(&gpu, &scene, profile, options, true, host.then(Default::default)).unwrap_or_else(|e| panic!("fracture world: {e}"));
    w.gated = drive.gated != 0;
    // The scene's events: the load path settled under its loads before the moment (in the
    // file's buffers); every call from the first frame on recorded.
    let mut events = host.then(|| stress_rubble::host_events::SceneEvents::new(&w).unwrap_or_else(|e| panic!("scene events: {e}")));
    if let Some(ev) = events.as_mut() {
        let loads = ev_base_loads(ev);
        w.settle_load_path(&gpu, &loads).unwrap_or_else(|e| panic!("settle: {e}"));
    }
    let e = w.fracture.layout.e;
    let host_breaks: Vec<names::HostBreak> = arg("--host-breaks")
        .map(|v| {
            v.split(',')
                .flat_map(|part| {
                    let f: Vec<u32> = part.split(':').map(|x| x.parse().unwrap_or_else(|_| panic!("--host-breaks {part}: F:FIRST:COUNT"))).collect();
                    assert_eq!(f.len(), 3, "--host-breaks {part}: F:FIRST:COUNT");
                    (f[1]..(f[1] + f[2]).min(e)).map(move |bond| names::HostBreak { frame: f[0], bond })
                })
                .collect()
        })
        .unwrap_or_default();

    let mut p = Portable { note: format!("{name} under {profile_name}: the first shot launched, before frame 0 (written on {})", gpu.adapter_info.name), ..Default::default() };
    let (header, blobs) = w.engine.sim.portable_rigid();
    p.put(names::RIGID_HEADER, serde_json::to_vec(&header).expect("the rigid header"));
    for (n, b) in names::RIGID.iter().zip(blobs) {
        p.put(format!("rigid.{n}"), b);
    }
    p.put_pod(names::FRAME_PARAMS, &[w.frame_params()]);
    let hints = w.engine.sim.last_counters();
    p.put_pod(names::RECORD, &[names::Record { frame_dt: w.frame_dt, contact_sweeps: w.contact_fracture(), plan_contacts: hints.contact_count, plan_colors: hints.color_count, frames }]);
    p.put(names::PHASE, CONTACT_PHASE.as_bytes().to_vec());
    p.put_pod(names::DRIVE, &[drive]);
    if !host_breaks.is_empty() {
        p.put_pod(names::HOST_BREAKS, &host_breaks);
    }
    // The fracture: the helper's set-up of the world's tables and room, its contents now.
    let mut s = setup::setup(&w.tables, w.fracture.room()).expect("the fracture's set-up");
    read_back(&gpu, &mut s.buffers, &w.fracture.owned_buffers());
    let records = w.fracture.uniform_bytes();
    s.params = bytemuck::pod_read_unaligned(&records[0].1);
    s.crush = bytemuck::pod_read_unaligned(&records[1].1);
    for (b, bytes) in [(setup::Buffer::Params, &records[0].1), (setup::Buffer::CrushParams, &records[1].1)] {
        let spec = s.buffers.iter_mut().find(|x| x.buf == b).expect("a uniform");
        let mut v = bytes.clone();
        v.resize(spec.size as usize, 0);
        spec.init = Init::Bytes(v);
    }
    p.put_setup(names::FRACTURE, &s);
    let (_, mut log) = log_setup::setup(&w.fracture.layout, w.tables.bond_count(), &w.tables.chunk_body, &w.tables.frames);
    read_back(&gpu, &mut log, &w.fracture.log.owned_buffers());
    p.put_specs(names::LOG, &log, |b| log_setup::Buffer::ALL.iter().position(|&a| a == b).expect("a log buffer"));
    let d = w.ingest.dims();
    let table: Vec<ingest_setup::ColliderInfo> = gpu.read(&w.ingest.collider_info);
    let mut ingest = ingest_setup::setup(d.max_rows, d.max_substeps, d.max_bodies, d.chunk_count, &table);
    read_back(&gpu, &mut ingest, &w.ingest.owned_buffers());
    p.put_specs(names::INGEST, &ingest, |b| ingest_setup::Buffer::ALL.iter().position(|&a| a == b).expect("an ingest buffer"));
    p.put_pod(names::INGEST_DIMS, &[[d.max_rows, d.max_substeps, d.max_bodies, d.chunk_count]]);
    if let Some(b) = w.fracture.blast() {
        // The stress solver (`blast_gpu`): its buffers as the helper makes them, read back.
        use stress_layout::blast_setup as bs;
        let owned: Vec<(bs::Buffer, &wgpu::Buffer)> = b.solver.owned_buffers().into_iter().chain(b.owned_buffers()).collect();
        let g = &b.solver.graph;
        let mut specs = bs::solver(g, b.solver.materials());
        if owned.iter().any(|(x, _)| *x == bs::Buffer::Motion) {
            specs.push(bs::motion(g));
        }
        if let Some(wide) = b.solver.wide_setup() {
            specs.extend(wide.buffers);
        }
        specs.extend(bs::frame(g));
        read_back(&gpu, &mut specs, &owned);
        p.put_specs(names::SOLVER, &specs, |x| bs::Buffer::ALL.iter().position(|&a| a == x).expect("a solver buffer"));
        // The duration the fracture's frame gives the solver (`GpuFracture`'s replay of `Cmd::Solver`).
        let frame_dt = s.params.dt as f64;
        p.put_pod(names::SOLVER_PARAMS, &[b.frame_params(frame_dt, false, false), b.frame_params(frame_dt, true, false)]);
        let o = b.opts();
        p.put_pod(names::SOLVER_RECORD, &[names::SolverRecord { nodes: o.nodes as u32, bonds: o.bonds as u32, native: o.native as u32, iterations: o.iterations, virial: o.virial as u32 }]);
    }
    if let Some(dir) = std::path::Path::new(&out).parent() {
        std::fs::create_dir_all(dir).expect("the fixture's folder");
    }
    std::fs::write(&out, p.to_bytes()).expect("the fixture");
    println!(
        "wrote {out}: {} ({} chunks, {} bonds, {} body slots, {} colliders; gated {}, crush {crush}, {} shots, {} host breaks)",
        p.note, w.fracture.layout.n, w.fracture.layout.e, w.fracture.layout.b, header.collider_count, w.gated, scene.impactors.len(), host_breaks.len()
    );

    // The reference trace: the same lines fracture_replay prints.
    let mut lines = Vec::new();
    let mut strikes = 0;
    let l = w.fracture.layout;
    let body_words = std::mem::size_of::<engine_schema::BodyState>() / 4;
    for k in 0..frames {
        let breaks = names::breaks_before(&host_breaks, k);
        if !breaks.is_empty() {
            w.fracture.break_bonds_sparse(&breaks);
        }
        if let Some(ev) = events.as_mut() {
            ev.before_frame(&gpu, &mut w, k as usize).unwrap_or_else(|e| panic!("scene events: {e}"));
        }
        let t = Instant::now();
        w.step_frame(&gpu).unwrap_or_else(|e| panic!("frame {k}: {e}"));
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let c = w.fracture.counters(&gpu);
        let alive = fnv1a(FNV_START, &gpu.read_range::<u32>(&w.fracture.work, l.w_alive() as usize, l.e as usize));
        let bodies = fnv1a(FNV_START, &gpu.read_range::<u32>(w.engine.sim.body_buffer(), 0, w.engine.sim.body_count() as usize * body_words));
        // This frame's crush events (the words fr_crush_apply wrote; as many as it counted).
        let (at, room) = w.fracture.crush_events_range();
        let count = if w.fracture.crushes() { (c.crush_events as u64).min(room / 96) } else { 0 };
        let events = if count > 0 { fnv1a(FNV_START, &gpu.read_range::<u32>(&w.fracture.crush_rw, at as usize / 4, 24 * count as usize)) } else { FNV_START };
        let (quiet, wrong) = w.fracture.quiet_frame(&gpu, &w.ingest);
        if wrong > 0 {
            println!("frame {k}: the quiet gate skipped the frame with {wrong} words not as the passes would write them");
        }
        let quiet = quiet as u32;
        let line = format!(
            "frame {k} broken {} pieces {} split_frames {} error {} contact_strikes {} contact_breaks {} crushed {} crush_events {count} quiet {quiet} alive {alive:016x} bodies {bodies:016x} events {events:016x} ms {ms:.3}",
            c.broken, c.pieces, c.split_frames, c.error, c.contact_strikes, c.contact_breaks, c.crushed
        );
        println!("{line}");
        lines.push(line);
        if c.contact_strikes != strikes {
            strikes = c.contact_strikes;
            if let Some(hit) = w.fracture.strike_window(&gpu) {
                println!("  hit: {hit}");
            }
        }
    }
    std::fs::write(format!("{out}.wgpu.txt"), lines.join("\n") + "\n").expect("the trace");
    if let Some(ev) = &events {
        // The calls, appended to the file written before the frames (the moment is before
        // the first of them).
        let calls = host_calls(&ev.calls);
        p.put_pod(names::HOST_CALLS, &calls);
        std::fs::write(&out, p.to_bytes()).expect("the fixture");
        println!("{out}: {} host calls ({} records)", ev.calls.len(), calls.len());
    }
}

/// The scene's loads at the start (`SceneEvents` writes them before the first frame).
fn ev_base_loads(ev: &mut stress_rubble::host_events::SceneEvents) -> Vec<stress_gpu::fracture::ChunkLoad> {
    ev.base_loads()
}

/// [`SceneEvents::calls`](stress_rubble::host_events::SceneEvents) as the file's records.
fn host_calls(calls: &[stress_rubble::host_events::HostCall]) -> Vec<names::HostCall> {
    use stress_rubble::host_events::HostCall as C;
    let mut out = Vec::new();
    for c in calls {
        match c {
            C::Remove { frame, chunks } => out.extend(chunks.iter().map(|&k| names::HostCall { frame: *frame as u32, kind: names::HostCall::REMOVE, chunk: k, ..Default::default() })),
            C::Supports { frame, changes } => out.extend(changes.iter().map(|&(k, on)| names::HostCall { frame: *frame as u32, kind: if on { names::HostCall::SUPPORT_ON } else { names::HostCall::SUPPORT_OFF }, chunk: k, ..Default::default() })),
            C::Loads { frame, loads } => {
                out.push(names::HostCall { frame: *frame as u32, kind: names::HostCall::LOADS, ..Default::default() });
                out.extend(loads.iter().map(|l| names::HostCall {
                    frame: *frame as u32,
                    kind: names::HostCall::LOAD,
                    chunk: l.chunk,
                    pad: 0,
                    force: [l.force[0], l.force[1], l.force[2], 0.0],
                    moment: [l.moment[0], l.moment[1], l.moment[2], 0.0],
                }));
            }
        }
    }
    out
}
