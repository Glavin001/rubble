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
//!   cargo run --release -p stress-rubble --features gpu --example fracture_fixture -- \
//!     --scene wall_shot_spall --profile threshold --frames 60 --out out/fracture/wall_shot_spall.ffx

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
    let scene = stress_rubble::scenes::shots(frames as f64 / 60.0).into_iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("--scene {name}: not a shots scene")).1;
    let gpu = stress_gpu::gpu::Gpu::new().expect("GPU");
    let mut w = ThresholdWorld::with_first_shot(&gpu, &scene, profile).unwrap_or_else(|e| panic!("fracture world: {e}"));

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
    let (_, mut log) = log_setup::setup(&w.fracture.layout, &w.tables.chunk_body, &w.tables.frames);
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
    println!("wrote {out}: {} ({} chunks, {} bonds, {} body slots, {} colliders)", p.note, w.fracture.layout.n, w.fracture.layout.e, w.fracture.layout.b, header.collider_count);

    // The reference trace: the same lines fracture_replay prints.
    let mut lines = Vec::new();
    let l = w.fracture.layout;
    let body_words = std::mem::size_of::<engine_schema::BodyState>() / 4;
    for k in 0..frames {
        let t = Instant::now();
        w.step_frame(&gpu).unwrap_or_else(|e| panic!("frame {k}: {e}"));
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let c = w.fracture.counters(&gpu);
        let alive = fnv1a(FNV_START, &gpu.read_range::<u32>(&w.fracture.work, l.w_alive() as usize, l.e as usize));
        let bodies = fnv1a(FNV_START, &gpu.read_range::<u32>(w.engine.sim.body_buffer(), 0, w.engine.sim.body_count() as usize * body_words));
        let line = format!(
            "frame {k} broken {} pieces {} split_frames {} error {} contact_strikes {} contact_breaks {} alive {alive:016x} bodies {bodies:016x} ms {ms:.3}",
            c.broken, c.pieces, c.split_frames, c.error, c.contact_strikes, c.contact_breaks
        );
        println!("{line}");
        lines.push(line);
    }
    std::fs::write(format!("{out}.wgpu.txt"), lines.join("\n") + "\n").expect("the trace");
}
