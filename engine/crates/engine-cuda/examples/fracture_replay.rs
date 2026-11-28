//! A saved moment of a fracture world stepped on CUDA (`CudaFractureWorld`; feature
//! `stress`): engine/docs/world-on-cuda.md C6's first verdict.
//!
//! `--fixture FILE`: a portable fracture world (`stress_layout::portable`, written on the
//! Mac by `stress-rubble --example fracture_fixture`): the rigid scene, the fracture's, its
//! log's and the ingest's buffers at the moment, the engine's settings; no scene, asset or
//! wgpu here. `--frames N` frames (default: as many as the saving host traced), each waited
//! for and printed as the saving host's trace prints it (`frame K broken B pieces P
//! split_frames S error E contact_strikes C contact_breaks D alive HASH bodies HASH ms X`):
//! the fracture's counters now, FNV-1a of every bond's alive word and of the bodies, the
//! frame's GPU time from events on the stream. Then the first frame with a break and the
//! totals.
//!
//! `--check`: no device: the file read, every kernel bank resolved from its buffers, the
//! first frame's lists made (a check of the fixture on any machine).
//!
//! `--runs R` (default 2): the replay R times from the file, each in a world of its own,
//! and whether every run printed the same hashes every frame (else the first frame that
//! differs: a race, reported, never hidden).
//!
//!   cargo run --release -p engine-cuda --features stress --example fracture_replay -- --fixture F

use engine_cuda::fracture_world::CudaFractureWorld;
use stress_layout::portable::{fnv1a, world as names, Portable, FNV_START};

fn arg(name: &str) -> Option<String> {
    let a: Vec<String> = std::env::args().collect();
    a.iter()
        .position(|x| x == name)
        .and_then(|i| a.get(i + 1).cloned())
}

/// One frame's line.
#[derive(Clone, Debug, PartialEq)]
struct Line {
    broken: u32,
    pieces: u32,
    alive: u64,
    bodies: u64,
    text: String,
}

fn run(p: &Portable, frames: u32) -> anyhow::Result<Vec<Line>> {
    let mut w = CudaFractureWorld::from_portable(p)?;
    let e = |x: engine_exec::ExecError| anyhow::anyhow!("{x}");
    let mut out = Vec::with_capacity(frames as usize);
    for k in 0..frames {
        w.enable_timing();
        w.step_frame().map_err(e)?;
        let ms = w
            .frame_ms()
            .map_err(e)?
            .first()
            .copied()
            .unwrap_or(f64::NAN);
        let c = w.fracture.counters().map_err(e)?;
        let alive = fnv1a(FNV_START, &w.fracture.alive_words().map_err(e)?);
        let bodies: Vec<u32> = bytemuck::cast_slice(&w.sim.download_bodies()).to_vec();
        let bodies = fnv1a(FNV_START, &bodies);
        let text = format!(
            "frame {k} broken {} pieces {} split_frames {} error {} contact_strikes {} contact_breaks {} alive {alive:016x} bodies {bodies:016x} ms {ms:.3}",
            c.broken, c.pieces, c.split_frames, c.error, c.contact_strikes, c.contact_breaks
        );
        println!("{text}");
        if c.error != 0 {
            anyhow::bail!("frame {k}: fracture error bits 0x{:x}", c.error);
        }
        out.push(Line {
            broken: c.broken,
            pieces: c.pieces,
            alive,
            bodies,
            text,
        });
    }
    let s = w.wait().map_err(e)?;
    println!(
        "status (one frame late): frame {} broken {} contacts {} awake {} ring waits {}",
        s.frame, s.fracture.broken, s.engine.contact_count, s.engine.awake_count, w.ring_waits
    );
    Ok(out)
}

fn main() -> anyhow::Result<()> {
    let file = arg("--fixture").ok_or_else(|| anyhow::anyhow!("--fixture FILE"))?;
    let p =
        Portable::from_bytes(&std::fs::read(&file)?).map_err(|e| anyhow::anyhow!("{file}: {e}"))?;
    let record: names::Record = p.pod(names::RECORD).map_err(|e| anyhow::anyhow!("{e}"))?;
    let frames: u32 = arg("--frames")
        .and_then(|v| v.parse().ok())
        .unwrap_or(record.frames.max(1));
    let runs: u32 = arg("--runs")
        .and_then(|v| v.parse().ok())
        .unwrap_or(2)
        .max(1);
    println!("fixture {file}: {}", p.note);
    if std::env::args().any(|a| a == "--check") {
        let f = engine_cuda::fracture_world::FractureFixture::read(&p)?;
        let (banks, cmds) = f.check()?;
        let l = f.setup.layout;
        println!(
            "check: {} chunks, {} bonds, {} body slots; {} bodies, {} colliders; ingest {:?}; contact sweeps {}, shots {}; {banks} kernel banks resolve; the first frame's lists hold {cmds} commands",
            l.n, l.e, l.b, f.rigid.body_count, f.rigid.collider_count, f.dims, f.record.contact_sweeps, f.setup.params.shot_count
        );
        return Ok(());
    }
    let mut all = Vec::new();
    for r in 0..runs {
        println!("run {r}:");
        let lines = run(&p, frames)?;
        let first = lines.iter().position(|l| l.broken > 0);
        let last = lines.last().cloned();
        println!(
            "run {r}: first break at frame {} ({} bonds), after {frames} frames {} broken, {} pieces; median GPU ms {:.3}",
            first.map_or("none".into(), |f| f.to_string()),
            first.map_or(0, |f| lines[f].broken),
            last.as_ref().map_or(0, |l| l.broken),
            last.as_ref().map_or(0, |l| l.pieces),
            median(&lines)
        );
        all.push(lines);
    }
    let mut same = true;
    for (r, lines) in all.iter().enumerate().skip(1) {
        if let Some(k) = (0..frames as usize)
            .find(|&k| (lines[k].alive, lines[k].bodies) != (all[0][k].alive, all[0][k].bodies))
        {
            println!(
                "run {r} differs from run 0 first at frame {k}:\n  run 0: {}\n  run {r}: {}",
                all[0][k].text, lines[k].text
            );
            same = false;
        }
    }
    if runs > 1 {
        println!(
            "repeat: {}",
            if same {
                "every run bit for bit (bond states and bodies, every frame)"
            } else {
                "RUNS DIFFER"
            }
        );
    }
    anyhow::ensure!(same, "the CUDA runs differ");
    Ok(())
}

fn median(lines: &[Line]) -> f64 {
    let mut ms: Vec<f64> = lines
        .iter()
        .filter_map(|l| l.text.rsplit(' ').next()?.parse().ok())
        .collect();
    ms.sort_by(f64::total_cmp);
    ms.get(ms.len() / 2).copied().unwrap_or(f64::NAN)
}
