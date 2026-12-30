//! A saved moment of a fracture world stepped on CUDA (`CudaFractureWorld`; feature
//! `stress`): engine/docs/world-on-cuda.md C6's first verdict, and the destruction matrix
//! (engine/tools/destruction-matrix).
//!
//! `--fixture FILE`: a portable fracture world (`stress_layout::portable`, written on the
//! Mac by `stress-rubble --example fracture_fixture`): the rigid scene, the fracture's, its
//! log's and the ingest's buffers at the moment, the engine's settings and how the frames
//! are driven (the quiet gate, the host's breaks); no scene, asset or wgpu here.
//! `--frames N` frames (default: as many as the saving host traced), each waited for and
//! printed as the saving host's trace prints it (`frame K broken B pieces P split_frames S
//! error E contact_strikes C contact_breaks D crushed X crush_events N quiet Q alive HASH
//! bodies HASH events HASH ms T`): the fracture's counters now, whether the quiet gate
//! skipped the frame, FNV-1a of every bond's alive word, of the bodies and of the frame's
//! crush events (from the status ring), the frame's GPU time from events on the stream.
//! Then the first frame with a break and the totals.
//!
//! `--check`: no device: the file read, every kernel bank resolved from its buffers, the
//! first frame's lists made (a check of the fixture on any machine).
//!
//! `--runs R` (default 2): the replay R times from the file, each in a world of its own,
//! and whether every run printed the same hashes every frame (else the first frame that
//! differs: a race, reported, never hidden). `--quiet`: no frame lines. `--machine`: one
//! `result` line (key=value) for the matrix's two-build driver.
//!
//! `--launch-floor`: after the frames, a launch's GPU time when it does no work
//! (`CudaFracture::launch_floor`).
//!
//! `--profile`: one run with each launch timed: the frames with a hit in them, their kernels by
//! time. Each hit of the strike window prints what it did to its striker.
//!
//! `--trace FRAME`: that frame twice, each launch's results compared (`fracture_trace`): the first
//! launch that left something else is the kernel that depends on its threads' order.
//!
//! `--merge-stats`: each frame, what the contact ingest's merge had to do (`merge_stats.rs`).
//!
//! `--matrix DIR [ROW ...]`: every fixture in DIR (or the rows named), one table
//! (`matrix.rs`); `--two-builds` there compares two builds (`BASE_BIN`, `HEAD_BIN`).
//!
//!   cargo run --release -p engine-cuda --features stress --example fracture_replay -- --fixture F

mod matrix;
mod merge_stats;

use engine_cuda::fracture_profile::KernelTime;
use engine_cuda::fracture_world::{CudaFractureWorld, FrameProfile};
use stress_layout::portable::{fnv1a, world as names, Portable, FNV_START};

pub fn arg(name: &str) -> Option<String> {
    let a: Vec<String> = std::env::args().collect();
    a.iter()
        .position(|x| x == name)
        .and_then(|i| a.get(i + 1).cloned())
}

pub fn flag(name: &str) -> bool {
    std::env::args().any(|a| a == name)
}

/// One frame's line.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub broken: u32,
    pub pieces: u32,
    pub crushed: u32,
    pub contact_strikes: u32,
    pub quiet: bool,
    pub alive: u64,
    pub bodies: u64,
    pub events: u64,
    pub ms: f64,
    pub text: String,
}

impl Line {
    /// What two runs (or two builds) must agree on.
    pub fn state(&self) -> (u64, u64, u64) {
        (self.alive, self.bodies, self.events)
    }
}

/// `frames` frames of a world made from `p`; `profile`: each frame's launches timed too.
pub fn run(
    p: &Portable,
    frames: u32,
    print: bool,
    profile: bool,
) -> anyhow::Result<(Vec<Line>, Vec<FrameProfile>)> {
    let mut w = CudaFractureWorld::from_portable(p)?;
    let e = |x: engine_exec::ExecError| anyhow::anyhow!("{x}");
    let mut out = Vec::with_capacity(frames as usize);
    let mut profiles = Vec::new();
    if profile {
        w.enable_profile();
    }
    let mut strikes = 0;
    for k in 0..frames {
        if !profile {
            w.enable_timing();
        }
        w.step_frame().map_err(e)?;
        let ms = if profile {
            profiles.push(w.frame_profile().map_err(e)?);
            f64::NAN
        } else {
            w.frame_ms()
                .map_err(e)?
                .first()
                .copied()
                .unwrap_or(f64::NAN)
        };
        let c = w.fracture.counters().map_err(e)?;
        let alive = fnv1a(FNV_START, &w.fracture.alive_words().map_err(e)?);
        let bodies: Vec<u32> = bytemuck::cast_slice(&w.sim.download_bodies()).to_vec();
        let bodies = fnv1a(FNV_START, &bodies);
        let crush: Vec<(u64, Vec<u32>)> = w.take_crush_events();
        let count = crush.iter().map(|x| x.1.len() / 24).sum::<usize>();
        let events = crush.iter().fold(FNV_START, |h, x| fnv1a(h, &x.1));
        let quiet = w.fracture.quiet_skipped().map_err(e)?;
        if flag("--merge-stats") {
            merge_stats::print(&w, k)?;
        }
        let text = format!(
            "frame {k} broken {} pieces {} split_frames {} error {} contact_strikes {} contact_breaks {} crushed {} crush_events {count} quiet {} alive {alive:016x} bodies {bodies:016x} events {events:016x} ms {ms:.3}",
            c.broken, c.pieces, c.split_frames, c.error, c.contact_strikes, c.contact_breaks, c.crushed, quiet as u32
        );
        if print {
            println!("{text}");
            if c.contact_strikes != strikes {
                strikes = c.contact_strikes;
                if let Some(hit) = w.fracture.strike_window().map_err(e)? {
                    println!("  hit: {hit}");
                }
            }
        }
        if c.error != 0 {
            anyhow::bail!("frame {k}: fracture error bits 0x{:x}", c.error);
        }
        out.push(Line {
            broken: c.broken,
            pieces: c.pieces,
            crushed: c.crushed,
            contact_strikes: c.contact_strikes,
            quiet,
            alive,
            bodies,
            events,
            ms,
            text,
        });
    }
    let s = w.wait().map_err(e)?;
    if flag("--launch-floor") {
        let m = stress_layout::plan::Module::Fracture;
        for n in [200, 2000] {
            let f = w.fracture.launch_floor(m, "fr_loads", n).map_err(e)?;
            println!(
                "launch floor (fracture.fr_loads, {n} launches each, GPU us a launch): empty _gs over {} blocks {:.2}, direct one block {:.2}; in a graph of {n} nodes {:.2} and {:.2}; an event pair alone {:.2}",
                f.gs_blocks, f.indirect_empty_us, f.direct_one_block_us, f.graph_indirect_empty_us, f.graph_direct_one_block_us, f.event_pair_us
            );
        }
    }
    if print {
        println!(
            "status (one frame late): frame {} broken {} contacts {} awake {} ring waits {}",
            s.frame, s.fracture.broken, s.engine.contact_count, s.engine.awake_count, w.ring_waits
        );
    }
    Ok((out, profiles))
}

/// The median GPU ms of frames `from..` (all of them when fewer).
pub fn median_ms(lines: &[Line], from: usize) -> f64 {
    let from = if lines.len() > from { from } else { 0 };
    let mut ms: Vec<f64> = lines[from..]
        .iter()
        .map(|l| l.ms)
        .filter(|x| x.is_finite())
        .collect();
    ms.sort_by(f64::total_cmp);
    ms.get(ms.len() / 2).copied().unwrap_or(f64::NAN)
}

/// FNV-1a over every frame's state hashes: one word for "the same every frame".
pub fn digest(lines: &[Line], which: fn(&Line) -> u64) -> u64 {
    let words: Vec<u32> = lines
        .iter()
        .flat_map(|l| {
            let h = which(l);
            [h as u32, (h >> 32) as u32]
        })
        .collect();
    fnv1a(FNV_START, &words)
}

/// The profiled frames `from..` summed by group and kernel, divided by their count (a
/// frame's average), most time first; and the rigid step's phases the same way, and the
/// launches a frame (rigid, fracture).
pub fn profile_summary(
    p: &[FrameProfile],
    from: usize,
) -> (Vec<KernelTime>, Vec<(&'static str, f64)>, f64, f64) {
    let from = if p.len() > from { from } else { 0 };
    let n = (p.len() - from).max(1) as f64;
    let mut kernels: Vec<KernelTime> = Vec::new();
    let mut rigid: Vec<(&'static str, f64)> = Vec::new();
    let (mut rl, mut fl) = (0u64, 0u64);
    for f in &p[from..] {
        for k in &f.kernels {
            match kernels
                .iter_mut()
                .find(|x| x.group == k.group && x.kernel == k.kernel)
            {
                Some(x) => {
                    x.launches += k.launches;
                    x.ms += k.ms;
                }
                None => kernels.push(k.clone()),
            }
        }
        for &(name, ms) in &f.rigid {
            match rigid.iter_mut().find(|r| r.0 == name) {
                Some(r) => r.1 += ms,
                None => rigid.push((name, ms)),
            }
        }
        rl += f.rigid_launches;
        fl += f.fracture_launches;
    }
    for k in &mut kernels {
        k.ms /= n;
    }
    for r in &mut rigid {
        r.1 /= n;
    }
    kernels.sort_by(|a, b| b.ms.total_cmp(&a.ms));
    (kernels, rigid, rl as f64 / n, fl as f64 / n)
}

pub fn read(file: &str) -> anyhow::Result<Portable> {
    Portable::from_bytes(&std::fs::read(file)?).map_err(|e| anyhow::anyhow!("{file}: {e}"))
}

pub fn frames_of(p: &Portable) -> anyhow::Result<u32> {
    let record: names::Record = p.pod(names::RECORD).map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(arg("--frames")
        .and_then(|v| v.parse().ok())
        .unwrap_or(record.frames.max(1)))
}

/// Frame `frame` in two worlds, launch by launch: where they part, and the strike window's
/// records that differ there.
fn trace(p: &Portable, frame: u32) -> anyhow::Result<()> {
    let one = || -> anyhow::Result<engine_cuda::fracture_trace::Trace> {
        let mut w = CudaFractureWorld::from_portable(p)?;
        for k in 0..=frame {
            if k == frame {
                w.fracture.trace(arg("--launches").and_then(|v| v.parse().ok()).unwrap_or(80));
            }
            w.step_frame().map_err(|e| anyhow::anyhow!("frame {k}: {e}"))?;
        }
        Ok(w.fracture.take_trace().unwrap_or_default())
    };
    let (a, b) = (one()?, one()?);
    let mut parted = 0;
    for (k, (x, y)) in a.lines.iter().zip(&b.lines).enumerate() {
        if x == y {
            println!("{k:3} {x}");
        } else {
            println!("{k:3} {x}\n  * {y}");
            parted += 1;
            if parted == 6 {
                break;
            }
        }
    }
    println!("the window's records at its gate: {} and {}", a.sides.len(), b.sides.len());
    // The first piece whose sides differ, whole: each side's other chunk and kind.
    if let Some((x, _)) = a.sides.iter().zip(&b.sides).find(|(x, y)| x != y) {
        let head: Vec<&str> = x.split(' ').take(2).collect();
        for t in [&a, &b] {
            let list: Vec<String> = t.sides.iter().filter(|l| l.split(' ').take(2).eq(head.iter().copied()) && l.contains(" side ")).map(|l| l.split(' ').collect::<Vec<_>>()).map(|w| format!("{}{}", w[5], match &w[9][..1] { "0" | "8" => "j", "4" | "c" => "J", "2" | "a" => "t", _ => "n" })).collect();
            println!("  {}: {}", head.join(" "), list.join(" "));
        }
    }
    for (x, y) in a.sides.iter().zip(&b.sides).filter(|(x, y)| x != y).take(6) {
        println!("  {x}\n  {y}\n");
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    if let Some(dir) = arg("--matrix") {
        return matrix::main(&dir);
    }
    // `FRACTURE_FIXTURE`: the file from the environment (gpu_run's `--variant`s, one a row).
    let file = arg("--fixture")
        .or_else(|| std::env::var("FRACTURE_FIXTURE").ok())
        .ok_or_else(|| anyhow::anyhow!("--fixture FILE | --matrix DIR"))?;
    let p = read(&file)?;
    let frames = frames_of(&p)?;
    let runs: u32 = arg("--runs")
        .and_then(|v| v.parse().ok())
        .unwrap_or(2)
        .max(1);
    let machine = flag("--machine");
    let print = !flag("--quiet") && !machine;
    if !machine {
        println!("fixture {file}: {}", p.note);
    }
    if flag("--check") {
        let f = engine_cuda::fracture_world::FractureFixture::read(&p)?;
        let (banks, cmds) = f.check()?;
        let l = f.setup.layout;
        println!(
            "check: {} chunks, {} bonds, {} body slots; {} bodies, {} colliders; ingest {:?}; contact sweeps {}, shots {}; gated {}, {} host breaks; {banks} kernel banks resolve; the first frame's lists hold {cmds} commands",
            l.n, l.e, l.b, f.rigid.body_count, f.rigid.collider_count, f.dims, f.record.contact_sweeps, f.setup.params.shot_count, f.drive.gated, f.host_breaks.len()
        );
        return Ok(());
    }
    if let Some(frame) = arg("--trace").and_then(|v| v.parse::<u32>().ok()) {
        return trace(&p, frame);
    }
    if flag("--profile") {
        let (lines, profiles) = run(&p, frames, false, true)?;
        for (k, (l, f)) in lines.iter().zip(&profiles).enumerate() {
            let before = if k == 0 { 0 } else { lines[k - 1].contact_strikes };
            let mut kernels: Vec<&KernelTime> = f.kernels.iter().collect();
            kernels.sort_by(|a, b| b.ms.total_cmp(&a.ms));
            let total: f64 = kernels.iter().map(|x| x.ms).sum();
            let top: Vec<String> = kernels.iter().take(6).map(|x| format!("{} {:.2} ({})", x.kernel, x.ms, x.launches)).collect();
            println!("frame {k}: {} strikes; fracture {total:.2} ms in {} launches: {}", l.contact_strikes - before, f.fracture_launches, top.join(", "));
        }
        return Ok(());
    }
    let mut all = Vec::new();
    for r in 0..runs {
        if print {
            println!("run {r}:");
        }
        let (lines, _) = run(&p, frames, print, false)?;
        let first = lines.iter().position(|l| l.broken > 0);
        let last = lines.last().cloned();
        if !machine {
            println!(
                "run {r}: first break at frame {} ({} bonds), after {frames} frames {} broken, {} pieces; median GPU ms {:.3}",
                first.map_or("none".into(), |f| f.to_string()),
                first.map_or(0, |f| lines[f].broken),
                last.as_ref().map_or(0, |l| l.broken),
                last.as_ref().map_or(0, |l| l.pieces),
                median_ms(&lines, 0)
            );
        }
        all.push(lines);
    }
    let mut same = true;
    for (r, lines) in all.iter().enumerate().skip(1) {
        if let Some(k) = (0..frames as usize).find(|&k| lines[k].state() != all[0][k].state()) {
            println!(
                "run {r} differs from run 0 first at frame {k}:\n  run 0: {}\n  run {r}: {}",
                all[0][k].text, lines[k].text
            );
            same = false;
        }
    }
    if machine {
        let l = all.last().expect("a run");
        println!(
            "result repeat={} alive={:016x} bodies={:016x} events={:016x} ms={:.4}",
            same as u32,
            digest(l, |x| x.alive),
            digest(l, |x| x.bodies),
            digest(l, |x| x.events),
            median_ms(l, 10)
        );
    } else if runs > 1 {
        println!(
            "repeat: {}",
            if same {
                "every run bit for bit (bond states, bodies and crush events, every frame)"
            } else {
                "RUNS DIFFER"
            }
        );
    }
    anyhow::ensure!(same, "the CUDA runs differ");
    Ok(())
}
