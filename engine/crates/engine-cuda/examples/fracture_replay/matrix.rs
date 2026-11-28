//! The destruction matrix on CUDA (`--matrix DIR [ROW ...]`): every portable fracture
//! world in DIR (`ROW.ffx`, written by engine/tools/destruction-matrix/make.sh; or the rows
//! named), each replayed in one process and reported on one line, then each row's GPU time
//! by kernel. A row: its scene, profile and how its frames are driven; the first frame with
//! a break and its bonds; the totals after the last frame (bonds broken, pieces, chunks
//! crushed, the quiet gate's skipped frames); whether two runs are bit for bit (bond states,
//! bodies and crush events, every frame); how many frames' bond states equal the Mac's
//! wgpu trace beside the file (`ROW.ffx.wgpu.txt`); the median GPU ms a frame (frames 10
//! and on of the second run, events on the stream); the launches a frame. A third run
//! times every launch (`CudaFractureWorld::enable_profile`), frames 10 and on averaged.
//! `--lines`: each row's frame lines (the second run's) too.
//!
//! `--two-builds`: the same rows replayed by two builds in turn (`BASE_BIN`, and `HEAD_BIN`
//! or this binary; `--noise`: this binary against itself), each `--fixture F --runs 2
//! --machine`: per row whether the builds' bond states, bodies and crush events are equal
//! every frame (digests over every frame's hashes), each build's repeat, and the head's ms
//! against the base's. PASS only if every row is bit for bit and none is slower than the
//! base past the noise threshold (`THRESHOLD` % and `NOISE_MS` ms, both; defaults in
//! engine/docs/measurements/destruction-cuda-profile.md). Each build runs `PROCS`
//! (default 3) processes a row in alternating order (as the vehicle matrix's
//! `--two-builds`); a build's ms is their median; the table shows each build's spread
//! (fastest to slowest process), and a row is slower only past that spread too.

use crate::{arg, flag, frames_of, median_ms, profile_summary, read, run};
use std::path::{Path, PathBuf};

/// The rows: DIR's fixtures (not dot files), sorted, or those named after `--matrix DIR`.
fn rows(dir: &str) -> anyhow::Result<Vec<(String, PathBuf)>> {
    let named: Vec<String> = {
        let a: Vec<String> = std::env::args().collect();
        let at = a.iter().position(|x| x == "--matrix").expect("--matrix") + 2;
        a[at.min(a.len())..]
            .iter()
            .take_while(|x| !x.starts_with("--"))
            .cloned()
            .collect()
    };
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir)? {
        let path = e?.path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        if name.starts_with('.') || !name.ends_with(".ffx") {
            continue;
        }
        let row = name.trim_end_matches(".ffx").to_string();
        if named.is_empty() || named.contains(&row) {
            out.push((row, path));
        }
    }
    out.sort();
    for n in &named {
        anyhow::ensure!(out.iter().any(|r| &r.0 == n), "no row {n} in {dir}");
    }
    Ok(out)
}

/// The wgpu trace's bond-state hash and broken count, frame by frame.
fn wgpu_trace(path: &Path) -> Option<Vec<(u64, u32)>> {
    let text = std::fs::read_to_string(format!("{}.wgpu.txt", path.display())).ok()?;
    fn field<'a>(w: &[&'a str], k: &str) -> Option<&'a str> {
        w.iter()
            .position(|x| *x == k)
            .and_then(|i| w.get(i + 1).copied())
    }
    Some(
        text.lines()
            .filter(|l| l.starts_with("frame "))
            .filter_map(|l| {
                let w: Vec<&str> = l.split_whitespace().collect();
                Some((
                    u64::from_str_radix(field(&w, "alive")?, 16).ok()?,
                    field(&w, "broken")?.parse().ok()?,
                ))
            })
            .collect(),
    )
}

pub fn main(dir: &str) -> anyhow::Result<()> {
    if flag("--two-builds") || flag("--noise") {
        return two_builds(dir);
    }
    let rows = rows(dir)?;
    let top: usize = arg("--top").and_then(|v| v.parse().ok()).unwrap_or(8);
    println!("destruction matrix: {} rows from {dir}; GPU time from events on the stream (frames 10+ of the second run)", rows.len());
    println!(
        "{:<28} {:>6} {:>7} {:>7} {:>6} {:>7} {:>5} {:>6} {:>8} {:>9} {:>8} {:>12}",
        "row",
        "frames",
        "1st brk",
        "bonds",
        "broken",
        "pieces",
        "crush",
        "quiet",
        "repeat",
        "vs wgpu",
        "ms",
        "launches r+f"
    );
    let mut failed = Vec::new();
    let mut details = Vec::new();
    for (row, path) in &rows {
        let p = read(&path.display().to_string())?;
        let frames = frames_of(&p)?;
        let res = (|| -> anyhow::Result<_> {
            let (a, _) = run(&p, frames, false, false)?;
            let (b, _) = run(&p, frames, false, false)?;
            let (_, prof) = run(&p, frames, false, true)?;
            Ok((a, b, prof))
        })();
        let (a, b, prof) = match res {
            Ok(x) => x,
            Err(e) => {
                println!("{row:<28} FAILED: {e}");
                failed.push(row.clone());
                continue;
            }
        };
        if flag("--lines") {
            for l in &b {
                println!("  {row} {}", l.text);
            }
        }
        let repeat = (0..a.len()).find(|&k| a[k].state() != b[k].state());
        let first = b.iter().position(|l| l.broken > 0);
        let last = b.last().expect("frames");
        let wgpu = wgpu_trace(path).map(|t| {
            let n = t.len().min(b.len());
            let equal = (0..n).filter(|&k| t[k].0 == b[k].alive).count();
            let first_diff = (0..n).find(|&k| t[k].0 != b[k].alive);
            (equal, n, first_diff)
        });
        let (kernels, rigid, rl, fl) = profile_summary(&prof, 10);
        println!(
            "{:<28} {:>6} {:>7} {:>7} {:>6} {:>7} {:>5} {:>6} {:>8} {:>9} {:>8.3} {:>12}",
            row,
            frames,
            first.map_or("none".into(), |f| f.to_string()),
            first.map_or(0, |f| b[f].broken),
            last.broken,
            last.pieces,
            last.crushed,
            b.iter().filter(|l| l.quiet).count(),
            repeat.map_or("yes".into(), |k| format!("NO@{k}")),
            wgpu.map_or("-".into(), |(e, n, _)| format!("{e}/{n}")),
            median_ms(&b, 10),
            format!("{rl:.0}+{fl:.0}"),
        );
        if repeat.is_some() {
            failed.push(row.clone());
        }
        let mut d = vec![format!(
            "  {row}: frames 10+ averaged; the fracture's launches by group and kernel (launches a frame, ms a frame), then the rigid step's phases (ms a frame){}",
            wgpu.and_then(|w| w.2).map_or(String::new(), |k| format!("; bond states first differ from wgpu at frame {k}"))
        )];
        let total: f64 = kernels.iter().map(|k| k.ms).sum();
        d.push(format!(
            "    fracture stage, timed launch by launch: {total:.3} ms a frame in {fl:.0} launches"
        ));
        for k in kernels.iter().take(top) {
            d.push(format!(
                "    {:<9} {:<40} {:>6.1} {:>8.4}",
                k.group,
                k.kernel,
                k.launches as f64 / (prof.len().saturating_sub(10).max(1)) as f64,
                k.ms
            ));
        }
        let mut rigid = rigid;
        rigid.sort_by(|a, b| b.1.total_cmp(&a.1));
        let rt: f64 = rigid.iter().map(|r| r.1).sum();
        d.push(format!(
            "    rigid step: {rt:.3} ms a frame in {rl:.0} launches (the in-step contact fracture's inside 'contact'): {}",
            rigid.iter().take(6).map(|(n, ms)| format!("{n} {ms:.3}")).collect::<Vec<_>>().join(", ")
        ));
        details.push(d.join("\n"));
    }
    println!("\nper-kernel time (a third run, every launch between two events; their own cost is in these numbers, not in the table's ms):");
    for d in details {
        println!("{d}");
    }
    anyhow::ensure!(
        failed.is_empty(),
        "rows failed or did not repeat: {failed:?}"
    );
    println!("verdict: every row repeats bit for bit");
    Ok(())
}

/// One build's `--machine` run of a row: (repeat, alive, bodies, events digests, ms).
fn machine(bin: &str, fixture: &Path) -> anyhow::Result<(bool, String, f64)> {
    let o = std::process::Command::new(bin)
        .args([
            "--fixture",
            &fixture.display().to_string(),
            "--runs",
            "2",
            "--machine",
        ])
        .args(
            arg("--frames")
                .map(|f| vec!["--frames".to_string(), f])
                .unwrap_or_default(),
        )
        .output()?;
    let text = String::from_utf8_lossy(&o.stdout);
    let line = text
        .lines()
        .find(|l| l.starts_with("result "))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "{bin}: no result line ({}): {}",
                o.status,
                String::from_utf8_lossy(&o.stderr)
                    .lines()
                    .last()
                    .unwrap_or("")
            )
        })?;
    let get = |k: &str| {
        line.split_whitespace()
            .find_map(|w| w.strip_prefix(&format!("{k}=")).map(str::to_string))
            .unwrap_or_default()
    };
    let state = format!("{} {} {}", get("alive"), get("bodies"), get("events"));
    Ok((
        get("repeat") == "1",
        state,
        get("ms").parse().unwrap_or(f64::NAN),
    ))
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn env_or<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn two_builds(dir: &str) -> anyhow::Result<()> {
    let me = std::env::current_exe()?.display().to_string();
    let noise = flag("--noise");
    let base = match std::env::var("BASE_BIN") {
        _ if noise => me.clone(),
        Ok(b) => b,
        _ => anyhow::bail!("--two-builds: BASE_BIN names the base build (gpu_run.sh --base REF); --noise: this build against itself"),
    };
    let head = if noise {
        me.clone()
    } else {
        std::env::var("HEAD_BIN").unwrap_or(me.clone())
    };
    let pct: f64 = env_or("THRESHOLD", 5.0);
    let noise_ms: f64 = env_or("NOISE_MS", 0.05);
    let procs: usize = env_or("PROCS", 3usize).max(1);
    let rows = rows(dir)?;
    println!(
        "destruction matrix, two builds{}: base {base}, head {head}; {procs} processes of each a row, alternating; a build's ms: its processes' median (each the median of frames 10+ of its second run); slower = past {pct} % and {noise_ms} ms and either build's spread",
        if noise { " (noise: one build against itself)" } else { "" }
    );
    println!(
        "{:<28} {:>5} {:>9} {:>9} {:>9} {:>9} {:>8} {:>15} {:>7}",
        "row",
        "same",
        "repeat",
        "base ms",
        "head ms",
        "diff ms",
        "diff %",
        "spread b/h ms",
        "verdict"
    );
    let mut pass = true;
    for (row, path) in &rows {
        let (mut b_ms, mut h_ms) = (Vec::new(), Vec::new());
        let (mut rb, mut rh, mut sb, mut sh) = (true, true, Vec::new(), Vec::new());
        for k in 0..procs {
            let order = if k % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for is_head in order {
                let (r, st, ms) = machine(if is_head { &head } else { &base }, path)?;
                let (rep, states, times) = if is_head {
                    (&mut rh, &mut sh, &mut h_ms)
                } else {
                    (&mut rb, &mut sb, &mut b_ms)
                };
                *rep &= r;
                states.push(st);
                times.push(ms);
            }
        }
        // Every process of a build ends in the same states (else it does not repeat).
        rb &= sb.iter().all(|x| *x == sb[0]);
        rh &= sh.iter().all(|x| *x == sh[0]);
        let same = sb[0] == sh[0];
        let spread = |v: &[f64]| {
            v.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
                - v.iter().cloned().fold(f64::INFINITY, f64::min)
        };
        let (bs, hs) = (spread(&b_ms), spread(&h_ms));
        let (b, h) = (median(&mut b_ms), median(&mut h_ms));
        // Slower: past both thresholds and past either build's own spread over its
        // processes (a row whose level moves process to process, as the idle house's does
        // by up to 0.66 ms, is judged against that, not against the fixed floor alone).
        let slower = h - b > noise_ms && h - b > b * pct / 100.0 && h - b > bs.max(hs);
        let ok = same && rb && rh && !slower;
        pass &= ok;
        println!(
            "{:<28} {:>5} {:>9} {:>9.4} {:>9.4} {:>+9.4} {:>+7.1}% {:>15} {:>7}",
            row,
            if same { "yes" } else { "NO" },
            format!(
                "{}/{}",
                if rb { "yes" } else { "NO" },
                if rh { "yes" } else { "NO" }
            ),
            b,
            h,
            h - b,
            100.0 * (h - b) / b,
            format!("{bs:.4}/{hs:.4}"),
            if ok {
                "ok"
            } else if slower {
                "SLOWER"
            } else {
                "FAIL"
            },
        );
    }
    println!(
        "verdict: {}",
        if pass {
            "PASS (every row bit for bit, none slower past the threshold)"
        } else {
            "FAIL"
        }
    );
    anyhow::ensure!(pass, "the two builds differ or the head is slower");
    Ok(())
}
