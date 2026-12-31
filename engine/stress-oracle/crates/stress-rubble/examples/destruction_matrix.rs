//! The destruction matrix: twenty fracture worlds built and stepped live on
//! whichever platform `RUBBLE_GPU` names, one line a row (engine/tools/destruction-matrix).
//!
//! A row is stress_bench's `--solver fracture-gpu` world of a scene ([`ROWS`]): its impactors
//! launched at the start, `--frames N` frames (default 60; a row's own), each waited for. The
//! line: the first frame with a break and its bonds; the totals after the last frame (bonds
//! broken, pieces, chunks crushed, frames the quiet gate skipped); whether two runs are bit for
//! bit (every bond, body and crush event after every frame); the GPU time of a frame (the median
//! of the last 32, `gpu_frame_ms`); the slowest frame's GPU time and which it was. For those two
//! the row's frames run again, `ROUNDS` times (default 3) after one that wakes the GPU's clock,
//! one after the other with nothing read back but the time: a frame's is its median over them.
//!
//!   cargo run --release -p stress-rubble --features gpu --example destruction_matrix -- [ROW ...]
//!     --list             the rows and what they are
//!     --lines            every frame's line, and what each hit of a strike window did
//!     --out DIR          each row's lines in DIR/ROW.txt
//!     --against DIR      and how many frames' bonds equal those of an earlier --out there
//!                        (another platform, another build)
//!     --two-builds       BASE_BIN and HEAD_BIN (or this binary) in turn, PROCS (default 3)
//!                        processes each a row: PASS only if every row is bit for bit and none is
//!                        slower past THRESHOLD % (5), NOISE_MS (0.05) and either build's own
//!                        spread over its processes
//!     --noise            the same, this build against itself: what the threshold is set from

use stress_ref::capability::{ImpactResponse, Profile, PulseModel};
use stress_ref::scene::Scene;
use stress_rubble::host_events::SceneEvents;
use stress_rubble::threshold::{FractureOptions, ThresholdWorld};
use stress_rubble::{bench_sets, lost_supports, scenes};

/// A row: its scene, the strength model and how its frames are driven.
#[derive(Clone, Copy)]
struct Row {
    name: &'static str,
    scene: &'static str,
    profile: Profile,
    frames: u32,
    /// Hits by the strike window.
    window: bool,
    crush: bool,
    /// Each frame's merge and fracture behind the quiet gate (the World's path).
    gated: bool,
    /// The shots this many frames further back: quiet frames before the strike.
    delay: usize,
    /// Bonds the host breaks: before frame `.0`, `.2` of them from `.1`.
    host_breaks: &'static [(u32, u32, u32)],
    /// The row's `blast::set_wide_min`.
    wide_min: Option<u32>,
}

const fn row(name: &'static str, scene: &'static str, profile: Profile) -> Row {
    Row { name, scene, profile, frames: 60, window: false, crush: false, gated: false, delay: 0, host_breaks: &[], wide_min: None }
}

const ROWS: &[Row] = &[
    row("wall_shot_spall.threshold", "wall_shot_spall", Profile::Threshold),
    row("wall_shot_spall.load_path", "wall_shot_spall", Profile::LoadPath),
    row("wall_shot_spall.impact_local", "wall_shot_spall", Profile::ImpactLocal),
    row("wall_shot_spall.blast_gpu", "wall_shot_spall", Profile::BlastGpu),
    Row { wide_min: Some(64), ..row("wall_shot_spall.blast_wide", "wall_shot_spall", Profile::BlastGpu) },
    Row { gated: true, delay: 6, ..row("wall_shot_gated.threshold", "wall_shot_spall", Profile::Threshold) },
    Row { gated: true, delay: 6, ..row("wall_shot_gated.load_path", "wall_shot_spall", Profile::LoadPath) },
    Row { delay: 6, ..row("wall_shot_late.load_path", "wall_shot_spall", Profile::LoadPath) },
    Row { gated: true, host_breaks: &[(10, 0, 40), (30, 200, 40)], ..row("house_breaks.threshold", "house_idle", Profile::Threshold) },
    row("house_idle.threshold", "house_idle", Profile::Threshold),
    Row { crush: true, ..row("crush_wall.threshold", "crush_wall", Profile::Threshold) },
    row("plate_weight.load_path", "plate_weight", Profile::LoadPath),
    row("wall_row_shot.threshold", "wall_row_shot", Profile::Threshold),
    row("shot_grid.threshold", "shot_grid", Profile::Threshold),
    Row { frames: 250, ..row("b8_sudden.load_path", "b8_frame_sudden", Profile::LoadPath) },
    row("house_settlement.threshold", "s_house_settlement", Profile::Threshold),
    Row { window: true, ..row("wall_row2_ball.window", "wall_row2_ball", Profile::LoadPath) },
    Row { window: true, frames: 12, ..row("wall_ball_ram.window", "wall_ball_ram", Profile::LoadPath) },
    Row { window: true, frames: 20, ..row("house_ball_ram.window", "house_ball_ram", Profile::LoadPath) },
    Row { window: true, frames: 12, ..row("tall_wall_ball.window", "tall_wall_ball_v75", Profile::LoadPath) },
];

fn arg(name: &str) -> Option<String> {
    let a = engine_gpu_wait::args();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned())
}

fn flag(name: &str) -> bool {
    engine_gpu_wait::args().iter().any(|a| a == name)
}

fn env_or<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// FNV-1a over words.
fn fnv1a(h: u64, words: &[u32]) -> u64 {
    words.iter().flat_map(|w| w.to_le_bytes()).fold(h, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}
const FNV_START: u64 = 0xcbf2_9ce4_8422_2325;

impl Row {
    fn scene(&self) -> Result<Scene, String> {
        let seconds = self.frames as f64 / 60.0;
        let prepared = |s| bench_sets::prepare(s, self.profile.name(), &[], &[]).0;
        let scene = match self.scene {
            "crush_wall" => scenes::crush_wall(self.profile),
            // (10,560 chunks, a shot into each front wall.)
            "shot_grid" => scenes::shot_grid(8, 6, 100.0, seconds),
            name => match lost_supports::lost_supports().into_iter().find(|(n, _)| *n == name) {
                Some((_, s)) => prepared(s),
                None => {
                    let mut all = scenes::shots(seconds).into_iter().chain(scenes::impacts(seconds)).chain(scenes::holdouts(seconds));
                    let (_, s) = all.find(|(n, _)| *n == name).ok_or_else(|| format!("no scene {name}"))?;
                    // (As stress_bench prepares a scene for `--config load_path`.)
                    if self.window { prepared(s) } else { s }
                }
            },
        };
        Ok(if self.delay > 0 { scenes::later(scene, self.delay) } else { scene })
    }
}

/// After one frame.
struct Frame {
    broken: u32,
    pieces: u32,
    crushed: u32,
    quiet: bool,
    /// Every bond's alive word, every body and the frame's crush events, hashed.
    state: [u64; 3],
    text: String,
}

struct Run {
    frames: Vec<Frame>,
    /// GPU ms a frame, where the device has timestamps; else the wall clock's.
    ms: f64,
    /// The slowest frame's, and which it was.
    worst: (f64, usize),
}

/// A row's world, before its first frame.
fn world(gpu: &stress_gpu::gpu::Gpu, row: &Row) -> Result<(ThresholdWorld, Option<SceneEvents>), String> {
    stress_gpu::blast::set_wide_min(row.wide_min);
    let scene = row.scene()?;
    let has_events = !(scene.loads.is_empty() && scene.events.is_empty());
    let options = FractureOptions { crush: row.crush, impact_response: row.window.then_some(ImpactResponse { pulse: PulseModel::Window, scale_pct: 100 }), ..Default::default() };
    let mut w = ThresholdWorld::with_impactors_host(gpu, &scene, row.profile, options, true, has_events.then(Default::default))?;
    w.gated = row.gated;
    let events = if has_events { Some(SceneEvents::new(&w)?) } else { None };
    if let Some(ev) = events.as_ref() {
        let loads = ev.base_loads();
        w.settle_load_path(gpu, &loads)?;
    }
    Ok((w, events))
}

/// What the host does before frame `k`, and the frame, until the GPU has finished it: the wall
/// clock's ms.
fn frame(gpu: &stress_gpu::gpu::Gpu, row: &Row, w: &mut ThresholdWorld, events: &mut Option<SceneEvents>, k: u32) -> Result<f64, String> {
    let e = w.fracture.layout.e;
    let breaks: Vec<u32> = row.host_breaks.iter().filter(|b| b.0 == k).flat_map(|b| b.1..(b.1 + b.2).min(e)).collect();
    if !breaks.is_empty() {
        w.fracture.break_bonds_sparse(&breaks);
    }
    if let Some(ev) = events.as_mut() {
        ev.before_frame(gpu, w, k as usize)?;
    }
    let t = web_time::Instant::now();
    w.step_frame(gpu).map_err(|e| format!("frame {k}: {e}"))?;
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    Ok(t.elapsed().as_secs_f64() * 1e3)
}

/// How long a GPU works on a row before its frames count, s: one that has rested runs at a
/// fraction of its clock at first (a T4 at 585 MHz of 1590).
const WARM: f64 = 1.0;

/// The time of each of a row's frames, ms: the GPU's own where the device has timestamps, else
/// the wall clock's.
fn times(gpu: &stress_gpu::gpu::Gpu, row: &Row, frames: u32) -> Result<Vec<f64>, String> {
    let rounds: usize = env_or("ROUNDS", 3).max(1);
    let mut worlds = (0..=rounds).map(|_| world(gpu, row)).collect::<Result<Vec<_>, _>>()?;
    let mut of = vec![Vec::new(); frames as usize];
    let begun = web_time::Instant::now();
    for (round, (w, events)) in worlds.iter_mut().enumerate() {
        for k in 0..if round > 0 { frames } else { frames.max(2000) } {
            if k >= frames && begun.elapsed().as_secs_f64() > WARM {
                break;
            }
            let wall = frame(gpu, row, w, events, k)?;
            w.poll(gpu);
            if round > 0 {
                of[k as usize].push(w.gpu_last_ms().unwrap_or(wall));
            }
        }
    }
    Ok(of.iter_mut().map(|v| median(v)).collect())
}

fn run(gpu: &stress_gpu::gpu::Gpu, row: &Row, frames: u32) -> Result<Run, String> {
    let (mut w, mut events) = world(gpu, row)?;
    let l = w.fracture.layout;
    let body_words = w.engine.sim.body_count() as usize * std::mem::size_of::<engine_schema::BodyState>() / 4;
    let (mut out, mut strikes) = (Vec::new(), 0);
    for k in 0..frames {
        frame(gpu, row, &mut w, &mut events, k)?;
        w.poll(gpu);
        let c = w.fracture.counters(gpu);
        if c.error != 0 {
            return Err(format!("frame {k}: fracture error bits 0x{:x}", c.error));
        }
        let alive = fnv1a(FNV_START, &gpu.read_range::<u32>(&w.fracture.work, l.w_alive() as usize, l.e as usize));
        let bodies = fnv1a(FNV_START, &gpu.read_range::<u32>(w.engine.sim.body_buffer(), 0, body_words));
        // (The words fr_crush_apply wrote this frame; as many events as it counted.)
        let (at, room) = w.fracture.crush_events_range();
        let count = if w.fracture.crushes() { (c.crush_events as u64).min(room / 96) } else { 0 };
        let events = if count > 0 { fnv1a(FNV_START, &gpu.read_range::<u32>(&w.fracture.crush_rw, at as usize / 4, 24 * count as usize)) } else { FNV_START };
        let (quiet, wrong) = w.fracture.quiet_frame(gpu, &w.ingest);
        if wrong > 0 {
            return Err(format!("frame {k}: the quiet gate skipped the frame with {wrong} words not as the passes would write them"));
        }
        let mut text = format!(
            "frame {k} broken {} pieces {} split_frames {} contact_strikes {} contact_breaks {} crushed {} crush_events {count} quiet {} alive {alive:016x} bodies {bodies:016x} events {events:016x}",
            c.broken, c.pieces, c.split_frames, c.contact_strikes, c.contact_breaks, c.crushed, quiet as u32
        );
        if c.contact_strikes != strikes {
            strikes = c.contact_strikes;
            if let Some(hit) = w.fracture.strike_window(gpu) {
                text += &format!("\n  hit: {hit}");
            }
        }
        out.push(Frame { broken: c.broken, pieces: c.pieces, crushed: c.crushed, quiet, state: [alive, bodies, events], text });
    }
    Ok(Run { frames: out, ms: f64::NAN, worst: (f64::NAN, 0) })
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

/// One hash of every frame's state.
fn digest(r: &Run) -> u64 {
    r.frames.iter().flat_map(|f| f.state).fold(FNV_START, |h, s| fnv1a(h, &[s as u32, (s >> 32) as u32]))
}

pub fn main() {
    let named: Vec<String> = {
        let mut args = engine_gpu_wait::args().into_iter();
        let mut out = Vec::new();
        while let Some(a) = args.next() {
            match a.as_str() {
                "--frames" | "--out" | "--against" => drop(args.next()),
                a if a.starts_with("--") => {}
                _ => out.push(a),
            }
        }
        out
    };
    let rows: Vec<Row> = ROWS.iter().filter(|r| named.is_empty() || named.iter().any(|n| n == r.name)).copied().collect();
    if let Some(n) = named.iter().find(|n| rows.iter().all(|r| r.name != **n)) {
        eprintln!("no row {n} (--list)");
        std::process::exit(2);
    }
    if flag("--list") {
        for r in &rows {
            println!("{:<30} {} under {}{}", r.name, r.scene, r.profile.name(), if r.window { ", hits by the strike window" } else { "" });
        }
        return;
    }
    let ok = if flag("--two-builds") || flag("--noise") { two_builds(&rows) } else { table(&rows) };
    if !ok {
        std::process::exit(1);
    }
}

fn frames_of(r: &Row) -> u32 {
    arg("--frames").map_or(r.frames, |v| v.parse().expect("--frames N"))
}

fn table(rows: &[Row]) -> bool {
    let gpu = stress_gpu::gpu::Gpu::new().expect("GPU");
    let (machine, lines, out, against) = (flag("--machine"), flag("--lines"), arg("--out"), arg("--against"));
    if !machine {
        println!("destruction matrix: {}", gpu.device_line());
        println!("{:<30} {:>6} {:>7} {:>5} {:>6} {:>6} {:>7} {:>5} {:>6} {:>8} {:>12} {:>9}", "row", "frames", "1st brk", "bonds", "broken", "pieces", "crushed", "quiet", "repeat", "GPU ms", "worst ms", "vs");
    }
    let mut failed = Vec::new();
    for row in rows {
        let frames = frames_of(row);
        let runs = run(&gpu, row, frames).and_then(|a| Ok((a, run(&gpu, row, frames)?, times(&gpu, row, frames)?)));
        let (a, b) = match runs {
            Ok((a, mut b, mut ms)) => {
                if lines {
                    println!("{} GPU ms by frame:{}", row.name, ms.iter().fold(String::new(), |s, v| s + &format!(" {v:.2}")));
                }
                b.worst = ms.iter().copied().enumerate().fold((0.0, 0), |a, (k, ms)| if ms > a.0 { (ms, k) } else { a });
                b.ms = median(&mut ms[frames.saturating_sub(32) as usize..]);
                (a, b)
            }
            Err(e) => {
                println!("{:<30} FAILED: {e}", row.name);
                failed.push(row.name);
                continue;
            }
        };
        let parted = a.frames.iter().zip(&b.frames).position(|(x, y)| x.state != y.state);
        if machine {
            println!("result repeat={} state={:016x} ms={:.4} worst={:.4}", parted.is_none() as u32, digest(&b), b.ms, b.worst.0);
            continue;
        }
        let text = b.frames.iter().map(|f| f.text.as_str()).collect::<Vec<_>>().join("\n") + "\n";
        // Frames whose bonds are those of the other run's.
        let vs = against.as_ref().map(|dir| match std::fs::read_to_string(format!("{dir}/{}.txt", row.name)) {
            Ok(other) => {
                let alive = |t: &str| -> Vec<String> { t.lines().filter_map(|l| l.split(" alive ").nth(1)?.split(' ').next().map(str::to_string)).collect() };
                let (x, y) = (alive(&text), alive(&other));
                format!("{}/{}", x.iter().zip(&y).filter(|(x, y)| x == y).count(), x.len().min(y.len()))
            }
            Err(_) => "none".into(),
        });
        let first = b.frames.iter().position(|f| f.broken > 0);
        let last = b.frames.last().expect("frames");
        println!(
            "{:<30} {:>6} {:>7} {:>5} {:>6} {:>6} {:>7} {:>5} {:>6} {:>8.3} {:>12} {:>9}",
            row.name,
            frames,
            first.map_or("none".into(), |f| f.to_string()),
            first.map_or(0, |f| b.frames[f].broken),
            last.broken,
            last.pieces,
            last.crushed,
            b.frames.iter().filter(|f| f.quiet).count(),
            parted.map_or("yes".into(), |k| format!("NO@{k}")),
            b.ms,
            format!("{:.2}@{}", b.worst.0, b.worst.1),
            vs.unwrap_or("-".into()),
        );
        if lines {
            print!("{text}");
        }
        if let Some(dir) = &out {
            engine_gpu_wait::write_file(format!("{dir}/{}.txt", row.name), text).expect("--out's file");
        }
        if parted.is_some() {
            failed.push(row.name);
        }
    }
    if !machine {
        println!("{}", if failed.is_empty() { "verdict: every row repeats bit for bit".into() } else { format!("verdict: FAIL, failed or did not repeat: {}", failed.join(", ")) });
    }
    failed.is_empty()
}

/// One build's `--machine` run of a row: (repeats, its state's hash, ms, the slowest frame's).
fn machine(bin: &str, row: &Row) -> (bool, String, [f64; 2]) {
    let o = std::process::Command::new(bin).args([row.name, "--machine", "--frames", &frames_of(row).to_string()]).output().unwrap_or_else(|e| panic!("{bin}: {e}"));
    let text = String::from_utf8_lossy(&o.stdout);
    let line = text.lines().find(|l| l.starts_with("result ")).unwrap_or_else(|| panic!("{bin} {}: no result ({}): {text}{}", row.name, o.status, String::from_utf8_lossy(&o.stderr)));
    let get = |k: &str| line.split(' ').find_map(|w| w.strip_prefix(k)).unwrap_or_default().to_string();
    (get("repeat=") == "1", get("state="), ["ms=", "worst="].map(|k| get(k).parse().unwrap_or(f64::NAN)))
}

fn two_builds(rows: &[Row]) -> bool {
    let me = std::env::current_exe().expect("this binary").display().to_string();
    let noise = flag("--noise");
    let base = if noise { me.clone() } else { std::env::var("BASE_BIN").expect("--two-builds: BASE_BIN names the base's build (or --noise)") };
    let head = if noise { me } else { std::env::var("HEAD_BIN").unwrap_or(me) };
    let (pct, noise_ms, procs): (f64, f64, usize) = (env_or("THRESHOLD", 5.0), env_or("NOISE_MS", 0.05), env_or("PROCS", 3).max(1));
    println!("destruction matrix, two builds: base {base}, head {head}; {procs} processes of each a row, alternating; slower: past {pct} %, {noise_ms} ms and either build's spread");
    println!("{:<30} {:>5} {:>8} {:>9} {:>9} {:>9} {:>8} {:>15} {:>17} {:>7}", "row", "same", "repeat", "base ms", "head ms", "diff ms", "diff %", "spread b/h ms", "worst b/h ms", "verdict");
    let mut pass = true;
    for row in rows {
        // (Base's and head's: repeats, states, times.)
        let mut of = [(true, Vec::new(), Vec::new()), (true, Vec::new(), Vec::new())];
        let mut worst = [Vec::new(), Vec::new()];
        for k in 0..procs {
            for side in if k % 2 == 0 { [0, 1] } else { [1, 0] } {
                let (repeats, state, [ms, peak]) = machine([&base, &head][side], row);
                of[side].0 &= repeats;
                of[side].1.push(state);
                of[side].2.push(ms);
                worst[side].push(peak);
            }
        }
        let same = of[0].1[0] == of[1].1[0];
        let [b, h] = of.map(|(repeats, states, mut ms): (bool, Vec<String>, Vec<f64>)| {
            let spread = ms.iter().copied().fold(f64::MIN, f64::max) - ms.iter().copied().fold(f64::MAX, f64::min);
            (repeats && states.iter().all(|s| *s == states[0]), median(&mut ms), spread)
        });
        let more = h.1 - b.1;
        let slower = more > noise_ms && more > b.1 * pct / 100.0 && more > b.2.max(h.2);
        let ok = same && b.0 && h.0 && !slower;
        pass &= ok;
        let yes = |x: bool| if x { "yes" } else { "NO" };
        println!(
            "{:<30} {:>5} {:>8} {:>9.4} {:>9.4} {:>+9.4} {:>+7.1}% {:>15} {:>17} {:>7}",
            row.name,
            yes(same),
            format!("{}/{}", yes(b.0), yes(h.0)),
            b.1,
            h.1,
            more,
            100.0 * more / b.1,
            format!("{:.4}/{:.4}", b.2, h.2),
            format!("{:.2}/{:.2}", median(&mut worst[0]), median(&mut worst[1])),
            if ok { "ok" } else if slower { "SLOWER" } else { "FAIL" },
        );
    }
    println!("verdict: {}", if pass { "PASS (every row bit for bit, none slower past the threshold)" } else { "FAIL" });
    pass
}
