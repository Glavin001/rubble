//! One saved moment replayed on CUDA with a switch on and off: the scenario matrix's
//! row on this host (`tools/scenario-matrix/matrix.py --cuda`).
//!
//! `--fixture FILE`: a portable fixture (`engine_exec::explicit_plan::portable`, saved by
//! `vehicle_lab --from-fixture ROW.fx --save-portable FILE` on any wgpu host): every
//! binding, the layout, the planner and that host's frame paths, so no vehicle, scene or
//! World is built here. `--ab-switch SWITCH --ab-frames N` (default 20): N frames of 34
//! steps from the state with the switch on, the same from the state with it off, every
//! state word compared (the vehicle-contact plan's records outside the verdict, as the
//! lab's), each frame's wall time (launch to finish) reported as vehicle_lab reports it:
//! `AB_WARM_MS` (frames from the state for that long first), `AB_ROUNDS` (the halves in
//! turn, each frame's fastest round), `AB_STEPS` (steps a frame, default 34).
//!
//! Switches (vehicle_lab's `--ab-switch` names): `perf=MASK` (the planner's perf flags
//! with MASK set or cleared), `groupsplit` (the split group path and self split),
//! `selfsplit`, `surffast` (a fleet with surface contact on the fast schedules, its pass
//! as pipelines), `vvwide` (vehicle contact's frames without a group on the wide passes),
//! `vv` (a measurement, not bit for bit: vehicle contact on against off), `widelist` (the wide passes with their reused pair list), `fused` (its
//! fused aux pass), `wide` (the wide passes); this host's own `devindirect` (indirect
//! launches read their counts on the GPU, off: the host reads them back).
//! `--ab-profile`: each half's frame by kernel, gaps and host work, after the A/B. Exit 0 when the halves end bit for bit.
//!
//! `--run [--save-state FILE]`: this build alone, no switch: `AB_ROUNDS` rounds of N frames
//! from the state (the time: each frame's fastest round, their mean), then the end state
//! (every binding's words by name, the plan's records zeroed) into FILE. matrix.py's
//! two-build A/B (`BASE_BIN`) runs it for each build in turn and compares the files.
//!
//! `--modules FILE ...`: only print the modules a replay of those fixtures may launch.

use engine_cuda::CudaExplicitBeams;
use engine_exec::explicit_plan::{self as plan, portable::Portable, VV_RECS};
use std::time::Instant;

fn arg(name: &str) -> Option<String> {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned())
}

fn env_u(k: &str, d: u32) -> u32 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn main() -> anyhow::Result<()> {
    // `--modules FILE ...`: the modules a replay of these fixtures may launch, comma
    // separated (ENGINE_CUDA_EXPLICIT_MODULES for the build; no device needed).
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--modules") {
        let mut all: Vec<String> = Vec::new();
        for file in &args[2..] {
            let p = Portable::from_bytes(&std::fs::read(file)?).map_err(|e| anyhow::anyhow!("{file}: {e}"))?;
            all.extend(CudaExplicitBeams::modules_for_replay(&p.header.layout));
        }
        all.sort();
        all.dedup();
        println!("{}", all.join(","));
        return Ok(());
    }
    let file = arg("--fixture").ok_or_else(|| anyhow::anyhow!("--fixture FILE (a portable fixture)"))?;
    let switch = arg("--ab-switch").unwrap_or_else(|| "perf=0".into());
    let frames = arg("--ab-frames").and_then(|v| v.parse().ok()).unwrap_or(20u32).max(1);
    let mut p = coupling_measure(Portable::from_bytes(&std::fs::read(&file)?).map_err(|e| anyhow::anyhow!("{file}: {e}"))?);
    wheels_bodies(&mut p);
    let mut x = CudaExplicitBeams::from_portable(&p)?;
    println!("{file}: {} ({} vehicles, t {:.3}) on {}", p.header.note, p.header.layout.spans.len(), p.header.t, x.device_name());
    print_coupling(&p);
    println!("vehicle sleep on: {}", x.planner_mut().sleep_on());
    replay_switches(&mut x)?;
    let (perf0, perf2) = (replay_perf_masks(&mut x), x.planner_mut().perf_flags2());
    let apply = |x: &mut CudaExplicitBeams, on: bool| apply_switch(x, &switch, perf0, perf2, on);
    let steps = env_u("AB_STEPS", 34);
    let snap = x.snapshot()?;
    // (AB_WARM_MS: frames from the state first, so a GPU at its idle clock slows no half alone.)
    let warm = f64::from(env_u("AB_WARM_MS", 0));
    if warm > 0.0 {
        let t = Instant::now();
        while t.elapsed().as_secs_f64() * 1e3 < warm {
            x.restore(&snap)?;
            for _ in 0..4 {
                x.frame(steps)?;
            }
            x.wait()?;
        }
    }
    let rounds = env_u("AB_ROUNDS", 1).max(1);
    // The vehicle-contact plan's records are planning state (which vehicle overflowed a
    // bucket first differs between two runs of one path): outside the verdict, as the lab's.
    let at = x.planner_mut().words[43] as usize * 4;
    let plan = at..at + p.header.layout.spans.len() * VV_RECS * 4;
    let masked = |w: &[(&'static str, Vec<u32>)]| -> Vec<Vec<u32>> {
        w.iter()
            .map(|(name, v)| {
                let mut v = v.clone();
                if *name == "misc" && plan.end <= v.len() {
                    v[plan.clone()].fill(0);
                }
                v
            })
            .collect()
    };
    if std::env::var("RUBBLE_REPLAY_SELF_CENSUS").is_ok() {
        return self_census(&mut x, &snap, &p, frames, steps);
    }
    if args.iter().any(|a| a == "--run") {
        // One build, no switch (matrix.py's two-build A/B runs this binary and another,
        // process by process): the frames from the state ROUNDS times, then the end state.
        let mut runs: Vec<Vec<f64>> = Vec::new();
        for _ in 0..rounds {
            x.restore(&snap)?;
            x.frame(steps)?;
            x.wait()?;
            x.restore(&snap)?;
            let mut each = Vec::with_capacity(frames as usize);
            for _ in 0..frames {
                let t = Instant::now();
                x.frame(steps)?;
                x.wait()?;
                each.push(t.elapsed().as_secs_f64() * 1e3);
            }
            runs.push(each);
        }
        let best = (0..runs[0].len()).map(|k| runs.iter().map(|r| r[k]).fold(f64::MAX, f64::min)).sum::<f64>() / runs[0].len() as f64;
        let words = x.state_words()?;
        if let Some(path) = arg("--save-state") {
            // name, word count (u32 LE), the words; the plan's records zeroed.
            let mut out = Vec::new();
            for ((name, _), w) in words.iter().zip(masked(&words)) {
                out.extend_from_slice(name.as_bytes());
                out.push(0);
                out.extend_from_slice(&(w.len() as u32).to_le_bytes());
                for v in w {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            std::fs::write(&path, out)?;
        }
        println!("   run at t {:.1}: {best:.3} ms/frame (each frame's best of {rounds} rounds, mean)", p.header.t);
        print_peak(&runs);
        return Ok(());
    }
    let mut pooled: [Vec<Vec<f64>>; 2] = [Vec::new(), Vec::new()];
    let mut words: [Vec<(&'static str, Vec<u32>)>; 2] = [Vec::new(), Vec::new()];
    let mut unstable = false;
    for _ in 0..rounds {
        for (side, on) in [(0usize, true), (1, false)] {
            x.restore(&snap)?;
            apply(&mut x, on)?;
            // (One untimed frame first: a module this path loads on first use loads there.
            // Then the state again.)
            x.frame(steps)?;
            x.wait()?;
            x.restore(&snap)?;
            // (The snapshot holds the planner's words, the perf flags among them: a
            // `perf=MASK` switch is set again, or both halves' timed frames run the
            // snapshot's flags.)
            apply(&mut x, on)?;
            let mut each = Vec::with_capacity(frames as usize);
            for _ in 0..frames {
                let t = Instant::now();
                x.frame(steps)?;
                x.wait()?;
                each.push(t.elapsed().as_secs_f64() * 1e3);
            }
            pooled[side].push(each);
            println!("     half {}: {}", if on { "on" } else { "off" }, x.last_frame);
            // (HOIST_STATS=1: the kept candidates' counters of this half.)
            hoist_stats(&mut x, &p, &snap, frames, steps, on, &apply)?;
            // (A header switch's own word is the one the halves set apart.)
            if switch == "cplhits" {
                apply(&mut x, true)?;
            }
            let now = x.state_words()?;
            unstable |= !words[side].is_empty() && masked(&words[side]) != masked(&now) && name_unstable(on, &words[side], &now);
            words[side] = now;
        }
    }
    for (side, name) in [(0, "on"), (1, "off")] {
        let runs = &pooled[side];
        // Frame k is the same work in every round: its fastest round is its time without
        // the noise, their mean the half's time.
        let best = (0..runs[0].len()).map(|k| runs.iter().map(|r| r[k]).fold(f64::MAX, f64::min)).sum::<f64>() / runs[0].len() as f64;
        println!("     frames ({name}): best of {rounds} rounds a frame, mean {best:.3} ms");
        let mut each: Vec<f64> = runs.concat();
        each.sort_by(f64::total_cmp);
        println!(
            "     frames ({name}): median {:.3} ms, min {:.3}, max {:.3} ({} frames)",
            each[each.len() / 2],
            each[0],
            each[each.len() - 1],
            each.len()
        );
    }
    let same = masked(&words[0]) == masked(&words[1]) && !unstable;
    for ((name, a), (_, b)) in words[0].iter().zip(&words[1]) {
        let diff = a.iter().zip(b).filter(|(p, q)| p != q).count();
        if diff > 0 {
            let at: Vec<String> = a.iter().zip(b).enumerate().filter(|(_, (p, q))| p != q).take(4).map(|(i, (p, q))| format!("[{i}] {p:#x} / {q:#x}")).collect();
            println!("     {name}: {diff} of {} words differ: {}", a.len(), at.join(", "));
        }
    }
    let ms = |side: usize| pooled[side].concat().iter().sum::<f64>() / pooled[side].concat().len() as f64;
    println!(
        "   A/B at t {:.1}: {switch} on {:.2} ms/frame, off {:.2} ms/frame; state bit for bit: {same}",
        p.header.t,
        ms(0),
        ms(1)
    );
    println!("   frames on a split path: {}; argument reads (waits): {}", x.split_frames, x.args_syncs);
    if args.iter().any(|a| a == "--ab-profile") {
        profile(&mut x, &snap, steps, &p, "on", |x| apply(x, true))?;
        profile(&mut x, &snap, steps, &p, "off", |x| apply(x, false))?;
    }
    std::process::exit(i32::from(!same));
}

/// A half that did not repeat its own last round, word for word (`last`, `now`): named,
/// so a difference between the halves is not read as the switch's. Returns true.
fn name_unstable(on: bool, last: &[(&'static str, Vec<u32>)], now: &[(&'static str, Vec<u32>)]) -> bool {
    for ((name, a), (_, b)) in last.iter().zip(now) {
        let at: Vec<String> = a.iter().zip(b).enumerate().filter(|(_, (p, q))| p != q).take(4).map(|(i, (p, q))| format!("[{i}] {p:#x} / {q:#x}")).collect();
        if !at.is_empty() {
            println!("     the {} half differs from its own last round: {name}: {}", if on { "on" } else { "off" }, at.join(", "));
        }
    }
    true
}

/// `--ab-profile` (matrix.py PROFILE_SPLIT=1): where the frame's time goes with the switch
/// on (`side`), then off, from the state. 10 frames: wall (launch to finish) and GPU
/// (events around the frame) medians, and the host's work a frame (launches, bank writes,
/// argument reads); then 10 more with an event pair around every launch: each kernel's GPU
/// time a frame. GPU minus the kernels is the stream's gaps between launches; wall minus
/// GPU the host.
fn profile(
    x: &mut CudaExplicitBeams,
    snap: &engine_cuda::CudaSnapshot,
    steps: u32,
    p: &Portable,
    side: &str,
    on: impl Fn(&mut CudaExplicitBeams) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    const N: usize = 10;
    let med = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    x.restore(snap)?;
    on(x)?;
    x.frame(steps)?;
    x.wait()?;
    // (The snapshot holds the planner's words, the switch among them: set again after each restore.)
    x.restore(snap)?;
    on(x)?;
    let (l0, b0, s0) = (x.launches, x.bank_writes, x.args_syncs);
    x.enable_frame_timing(N as u32);
    let mut wall = Vec::with_capacity(N);
    for _ in 0..N {
        let t = Instant::now();
        x.frame(steps)?;
        x.wait()?;
        wall.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let gpu = med(x.frame_times_ms()?);
    let wall = med(wall);
    let per = |a: u64, b: u64| (a - b) as f64 / N as f64;
    let (launches, banks, syncs) = (per(x.launches, l0), per(x.bank_writes, b0), per(x.args_syncs, s0));
    x.restore(snap)?;
    on(x)?;
    x.set_phase_timing(true);
    for _ in 0..N {
        x.frame(steps)?;
    }
    let phases = x.phase_times_ms()?;
    x.set_phase_timing(false);
    let kernels: f64 = phases.iter().map(|k| k.1).sum::<f64>() / N as f64;
    println!(
        "   profile at t {:.1} ({side}): wall {wall:.3} ms, GPU {gpu:.3} ms a frame (medians of {N}); kernels {kernels:.3} ms, \
         gaps {:.3} ms, host {:.3} ms; a frame: {launches:.0} launches, {banks:.0} bank writes, {syncs:.1} argument reads",
        p.header.t,
        gpu - kernels,
        wall - gpu
    );
    for (k, ms, n) in &phases {
        let ms = ms / N as f64;
        println!(
            "     {k:<44} {ms:>8.3} ms {:>6.1}x {:>6.1}%",
            f64::from(*n) / N as f64,
            100.0 * ms / gpu.max(1e-9)
        );
    }
    Ok(())
}

/// The fixture's raycast wheels made to see bodies (`RUBBLE_REPLAY_WHEELS_BODIES=1`).
fn wheels_bodies(p: &mut Portable) {
    // `RUBBLE_REPLAY_WHEELS_BODIES=1`: the raycast wheels see bodies in both halves (the
    // drive header's bit 2 and each wheeled vehicle's FLAG_SEE_BODIES, as the WebGPU host's
    // set_wheels_see_bodies writes them; the host then leaves the fused aux work out).
    if std::env::var("RUBBLE_REPLAY_WHEELS_BODIES").as_deref() == Ok("1") {
        if let Some(d) = p.header.layout.drive {
            let misc = &mut p.bindings[engine_exec::explicit_plan::BIND_MISC as usize];
            let mut put = |at: usize, f: &dyn Fn(u32) -> u32| {
                let w = u32::from_le_bytes(misc[at..at + 4].try_into().unwrap());
                misc[at..at + 4].copy_from_slice(&f(w).to_le_bytes());
            };
            put(d.header as usize * 16, &|_| 3);
            for v in 0..p.header.layout.spans.len() {
                put((d.vehicle(v) as usize + 5) * 16 + 4, &|w| if w != 0 { w | engine_exec::explicit_plan::drive::FLAG_SEE_BODIES } else { w });
            }
        }
    }
}

/// The coupling as the fixture saved it.
fn print_coupling(p: &Portable) {
    // The coupling as saved: its header's on word and each vehicle's proxy header record
    // (bodies, shapes, ...; coupled-wide.md).
    if let Some(c) = p.header.layout.coupling {
        let misc = &p.bindings[engine_exec::explicit_plan::BIND_MISC as usize];
        let word = |at: usize| misc.get(4 * at..4 * at + 4).map_or(0, |w| u32::from_le_bytes(w.try_into().unwrap()));
        let on = word(p.header.layout.coupling_on_offset() as usize / 4);
        let recs: Vec<String> = (0..p.header.layout.spans.len() as u32)
            .map(|v| {
                let r = 4 * c.vehicle(v) as usize;
                format!("{:?}", [word(r), word(r + 1), word(r + 2), word(r + 3)])
            })
            .collect();
        println!(
            "coupling: on word {on:#x}, wide default {}, vehicle sleep room {}, wide sleep {}, vehicles' proxy headers {}",
            p.header.layout.wide_default,
            p.header.layout.sleep.is_some(),
            p.header.planner.wide_sleep,
            recs.join(" ")
        );
    } else {
        println!("coupling: no room");
    }
}

/// The peak: each frame's best round (frame k is the same work in every round), the
/// worst of them and where it is. A run is judged by its worst frame.
fn print_peak(runs: &[Vec<f64>]) {
    let each: Vec<f64> = (0..runs[0].len()).map(|k| runs.iter().map(|r| r[k]).fold(f64::MAX, f64::min)).collect();
    let (at, worst) = each.iter().copied().enumerate().fold((0, 0.0), |a, b| if b.1 > a.1 { b } else { a });
    println!(
        "   run peak: worst {worst:.3} ms at frame {at} of {}; frames: {}",
        each.len(),
        each.iter().map(|m| format!("{m:.2}")).collect::<Vec<_>>().join(" ")
    );
}

/// `RUBBLE_REPLAY_SWITCHES=name=0|1:...` (or `,`) (`group_split`, `self_split`, `wide_fused`, `wide`): the
/// host switches both halves start from in place of the fixture's (a fixture carries its
/// maker's; the lab's differ from the World's defaults).
fn replay_switches(x: &mut CudaExplicitBeams) -> anyhow::Result<()> {
    let Ok(list) = std::env::var("RUBBLE_REPLAY_SWITCHES") else { return Ok(()) };
    for item in list.split([',', ':']).filter(|s| !s.is_empty()) {
        let (name, v) = item.split_once('=').ok_or_else(|| anyhow::anyhow!("RUBBLE_REPLAY_SWITCHES: {item} is not name=0|1"))?;
        let on = v == "1";
        match name {
            "group_split" => x.set_group_split(on),
            "self_split" => x.set_self_split(on),
            "wide_fused" => x.set_wide_fused(on),
            // The frame kind: the wide passes (1) or a workgroup a vehicle (0), as the World's
            // coupled wide chooses it for a coupled car (coupled-wide.md).
            "wide" => {
                x.set_wide(on);
            }
            other => anyhow::bail!("RUBBLE_REPLAY_SWITCHES: {other} (group_split, self_split, wide_fused, wide)"),
        }
    }
    println!("replay switches {list} (both halves, before the A/B's switch)");
    Ok(())
}

/// The fixture's own perf flags, with `RUBBLE_REPLAY_PERF_CLEAR` / `_SET` applied to both halves
/// (measurement: a portable fixture carries its maker's flags, so `RUBBLE_PERF_FLAGS` does not
/// reach it; docs/hoisted-detection.md).
/// HOIST_STATS=1: the kept candidates' counters after a half's frames, less the state's (builds, passes
/// reused, passes on the front's own path), the last pass's mode, the backoff left, the record of builds
/// past the room; then the half's frames again from the state, so its end state is as it was.
fn hoist_stats(
    x: &mut CudaExplicitBeams,
    p: &Portable,
    snap: &engine_cuda::CudaSnapshot,
    frames: u32,
    steps: u32,
    on: bool,
    apply: &dyn Fn(&mut CudaExplicitBeams, bool) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    if !std::env::var("HOIST_STATS").is_ok_and(|v| v == "1") {
        return Ok(());
    }
    let ctl = |x: &mut CudaExplicitBeams| -> anyhow::Result<Vec<u32>> {
        let w = x.planner_mut().words;
        let at = w[plan::W_VV_FLEET_NEXT] as usize;
        if at == 0 {
            return Ok(vec![0; plan::FLEET_CTL_WORDS]);
        }
        let nv = p.header.layout.spans.len();
        let end = at + plan::fleet_next_words(nv, w[49] as usize, p.header.layout.total[2] as usize) - plan::fleet_level_words(nv) - plan::fleet_pile_words(nv);
        let next = x.download_words(plan::BIND_NEXT)?;
        Ok(next[end - plan::FLEET_CTL_WORDS..end].to_vec())
    };
    let after = ctl(x)?;
    // (Each owner's box span, the largest axis (flBoxAt: gBeams at W_VV_FLEET_BOX, four records a vehicle).)
    let wb = x.planner_mut().words[plan::W_VV_FLEET_BOX] as usize;
    if wb != 0 {
        let beams: Vec<f32> = bytemuck::cast_slice(&x.download_words(plan::BIND_BEAMS)?).to_vec();
        let spans: Vec<f32> = (0..p.header.layout.spans.len())
            .map(|v| (0..3).map(|k| beams[(wb + 4 * v + 1) * 4 + k] - beams[(wb + 4 * v) * 4 + k]).fold(f32::MIN, f32::max))
            .collect();
        println!("   hoist stats ({}): owner box spans {:?}", if on { "on" } else { "off" }, spans.iter().map(|s| (s * 10.0).round() / 10.0).collect::<Vec<_>>());
    }
    x.restore(snap)?;
    let before = ctl(x)?;
    apply(x, on)?;
    println!(
        "   hoist stats ({}): builds {} reused {} fell {} mode {} wait {} over {} kept {} ({frames} frames)",
        if on { "on" } else { "off" },
        after[5].wrapping_sub(before[5]),
        after[6].wrapping_sub(before[6]),
        after[8].wrapping_sub(before[8]),
        after[0],
        after[3] & 0xFFFF,
        after[4] >> 7,
        // (Pairs kept, summed over the builds.)
        after[7].wrapping_sub(before[7])
    );
    for _ in 0..frames {
        x.frame(steps)?;
    }
    x.wait()?;
    Ok(())
}

/// The A/B's switch `switch` on or off (`--ab-switch`), from the fixture's flags `perf0` and `perf2`.
fn apply_switch(x: &mut CudaExplicitBeams, switch: &str, perf0: u32, perf2: u32, on: bool) -> anyhow::Result<()> {
    match switch {
        s if s.starts_with("perf=") => {
            let mask: u32 = s["perf=".len()..].parse()?;
            x.planner_mut().set_perf_flags(if on { perf0 | mask } else { perf0 & !mask });
        }
        // (The callers' second word, explicit_plan::PERF2_*.)
        s if s.starts_with("perf2=") => {
            let mask: u32 = s["perf2=".len()..].parse()?;
            x.planner_mut().set_perf_flags2(if on { perf2 | mask } else { perf2 & !mask });
        }
        // (The kept candidates on piles: perf2=PERF2_FLEET_KEEP_PILE.)
        "keeppile" => x.planner_mut().set_fleet_keep_pile(on),
        // (Car-against-car detection hoisted: perf2=PERF2_FLEET_HOIST.)
        "hoist" => x.planner_mut().set_fleet_hoist(on),
        "groupsplit" => {
            x.set_group_split(on);
            x.set_self_split(on);
        }
        "selfsplit" => x.set_self_split(on),
        // Surface contact on the fast schedules (the pass as pipelines).
        "surffast" => x.set_surface_fast(on),
        // Vehicle contact's frames without a group on the wide passes.
        "vvwide" => x.planner_mut().set_vv_wide(on),
        // Measurement (time only: the halves differ by design): vehicle contact on
        // against off, where the fleet's own steps run as the wide passes.
        "vv" => x.set_vehicle_contact(on),
        "widelist" => {
            x.set_wide(true);
            x.set_wide_list(on);
        }
        // The kept list alone, unfused, self split off (both halves run the aux pass).
        "widelistu" => x.set_wide_against_frame(on, true),
        // The wide passes without (`wnl`) or with the kept list, unfused, self split off,
        // against the frame kernel (off).
        "wnl" | "wl" => x.set_wide_against_frame(switch == "wl", on),
        "fused" => {
            x.set_wide(true);
            x.set_wide_list(true);
            x.set_wide_fused(on);
        }
        "wide" => {
            x.set_wide(on);
        }
        // A coupled car's frame kind as the World chooses it (coupled-wide.md): on, the
        // planner's own wide choice for the fleet (`FramePlanner::set_coupling` with
        // coupled wide on: the layout's default, big vehicles wide); off, a workgroup a
        // vehicle (coupling on turned wide off, as before). The fixture's coupling header
        // is left as saved.
        "coupledwide" => {
            let wide = x.layout().wide_default;
            x.planner_mut().set_coupled_wide(on);
            x.set_wide(wide);
            x.planner_mut().set_coupling(true);
        }
        // The World's schedule for a lone car: fused aux work and self split on
        // (the lab's), or both off (the World's defaults before 2026-12-01).
        "worldsched" => {
            x.set_wide(true);
            x.set_wide_list(true);
            x.set_wide_fused(on);
            x.set_self_split(on);
        }
        // The lab's schedule (group split, self split, fused aux work on) against the
        // World's defaults before 2026-12-01 (all three off); the kept list on in both.
        "labsched" => {
            x.set_wide(true);
            x.set_wide_list(true);
            x.set_wide_fused(on);
            x.set_self_split(on);
            x.set_group_split(on);
        }
        // The node phase's use of the count pass's hits (the coupling header's bit
        // COUPLING_HITS_OFF clear when on; ring-impact.md).
        "cplhits" => x.set_coupling_header(true, if on { 0 } else { engine_exec::explicit_plan::COUPLING_HITS_OFF })?,
        // The host's own: indirect launches' counts read on the GPU, or read back.
        "devindirect" => x.set_device_indirect(on),
        other => anyhow::bail!("switch {other} is not on this host (perf=MASK, perf2=MASK, keeppile, hoist, groupsplit, selfsplit, surffast, vvwide, vv, widelist, widelistu, wnl, wl, fused, wide, coupledwide, worldsched, labsched, cplhits, devindirect)"),
    }
    Ok(())
}

fn replay_perf_masks(x: &mut CudaExplicitBeams) -> u32 {
    let mut perf0 = x.planner_mut().perf_flags();
    let clear = env_u("RUBBLE_REPLAY_PERF_CLEAR", 0);
    let set = env_u("RUBBLE_REPLAY_PERF_SET", 0);
    // (`RUBBLE_REPLAY_A2=MASK`: the second measurement word on both halves; time only,
    // docs/measurements/car-step-depth.md.)
    let a2 = env_u("RUBBLE_REPLAY_A2", 0);
    if a2 != 0 {
        x.planner_mut().set_ablation2(a2);
        println!("replay measurement word {a2}");
    }
    if clear | set != 0 {
        perf0 = (perf0 & !clear) | set;
        x.planner_mut().set_perf_flags(perf0);
        perf0 = x.planner_mut().perf_flags();
        println!("replay perf flags {perf0} (clear {clear}, set {set})");
    }
    // (PERF_FLEET_HOIST's invariant check and margin: not perf flags, so a fixture's planner does not
    // carry this run's; from the environment, the same on both sides of the A/B.)
    if std::env::var("RUBBLE_FLEET_HOIST_CHECK").as_deref() == Ok("1") {
        x.planner_mut().set_fleet_hoist_check(true);
    }
    if let Some(cm) = std::env::var("RUBBLE_FLEET_HOIST_MARGIN").ok().and_then(|v| v.parse().ok()) {
        x.planner_mut().set_fleet_hoist_margin(cm);
    }
    perf0
}

/// `RUBBLE_REPLAY_SELF_CENSUS`: see the comment at its head (measurement only).
fn self_census(x: &mut CudaExplicitBeams, snap: &engine_cuda::CudaSnapshot, p: &Portable, frames: u32, steps: u32) -> anyhow::Result<()> {
    // Measurement (docs/measurements/car-step-depth.md §8; with tools/car-step-depth's
    // census patch and RUBBLE_REPLAY_A2 holding 2^23): per vehicle over the frames, its
    // member steps, tested triangles, tested-list changes, rests, listed pairs, hits.
    x.restore(snap)?;
    for _ in 0..frames {
        x.frame(steps)?;
    }
    let beams = x.download_words(4)?;
    let nv = p.header.layout.spans.len();
    let base = x.planner_mut().words[91] as usize + p.header.layout.total[0] as usize + 2 * nv;
    let mut sum = [0u64; 8];
    for v in 0..nv {
        let w = &beams[(base + 2 * v) * 4..(base + 2 * v) * 4 + 8];
        let steps = f64::from(w[0].max(1));
        let rests = f64::from(w[4].max(1));
        println!(
            "   census car {v}: steps {} tested tris {:.1} changes {:.2} [a.w {}] | rests {} listed pairs {:.1} hits {:.2} (most {})",
            w[0],
            f64::from(w[1]) / steps,
            f64::from(w[2]) / steps,
            w[3],
            w[4],
            f64::from(w[5]) / rests,
            f64::from(w[6]) / rests,
            w[7]
        );
        for k in 0..8 {
            sum[k] = if k == 7 { sum[k].max(u64::from(w[k])) } else { sum[k] + u64::from(w[k]) };
        }
    }
    let (s, r) = (sum[0].max(1) as f64, sum[4].max(1) as f64);
    println!(
        "   census all {nv} cars a car-step: tested tris {:.1} changes {:.2} listed pairs {:.1} hits {:.2} (most a step {})",
        sum[1] as f64 / s,
        sum[2] as f64 / s,
        sum[5] as f64 / r,
        sum[6] as f64 / r,
        sum[7]
    );
    Ok(())
}

/// Measurement only (time; results then differ by design): `RUBBLE_REPLAY_COUPLING=empty`
/// leaves the rigid coupling on with no proxy bodies or shapes in any vehicle's region
/// (its per-step phases and barriers run, over nothing); `off` turns the coupling off
/// (its `on` word 0: the frame as with no proxies); `far` and `idle` below. Unset: the
/// fixture as saved.
fn coupling_measure(mut p: Portable) -> Portable {
    // `RUBBLE_REPLAY_CPL_BITS=MASK`: the coupling header's switch bits set (the same
    // results: 64 node ranges off as in browsers, 128 the candidate list off, 256 and 512
    // its test skins, 1024 the folded step off).
    if let Some(bits) = std::env::var("RUBBLE_REPLAY_CPL_BITS").ok().and_then(|v| v.parse::<u32>().ok()) {
        let at = p.header.layout.coupling_on_offset() as usize;
        let misc = &mut p.bindings[engine_exec::explicit_plan::BIND_MISC as usize];
        let on = u32::from_le_bytes(misc[at..at + 4].try_into().unwrap());
        misc[at..at + 4].copy_from_slice(&(on | bits).to_le_bytes());
        println!("replay measurement: coupling header {on:#x} | {bits}");
    }
    let (Ok(how), Some(c)) = (std::env::var("RUBBLE_REPLAY_COUPLING"), p.header.layout.coupling) else {
        return p;
    };
    let misc = &mut p.bindings[engine_exec::explicit_plan::BIND_MISC as usize];
    let word = |m: &[u8], rec: u32, i: u32| -> u32 {
        let at = (rec * 16 + 4 * i) as usize;
        u32::from_le_bytes(m[at..at + 4].try_into().unwrap())
    };
    // `far`: every proxy body 1 km up (no node reaches a shape: the shapes' per-step
    // bookkeeping without their tests); `idle`: only the bodies none of whose shapes took
    // an impulse in the saved window (those near the car that it did not touch).
    if how == "census" {
        census(&p, c);
        return p;
    }
    if how == "far" || how == "idle" {
        for v in 0..c.vehicles {
            let (nb, ns) = (word(misc, c.vehicle(v), 0), word(misc, c.vehicle(v), 1));
            let mut touched = vec![false; nb as usize];
            for k in 0..ns {
                let j = word(misc, c.shape(v, k), 1) as usize;
                let imp = (0..3).any(|i| f32::from_bits(word(misc, c.shape(v, k) + 4, i)) != 0.0);
                if imp && j < touched.len() {
                    touched[j] = true;
                }
            }
            let moved = (0..nb).filter(|&j| how == "far" || !touched[j as usize]).collect::<Vec<_>>();
            for &j in &moved {
                let at = (c.body(v, j) * 16 + 4) as usize;
                let y = f32::from_le_bytes(misc[at..at + 4].try_into().unwrap()) + 1000.0;
                misc[at..at + 4].copy_from_slice(&y.to_le_bytes());
            }
            println!("replay measurement: vehicle {v}: {nb} proxy bodies, {ns} shapes, {} touched, {} moved 1 km up", touched.iter().filter(|t| **t).count(), moved.len());
        }
        return p;
    }
    match how.as_str() {
        "empty" => {
            for v in 0..c.vehicles {
                let at = c.vehicle(v) as usize * 16;
                misc[at..at + 8].fill(0);
            }
        }
        "off" => {
            let at = p.header.layout.coupling_on_offset() as usize;
            misc[at..at + 4].fill(0);
        }
        other => panic!("RUBBLE_REPLAY_COUPLING={other}: empty, off, far, idle or census"),
    }
    println!("replay measurement: coupling {how}");
    p
}

/// `RUBBLE_REPLAY_COUPLING=census`: the saved moment's node–shape pairs on the CPU (the
/// state unchanged; `engine_exec::explicit_plan::coupling::census`).
fn census(p: &Portable, c: engine_exec::explicit_plan::CouplingLayout) {
    use engine_exec::explicit_plan::{BIND_MISC, BIND_NODES};
    let words = |b: u32| -> Vec<u32> { p.bindings[b as usize].chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect() };
    let all = engine_exec::explicit_plan::coupling::census::census(&c, &p.header.layout.spans, &words(BIND_MISC), &words(BIND_NODES));
    for (v, n) in all.iter().enumerate() {
        println!("census vehicle {v}: {n:?}");
    }
}
