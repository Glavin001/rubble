//! Old against new on the CUDA host, from one state: a scenario, two (or more) switch
//! settings, every state word compared bit for bit between them, each against the CPU
//! reference within the parity tests' tolerances, and per-kernel GPU timings.
//! Device code is built locally (engine-cuda's build.rs: Slang → CUDA → fatbin), so a
//! Modal GPU only runs it (seconds); `engine/tools/modal/gpu_run.sh` ships it.
//!
//! ```text
//! cargo run --release -p engine-cuda --example explicit_ab -- \
//!     --scenario contact --count 8 --frames 30 --a pair_reuse=0 --b pair_reuse=0.02
//! cargo run --release -p engine-cuda --example explicit_ab -- --spec ab.json
//! ```
//! Scenario (`--scenario` / "scenario"):
//! - `parked`: one car at rest on the ground;
//! - `crash`: one car at 56 km/h into a static wall;
//! - `tumble`: one car dropped 1.5 m, pitched and rolled, spinning (a mountain-like tumble);
//! - `apart`: `count` cars side by side, 6 m apart, rolling at 10 m/s (no contact);
//! - `contact`: `count` cars nose to tail, alternate ones driving into the next at 8 m/s;
//! - `overlimit`: a chain of `count` (at least VV_PART + 2) cars rear-ended into one
//!   contact group larger than the small groups' limit (the big-group module).
//!
//! `--car procedural` (default: the parity tests' crash sedan) | `repo` (the
//! repository's `rubble_sedan_ror.truck`) | a JBeam export directory (`files.json`,
//! `*.jbeam`, `*.pc`; `@sedan` with gpu_run.sh). `--at S`: the CPU reference runs S
//! seconds first and both hosts start from its state (a crash or tumble mid-way).
//! `--frames F` (default 30) of `--steps N` (default 17: 120 fps at 2 kHz).
//!
//! Switches (`--a` / `--b` / `--c` ..., `k=v,k2=v2`; JSON: "variants": [{"name",
//! "switches": {k: v}}]), each applied to a host of its own built from the same state:
//! - `pair_reuse=M`: the self-collision pair list's reuse margin in metres (0: list
//!   every step);
//! - `vv_grid=0|1`: vehicle contact's candidate grid;
//! - `wide=0|1`: the wide passes (several workgroups a vehicle) where the fleet allows;
//! - `contact=0|1`: vehicle contact; `contact_margin=M` (metres);
//! - `group_split=0|1`, `group_split_tests=0|1`, `self_split=0|1`, `wide_list=0|1`,
//!   `wide_fused=0|1`: the split paths (engine_exec's frame schedule; their modules must
//!   be in the build: `ENGINE_CUDA_EXPLICIT_MODULES`, `explicit_beams_split_*`,
//!   `explicit_beams_selfsplit_*`);
//! - `env.NAME=V`: an environment variable set while that variant's host is built
//!   (switches the plan reads at upload, e.g. `env.RUBBLE_PAIR_REUSE=0`);
//! - `param.W=V`: the planner's parameter word W (a switch that is a word, e.g. a
//!   branch's `W_BEAM_ORDER`).
//!
//! Not on this host (rejected with the reason): `coupling_list`, `coupling_fold`,
//! `piece_windows` (the scenarios have no World coupling or piece labels), `ablate`
//! (no ablation modules are built for CUDA).
//!
//! Exit status: 0 when every variant is bit for bit the first and each is within the
//! CPU tolerance; 1 otherwise (the first differing words are printed).

use engine_cuda::CudaExplicitBeams;
use engine_exec::explicit_plan::VV_PART;
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, StaticBox};
use engine_softbody::explicit_contact::ExplicitBeamsWorld;
use engine_softbody::procedural::{car_truck_bare, CarParams};
use glam::{Quat, Vec3};
use serde_json::{json, Value};

fn arg(k: &str) -> Option<String> {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned())
}

fn kv(spec: &str) -> serde_json::Map<String, Value> {
    let mut m = serde_json::Map::new();
    for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (k, v) = part.split_once('=').unwrap_or((part, "1"));
        m.insert(k.to_string(), Value::String(v.to_string()));
    }
    m
}

/// The run's description: `--spec FILE` (JSON) or the flags.
fn spec() -> anyhow::Result<Value> {
    if let Some(path) = arg("--spec") {
        return Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?);
    }
    let mut variants = Vec::new();
    for (i, flag) in ["--a", "--b", "--c", "--d"].iter().enumerate() {
        if let Some(s) = arg(flag) {
            let name = ["a", "b", "c", "d"][i];
            variants.push(json!({ "name": name, "switches": kv(&s) }));
        }
    }
    if variants.is_empty() {
        variants = vec![json!({ "name": "a", "switches": {} }), json!({ "name": "same", "switches": {} })];
    }
    Ok(json!({
        "scenario": arg("--scenario").unwrap_or_else(|| "parked".into()),
        "car": arg("--car").unwrap_or_else(|| "procedural".into()),
        "count": arg("--count").map(|c| c.parse::<u64>().unwrap()),
        "frames": arg("--frames").map_or(30, |f| f.parse::<u64>().unwrap()),
        "steps": arg("--steps").map_or(17, |f| f.parse::<u64>().unwrap()),
        "at": arg("--at").map_or(0.0, |f| f.parse::<f64>().unwrap()),
        "variants": variants,
    }))
}

fn settings() -> ExplicitBeamsSettings {
    ExplicitBeamsSettings { turbulence: false, ..Default::default() }
}

/// One car at the origin, its lowest node 1 cm above the ground.
fn car(kind: &str) -> anyhow::Result<ExplicitBeams> {
    let mut c = match kind {
        "procedural" => {
            let text = car_truck_bare(&CarParams { minimass: 10.0, ..CarParams::sedan() });
            ExplicitBeams::from_truck(&text, Vec3::ZERO, Vec3::ZERO, settings()).map_err(anyhow::Error::msg)?
        }
        "repo" => {
            let text = std::fs::read_to_string(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../docs/explicit-beams-acceptance/vehicles/rubble_sedan_ror.truck"
            ))?;
            ExplicitBeams::from_truck(&text, Vec3::ZERO, Vec3::ZERO, settings()).map_err(anyhow::Error::msg)?
        }
        dir => {
            let dir = std::path::Path::new(dir);
            let list: Vec<String> = serde_json::from_str(&std::fs::read_to_string(dir.join("files.json"))?)?;
            let mut texts = Vec::new();
            let mut pc = None;
            for f in &list {
                if f.ends_with(".jbeam") {
                    texts.push((f.clone(), std::fs::read_to_string(dir.join(f))?));
                } else if f.ends_with(".pc") {
                    pc = Some(std::fs::read_to_string(dir.join(f))?);
                }
            }
            let refs: Vec<(&str, &str)> = texts.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
            let desc = engine_softbody::jbeam::load_jbeam(&refs, pc.as_deref()).map_err(anyhow::Error::msg)?;
            // As the ring page loads a JBeam car (engine-world-wasm ring_drive.rs,
            // jbeam_vehicle_on with raycast wheels: from_desc_jbeam_raycast, which also
            // attaches the drive), with the page's settings: the car the page times.
            let s = ExplicitBeamsSettings { fast_inv_sqrt: true, ..Default::default() };
            let c = ExplicitBeams::from_desc_jbeam_raycast(&desc, Vec3::ZERO, Vec3::ZERO, s).map_err(anyhow::Error::msg)?.0;
            println!(
                "car {}: nodes {} beams {} triangles {} slide nodes {} (wings {} commands {} brakes {} shocks2 {} triggers {})",
                dir.display(),
                c.nodes.len(),
                c.beams.len(),
                c.triangles.len(),
                c.slides.len(),
                c.wings.len(),
                c.commands.len(),
                c.brakes.len(),
                c.shocks2.len(),
                c.triggers.len()
            );
            c
        }
    };
    let low = c.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    for n in &mut c.nodes {
        n.pos.y += 0.01 - low;
    }
    Ok(c)
}

fn moved(c: &ExplicitBeams, by: Vec3, vel: Vec3) -> ExplicitBeams {
    let mut c = c.clone();
    for n in &mut c.nodes {
        n.pos += by;
        n.vel = vel;
    }
    if vel.length() > 0.0 {
        c.roll_tyres(vel);
    }
    c
}

fn z_extent(c: &ExplicitBeams) -> (f32, f32) {
    c.nodes.iter().fold((f32::MAX, f32::MIN), |(a, b), n| (a.min(n.pos.z), b.max(n.pos.z)))
}

fn scenario(name: &str, base: &ExplicitBeams, count: Option<usize>) -> anyhow::Result<Vec<ExplicitBeams>> {
    let (z0, z1) = z_extent(base);
    let len = z1 - z0;
    Ok(match name {
        "parked" => vec![base.clone()],
        "crash" => {
            let v = Vec3::new(0.0, 0.0, 56.0 / 3.6);
            let mut c = moved(base, Vec3::ZERO, v);
            c.boxes.push(StaticBox::centered(Vec3::new(0.0, 1.0, z1 + 0.05 + 1.0), Vec3::new(3.0, 2.0, 1.0)));
            vec![c]
        }
        "tumble" => {
            let mut c = base.clone();
            let centre = c.nodes.iter().map(|n| n.pos).sum::<Vec3>() / c.nodes.len() as f32;
            let q = Quat::from_rotation_x(0.5) * Quat::from_rotation_z(0.7);
            let spin = Vec3::new(2.0, 0.5, 3.0);
            for n in &mut c.nodes {
                let r = q * (n.pos - centre);
                n.pos = centre + r + Vec3::new(0.0, 1.5, 0.0);
                n.vel = Vec3::new(0.0, -2.0, 6.0) + spin.cross(r);
            }
            vec![c]
        }
        "apart" => {
            let v = Vec3::new(0.0, 0.0, 10.0);
            (0..count.unwrap_or(8)).map(|i| moved(base, Vec3::new(6.0 * i as f32, 0.0, 0.0), v)).collect()
        }
        "contact" => (0..count.unwrap_or(8))
            .map(|i| {
                let v = if i % 2 == 0 { Vec3::new(0.0, 0.0, 8.0) } else { Vec3::ZERO };
                moved(base, Vec3::new(0.0, 0.0, i as f32 * (len + 0.4)), v)
            })
            .collect(),
        "overlimit" => {
            let n = count.unwrap_or(VV_PART + 2).max(VV_PART + 2);
            (0..n)
                .map(|i| {
                    let v = if i == 0 { Vec3::new(0.0, 0.0, 14.0) } else { Vec3::ZERO };
                    moved(base, Vec3::new(0.0, 0.0, i as f32 * (len + 0.3)), v)
                })
                .collect()
        }
        // Car 1 starts 0.3 m behind parked car 0 (a group {0, 1}: rank 1), backs away at
        // 4 m/s (alone: on the solo frame with solo singletons), then meets car 2 coming
        // at 2 m/s from 12 m behind (a group {1, 2}: rank 0, another partner); car 3 alone.
        "rejoin" => vec![
            moved(base, Vec3::new(0.0, 0.0, len + 0.3), Vec3::ZERO),
            moved(base, Vec3::ZERO, Vec3::new(0.0, 0.0, -4.0)),
            moved(base, Vec3::new(0.0, 0.0, -(len + 12.0)), Vec3::new(0.0, 0.0, 2.0)),
            moved(base, Vec3::new(10.0, 0.0, 0.0), Vec3::ZERO),
        ],
        // `count` cars in columns 6 m apart: in the even columns a rear-end pair (a group),
        // in the odd ones two lone cars 8 m apart rolling at 10 m/s (some alone, some not).
        "mixed" => (0..count.unwrap_or(8))
            .map(|i| {
                let col = (i / 2) as f32 * 6.0;
                match ((i / 2) % 2, i % 2) {
                    (0, 0) => moved(base, Vec3::new(col, 0.0, len + 0.3), Vec3::ZERO),
                    (0, _) => moved(base, Vec3::new(col, 0.0, 0.0), Vec3::new(0.0, 0.0, 8.0)),
                    (_, k) => moved(base, Vec3::new(col, 0.0, k as f32 * (len + 8.0)), Vec3::new(0.0, 0.0, 10.0)),
                }
            })
            .collect(),
        other => anyhow::bail!("unknown scenario {other} (parked, crash, tumble, apart, contact, overlimit, rejoin, mixed)"),
    })
}

/// A host for `fleet` with `switches` applied; `env.*` are set while it is built.
fn host(fleet: &[ExplicitBeams], switches: &serde_json::Map<String, Value>) -> anyhow::Result<CudaExplicitBeams> {
    let s = |v: &Value| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string());
    let mut set = Vec::new();
    for (k, v) in switches {
        if let Some(name) = k.strip_prefix("env.") {
            set.push((name.to_string(), std::env::var(name).ok()));
            std::env::set_var(name, s(v));
        }
    }
    let built = CudaExplicitBeams::new(fleet);
    for (name, old) in set {
        match old {
            Some(o) => std::env::set_var(&name, o),
            None => std::env::remove_var(&name),
        }
    }
    let mut g = built?;
    for (k, v) in switches {
        let v = s(v);
        let on = || v != "0";
        match k.as_str() {
            k if k.starts_with("env.") => {}
            // A parameter word by index (a switch that is a planner word, e.g. a
            // stream branch's W_BEAM_ORDER: `param.96=0`).
            k if k.starts_with("param.") => {
                let w: usize = k["param.".len()..].parse()?;
                g.planner_mut().words[w] = v.parse()?;
            }
            "pair_reuse" => g.set_pair_reuse_margin(v.parse()?),
            "vv_grid" => g.set_vv_grid(on())?,
            "wide" => {
                g.set_wide(on());
            }
            "contact" => g.set_vehicle_contact(on()),
            // The split paths (engine_exec's frame schedule): bit for bit against off.
            "group_split" => g.set_group_split(on()),
            "group_split_tests" => g.set_group_split_tests(on()),
            "self_split" => g.set_self_split(on()),
            "wide_list" => g.set_wide_list(on()),
            "wide_fused" => g.set_wide_fused(on()),
            "contact_margin" => g.planner_mut().set_contact_margin(v.parse()?),
            "coupling_list" | "coupling_fold" | "piece_windows" => anyhow::bail!(
                "{k}: the World coupling's switch; these scenarios have no coupling proxies (run it \
                 through the WebGPU route: vehicle_lab --ab-switch)"
            ),
            "ablate" => anyhow::bail!("ablate: no EB_ABLATE modules are built for CUDA (WebGPU route only)"),
            other => anyhow::bail!("unknown switch {other}"),
        }
    }
    Ok(g)
}

fn rms_max(a: &[Vec3], b: &[Vec3]) -> (f32, f32) {
    let mut sum = 0.0f64;
    let mut max = 0.0f32;
    for (p, q) in a.iter().zip(b) {
        let d = p.distance(*q);
        sum += f64::from(d).powi(2);
        max = max.max(d);
    }
    ((sum / a.len().max(1) as f64).sqrt() as f32, max)
}

/// `words` with the plan's marks that differ by design between the solo-singletons
/// settings (`env.RUBBLE_SOLO_SINGLETONS`) cleared, as the lab's and explicit_replay's
/// plan records are kept outside their verdicts:
/// * every vehicle's VV_FLAGS.y (record 4): 1 stepped in a contact group, 0 on the solo
///   frame;
/// * VV_MEMBER.x (record 5, a member's rank in its group) only of a vehicle on the solo
///   frame (its .y 0). A group's step writes its members' ranks before reading any, so a
///   member's rank is compared; a lone vehicle keeps the rank it left its group with,
///   where a group of one gets 0 (the `rejoin` scenario: alone, then a member again with
///   another rank and partner, every frame compared).
fn member_marks_masked(g: &mut CudaExplicitBeams, nv: usize) -> anyhow::Result<Vec<(&'static str, Vec<u32>)>> {
    let mut words = g.state_words()?;
    let recs: Vec<(usize, usize)> = (0..nv)
        .map(|v| (g.planner_mut().vv_record(v as u32, 4) as usize * 4 + 1, g.planner_mut().vv_record(v as u32, 5) as usize * 4))
        .collect();
    for (name, w) in &mut words {
        if *name == "misc" {
            for &(flag, rank) in &recs {
                if rank < w.len() && w[flag] == 0 {
                    w[rank] = 0;
                }
                if flag < w.len() {
                    w[flag] = 0;
                }
            }
        }
    }
    Ok(words)
}

/// Vehicle `v`'s (member mark, rank): VV_FLAGS.y and VV_MEMBER.x.
fn mark_rank(g: &mut CudaExplicitBeams, v: u32) -> anyhow::Result<(u32, u32)> {
    let (flag, rank) = (g.planner_mut().vv_record(v, 4) as usize * 4 + 1, g.planner_mut().vv_record(v, 5) as usize * 4);
    let words = g.state_words()?;
    let misc = &words.iter().find(|(n, _)| *n == "misc").expect("misc").1;
    Ok((misc[flag], misc[rank]))
}

/// The gap between two vehicles' node boxes (0 when they overlap).
fn box_gap(a: &[Vec3], b: &[Vec3]) -> f32 {
    let bx = |p: &[Vec3]| p.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), q| (l.min(*q), h.max(*q)));
    let ((la, ha), (lb, hb)) = (bx(a), bx(b));
    (la - hb).max(lb - ha).max(Vec3::ZERO).length()
}

/// The `rejoin` scenario's frames, each state compared with the first variant's: per frame
/// the masked words and car 1's (mark, rank, gap to car 0, gap to car 2).
fn rejoin_frames(g: &mut CudaExplicitBeams, frames: u32, steps: u32) -> anyhow::Result<(Vec<Vec<(&'static str, Vec<u32>)>>, Vec<(u32, u32, f32, f32)>)> {
    let (mut states, mut track) = (Vec::new(), Vec::new());
    for _ in 0..frames {
        g.frame(steps)?;
        g.wait()?;
        states.push(member_marks_masked(g, 4)?);
        let (m, r) = mark_rank(g, 1)?;
        let p = g.positions()?;
        track.push((m, r, box_gap(&p[0], &p[1]), box_gap(&p[1], &p[2])));
    }
    Ok((states, track))
}

/// Whether car 1 was in a group with car 0, then alone, then in a group with car 2 (the
/// gaps against the 1 m contact margin) with another rank (from a run with solo
/// singletons on: there a lone vehicle's mark is 0).
fn rejoined(track: &[(u32, u32, f32, f32)]) -> Option<String> {
    let first = track.first()?;
    let left = track.iter().position(|t| t.2 > 1.5)?;
    let back = left + track[left..].iter().position(|t| t.3 < 0.5)?;
    let alone = track[left..back].iter().any(|t| t.0 == 0);
    let last = track.last()?;
    (first.0 == 1 && alone && last.0 == 1 && last.1 != first.1 && last.3 < 1.0).then(|| {
        format!("car 1: rank {} in a group with car 0, alone from frame {left}, a member again with car 2 from frame {back} with rank {}", first.1, last.1)
    })
}

fn first_diff(a: &[(&str, Vec<u32>)], b: &[(&str, Vec<u32>)]) -> Option<String> {
    for ((name, x), (_, y)) in a.iter().zip(b) {
        if x.len() != y.len() {
            return Some(format!("{name}: {} words against {}", x.len(), y.len()));
        }
        let diff: Vec<usize> = (0..x.len()).filter(|&i| x[i] != y[i]).collect();
        if !diff.is_empty() {
            let at: Vec<String> =
                diff.iter().take(4).map(|&i| format!("[{i}] {:#x} / {:#x}", x[i], y[i])).collect();
            return Some(format!("{name}: {} of {} words differ: {}", diff.len(), x.len(), at.join(", ")));
        }
    }
    None
}

/// The modules a fleet's host loads (as `CudaExplicitBeams::with_coupling` picks them).
fn modules_for(fleet: &[ExplicitBeams]) -> Vec<&'static str> {
    use engine_exec::explicit_plan::{ExplicitUpload, Kernel, VV_PASSES, WIDE_PASSES};
    let l = ExplicitUpload::new(fleet, None).layout;
    let mut k = vec![Kernel::Frame, Kernel::Solo, Kernel::Contact, Kernel::ContactBig];
    k.extend((0..VV_PASSES.len()).map(Kernel::Vv));
    if l.wide_ok {
        k.extend((0..WIDE_PASSES.len()).map(Kernel::Wide));
    }
    let mut names: Vec<&'static str> = k.into_iter().map(|k| k.module_for(l.aero, l.lanes, l.surface)).collect();
    names.dedup();
    names
}

fn main() -> anyhow::Result<()> {
    let spec = spec()?;
    // `--modules` (no GPU): the modules this run loads, comma-separated, for
    // ENGINE_CUDA_EXPLICIT_MODULES (a build of only those is minutes, not an hour).
    if std::env::args().any(|a| a == "--modules") {
        let base = car(spec["car"].as_str().unwrap_or("procedural"))?;
        let fleet = scenario(
            spec["scenario"].as_str().unwrap_or("parked"),
            &base,
            spec["count"].as_u64().map(|c| c as usize),
        )?;
        println!("{}", modules_for(&fleet).join(","));
        return Ok(());
    }
    anyhow::ensure!(
        CudaExplicitBeams::available(),
        "no CUDA device or no embedded device code (build with nvcc; run on an NVIDIA GPU)"
    );
    let get = |k: &str| spec.get(k).cloned().unwrap_or(Value::Null);
    let name = get("scenario").as_str().unwrap_or("parked").to_string();
    let car_kind = get("car").as_str().unwrap_or("procedural").to_string();
    let frames = get("frames").as_u64().unwrap_or(30) as u32;
    let steps = get("steps").as_u64().unwrap_or(17) as u32;
    let at = get("at").as_f64().unwrap_or(0.0);
    let count = get("count").as_u64().map(|c| c as usize);
    let variants = get("variants").as_array().cloned().unwrap_or_default();
    anyhow::ensure!(!variants.is_empty(), "no variants");

    let base = car(&car_kind)?;
    let fleet = scenario(&name, &base, count)?;
    let mut cpu = ExplicitBeamsWorld::new(fleet);
    let prefix = (at * 2000.0 / f64::from(steps)).round() as u32;
    for _ in 0..prefix {
        cpu.frame(steps);
    }
    let start = cpu.vehicles.clone();
    println!(
        "scenario {name}: {} × {car_kind} ({} nodes, {} beams each), from t = {:.3} s, {frames} frames of {steps} steps",
        start.len(),
        start[0].nodes.len(),
        start[0].beams.len(),
        f64::from(prefix * steps) / 2000.0
    );
    let t_cpu = std::time::Instant::now();
    for _ in 0..frames {
        cpu.frame(steps);
    }
    println!("CPU reference: {:.2} s", t_cpu.elapsed().as_secs_f64());

    let mut first: Option<Vec<(&'static str, Vec<u32>)>> = None;
    let mut ok = true;
    // (The rejoin scenario: the first variant's state every frame, and whether a variant
    // saw the case.)
    let mut rejoin_states: Option<Vec<Vec<(&'static str, Vec<u32>)>>> = None;
    let mut rejoin_seen = false;
    for v in &variants {
        let vname = v.get("name").and_then(Value::as_str).unwrap_or("?").to_string();
        let switches = v.get("switches").and_then(Value::as_object).cloned().unwrap_or_default();
        let mut g = host(&start, &switches)?;
        let snap = g.snapshot()?;
        let t = std::time::Instant::now();
        if name == "rejoin" {
            let (states, track) = rejoin_frames(&mut g, frames, steps)?;
            if let Some(seq) = &rejoin_states {
                let d = states.iter().zip(seq).enumerate().find_map(|(f, (a, b))| first_diff(b, a).map(|d| format!("frame {f}: {d}")));
                println!("  rejoin, every frame against the first variant: {}", d.as_deref().unwrap_or("bit for bit"));
                ok &= d.is_none();
            } else {
                rejoin_states = Some(states);
            }
            let happened = rejoined(&track);
            println!("  rejoin case: {}", happened.as_deref().unwrap_or("not seen in this variant"));
            // Car 1 every 10 frames: (mark, rank, gap to car 0, gap to car 2).
            let every: Vec<String> = track.iter().step_by(10).map(|t| format!("({},{},{:.2},{:.2})", t.0, t.1, t.2, t.3)).collect();
            println!("  car 1 every 10 frames: {}", every.join(" "));
            rejoin_seen |= happened.is_some();
        } else {
            for _ in 0..frames {
                g.frame(steps)?;
            }
        }
        g.wait()?;
        let wall = t.elapsed().as_secs_f64() * 1e3 / f64::from(frames);
        let words = member_marks_masked(&mut g, cpu.vehicles.len())?;
        // Again from the snapshot, timed: GPU time a frame, and per kernel.
        g.restore(&snap)?;
        g.enable_frame_timing(frames);
        g.set_phase_timing(true);
        for _ in 0..frames {
            g.frame(steps)?;
        }
        let ft = g.frame_times_ms()?;
        let phases = g.phase_times_ms()?;
        g.set_phase_timing(false);
        let again = member_marks_masked(&mut g, cpu.vehicles.len())?;
        let repeat = first_diff(&words, &again);
        // Against the CPU reference.
        let gp = g.positions()?;
        let gb = g.beams()?;
        let mut worst = (0.0f32, 0.0f32);
        let mut damage = Vec::new();
        let mut within = true;
        for (k, veh) in cpu.vehicles.iter().enumerate() {
            let (rms, max) = rms_max(&veh.positions(), &gp[k]);
            worst = (worst.0.max(rms), worst.1.max(max));
            let (cb, cbent) = veh.damage();
            let gbk = gb[k].iter().filter(|b| b.broken).count();
            let gbent = gb[k].iter().filter(|b| b.bent()).count();
            let close = |a: usize, b: usize| (a as f32 - b as f32).abs() <= 0.15 * a.max(b) as f32 + 3.0;
            within &= close(cb, gbk) && close(cbent, gbent);
            damage.push(format!("{cb}/{gbk} broken, {cbent}/{gbent} bent"));
        }
        // Rest: positions within the parity test's tolerance; motion: damage counts.
        if name == "parked" {
            within &= worst.0 < 3e-3 && worst.1 < 1e-2;
        }
        ok &= within && repeat.is_none();
        let frame_ms = ft.iter().sum::<f64>() / ft.len().max(1) as f64;
        println!(
            "[{vname}] {switches:?}\n  CPU vs GPU: position rms {:.3} mm, max {:.3} mm; damage CPU/GPU per car: {}; within tolerance: {within}",
            worst.0 * 1e3,
            worst.1 * 1e3,
            damage.join("; ")
        );
        println!(
            "  timing: {frame_ms:.3} ms GPU a frame (events), {wall:.3} ms wall a frame; rerun from snapshot bit for bit: {}",
            repeat.as_deref().unwrap_or("yes")
        );
        println!("  frames on a split path: {}; argument reads (waits): {}", g.split_frames, g.args_syncs);
        println!(
            "  per kernel (ms over {frames} frames, launches): {}",
            phases.iter().map(|(k, ms, n)| format!("{k} {ms:.2}×{n}")).collect::<Vec<_>>().join(", ")
        );
        match &first {
            None => first = Some(words),
            Some(f) => match first_diff(f, &words) {
                None => println!("  bit for bit against [{}]: yes (every state word)", variants[0]["name"].as_str().unwrap_or("a")),
                Some(d) => {
                    ok = false;
                    println!("  bit for bit against the first variant: NO, {d}");
                }
            },
        }
    }
    if name == "rejoin" && !rejoin_seen {
        println!("rejoin: the case did not happen (no variant with solo singletons saw car 1 leave and rejoin with another rank)");
        ok = false;
    }
    println!("verdict: {}", if ok { "PASS" } else { "FAIL" });
    std::process::exit(if ok { 0 } else { 1 });
}
