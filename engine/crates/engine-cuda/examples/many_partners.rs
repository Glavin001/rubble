//! `levels_once_offsets_gpu`'s nine-cars-driven-together scene on CUDA (hit-application.md):
//! each frame timed, with the levels once (the slot table) and with the older levels path,
//! every frame's kernel status read (a loop past its cap or the frame's pass budget fails
//! the frame: run with `RUBBLE_LOOP_BUDGET=N` small to see a runaway as that error, not a
//! hang), and every frame's state compared between the two paths (the plan's records
//! masked). `FRAMES` (default 40), `STEPS` (default 17).
use engine_cuda::CudaExplicitBeams;
use engine_exec::explicit_plan::{PERF_LEVELS_ONCE, PERF_LEVELS_ONCE_OFFSETS, VV_RECS};
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};
use engine_softbody_authoring::authoring::{build, style, BuildParams, Resolution};
use glam::Vec3;
use std::time::Instant;

fn sedan(text: &str, at: Vec3, vel: Vec3, off: f32) -> ExplicitBeams {
    let settings = ExplicitBeamsSettings { drag: false, turbulence: false, ..Default::default() };
    let mut s = ExplicitBeams::from_truck_config(text, None, at, vel, settings).expect("spawn");
    let low = s.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    for n in &mut s.nodes {
        n.pos.y += 0.02 - low;
    }
    s.roll_tyres(vel);
    if off > 0.0 {
        s.contact_offset = vec![off; s.nodes.len()];
    }
    s.finish();
    s
}

fn env_u(k: &str, d: u32) -> u32 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn main() -> anyhow::Result<()> {
    let text = build(&style("sedan").unwrap(), &BuildParams { resolution: Resolution::Low, ..Default::default() }).map_err(anyhow::Error::msg)?.truck;
    let probe = sedan(&text, Vec3::ZERO, Vec3::ZERO, 0.0);
    let span = |f: fn(&Vec3) -> f32| probe.nodes.iter().fold((f32::MAX, f32::MIN), |(l, h), n| (l.min(f(&n.pos)), h.max(f(&n.pos))));
    let ((x0, x1), (z0, z1)) = (span(|p| p.x), span(|p| p.z));
    let (px, pz) = (x1 - x0 + 0.15, z1 - z0 + 0.15);
    let fleet: Vec<ExplicitBeams> = (0..9)
        .map(|i| {
            let (a, b) = ((i % 3) as f32 - 1.0, (i / 3) as f32 - 1.0);
            let to = Vec3::new(-a, 0.0, -b);
            let v = if to.length() > 0.0 { to.normalize() * 8.0 } else { Vec3::ZERO };
            sedan(&text, Vec3::new(a * px, 0.0, b * pz), v, 0.04)
        })
        .collect();
    let (frames, steps) = (env_u("FRAMES", 40), env_u("STEPS", 17));
    let mut x = CudaExplicitBeams::new(&fleet)?;
    x.set_vehicle_contact(true);
    x.set_wide(false);
    x.set_group_split(true);
    x.set_self_split(true);
    let flags = x.planner_mut().perf_flags();
    let mask = PERF_LEVELS_ONCE | PERF_LEVELS_ONCE_OFFSETS;
    println!("{} on {}: {frames} frames of {steps} steps, flags {flags:#x}", fleet.len(), x.device_name());
    let plan = {
        let at = x.planner_mut().words[43] as usize * 4;
        at..at + fleet.len() * VV_RECS * 4
    };
    let masked = |mut w: Vec<(&'static str, Vec<u32>)>| {
        for (name, v) in &mut w {
            if *name == "misc" && plan.end <= v.len() {
                v[plan.clone()].fill(0);
            }
        }
        w
    };
    let mut bad = 0;
    for f in 0..frames {
        let snap = x.snapshot()?;
        let mut ms = [0.0f64; 2];
        let mut words = Vec::new();
        for (side, on) in [(0usize, false), (1, true)] {
            x.restore(&snap)?;
            x.planner_mut().set_perf_flags(if on { flags | mask } else { flags & !mask });
            let t = Instant::now();
            x.frame(steps)?;
            if let Err(e) = x.wait() {
                println!("frame {f} ({}): kernel status: {e}", if on { "levels once" } else { "older path" });
                std::process::exit(2);
            }
            ms[side] = t.elapsed().as_secs_f64() * 1e3;
            words.push(masked(x.state_words()?));
        }
        let diff: Vec<String> = words[0]
            .iter()
            .zip(&words[1])
            .filter_map(|((n, a), (_, b))| a.iter().zip(b).position(|(p, q)| p != q).map(|i| format!("{n}[{i}]")))
            .collect();
        bad += usize::from(!diff.is_empty());
        println!("frame {f}: older {:.2} ms, levels once {:.2} ms{}", ms[0], ms[1], if diff.is_empty() { String::new() } else { format!(", DIFFER {diff:?}") });
    }
    println!("done: {bad} frames differ");
    std::process::exit(i32::from(bad > 0));
}
