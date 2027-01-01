//! How long the GPU takes over each 1/60 s of a crash (a frame of 33 or 34 steps at 2 kHz), with nothing drawn:
//! `crash_pace_cuda [--car local:kit_midsize/kit_midsize.pc] [--speed 56] [--contact discrete] [--surface 0|1]
//! [--runs 3] [--seconds 1] [--each] [--kernels] [--velocity] [--modules] [--footage all|id,id]`. `engine-softbody-lab`'s `crash_pace` is the same on
//! the CPU. Results: `docs/measurements/kit-crash-pace.md`.
//!
//! One car into a wall (S11), then two, half head-on (S08); or with `--footage` the scenes of
//! `engine_softbody::footage`, which `engine-softbody-lab`'s `footage` films. Every run is the same crash again from the same state on
//! the same host. The first loads each kernel where it is first launched, and is not counted.
//! The host waits for each frame and reads whether the cars touch, as a live scene does: the next frame's route
//! hangs on it, and a host that never reads it keeps to the route for cars apart, half as slow again.
//! `--surface 0` leaves out surface contact and the wall rules that need it, as the pages ship. `--kernels` adds the
//! time by kernel over the crash (its events add to the time: read the shares). `--modules` needs no device: the
//! modules to build (`ENGINE_CUDA_EXPLICIT_MODULES`). `--velocity` with `--contact continuous` is velocity contact
//! (`DAT_RESPONSE=vel` on the CPU), which needs the module `ccvel` in `SPLIT_WHICH`; the GPU has neither its warm
//! starts nor its relisting. The first run also counts, each frame, the edges of a car through the other's skin.
use anyhow::{anyhow, ensure, Error, Result};
use engine_cuda::explicit::crash_runner::CudaRunner;
use engine_cuda::CudaExplicitBeams;
use engine_exec::explicit_plan::{continuous as cc, ExplicitUpload, BIND_ACC};
use engine_softbody::crash_reference::{
    self as cr, Built, Contact, CpuRunner, Jitter, Runner, Sample,
};
use engine_softbody::explicit_contact::ExplicitBeamsWorld;
use engine_softbody::explicit_jbeam_ext::NO_BEAM;
use engine_softbody::footage;
use engine_softbody_authoring::crash_templates::{template, templates_for_with};
use std::collections::{BTreeMap, BTreeSet};

fn flag(k: &str) -> Option<String> {
    let a: Vec<String> = std::env::args().collect();
    a.iter()
        .position(|x| x == k)
        .and_then(|i| a.get(i + 1).cloned())
}

fn on(k: &str) -> bool {
    std::env::args().any(|x| x == k)
}

/// The steps of frame `k` at 60 a second: 33 or 34, so that frames keep to the clock.
fn steps(k: usize) -> u32 {
    let at = |k: usize| (k as f64 * 2000.0 / 60.0).round() as u32;
    at(k + 1) - at(k)
}

fn built(id: &str, sets: &[(&str, &str)], contact: Contact, surface: bool) -> Result<Built> {
    let s = cr::get(id).ok_or_else(|| anyhow!("no scenario {id}"))?;
    let (f, base) = s.family().ok_or_else(|| anyhow!("{id} has no family"))?;
    let sets: Vec<(String, String)> = sets
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    let s = s
        .with_values(&f.parse_onto(base, &sets).map_err(Error::msg)?)
        .map_err(Error::msg)?;
    let templates = templates_for_with(&s, &[]).map_err(Error::msg)?;
    let mut b = s
        .build(&templates, Jitter::run(0), contact)
        .map_err(Error::msg)?;
    for v in &mut b.fleet {
        if !surface {
            // (The wall rules work on surface contact's records.)
            (
                v.surface_contact,
                v.weighted_split,
                v.static_guard,
                v.budgeted_shift,
            ) = (false, false, false, false);
        }
    }
    Ok(b)
}

/// Each car's length now and its mean speed along its way: whether two hosts ran the same crash.
fn end(s: &Sample) -> String {
    let cars = s.pos.iter().zip(&s.vel).map(|(p, v)| {
        let (lo, hi) = p
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p.z), b.max(p.z)));
        format!(
            "{:.2} m long at {:+.2} m/s",
            hi - lo,
            v.iter().map(|v| v.z).sum::<f32>() / v.len() as f32
        )
    });
    cars.collect::<Vec<_>>().join(", ")
}

/// The edges of a car through a live triangle of another, as the GPU has them now.
fn crossed(w: &mut ExplicitBeamsWorld, s: &Sample) -> usize {
    for ((v, pos), beams) in w.vehicles.iter_mut().zip(&s.pos).zip(&s.beams) {
        let origin = v.origin;
        for (n, p) in v.nodes.iter_mut().zip(pos) {
            n.pos = *p - origin;
        }
        for (dead, breaks) in v.tri_dead.iter_mut().zip(&v.tri_breaks) {
            *dead |= breaks
                .iter()
                .any(|&j| j != NO_BEAM && beams[j as usize].broken);
        }
    }
    w.mesh_crossings()
}

/// The furthest any node of each body lies from the same node in the other sample (mm).
fn apart_mm(a: &Sample, b: &Sample) -> Vec<f32> {
    let far = |(a, b): (&Vec<_>, &Vec<_>)| {
        let d = a.iter().zip(b).map(|(p, q): (&glam::Vec3, &glam::Vec3)| p.distance(*q));
        1e3 * d.fold(0.0, f32::max)
    };
    a.pos.iter().zip(&b.pos).map(far).collect()
}

/// What continuous contact counted so far: overflows, impacts, zones, unresolved, .., rounds, iterations.
fn counters(g: &mut CudaExplicitBeams) -> Result<Option<Vec<u32>>> {
    if g.layout().words[cc::W_CC] == 0 {
        return Ok(None);
    }
    let at = g.layout().words[cc::W_CC + 1] as usize + cc::CC_VEH_WORDS * g.layout().spans.len();
    Ok(Some(g.download_words(BIND_ACC)?[at..at + 8].to_vec()))
}

/// One car into a wall, and two half head-on.
fn reference(car: &str, speed: &str, contact: Contact, surface: bool) -> Result<Vec<(String, Built)>> {
    let wall = [("car", car), ("speed", speed)];
    let pair = [("car_a", car), ("car_b", car), ("speed", speed), ("speed_b", speed)];
    Ok(vec![
        ("one car, wall".into(), built("S11", &wall, contact, surface)?),
        ("two cars, half head-on".into(), built("S08", &pair, contact, surface)?),
    ])
}

/// The scenes staged after videos (all of them, or those named), on the shipped Kit cars: built anew (a minute
/// or two each), or from their exports (`vehicle_gen_rig DESIGN --out DIR/DESIGN_new`) if `RUBBLE_LOCAL_MODS` is DIR.
fn staged(ids: &str, contact: Contact, surface: bool) -> Result<Vec<(String, Built)>> {
    let mut cars = BTreeMap::new();
    for design in ["kit_midsize", "kit_rally"] {
        let from = match std::env::var_os("RUBBLE_LOCAL_MODS") {
            Some(_) => format!("local:{design}_new/{design}/{design}.pc"),
            None => design.to_string(),
        };
        cars.insert(design, template(&from).map_err(Error::msg)?);
    }
    let scenes = footage::all(&|d| cr::Extent::of(&cars[d].desc));
    let chosen = scenes.iter().filter(|s| ids == "all" || ids.split(',').any(|i| i == s.id));
    chosen
        .map(|s| Ok((s.id.to_string(), s.build(&|d| cars[d].clone(), contact, surface).map_err(Error::msg)?)))
        .collect()
}

fn main() -> Result<()> {
    let velocity = on("--velocity");
    if velocity {
        std::env::set_var("DAT_RESPONSE", "vel");
    }
    let car = flag("--car").unwrap_or_else(|| "local:kit_midsize/kit_midsize.pc".into());
    let speed = flag("--speed").unwrap_or_else(|| "56".into());
    let contact = flag("--contact").unwrap_or_else(|| "discrete".into());
    let contact =
        Contact::from_name(&contact).ok_or_else(|| anyhow!("no contact setting {contact}"))?;
    let surface = flag("--surface").as_deref() != Some("0");
    let runs: usize = flag("--runs").map_or(Ok(3), |x| x.parse())?;
    let frames = (flag("--seconds").map_or(Ok(1.0), |x| x.parse::<f64>())? * 60.0) as usize;
    let crashes = match flag("--footage") {
        Some(ids) => staged(&ids, contact, surface)?,
        None => reference(&car, &speed, contact, surface)?,
    };
    if on("--modules") {
        let all: BTreeSet<String> = (crashes.iter())
            .flat_map(|(_, b)| {
                CudaExplicitBeams::modules_for_replay(&ExplicitUpload::new(&b.fleet, None).layout)
            })
            .collect();
        println!("{}", all.into_iter().collect::<Vec<_>>().join(","));
        return Ok(());
    }
    ensure!(
        CudaExplicitBeams::available(),
        "no NVIDIA device, or a build without its device code"
    );
    for (name, b) in &crashes {
        let mut each: Vec<Vec<f64>> = Vec::new();
        let mut host = f64::MAX;
        let mut g = CudaRunner::new(b)?;
        if velocity {
            g.0.set_continuous_velocity(true)?;
        }
        let start = g.0.snapshot()?;
        for run in 0..=runs {
            g.0.restore(&start)?;
            g.0.enable_frame_timing(frames as u32);
            let (mut through, mut cpu, mut apart) = (Vec::new(), CpuRunner::new(b), Vec::new());
            let mut seen = CpuRunner::new(b).0;
            let t = std::time::Instant::now();
            for k in 0..frames {
                g.frame(steps(k)).map_err(Error::msg)?;
                g.0.wait()?;
                if run == 0 {
                    let now = g.sample().map_err(Error::msg)?;
                    through.push(crossed(&mut seen, &now));
                    cpu.frame(steps(k)).map_err(Error::msg)?;
                    apart.push(apart_mm(&now, &cpu.sample().map_err(Error::msg)?));
                }
            }
            let ms = g.0.frame_times_ms()?;
            ensure!(ms.len() == frames, "{} frames timed of {frames}", ms.len());
            if run == 0 {
                let v = &b.fleet[0];
                println!(
                    "== {name} on {}: {} nodes and {} beams a car, contact {}, surface {surface}",
                    g.0.device_name(),
                    v.nodes.len(),
                    v.beams.len(),
                    b.contact.name()
                );
                println!(
                    "ends: GPU {}; CPU {}",
                    end(&g.sample().map_err(Error::msg)?),
                    end(&cpu.sample().map_err(Error::msg)?)
                );
                println!("edges through the other car, by frame: {through:?}");
                println!("GPU from CPU, each body's furthest node, mm by frame: {apart:.3?}");
                if let Some(n) = counters(&mut g.0)? {
                    println!("contact: overflows, impacts, zones, unresolved, .., rounds, iterations {n:?}");
                }
                continue;
            }
            host = host.min(t.elapsed().as_secs_f64() * 1e3 / frames as f64);
            each.push(ms);
        }
        for ms in &each {
            let mut s = ms.clone();
            s.sort_by(f64::total_cmp);
            let worst = (0..frames)
                .max_by(|&i, &j| ms[i].total_cmp(&ms[j]))
                .unwrap_or(0);
            println!(
                "GPU ms a frame: middle {:.2}, worst {:.2} at {:.0} ms, mean {:.2}",
                s[frames / 2],
                ms[worst],
                1e3 * worst as f64 / 60.0,
                s.iter().sum::<f64>() / frames as f64
            );
        }
        println!("wall ms a frame, host and all: {host:.2}");
        if on("--each") {
            let quickest = (0..frames).map(|k| each.iter().map(|m| m[k]).fold(f64::MAX, f64::min));
            println!(
                "quickest of each: {}",
                quickest
                    .map(|m| format!("{m:.2}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
        if on("--kernels") {
            g.0.restore(&start)?;
            g.0.set_phase_timing(true);
            for k in 0..frames {
                g.frame(steps(k)).map_err(Error::msg)?;
                g.0.wait()?;
            }
            let mut by = g.0.phase_times_ms()?;
            by.sort_by(|a, b| b.1.total_cmp(&a.1));
            let all: f64 = by.iter().map(|k| k.1).sum();
            for (k, ms, n) in by.iter().take(12) {
                println!(
                    "  {:5.1} %  {:6.2} ms a frame  {:5} launches a frame  {k}",
                    100.0 * ms / all,
                    ms / frames as f64,
                    *n as usize / frames
                );
            }
        }
    }
    Ok(())
}
