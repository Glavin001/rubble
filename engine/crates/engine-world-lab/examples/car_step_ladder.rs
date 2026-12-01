//! What each feature of the generated sedan costs one car's explicit step on the GPU
//! (`docs/measurements/car-step-floor.md`): the car loaded as the lab loads it, then the
//! same car with its features taken off one at a time, cumulatively (wheels, self-collision,
//! anti-clip / two-body / dissipative contact, centred damping, air drag), each timed on
//! native wgpu at N cars parked 8 m apart (no contact between them), on the engine's
//! default schedule (one workgroup a car, one dispatch a frame) and on the lab's fleet-wide
//! passes; `LADDER_ABLATE=M:M2,...` times the full car under the frame kernel's ablation
//! masks instead. Wall ms a frame. Measurement only: a stripped car is not the shipped physics. Bit-exact on.
//! `LADDER_DEBUG=1` also prints each timing's perf flags and its pair list's statistics.
//!
//!   cargo run --profile fast -p engine-world-lab --example car_step_ladder -- out/gen/sedan_new [1,8]
//!
//! The binary takes the GPU lock itself.
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, FrameClock};
use glam::Vec3;

thread_local! {
    /// Perf switches OR'd into the next timings' flags (`LADDER_PERF_AB`).
    static PERF_EXTRA: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}
const WARMUP: u32 = 30;
const TIMED: u32 = 60;

fn load(dir: &str) -> anyhow::Result<ExplicitBeams> {
    let dir = std::path::Path::new(dir);
    let list: Vec<String> =
        serde_json::from_str(&std::fs::read_to_string(dir.join("files.json"))?)?;
    let mut texts = Vec::new();
    let mut pc = None;
    for f in &list {
        if f.ends_with(".jbeam") {
            texts.push((f.clone(), std::fs::read_to_string(dir.join(f))?));
        } else if f.ends_with(".pc") {
            pc = Some(std::fs::read_to_string(dir.join(f))?);
        }
    }
    let files: Vec<(&str, &str)> = texts
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    let settings = ExplicitBeamsSettings {
        fast_inv_sqrt: true,
        drag: true,
        turbulence: true,
        ..Default::default()
    };
    Ok(rubble::showcase_scene::jbeam_vehicle_on(
        &files,
        pc.as_deref(),
        settings,
        engine_softbody::explicit_beams::JbeamWheels::Raycast,
    )?
    .0)
}

fn fleet(car: &ExplicitBeams, n: usize) -> Vec<ExplicitBeams> {
    let low = car.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    let side = (n as f32).sqrt().ceil() as usize;
    (0..n)
        .map(|i| {
            let mut c = car.clone();
            let at = Vec3::new(8.0 * (i % side) as f32, 0.01 - low, 8.0 * (i / side) as f32);
            for node in &mut c.nodes {
                node.pos += at;
            }
            c
        })
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

/// The schedules: 0 one workgroup a car, the whole frame one dispatch (the engine's
/// default); 1 the lab's lone-car path (the fleet-wide passes, the reused list, the fused
/// aux work, self split). (Self split alone does not engage without vehicle contact.)
fn time(device: &wgpu::Device, queue: &wgpu::Queue, f: &[ExplicitBeams], how: u32) -> f64 {
    time_with(device, queue, f, how, (0, 0))
}

/// `ablate`: the frame kernel's ablation masks (`set_ablation`, `set_ablation2`; time only,
/// the results are then meaningless; a nonzero first mask selects the ablation module).
fn time_with(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    f: &[ExplicitBeams],
    how: u32,
    ablate: (u32, u32),
) -> f64 {
    let mut g = engine_webgpu::ExplicitBeamsGpu::new(device, queue, f);
    g.set_bit_exact(true);
    g.set_vehicle_contact(false);
    if ablate.0 != 0 || ablate.1 != 0 {
        g.set_ablation2(ablate.1);
    }
    if ablate.0 != 0 {
        g.set_ablation(ablate.0);
    }
    if how == 1 {
        g.set_self_split(true);
        if !g.set_wide(true) {
            return f64::NAN;
        }
        g.set_wide_list(true);
        g.set_wide_fused(true);
    }
    // 2: the engine's default schedule with the kept pair list alone; 3: without it.
    if how >= 2 {
        g.set_wide_list(how == 2);
    }
    // (A perf switch for this timing: `LADDER_PERF_AB`'s rounds.)
    if let Some(m) = PERF_EXTRA.with(|c| c.get()) {
        let f = g.perf_flags();
        g.set_perf_flags(f | m);
    }
    if std::env::var("LADDER_DEBUG").is_ok() {
        eprintln!("perf flags {:#x}", g.perf_flags());
    }
    let mut clock = FrameClock::default();
    for _ in 0..WARMUP {
        g.frame(clock.next());
    }
    g.wait();
    let wall = median(
        (0..TIMED)
            .map(|_| {
                let t = std::time::Instant::now();
                g.frame(clock.next());
                g.wait();
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect(),
    );
    if std::env::var("LADDER_DEBUG").is_ok() {
        eprintln!("pair list stats {:?}", g.take_pair_reuse_stats());
        if let Some((d, span)) = g.profile_dispatches(34) {
            let line: Vec<String> = d.iter().map(|(n, ms, c)| format!("{n} {ms:.3} x{c}")).collect();
            eprintln!("dispatches (each timed apart, ms a frame): {}; span {span:.3}", line.join(", "));
        }
    }
    wall
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("out/gen/sedan_new");
    let counts: Vec<usize> = args
        .get(2)
        .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 8]);
    engine_webgpu::hold_gpu_lock();
    let (_, device, queue) = engine_webgpu::default_device().expect("wgpu device");
    let full = load(dir)?;
    println!(
        "car {dir}: {} nodes, {} beams, {} triangles, {} contact candidates, wheels {}",
        full.nodes.len(),
        full.beams.len(),
        full.triangles.len(),
        full.candidates.len(),
        full.drive.is_some()
    );
    // `LADDER_ABLATE=M:M2,...`: the full car on the frame kernel under each pair of
    // ablation masks (the first nonzero: the ablation module; 2147483648 skips nothing).
    if let Ok(masks) = std::env::var("LADDER_ABLATE") {
        for &n in &counts {
            let f = fleet(&full, n);
            for m in masks.split(',') {
                let mut p = m.split(':').map(|x| x.parse::<u32>().unwrap_or(0));
                let (a, b) = (p.next().unwrap_or(0), p.next().unwrap_or(0));
                let wall = time_with(&device, &queue, &f, 0, (a, b));
                println!("{n} car(s) ablate {a}:{b}: {wall:.3} ms a frame");
            }
        }
        return Ok(());
    }
    // `LADDER_PERF_AB=MASK`: the full car on the lab's wide passes with the perf switches
    // MASK off and on, alternately (three rounds), and the near list's statistics.
    if let Ok(m) = std::env::var("LADDER_PERF_AB") {
        let mask: u32 = m.parse()?;
        for &n in &counts {
            let f = fleet(&full, n);
            let mut line = Vec::new();
            for _ in 0..3 {
                for on in [false, true] {
                    PERF_EXTRA.with(|c| c.set(on.then_some(mask)));
                    line.push(format!("{} {:.3}", if on { "on" } else { "off" }, time(&device, &queue, &f, 1)));
                }
            }
            PERF_EXTRA.with(|c| c.set(None));
            println!("{n} car(s), wide, perf {mask:#x}: {}", line.join(", "));
        }
        return Ok(());
    }
    // `LADDER_LIST=1`: the full car on the engine's default schedule without and with the
    // kept pair list alone (`set_wide_list`), alternately (three rounds), with its statistics.
    if std::env::var("LADDER_LIST").is_ok() {
        for &n in &counts {
            let f = fleet(&full, n);
            let line: Vec<String> = (0..6)
                .map(|k| format!("{} {:.3}", if k % 2 == 0 { "default" } else { "list" }, time(&device, &queue, &f, if k % 2 == 0 { 3 } else { 2 })))
                .collect();
            println!("{n} car(s), engine default schedule: {}", line.join(", "));
        }
        return Ok(());
    }
    // `LADDER_A2=M2,...`: the full car on both schedules (or `LADDER_ONLY=frame|wide`) under
    // each second measurement word alone (`set_ablation2`, no module swap; time only).
    if let Ok(masks) = std::env::var("LADDER_A2") {
        let only = std::env::var("LADDER_ONLY").unwrap_or_default();
        for &n in &counts {
            let f = fleet(&full, n);
            for m in masks.split(',') {
                let b = m.parse::<u32>().unwrap_or(0);
                let fr = if only == "wide" { f64::NAN } else { time_with(&device, &queue, &f, 0, (0, b)) };
                let wi = if only == "frame" { f64::NAN } else { time_with(&device, &queue, &f, 1, (0, b)) };
                println!("{n} car(s) a2 {b:#x}: frame kernel {fr:.3}, wide {wi:.3} ms a frame");
            }
        }
        return Ok(());
    }
    // The ladder: each rung takes one more feature off the rung before.
    let mut rungs: Vec<(&str, ExplicitBeams)> = vec![("full (as the lab loads it)", full.clone())];
    let mut c = full.clone();
    c.drive = None;
    rungs.push(("- raycast wheels and drive", c.clone()));
    c.candidates.clear();
    rungs.push(("- self-collision (no contact candidates)", c.clone()));
    c.anti_clip = false;
    c.two_body_contact = false;
    c.dissipative_contact = false;
    rungs.push(("- anti-clip, two-body, dissipative contact", c.clone()));
    c.settings.centred_damping = false;
    c.settings.centred_objective = false;
    rungs.push(("- centred damping", c.clone()));
    c.settings.drag = false;
    c.settings.turbulence = false;
    rungs.push(("- air drag", c.clone()));
    println!("wall ms a frame of 34 steps (a frame submitted and waited for), median of {TIMED}; vehicle contact off");
    for &n in &counts {
        println!("{n} car(s):                                     frame kernel  wide (lab)");
        for (name, car) in &rungs {
            let f = fleet(car, n);
            let (a, b) = (time(&device, &queue, &f, 0), time(&device, &queue, &f, 1));
            println!("  {name:<44} {a:>10.3}  {b:>10.3}");
        }
    }
    Ok(())
}
