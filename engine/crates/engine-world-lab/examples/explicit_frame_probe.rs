//! Measurement: the explicit vehicles' frame on one crash-town state, timed with its own
//! pass timestamps, under switches (each from the same snapshot): the coupling's shape
//! cull on and off, vehicle contact off, the coupling off. Diagnostic only.
//!
//! cargo run --release -p engine-world-lab --example explicit_frame_probe -- <cars> <steps before>
//! (EV_HZ, EV_RAYCAST as explicit_vehicles_bench; bounded: perl -e 'alarm 600; exec @ARGV').

//! EV_CAR=kit_midsize (default) or sedan (.truck). Legacy alternatives are
//! EV_PAGE=1, EV_RAYCAST=1 or EV_ETK=<folder>[:<pc>].
use engine_world_lab::vehicle;
use rubble::explicit_scene::town_coupling;
use rubble::*;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn triangle_stats(extra: f32) -> anyhow::Result<()> {
    let s = vehicle::crash_town_vehicle()?;
    let r = s.collision_range + extra;
    let cell = s.grid_cell;
    let (mut every, mut cells, mut inbox) = (0usize, Vec::new(), Vec::new());
    for t in &s.triangles {
        let p = t.nodes.map(|i| s.nodes[i as usize].pos);
        let lo = p[0].min(p[1]).min(p[2]) - glam::Vec3::splat(r);
        let hi = p[0].max(p[1]).max(p[2]) + glam::Vec3::splat(r);
        let span = (hi / cell).floor() - (lo / cell).floor() + glam::Vec3::ONE;
        let c = span.x * span.y * span.z;
        if span.max_element() > 64.0 || c > 64.0 {
            every += 1;
        }
        cells.push(c as usize);
        inbox.push(
            s.candidates
                .iter()
                .filter(|&&h| {
                    let q = s.nodes[h as usize].pos;
                    q.cmpge(lo).all() && q.cmple(hi).all()
                })
                .count(),
        );
    }
    cells.sort_unstable();
    inbox.sort_unstable();
    let q = |v: &Vec<usize>, f: f32| v[((v.len() - 1) as f32 * f) as usize];
    println!(
        "{} triangles, {} candidates, r {r}, cell {cell}: every-candidate {every}; cells p50 {} p90 {} max {}; in box p50 {} p90 {} max {} sum {}",
        s.triangles.len(), s.candidates.len(), q(&cells, 0.5), q(&cells, 0.9), q(&cells, 1.0),
        q(&inbox, 0.5), q(&inbox, 0.9), q(&inbox, 1.0), inbox.iter().sum::<usize>()
    );
    Ok(())
}

fn main() -> anyhow::Result<()> {
    // SAFETY: before any thread reads it (the device asks for timestamp queries).
    unsafe { std::env::set_var("RUBBLE_GPU_TIMING", "1") };
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    // EV_TRI_STATS=reach (m, the anti-clip band past r; measurement, no GPU): the
    // self-collision grid walk's work at the rest pose, per triangle its box's cells
    // (more than 64: every candidate) and the candidates in its box.
    if let Some(extra) = std::env::var("EV_TRI_STATS")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
    {
        return triangle_stats(extra);
    }
    let n = args.first().copied().unwrap_or(64);
    let before = args.get(1).copied().unwrap_or(150);
    let hz: f32 = std::env::var("EV_HZ")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(120.0);
    let mut template = vehicle::crash_town_vehicle()?;
    if std::env::var("EV_SURFACE").as_deref() == Ok("1") {
        template.surface_contact = true;
        template.dissipative_contact = true;
    }
    let mut town = rubble::explicit_scene::crash_town_at(
        GpuContext::Default,
        &template,
        n.div_ceil(4).min(32),
        n,
        15.0,
        8.0,
        30,
        &{
            // EV_NO_CONTACT=1 (measurement): the vehicles couple with nothing.
            let mut def = town_coupling();
            if std::env::var("EV_NO_CONTACT").is_ok() {
                def.mask = 0;
            }
            def
        },
        Some(1.0 / hz),
        Some(32),
    )?;
    let w = &mut town.world;
    let trace = std::env::var("EV_TRACE").is_ok();
    for k in 0..before {
        let t = std::time::Instant::now();
        w.step()?;
        w.poll_blocking()?;
        if trace {
            eprintln!("step {k}: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        }
    }
    let shapes: Vec<usize> = w
        .explicit_window_impulses()
        .iter()
        .map(|v| v.len())
        .collect();
    let steps = (1.0 / hz / engine_softbody::explicit_beams::STEP).round() as u32;
    let x = w.explicit_vehicles_mut().unwrap();
    let mut s = shapes.clone();
    s.sort_unstable();
    println!("{n} cars, after {before} steps at {hz} Hz; frame of {steps} steps; proxy shapes per car {s:?}");
    let rebased = x.origins().iter().filter(|o| **o != glam::Vec3::ZERO).count();
    println!("  {rebased} of {n} vehicles re-based (origin moved off 0)");
    assert!(x.enable_frame_timing(64));
    let snap = x.snapshot();
    let time = |x: &mut engine_webgpu::ExplicitBeamsGpu,
                    label: &str,
                    set: &dyn Fn(&mut engine_webgpu::ExplicitBeamsGpu)| {
        let mut t = Vec::new();
        for _ in 0..9 {
            x.restore(&snap);
            set(x);
            x.request_contact_replan();
            x.frame(steps);
            x.wait();
            t.extend(x.frame_times_ms());
        }
        x.restore(&snap);
        x.set_surface_pairs(true);
        x.set_surface_culls(true);
        x.set_coupling_on(true);
        x.set_coupling_cull(true);
        x.set_coupling_workgroup_cache(true);
        x.set_vehicle_contact(true);
        x.set_drive_pass_for_timing(true);
        println!(
            "  {label:40} median {:.3} ms (min {:.3})",
            median(t.clone()),
            t.iter().copied().fold(f64::MAX, f64::min)
        );
        if std::env::var("EV_PROFILE").is_ok() {
            x.restore(&snap);
            set(x);
            x.request_contact_replan();
            let p = x.profile_frame(steps);
            x.wait();
            println!("    per dispatch: {p:?}");
            x.restore(&snap);
            x.set_coupling_on(true);
            x.set_coupling_cull(true);
            x.set_coupling_workgroup_cache(true);
            x.set_vehicle_contact(true);
        }
    };
    time(x, "as shipped", &|_| {});
    if std::env::var("EV_SURFACE").as_deref() == Ok("1") {
        x.frame(steps);
        x.wait();
        let mut st = x.surface_pair_stats();
        st.sort_unstable();
        println!("  surface pairs (listed, hits) per car after a frame: {st:?}");
        x.restore(&snap);
        time(x, "surface pair path off", &|x| x.set_surface_pairs(false));
        time(x, "surface edge culls off", &|x| x.set_surface_culls(false));
        time(x, "surface pairs and culls off", &|x| {
            x.set_surface_pairs(false);
            x.set_surface_culls(false)
        });
        if std::env::var("EV_SURFACE_ONLY").is_ok() {
            return Ok(());
        }
    }
    // EV_ABLATE=m1,m2,...: the same frame with phases skipped (EB_ABLATE masks,
    // ExplicitBeamsGpu::set_ablation; time only), with vehicle contact on and off.
    if let Ok(list) = std::env::var("EV_ABLATE") {
        for m in list.split(',').filter_map(|m| m.trim().parse::<u32>().ok()) {
            x.set_ablation(m);
            time(x, &format!("ablate {m}"), &|_| {});
            time(x, &format!("ablate {m}, vehicle contact off"), &|x| {
                x.set_vehicle_contact(false)
            });
            time(x, &format!("ablate {m}, coupling off"), &|x| {
                x.set_coupling_on(false)
            });
        }
        x.set_ablation(0);
        if std::env::var("EV_ABLATE_ONLY").is_ok() {
            return Ok(());
        }
    }
    time(x, "workgroup copies off", &|x| {
        x.set_coupling_workgroup_cache(false)
    });
    time(x, "workgroup copies off, vehicle contact off", &|x| {
        x.set_coupling_workgroup_cache(false);
        x.set_vehicle_contact(false)
    });
    time(x, "shape cull off", &|x| x.set_coupling_cull(false));
    if std::env::var("EV_RAYCAST").as_deref() == Ok("1") {
        time(x, "raycast wheels' pass skipped (time only)", &|x| {
            x.set_drive_pass_for_timing(false)
        });
    }
    time(x, "vehicle contact off", &|x| x.set_vehicle_contact(false));
    time(x, "vehicle contact and shape cull off", &|x| {
        x.set_vehicle_contact(false);
        x.set_coupling_cull(false)
    });
    time(x, "coupling off", &|x| x.set_coupling_on(false));
    time(x, "coupling and vehicle contact off", &|x| {
        x.set_coupling_on(false);
        x.set_vehicle_contact(false)
    });
    Ok(())
}
