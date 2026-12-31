//! One scene built and stepped live in the page: how long its first load takes (which in a
//! browser is mostly compiling kernels) and what a step costs on the GPU.

use rubble::play::{preset, Playground, SceneDef};
use rubble::{GpuContext, GpuTiming, World};
use web_time::Instant;

/// The scene (a preset, or a rigid scene's query) and the steps, from the page's address.
fn asked(key: &str, default: &str) -> String {
    js_sys::Reflect::get(&js_sys::global(), &key.into()).ok().and_then(|v| v.as_string()).unwrap_or_else(|| default.into())
}

fn at(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

#[export_name = "timed"]
extern "C" fn timed() {
    let name = asked("RUBBLE_SCENE", "pyramid");
    let steps: usize = asked("RUBBLE_STEPS", "300").parse().expect("RUBBLE_STEPS");
    let p = preset(&name).unwrap_or_else(|| panic!("no preset {name}"));
    let def: SceneDef = p.scene_def().unwrap_or_else(|| panic!("{name} is not placed here")).unwrap();
    let t = Instant::now();
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let mut wd = def.world_def().unwrap();
    wd.gpu_timing = GpuTiming::Step;
    let mut world = World::new(GpuContext::Default, &wd).or_else(|e| {
        // GitHub's virtual Macs: the load and the wall clock are still worth having.
        if !e.to_string().contains("timestamp queries") {
            return Err(e);
        }
        println!("GPU: not timed: {e}");
        wd.gpu_timing = GpuTiming::Off;
        World::new(GpuContext::Default, &wd)
    }).unwrap();
    let placed = def.place(&mut world).unwrap();
    let mut play = Playground::of_placed(def, world, placed).unwrap();
    // The first step waits for every kernel it runs.
    play.world_mut().step().unwrap();
    play.world_mut().poll_blocking().unwrap();
    println!("load: {name}, {} bodies, {:.0} ms to the end of the first step", play.stats().bodies, ms(t));

    let (mut gpu, mut wall) = (Vec::new(), Vec::new());
    for _ in 0..steps {
        let t = Instant::now();
        play.world_mut().step().unwrap();
        for f in play.world_mut().poll_blocking().unwrap() {
            gpu.extend(f.gpu_time.map(|g| g.total_ms));
        }
        wall.push(ms(t));
    }
    assert_eq!(play.stats().overflow, 0, "a buffer overflowed");
    for (what, times) in [("GPU", &mut gpu), ("wall clock, waiting for each step", &mut wall)] {
        if times.is_empty() {
            println!("{what}: not timed");
            continue;
        }
        times.sort_by(f64::total_cmp);
        println!("{what}: {} steps, median {:.3} ms, p99 {:.3} ms, max {:.3} ms", times.len(), at(times, 0.5), at(times, 0.99), at(times, 1.0));
    }
}
