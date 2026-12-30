//! Where a step with a hit in it spends its time: GPU timestamps of the in-step contact
//! fracture's stages and of the load path, beside the step's wall time.
//!
//!   STRESS_CS_TIMING=1 cargo run --release -p stress-rubble --example window_timing -- SCENE[,SCENE...] [STEPS]
//!
//! One line a step: wall (encode, wait), the whole step on the GPU, then its stages (ms): the
//! detection, the verdict's set-up and window, the save and gate, the split, the fix; the load
//! path; the strikes, pieces and substeps of the window. Steps without a strike are summed up in
//! one line. The first steps build pipelines: left out.

use stress_gpu::gpu::Gpu;
use stress_ref::capability::{ImpactResponse, Profile, PulseModel};
use stress_ref::scene::{ImpactorShape, Methods, Scene};
use stress_rubble::threshold::{FractureOptions, ThresholdWorld};

fn main() {
    std::env::set_var("STRESS_CS_TIMING", "1");
    let args: Vec<String> = std::env::args().skip(1).collect();
    let which = args.first().cloned().unwrap_or_else(|| "wall_ball_ram".into());
    let count: usize = args.get(1).map_or(40, |s| s.parse().expect("STEPS"));
    let gpu = Gpu::new().expect("GPU");
    println!("{} ({:?})", gpu.adapter_info.name, gpu.adapter_info.backend);
    let all: Vec<(&str, Scene)> = stress_rubble::scenes::shots(0.5).into_iter().chain(stress_rubble::scenes::impacts(0.5)).chain(stress_rubble::scenes::holdouts(0.5)).collect();
    for (name, scene) in all.into_iter().filter(|(n, _)| which.split(',').any(|w| w == *n)) {
        let mut scene = scene.with_derived();
        scene.sim.methods = Methods::established();
        Profile::LoadPath.apply_scene(&mut scene);
        let shot = scene.impactors[0].clone();
        let ImpactorShape::Sphere { radius } = shot.shape else { panic!("{name}: a sphere striker") };
        let options = FractureOptions { contact: None, toi_ccd: None, crush: false, strike_prediction: None, strike: None, impact_response: Some(ImpactResponse { pulse: PulseModel::Window, scale_pct: 100 }) };
        let mut w = ThresholdWorld::with_options(&gpu, &scene, radius, shot.mass, Profile::LoadPath, options).expect("fracture world");
        let most = w.tables.window.expect("the window").steps;
        println!("{name}: {} chunks, {most} substeps encoded a step", w.chunk_of.len());
        // The pipelines and the first standing solve, before the shot.
        for _ in 0..3 {
            w.step_frame(&gpu).expect("step");
            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        }
        assert!(w.launch(&gpu, &shot));
        let (mut idle, mut strikes) = (Vec::new(), 0);
        for step in 0..count {
            let t = std::time::Instant::now();
            w.step_frame(&gpu).expect("step");
            let encoded = t.elapsed().as_secs_f64() * 1e3;
            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
            let wall = t.elapsed().as_secs_f64() * 1e3;
            let c = w.fracture.counters(&gpu);
            let cs = w.fracture.contact_timing(&gpu).unwrap_or([f64::NAN; 5]).map(|x| x * 1e-3);
            let lp: f64 = w.fracture.load_path_timing(&gpu).unwrap_or([f64::NAN; 5]).iter().sum::<f64>() * 1e-3;
            if c.contact_strikes == strikes {
                idle.push([wall, encoded, cs.iter().sum(), lp]);
                continue;
            }
            let window = w.fracture.strike_window(&gpu).expect("a window");
            println!("  step {step:3}: wall {wall:7.1} (encode {encoded:6.1}) | detect {:.2} window {:.2} save {:.2} split {:.2} fix {:.2} | load path {lp:.2} | {} strikes, {} pieces, {:.2} ms simulated", cs[0], cs[1], cs[2], cs[3], cs[4], c.contact_strikes - strikes, window.pieces, (window.end - window.start) * 1e3);
            strikes = c.contact_strikes;
        }
        let mean = |k: usize| idle.iter().map(|r| r[k]).sum::<f64>() / idle.len().max(1) as f64;
        println!("  {} steps without a strike, mean: wall {:.1} (encode {:.1}) | in-step {:.2} | load path {:.2}", idle.len(), mean(0), mean(1), mean(2), mean(3));
    }
}
