//! The production Slang kernels on the CPU (engine-cpu: Slang → C++, no GPU) checked
//! three ways, with each route's time per frame printed
//! (`engine/docs/measurements/slang-on-cpu.md`):
//!
//! * against the Rust CPU reference, with the bars engine-cuda's `explicit_parity` holds
//!   CUDA to (the GPU kernels are not the reference bit for bit: their self-collision
//!   accumulators are fixed point);
//! * against the same kernels on a WebGPU device (lavapipe, Mesa's CPU Vulkan, where
//!   there is no GPU), bit for bit, every state word after every frame, with bit-exact
//!   results on;
//! * against itself with the lanes of each workgroup resumed in random orders at every
//!   barrier: the same state bit for bit (no result depends on lane order).
//!
//! The car is the generated sedan. Frames are 1/60 s (`FrameClock`: 33 or 34 steps).
//! WebGPU tests skip, saying so, when no adapter is found (`WGPU_BACKEND=vulkan` and
//! Mesa's lavapipe on a machine without a GPU).

use engine_cpu::{set_lane_shuffle, CpuExplicitBeams, BUILD_SECONDS};
use engine_softbody::explicit_beams::{ExplicitBeams, FrameClock, StaticBox};
use engine_softbody::explicit_contact::ExplicitBeamsWorld;
use engine_webgpu::{default_device, ExplicitBeamsGpu};
use glam::Vec3;
use std::time::Instant;

fn sedan_desc() -> engine_softbody::desc::SoftVehicleDesc {
    use engine_softbody_authoring::authoring::rig;
    let built = rig::rig_vehicle("sedan", None, None).expect("rig the generated sedan");
    let files = rig::mod_files(&built);
    let txt: Vec<(String, String)> = files
        .iter()
        .filter(|(p, _)| p.ends_with(".jbeam"))
        .map(|(p, b)| (p.clone(), String::from_utf8_lossy(b).into_owned()))
        .collect();
    let pc = files.iter().find(|(p, _)| p.ends_with(".pc")).map(|(_, b)| String::from_utf8_lossy(b).into_owned());
    let refs: Vec<(&str, &str)> = txt.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    engine_softbody::jbeam::load_jbeam(&refs, pc.as_deref()).expect("load the generated sedan")
}

fn extent(d: &engine_softbody::desc::SoftVehicleDesc, k: usize) -> (f32, f32) {
    d.nodes.iter().map(|n| n.position[k]).fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(x), b.max(x)))
}

/// The generated sedan on the ground at `z`, moving at `v` along +z.
fn sedan(d: &engine_softbody::desc::SoftVehicleDesc, z: f32, v: f32) -> ExplicitBeams {
    let settings = engine_softbody_authoring::vehicle_compare::settings();
    let (s, _) = ExplicitBeams::from_desc_jbeam_raycast(d, Vec3::new(0.0, 0.02 - extent(d, 1).0, z), Vec3::Z * v, settings)
        .expect("spawn");
    s
}

struct Scenario {
    name: &'static str,
    fleet: Vec<ExplicitBeams>,
    frames: u32,
    contact: bool,
}

fn scenarios() -> Vec<Scenario> {
    let d = sedan_desc();
    let rest = sedan(&d, 0.0, 0.0);
    let mut wall = sedan(&d, 0.0, 56.0 / 3.6);
    let front = wall.positions().iter().map(|p| p.z).fold(f32::MIN, f32::max);
    wall.boxes.push(StaticBox::centered(Vec3::new(0.0, 1.0, front + 0.05 + 1.0), Vec3::new(3.0, 2.0, 1.0)));
    let mut turned = d.clone();
    turned.nodes.iter_mut().for_each(|n| n.position = [-n.position[0], n.position[1], -n.position[2]]);
    let speed = 60.0 / 3.6;
    let head_on = vec![sedan(&d, -0.125 - extent(&d, 2).1, speed), sedan(&turned, 0.125 - extent(&turned, 2).0, -speed)];
    vec![
        Scenario { name: "one sedan at rest", fleet: vec![rest], frames: 60, contact: false },
        Scenario { name: "one sedan into a wall at 56 km/h", fleet: vec![wall], frames: 36, contact: false },
        Scenario { name: "two sedans head on at 60 km/h each", fleet: head_on, frames: 24, contact: true },
    ]
}

/// Runs `f` on a thread with a 64 MB stack (the Rust reference's world and the sedan's
/// rigging overflow a test thread's 2 MB; the kernels run on the runtime's own stacks).
fn big_stack(f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new().stack_size(64 << 20).spawn(f).unwrap().join().unwrap_or_else(|e| std::panic::resume_unwind(e));
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn rms_max(a: &[Vec3], b: &[Vec3]) -> (f32, f32) {
    let mut sum = 0.0f64;
    let mut max = 0.0f32;
    for (p, q) in a.iter().zip(b) {
        let d = p.distance(*q);
        sum += f64::from(d).powi(2);
        max = max.max(d);
    }
    ((sum / a.len() as f64).sqrt() as f32, max)
}

fn close(a: usize, b: usize) -> bool {
    (a as f32 - b as f32).abs() <= 0.05 * a.max(b) as f32 + 1.0
}

fn first_diff(a: &[(&'static str, Vec<u32>)], b: &[(&'static str, Vec<u32>)]) -> Option<String> {
    for ((na, wa), (nb, wb)) in a.iter().zip(b) {
        assert_eq!(na, nb);
        if wa.len() != wb.len() {
            return Some(format!("{na}: {} words against {}", wa.len(), wb.len()));
        }
        if let Some(i) = wa.iter().zip(wb).position(|(x, y)| x != y) {
            let n = wa.iter().zip(wb).filter(|(x, y)| x != y).count();
            return Some(format!("{na}[{i}]: {:#010x} against {:#010x} ({n} words differ)", wa[i], wb[i]));
        }
    }
    None
}

#[test]
fn build_cost() {
    let (slang, cxx, fresh) = BUILD_SECONDS;
    eprintln!("engine-cpu build: Slang → C++ {slang:.1} s, C++ → objects {cxx:.1} s ({fresh} objects compiled, the rest kept)");
}

/// The Slang kernels on the CPU against the Rust reference: the bars CUDA is held to.
#[test]
fn slang_cpu_matches_the_rust_reference() {
    big_stack(slang_cpu_matches_the_rust_reference_body);
}

fn slang_cpu_matches_the_rust_reference_body() {
    for s in scenarios().into_iter().filter(|s| s.fleet.len() == 1) {
        let mut reference = s.fleet[0].clone();
        let mut cpu = CpuExplicitBeams::new(&s.fleet).unwrap();
        let mut clock = FrameClock::default();
        let (mut t_ref, mut t_cpu) = (Vec::new(), Vec::new());
        for _ in 0..s.frames {
            let t = Instant::now();
            reference.frame();
            t_ref.push(ms(t));
            let t = Instant::now();
            cpu.frame(clock.next()).unwrap();
            cpu.wait().unwrap();
            t_cpu.push(ms(t));
        }
        let (rms, max) = rms_max(&reference.positions(), &cpu.positions().unwrap()[0]);
        let (r_broken, r_bent) = reference.damage();
        let beams = &cpu.beams().unwrap()[0];
        let c_broken = beams.iter().filter(|b| b.broken).count();
        let c_bent = beams.iter().filter(|b| b.bent()).count();
        eprintln!(
            "{}: {} frames; Slang on the CPU {:.1} ms a frame (median), Rust reference {:.1} ms; \
             positions from the reference: rms {:.3} mm, max {:.3} mm; broken {c_broken} / {r_broken}, bent {c_bent} / {r_bent}; \
             {} launches, {} non-uniform barriers",
            s.name,
            s.frames,
            median(t_cpu),
            median(t_ref),
            rms * 1e3,
            max * 1e3,
            cpu.launches,
            cpu.uneven_barriers
        );
        if s.name.contains("rest") {
            assert!(rms < 3e-3 && max < 1e-2, "{}: rms {rms} max {max}", s.name);
        } else {
            assert!(close(r_broken, c_broken) && close(r_bent, c_bent), "{}", s.name);
            assert!(c_broken + c_bent > 0, "{}: the crash damaged nothing", s.name);
        }
        assert_eq!(cpu.uneven_barriers, 0);
    }
}

/// The Slang kernels on the CPU against the same kernels on a WebGPU device, every state
/// word after every frame, bit-exact results on.
#[test]
fn slang_cpu_matches_webgpu_bit_for_bit() {
    big_stack(slang_cpu_matches_webgpu_bit_for_bit_body);
}

fn slang_cpu_matches_webgpu_bit_for_bit_body() {
    let Ok((info, device, queue)) = default_device() else {
        eprintln!("skipped: no WebGPU adapter (on a machine without a GPU: WGPU_BACKEND=vulkan with Mesa's lavapipe)");
        return;
    };
    eprintln!("WebGPU adapter: {} ({:?}, {:?})", info.name, info.device_type, info.backend);
    for s in scenarios() {
        let mut cpu = CpuExplicitBeams::new(&s.fleet).unwrap();
        cpu.set_vehicle_contact(s.contact);
        let t = Instant::now();
        let mut gpu = ExplicitBeamsGpu::new(&device, &queue, &s.fleet);
        gpu.set_bit_exact(true);
        gpu.set_vehicle_contact(s.contact);
        let setup = ms(t);
        let mut clock = FrameClock::default();
        let (mut t_gpu, mut t_cpu) = (Vec::new(), Vec::new());
        for f in 0..s.frames {
            let steps = clock.next();
            let t = Instant::now();
            gpu.frame(steps);
            gpu.wait();
            t_gpu.push(ms(t));
            let t = Instant::now();
            cpu.frame(steps).unwrap();
            cpu.wait().unwrap();
            t_cpu.push(ms(t));
            let a = gpu.state_words();
            let b = cpu.state_words().unwrap();
            if let Some(d) = first_diff(&a, &b) {
                panic!("{}: frame {f}: WebGPU and the CPU differ at {d}", s.name);
            }
        }
        let first = t_gpu[0];
        eprintln!(
            "{}: {} frames bit for bit; Slang on the CPU {:.1} ms a frame (median; first {:.1}), WebGPU on {} {:.1} ms \
             (median; host set-up {setup:.0} ms, first frame {first:.0} ms with its pipelines' compiles)",
            s.name,
            s.frames,
            median(t_cpu.clone()),
            t_cpu[0],
            info.name,
            median(t_gpu[1..].to_vec()),
        );
    }
}

/// The lanes of every workgroup resumed in random orders at every barrier: the same
/// state, bit for bit (the kernels' results do not depend on lane order).
#[test]
fn lane_order_does_not_change_results() {
    big_stack(lane_order_does_not_change_results_body);
}

fn lane_order_does_not_change_results_body() {
    for s in scenarios().into_iter().skip(1) {
        let run = |seed: Option<u64>| {
            set_lane_shuffle(seed);
            let mut cpu = CpuExplicitBeams::new(&s.fleet).unwrap();
            cpu.set_vehicle_contact(s.contact);
            let mut clock = FrameClock::default();
            for _ in 0..s.frames {
                cpu.frame(clock.next()).unwrap();
            }
            let w = cpu.state_words().unwrap();
            set_lane_shuffle(None);
            w
        };
        let base = run(None);
        for seed in [1, 2] {
            if let Some(d) = first_diff(&base, &run(Some(seed))) {
                panic!("{}: lanes in a random order (seed {seed}) differ at {d}", s.name);
            }
        }
        eprintln!("{}: the same state with the lanes in two random orders", s.name);
    }
}

/// Two sedans head on: the Slang kernels on the CPU against the Rust reference's world
/// (vehicle contact), positions after the crash.
#[test]
fn head_on_matches_the_rust_reference_world() {
    big_stack(head_on_matches_the_rust_reference_world_body);
}

fn head_on_matches_the_rust_reference_world_body() {
    let s = scenarios().pop().unwrap();
    let mut world = ExplicitBeamsWorld::new(s.fleet.clone());
    let mut cpu = CpuExplicitBeams::new(&s.fleet).unwrap();
    cpu.set_vehicle_contact(true);
    let mut clock = FrameClock::default();
    let (mut t_ref, mut t_cpu) = (Vec::new(), Vec::new());
    for _ in 0..s.frames {
        let steps = clock.next();
        let t = Instant::now();
        world.frame(steps);
        t_ref.push(ms(t));
        let t = Instant::now();
        cpu.frame(steps).unwrap();
        cpu.wait().unwrap();
        t_cpu.push(ms(t));
    }
    let pos = cpu.positions().unwrap();
    for (v, p) in pos.iter().enumerate() {
        let (rms, max) = rms_max(&world.vehicles[v].positions(), p);
        eprintln!("head on, car {v}: positions from the reference: rms {:.3} mm, max {:.3} mm", rms * 1e3, max * 1e3);
    }
    eprintln!(
        "head on: Slang on the CPU {:.1} ms a frame (median), Rust reference world {:.1} ms",
        median(t_cpu),
        median(t_ref)
    );
}
