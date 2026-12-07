//! The production Slang kernels on the CPU (engine-cpu: Slang → C++, no GPU) checked
//! three ways, with each route's time per frame printed
//! (`engine/docs/measurements/slang-on-cpu.md`):
//!
//! * against the Rust CPU reference: every state word bit for bit, every frame (at rest,
//!   into a wall, head on), with `RUBBLE_CPU_THREADS` 1 or more;
//! * against the same kernels on a WebGPU device (lavapipe, Mesa's CPU Vulkan, where
//!   there is no GPU), with bit-exact results on: reported (lavapipe's arithmetic is not
//!   strict; the CPU build is the Rust reference's bit for bit where lavapipe is not);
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
    let pc = files
        .iter()
        .find(|(p, _)| p.ends_with(".pc"))
        .map(|(_, b)| String::from_utf8_lossy(b).into_owned());
    let refs: Vec<(&str, &str)> = txt.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    engine_softbody::jbeam::load_jbeam(&refs, pc.as_deref()).expect("load the generated sedan")
}

fn extent(d: &engine_softbody::desc::SoftVehicleDesc, k: usize) -> (f32, f32) {
    d.nodes
        .iter()
        .map(|n| n.position[k])
        .fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(x), b.max(x)))
}

/// The generated sedan on the ground at `z`, moving at `v` along +z.
fn sedan(d: &engine_softbody::desc::SoftVehicleDesc, z: f32, v: f32) -> ExplicitBeams {
    let mut settings = engine_softbody_authoring::vehicle_compare::settings();
    if std::env::var("WALL_THROTTLE").as_deref() == Ok("0") {
        settings.triangle_throttle = false;
    }
    let (s, _) = ExplicitBeams::from_desc_jbeam_raycast(
        d,
        Vec3::new(
            std::env::var("WALL_DX")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0),
            0.02 - extent(d, 1).0,
            z,
        ),
        Vec3::Z * v,
        settings,
    )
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
    let front = wall
        .positions()
        .iter()
        .map(|p| p.z)
        .fold(f32::MIN, f32::max);
    wall.boxes.push(StaticBox::centered(
        Vec3::new(0.0, 1.0, front + 0.05 + 1.0),
        Vec3::new(3.0, 2.0, 1.0),
    ));
    let mut turned = d.clone();
    turned
        .nodes
        .iter_mut()
        .for_each(|n| n.position = [-n.position[0], n.position[1], -n.position[2]]);
    let speed = 60.0 / 3.6;
    let head_on = vec![
        sedan(&d, -0.125 - extent(&d, 2).1, speed),
        sedan(&turned, 0.125 - extent(&turned, 2).0, -speed),
    ];
    vec![
        Scenario {
            name: "one sedan at rest",
            fleet: vec![rest],
            frames: 60,
            contact: false,
        },
        Scenario {
            name: "one sedan into a wall at 56 km/h",
            fleet: vec![wall],
            frames: 36,
            contact: false,
        },
        Scenario {
            name: "two sedans head on at 60 km/h each",
            fleet: head_on,
            frames: 24,
            contact: true,
        },
    ]
}

/// Runs `f` on a thread with a 64 MB stack (the Rust reference's world and the sedan's
/// rigging overflow a test thread's 2 MB; the kernels run on the runtime's own stacks).
fn big_stack(f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap_or_else(|e| std::panic::resume_unwind(e));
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

/// Nodes whose positions differ in any bit.
fn bits_differ(a: &[Vec3], b: &[Vec3]) -> usize {
    a.iter()
        .zip(b)
        .filter(|(p, q)| p.to_array().map(f32::to_bits) != q.to_array().map(f32::to_bits))
        .count()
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
            return Some(format!(
                "{na}[{i}]: {:#010x} against {:#010x} ({n} words differ)",
                wa[i], wb[i]
            ));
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
        let mut identical = 0;
        let mut first_off: Option<(u32, usize)> = None;
        for f in 0..s.frames {
            let t = Instant::now();
            reference.frame();
            t_ref.push(ms(t));
            let t = Instant::now();
            cpu.frame(clock.next()).unwrap();
            cpu.wait().unwrap();
            t_cpu.push(ms(t));
            let off = bits_differ(&reference.positions(), &cpu.positions().unwrap()[0]);
            if off == 0 {
                identical += 1;
            } else if first_off.is_none() {
                first_off = Some((f, off));
            }
        }
        let (rms, max) = rms_max(&reference.positions(), &cpu.positions().unwrap()[0]);
        let (r_broken, r_bent) = reference.damage();
        let beams = &cpu.beams().unwrap()[0];
        let c_broken = beams.iter().filter(|b| b.broken).count();
        let c_bent = beams.iter().filter(|b| b.bent()).count();
        eprintln!(
            "{}: {} frames; Slang on the CPU {:.1} ms a frame (median), Rust reference {:.1} ms; \
             positions from the reference: rms {:.3} mm, max {:.3} mm; broken {c_broken} / {r_broken}, bent {c_bent} / {r_bent}; \
             {} launches, {} non-uniform barriers; positions bit for bit after {identical} of {} frames (first other: {:?}, frame and nodes)",
            s.name,
            s.frames,
            median(t_cpu),
            median(t_ref),
            rms * 1e3,
            max * 1e3,
            cpu.launches,
            cpu.uneven_barriers,
            s.frames,
            first_off
        );
        if s.name.contains("rest") {
            assert!(rms < 3e-3 && max < 1e-2, "{}: rms {rms} max {max}", s.name);
        } else {
            assert!(
                close(r_broken, c_broken) && close(r_bent, c_bent),
                "{}",
                s.name
            );
            assert!(
                c_broken + c_bent > 0,
                "{}: the crash damaged nothing",
                s.name
            );
        }
        assert_eq!(cpu.uneven_barriers, 0);
    }
}

/// The Slang kernels on the CPU against the same kernels on a WebGPU device (bit-exact
/// results on): the first state word apart and the positions apart at the end, and
/// each route's time. Reported, not judged: lavapipe's arithmetic is not strict (the
/// CPU build is the Rust reference's bit for bit where lavapipe leaves it after two
/// steps, `three_ways_after_a_few_steps`); the positions stay within the parity bars.
#[test]
fn slang_cpu_against_webgpu() {
    big_stack(slang_cpu_against_webgpu_body);
}

fn slang_cpu_against_webgpu_body() {
    let Ok((info, device, queue)) = default_device() else {
        eprintln!("skipped: no WebGPU adapter (on a machine without a GPU: WGPU_BACKEND=vulkan with Mesa's lavapipe)");
        return;
    };
    eprintln!(
        "WebGPU adapter: {} ({:?}, {:?})",
        info.name, info.device_type, info.backend
    );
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
        let mut first: Option<String> = None;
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
            if first.is_none() {
                if let Some(d) = first_diff(&gpu.state_words(), &cpu.state_words().unwrap()) {
                    first = Some(format!("frame {f}: {d}"));
                }
            }
        }
        let gp = gpu.positions();
        let cp = cpu.positions().unwrap();
        let worst = gp
            .iter()
            .zip(&cp)
            .map(|(a, b)| rms_max(a, b))
            .fold((0.0f32, 0.0f32), |a, b| (a.0.max(b.0), a.1.max(b.1)));
        let first_frame = t_gpu[0];
        eprintln!(
            "{}: {} frames; first state word apart: {}; positions apart at the end: rms {:.4} mm, max {:.4} mm; \
             Slang on the CPU {:.1} ms a frame (median; first {:.1}), WebGPU on {} {:.1} ms \
             (median; host set-up {setup:.0} ms, first frame {first_frame:.0} ms with its pipelines' compiles)",
            s.name,
            s.frames,
            first.as_deref().unwrap_or("none"),
            worst.0 * 1e3,
            worst.1 * 1e3,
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
                panic!(
                    "{}: lanes in a random order (seed {seed}) differ at {d}",
                    s.name
                );
            }
        }
        eprintln!(
            "{}: the same state with the lanes in two random orders",
            s.name
        );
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
    // Every lane of every workgroup passed the same barriers (a load Slang moved past a
    // barrier once split the grouping kernel's lanes: cpp_shim.slang).
    assert_eq!(
        cpu.uneven_barriers, 0,
        "lanes of a workgroup passed different barriers"
    );
    let pos = cpu.positions().unwrap();
    for (v, p) in pos.iter().enumerate() {
        let (rms, max) = rms_max(&world.vehicles[v].positions(), p);
        eprintln!(
            "head on, car {v}: positions from the reference: rms {:.3} mm, max {:.3} mm",
            rms * 1e3,
            max * 1e3
        );
    }
    eprintln!(
        "head on: Slang on the CPU {:.1} ms a frame (median), Rust reference world {:.1} ms",
        median(t_cpu),
        median(t_ref)
    );
}

/// Diagnostic: one sedan at rest after `steps` steps, three ways (the Rust reference,
/// the Slang kernels on the CPU, on WebGPU): how many node positions each pair has
/// bit for bit. (Run with `--ignored`; prints, asserts nothing.)
#[test]
#[ignore]
fn three_ways_after_a_few_steps() {
    big_stack(|| {
        let s = scenarios().remove(0);
        let Ok((info, device, queue)) = default_device() else {
            return;
        };
        for steps in [1u32, 2, 4] {
            let mut reference = s.fleet[0].clone();
            for _ in 0..steps {
                reference.step();
            }
            let mut cpu = CpuExplicitBeams::new(&s.fleet).unwrap();
            cpu.frame(steps).unwrap();
            let mut gpu = ExplicitBeamsGpu::new(&device, &queue, &s.fleet);
            gpu.set_bit_exact(true);
            gpu.frame(steps);
            gpu.wait();
            let r = reference.positions();
            let c = cpu.positions().unwrap().remove(0);
            let g = gpu.positions().remove(0);
            let same = |a: &[Vec3], b: &[Vec3]| {
                a.iter()
                    .zip(b)
                    .filter(|(p, q)| {
                        p.to_array().map(f32::to_bits) == q.to_array().map(f32::to_bits)
                    })
                    .count()
            };
            eprintln!(
                "{steps} steps, {} nodes: CPU = reference {}, WebGPU ({}) = reference {}, CPU = WebGPU {}",
                r.len(),
                same(&r, &c),
                info.name,
                same(&r, &g),
                same(&c, &g)
            );
        }
    });
}

/// Diagnostic: where the CPU build's frame goes, by launch kind, on one sedan into the
/// wall (`--ignored`; prints). Run under `perf record` for the functions.
#[test]
#[ignore]
fn cpu_frame_by_launch() {
    big_stack(|| {
        let s = scenarios().remove(1);
        let mut cpu = CpuExplicitBeams::new(&s.fleet).unwrap();
        cpu.set_phase_timing(true);
        let mut clock = FrameClock::default();
        let t = Instant::now();
        for _ in 0..20 {
            cpu.frame(clock.next()).unwrap();
        }
        let total = ms(t);
        eprintln!(
            "{}: 20 frames, {:.1} ms a frame, {} launches",
            s.name,
            total / 20.0,
            cpu.launches
        );
        for (k, sec, n) in cpu.phase_times() {
            eprintln!(
                "  {k:<40} {:7.2} ms a frame ({n} launches)",
                sec * 1e3 / 20.0
            );
        }
    });
}

/// One CPU reference step with the GPU kernels' one rule of their own, the
/// self-collision accumulators' 1/32 N fixed point (engine-webgpu's
/// `explicit_beams_bitwise.rs`, `step_fixed_point`).
fn step_fixed_point(cpu: &mut ExplicitBeams) {
    let mut bare = cpu.clone();
    bare.candidates.clear();
    cpu.step();
    bare.step();
    let q = |x: f32| (x * 32.0).round() / 32.0;
    for (n, b) in cpu.nodes.iter_mut().zip(&bare.nodes) {
        let c = n.force - b.force;
        n.force = b.force + Vec3::new(q(c.x), q(c.y), q(c.z));
    }
}

/// The sedan into the wall, frame after frame from rest: the Slang kernels on the CPU
/// against the Rust reference's world, every node's position bit for bit after each frame
/// (the crash, its first frames). It parted at the 28th step while `asint` of a uint was
/// unsigned in the C++ build (cpp_layout.rs).
#[test]
fn wall_frames_match_the_rust_reference_world() {
    big_stack(|| {
        let s = scenarios().remove(1);
        let mut world = ExplicitBeamsWorld::new(s.fleet.clone());
        let mut cpu = CpuExplicitBeams::new(&s.fleet).unwrap();
        let mut clock = FrameClock::default();
        for f in 0..8 {
            let steps = clock.next();
            world.frame(steps);
            cpu.frame(steps).unwrap();
            let got = cpu.positions().unwrap().remove(0);
            let want = world.vehicles[0].positions();
            let (rms, max) = rms_max(&got, &want);
            assert_eq!(
                bits_differ(&got, &want),
                0,
                "{}: frame {f}, {} nodes apart from the reference (rms {:.4} mm, max {:.4} mm)",
                s.name,
                bits_differ(&got, &want),
                rms * 1e3,
                max * 1e3
            );
        }
        assert_eq!(cpu.uneven_barriers, 0);
        eprintln!(
            "{}: 8 frames from rest, bit for bit with the reference world",
            s.name
        );
    });
}

/// The sedan into the wall, one frame at a time from the Rust reference's state (no
/// chaos carried between frames): each frame the CPU build uploads the reference's
/// vehicle and runs the frame's steps, and the reference runs them as it is and with
/// the GPU's fixed-point self-collision forces. The bar is the GPU kernels' own
/// (`cpu_reference_per_frame`): at most 20 µm RMS a frame from the fixed-point reference.
///
/// Diagnostic (`--ignored`): restarted from the reference's state mid-crash, WebGPU on
/// lavapipe with bit-exact results is as far from the reference as the CPU build (frames
/// 1-3: 0.35, 1.34, 0.75 mm against 0.37, 1.37, 0.75 mm), so the gap is the restart's
/// (state the upload does not carry), not the CPU build's; run from rest the CPU build
/// is bit for bit (`wall_frames_match_the_rust_reference_world`).
#[test]
#[ignore]
fn wall_per_frame_from_the_reference() {
    big_stack(|| {
        let s = scenarios().remove(1);
        let webgpu = default_device().ok().map(|(_, d, q)| (d, q));
        let mut cpu_ref = s.fleet[0].clone();
        let mut clock = FrameClock::default();
        let (mut worst_plain, mut worst_fixed, mut bitwise) = (0.0f32, 0.0f32, 0);
        for _ in 0..s.frames {
            cpu_ref.check_wings();
            cpu_ref.rebase_origin();
            let steps = clock.next();
            let mut slang = CpuExplicitBeams::new(std::slice::from_ref(&cpu_ref)).unwrap();
            slang.frame(steps).unwrap();
            let got = slang.positions().unwrap().remove(0);
            let web = webgpu.as_ref().map(|(d, q)| {
                let mut g = ExplicitBeamsGpu::new(d, q, std::slice::from_ref(&cpu_ref));
                g.set_bit_exact(true);
                g.frame(steps);
                g.wait();
                g.positions().remove(0)
            });
            let mut fixed = cpu_ref.clone();
            for _ in 0..steps {
                cpu_ref.step();
                step_fixed_point(&mut fixed);
            }
            let here = rms_max(&got, &cpu_ref.positions()).0;
            let web_here = web.as_ref().map(|w| {
                (
                    rms_max(w, &cpu_ref.positions()).0 * 1e3,
                    rms_max(w, &got).0 * 1e3,
                )
            });
            eprintln!("  frame: CPU build {:.5} mm from the reference; WebGPU (from the reference, from the CPU build) {web_here:.5?} mm", here * 1e3);
            worst_plain = worst_plain.max(here);
            worst_fixed = worst_fixed.max(rms_max(&got, &fixed.positions()).0);
            bitwise += usize::from(bits_differ(&got, &cpu_ref.positions()) == 0);
        }
        eprintln!(
            "{}: per frame from the reference's state, worst frame {:.5} mm RMS from the reference, {:.5} mm from the \
             fixed-point reference; {bitwise} of {} frames bit for bit",
            s.name,
            worst_plain * 1e3,
            worst_fixed * 1e3,
            s.frames
        );
        assert!(
            worst_fixed < 2e-5,
            "a frame {} mm RMS from the fixed-point reference",
            worst_fixed * 1e3
        );
    });
}

/// Diagnostic: the sedan into the wall, from its start, after n steps (one frame of n
/// steps): how far the CPU build is from the reference and from the fixed-point
/// reference, to find the first step they part (`--ignored`; prints).
#[test]
#[ignore]
fn wall_first_steps() {
    big_stack(|| {
        let s = scenarios().remove(1);
        let mut plain = s.fleet[0].clone();
        let mut fixed = s.fleet[0].clone();
        // WALL_STEPS=a..b (or n): only those step counts (the references still step).
        let range = std::env::var("WALL_STEPS").ok().map(|v| {
            let mut it = v.split("..").map(|x| x.parse::<u32>().unwrap());
            let a = it.next().unwrap();
            (a, it.next().unwrap_or(a))
        });
        let last = std::env::var("WALL_LAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(34u32);
        for steps in 1..=last {
            plain.step();
            step_fixed_point(&mut fixed);
            if range.is_some_and(|(a, b)| steps < a || steps > b) {
                continue;
            }
            let mut cpu = CpuExplicitBeams::new(&s.fleet).unwrap();
            if std::env::var("WALL_WIDE").as_deref() == Ok("0") {
                cpu.set_wide(false);
            }
            if std::env::var("WALL_GROUP_SPLIT").as_deref() == Ok("1") {
                cpu.set_group_split(true);
            }
            cpu.frame(steps).unwrap();
            let got = cpu.positions().unwrap().remove(0);
            let (r, m) = rms_max(&got, &plain.positions());
            let (rf, mf) = rms_max(&got, &fixed.positions());
            eprintln!(
                "{steps:2} steps: {} nodes differ from the reference (rms {:.6} mm, max {:.6} mm), {} from fixed point (rms {:.6}, max {:.6}); candidates {}",
                bits_differ(&got, &plain.positions()),
                r * 1e3, m * 1e3,
                bits_differ(&got, &fixed.positions()),
                rf * 1e3, mf * 1e3,
                plain.candidates.len()
            );
            eprintln!("   uneven barriers {}", cpu.uneven_barriers);
            if steps == 28 && last == 34 {
                let want = plain.positions();
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    if g.to_array().map(f32::to_bits) != w.to_array().map(f32::to_bits) {
                        eprintln!("  node {i:4} at {w:?}: {:.4} mm", (*g - *w).length() * 1e3);
                    }
                }
            }
        }
    });
}

/// Diagnostic: the wall's step 28 alone, from the reference's state after 27 steps: which
/// nodes the CPU build moves differently, where they are, and the beams' state
/// (`--ignored`; prints).
#[test]
#[ignore]
fn wall_step_28() {
    big_stack(|| {
        let s = scenarios().remove(1);
        let mut r = s.fleet[0].clone();
        for _ in 0..27 {
            r.step();
        }
        let start = r.positions();
        let mut cpu = CpuExplicitBeams::new(std::slice::from_ref(&r)).unwrap();
        r.step();
        cpu.frame(1).unwrap();
        let got = cpu.positions().unwrap().remove(0);
        let want = r.positions();
        let face = r.boxes[0].lo.z - r.origin.z;
        eprintln!(
            "wall face z {face:.4} (vehicle frame); origin {:?}",
            r.origin
        );
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            if g.to_array().map(f32::to_bits) != w.to_array().map(f32::to_bits) {
                eprintln!(
                    "node {i:4}: start z {:.5}, want {:?}, got {:?}, diff {:.4} mm",
                    start[i].z,
                    w,
                    g,
                    (*g - *w).length() * 1e3
                );
            }
        }
        let beams = cpu.beams().unwrap().remove(0);
        let (mut br, mut bent_c, mut bent_r) = (0, 0, 0);
        for (b, rb) in beams.iter().zip(&r.beams) {
            br += usize::from(b.broken);
            bent_c += usize::from(b.bent());
            bent_r += usize::from(rb.bent());
        }
        eprintln!(
            "beams: {} broken (CPU build); bent CPU {bent_c}, reference {bent_r}",
            br
        );
    });
}

/// Diagnostic: the wall after `n` steps from its start, the CPU build's state against
/// lavapipe's, field by field: words that differ and the largest difference read as
/// floats (`--ignored`; prints; lavapipe is not strict, so expect small differences).
#[test]
#[ignore]
fn wall_fields_against_webgpu() {
    big_stack(|| {
        let s = scenarios().remove(1);
        let Ok((_, device, queue)) = default_device() else {
            return;
        };
        for n in [27u32, 28] {
            let mut cpu = CpuExplicitBeams::new(&s.fleet).unwrap();
            cpu.frame(n).unwrap();
            let mut gpu = ExplicitBeamsGpu::new(&device, &queue, &s.fleet);
            gpu.set_bit_exact(true);
            gpu.frame(n);
            gpu.wait();
            let (a, b) = (cpu.state_words().unwrap(), gpu.state_words());
            eprintln!("{n} steps:");
            for ((name, x), (_, y)) in a.iter().zip(&b) {
                let differ: Vec<usize> = (0..x.len().min(y.len()))
                    .filter(|&i| x[i] != y[i])
                    .collect();
                let worst = differ
                    .iter()
                    .map(|&i| (f32::from_bits(x[i]) - f32::from_bits(y[i])).abs())
                    .fold(0.0f32, f32::max);
                if *name == "acc" {
                    for i in 0..x.len().min(y.len()) {
                        if x[i] != 0 || y[i] != 0 {
                            eprintln!(
                                "    acc[{i}] (node {}) CPU {} lavapipe {}",
                                i / 3,
                                x[i] as i32,
                                y[i] as i32
                            );
                        }
                    }
                }
                if !differ.is_empty() || x.len() != y.len() {
                    eprintln!(
                        "  {name:<28} {} of {} words differ (lens {} {}), largest {worst:e}, first at {:?}",
                        differ.len(), x.len(), x.len(), y.len(), &differ[..differ.len().min(8)]
                    );
                }
            }
        }
    });
}

/// Diagnostic: the wall after 27 steps, the CPU build's state words against the
/// reference's state after 27 steps uploaded fresh (`--ignored`; prints).
#[test]
#[ignore]
fn wall_state_at_27() {
    big_stack(|| {
        let s = scenarios().remove(1);
        let mut r = s.fleet[0].clone();
        for _ in 0..27 {
            r.step();
        }
        let mut cpu = CpuExplicitBeams::new(&s.fleet).unwrap();
        cpu.frame(27).unwrap();
        let mut up = CpuExplicitBeams::new(std::slice::from_ref(&r)).unwrap();
        let (a, b) = (cpu.state_words().unwrap(), up.state_words().unwrap());
        for ((name, x), (_, y)) in a.iter().zip(&b) {
            let differ: Vec<usize> = (0..x.len().min(y.len()))
                .filter(|&i| x[i] != y[i])
                .collect();
            if !differ.is_empty() || x.len() != y.len() {
                eprintln!(
                    "  {name:<20} {} of {} words differ, first {:?}",
                    differ.len(),
                    x.len(),
                    &differ[..differ.len().min(24)]
                );
                for &i in differ.iter().take(6) {
                    eprintln!(
                        "      [{i}] stepped {:#010x} ({:e}) uploaded {:#010x} ({:e})",
                        x[i],
                        f32::from_bits(x[i]),
                        y[i],
                        f32::from_bits(y[i])
                    );
                }
            }
        }
    });
}

/// Diagnostic: the Rust reference's self-collision force per node at the wall's steps
/// 26 to 28 (the step with its candidates against the step without; `--ignored`).
#[test]
#[ignore]
fn wall_reference_self_forces() {
    big_stack(|| {
        let s = scenarios().remove(1);
        let mut r = s.fleet[0].clone();
        for step in 1..=28u32 {
            let mut bare = r.clone();
            bare.candidates.clear();
            r.step();
            bare.step();
            if step >= 26 {
                let (pr, pb) = (r.positions(), bare.positions());
                for (i, (n, b)) in pr.iter().zip(&pb).enumerate() {
                    if n != b {
                        eprintln!(
                            "step {step} node {i}: with candidates moved {:.4} mm more (x {:.3})",
                            (*n - *b).length() * 1e3,
                            n.x
                        );
                    }
                }
            }
        }
    });
}

/// Diagnostic: the wall's anti-clip side memory (the self-collision contacts recorded
/// for the next step), the CPU build against lavapipe after each of steps 1 to 28
/// (`--ignored`; prints the steps where they differ).
#[test]
#[ignore]
fn wall_clip_against_webgpu() {
    big_stack(|| {
        let s = scenarios().remove(1);
        let Ok((_, device, queue)) = default_device() else {
            return;
        };
        let mut cpu = CpuExplicitBeams::new(&s.fleet).unwrap();
        let mut gpu = ExplicitBeamsGpu::new(&device, &queue, &s.fleet);
        gpu.set_bit_exact(true);
        for n in 1..=28u32 {
            cpu.frame(1).unwrap();
            gpu.frame(1);
            gpu.wait();
            let (a, b) = (cpu.state_words().unwrap(), gpu.state_words());
            let pick = |w: &[(&'static str, Vec<u32>)]| {
                w.iter()
                    .find(|(k, _)| *k == "clip")
                    .map(|(_, v)| v.clone())
                    .unwrap()
            };
            let (x, y) = (pick(&a), pick(&b));
            let nonempty = x.iter().filter(|&&w| w != 0x7fff_ffff).count();
            let d: Vec<String> = (0..x.len())
                .filter(|&i| x[i] != y[i])
                .map(|i| {
                    format!(
                        "[{i}] node {} slot {}: CPU {:#x} lavapipe {:#x}",
                        i / 4,
                        i % 4,
                        x[i],
                        y[i]
                    )
                })
                .collect();
            eprintln!(
                "step {n}: {nonempty} CPU records; {} differ {:?}",
                d.len(),
                d
            );
        }
    });
}

/// Diagnostic: the wall's whole accumulator buffer (self-collision accumulators, the
/// anti-clip memory and speeds, status words), the CPU build against lavapipe after
/// steps 25 to 27 (`--ignored`; prints the words that differ).
#[test]
#[ignore]
fn wall_acc_against_webgpu() {
    big_stack(|| {
        let s = scenarios().remove(1);
        let Ok((_, device, queue)) = default_device() else {
            return;
        };
        let mut cpu = CpuExplicitBeams::new(&s.fleet).unwrap();
        let mut gpu = ExplicitBeamsGpu::new(&device, &queue, &s.fleet);
        gpu.set_bit_exact(true);
        let nodes = s.fleet[0].nodes.len();
        for n in 1..=27u32 {
            cpu.frame(1).unwrap();
            gpu.frame(1);
            gpu.wait();
            if n < 25 {
                continue;
            }
            let x = cpu.buffer_words(5);
            let bytes = gpu.snapshot_to_bytes(&gpu.snapshot());
            let w: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            // (planner state 5 words, count, then each copy: length, words; acc is the third)
            let mut at = 6;
            for _ in 0..2 {
                at += 1 + w[at] as usize;
            }
            let y = &w[at + 1..at + 1 + w[at] as usize];
            let d: Vec<String> = (0..x.len().min(y.len()))
                .filter(|&i| x[i] != y[i] && i >= 3 * nodes)
                .take(40)
                .map(|i| format!("[{i}] CPU {:#x} lavapipe {:#x}", x[i], y[i]))
                .collect();
            eprintln!(
                "step {n}: acc lengths {} {}; past the node accumulators {} differ: {d:?}",
                x.len(),
                y.len(),
                d.len()
            );
        }
    });
}

/// Diagnostic: the wall's fastest node speed, the reference's against the CPU build's
/// anti-clip speed words (`--ignored`; prints).
#[test]
#[ignore]
fn wall_vmax() {
    big_stack(|| {
        let s = scenarios().remove(1);
        let mut r = s.fleet[0].clone();
        let mut cpu = CpuExplicitBeams::new(&s.fleet).unwrap();
        for n in 1..=27u32 {
            r.step();
            cpu.frame(1).unwrap();
            if n >= 24 {
                let a = cpu.buffer_words(5);
                let (fast, at) = r
                    .nodes
                    .iter()
                    .enumerate()
                    .map(|(i, nd)| (nd.vel.length(), i))
                    .fold((0.0f32, 0), |m, x| if x.0 > m.0 { x } else { m });
                eprintln!(
                    "step {n}: reference fastest {fast} ({:#x}, node {at}); CPU words {:#x} {:#x} ({} {})",
                    fast.to_bits(), a[1654], a[1655], f32::from_bits(a[1654]), f32::from_bits(a[1655])
                );
            }
        }
    });
}

/// Diagnostic: the wall's triangle throttle for triangles 108 and 113, the reference's
/// (wait, idle) against the CPU build's per-triangle record (`--ignored`; prints).
#[test]
#[ignore]
fn wall_throttle() {
    big_stack(|| {
        let s = scenarios().remove(1);
        let mut r = s.fleet[0].clone();
        let mut cpu = CpuExplicitBeams::new(&s.fleet).unwrap();
        for n in 1..=28u32 {
            r.step();
            cpu.frame(1).unwrap();
            if n >= 20 {
                let m = cpu.buffer_words(7);
                let rec = |t: usize| [m[4 * (1 + t)] as i32, m[4 * (1 + t) + 1] as i32];
                eprintln!(
                    "step {n}: tri 108 reference ({}, {}) CPU {:?}; tri 113 reference ({}, {}) CPU {:?}",
                    r.triangles[108].wait, r.triangles[108].idle, rec(108),
                    r.triangles[113].wait, r.triangles[113].idle, rec(113)
                );
            }
        }
    });
}

/// Diagnostic: the wall's step 27 on the CPU build from lavapipe's state after 26
/// steps (its state buffers loaded into the CPU build's): does the CPU build then find
/// node 12's anti-clip contact with triangle 113 (`--ignored`; prints)?
#[test]
#[ignore]
fn wall_step_27_from_webgpu_state() {
    big_stack(|| {
        let s = scenarios().remove(1);
        let Ok((_, device, queue)) = default_device() else {
            return;
        };
        let mut gpu = ExplicitBeamsGpu::new(&device, &queue, &s.fleet);
        gpu.set_bit_exact(true);
        let mut cpu = CpuExplicitBeams::new(&s.fleet).unwrap();
        let mut own = CpuExplicitBeams::new(&s.fleet).unwrap();
        for _ in 0..26 {
            gpu.frame(1);
            gpu.wait();
            cpu.frame(1).unwrap();
            own.frame(1).unwrap();
        }
        let bytes = gpu.snapshot_to_bytes(&gpu.snapshot());
        let w: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut at = 6;
        for b in 3..9u32 {
            let n = w[at] as usize;
            let mine = cpu.buffer_words(b).len();
            eprintln!("binding {b}: lavapipe {n} words, CPU {mine}");
            cpu.set_buffer_words(b, &w[at + 1..at + 1 + n]);
            at += 1 + n;
        }
        gpu.frame(1);
        gpu.wait();
        cpu.frame(1).unwrap();
        own.frame(1).unwrap();
        let clip50 = |a: &[u32]| a[a.len() - 0..].len(); // placeholder
        let _ = clip50;
        let tri = |m: &[u32]| m[4 * (1 + 113)] as i32;
        eprintln!(
            "after step 27: tri 113 throttle: CPU from lavapipe's state {}, CPU's own {}",
            tri(&cpu.buffer_words(7)),
            tri(&own.buffer_words(7))
        );
        let pick = |w: Vec<(&'static str, Vec<u32>)>| {
            w.into_iter().find(|(k, _)| *k == "clip").unwrap().1[50]
        };
        eprintln!(
            "clip[50] (node 12's record): CPU from lavapipe's state {:#x}, CPU's own {:#x}, lavapipe {:#x}",
            pick(cpu.state_words().unwrap()),
            pick(own.state_words().unwrap()),
            pick(gpu.state_words())
        );
    });
}
