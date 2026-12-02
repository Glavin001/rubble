//! Self-collision on CUDA's three paths for a big vehicle, frame by frame from one state:
//! the frame kernel (a workgroup a vehicle), the wide passes without the kept pair list (the
//! grid walk every step) and the wide passes with it (`set_wide_list`), every state word
//! the same. The scene is a generated sedan with anti-clip into a wall: its panels meet, so
//! triangles carry the throttle word a hit leaves (-20000) into the next step. Slang's CUDA
//! prelude once read `asint` of such a word as unsigned, so the kept list (and every path
//! that tests `asint(throttle) > 0`) skipped those triangles on CUDA alone while the wide
//! walk tested them (car-step-floor.md §8; `engine_slang_build::cuda_layout::fix_prelude`).
//!
//! Bit for bit across modules needs strict floats: build with `ENGINE_CUDA_FMAD=0` (the
//! test skips otherwise, saying so). GPU tests run when `ENGINE_CUDA_DEVICE=1`.

use engine_cuda::CudaExplicitBeams;
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, StaticBox};
use glam::Vec3;

fn gpu() -> bool {
    if std::env::var("ENGINE_CUDA_DEVICE").as_deref() != Ok("1") {
        eprintln!("skipped: set ENGINE_CUDA_DEVICE=1 on an NVIDIA host (built with nvcc)");
        return false;
    }
    if option_env!("ENGINE_CUDA_FMAD") != Some("0") {
        eprintln!("skipped: build with ENGINE_CUDA_FMAD=0 (strict floats: the paths run different modules)");
        return false;
    }
    assert!(CudaExplicitBeams::available(), "ENGINE_CUDA_DEVICE=1 but no NVIDIA driver/device loaded");
    true
}

/// The generated sedan (low resolution) at 30 m/s, 6 m from a wall, anti-clip on.
fn sedan_into_wall() -> ExplicitBeams {
    use engine_softbody_authoring::authoring::{build, style, BuildParams, Resolution};
    let truck = build(&style("sedan").unwrap(), &BuildParams { resolution: Resolution::Low, ..Default::default() })
        .unwrap()
        .truck;
    let vel = Vec3::new(0.0, 0.0, 30.0);
    let settings = ExplicitBeamsSettings { triangle_throttle: false, ..Default::default() };
    let mut s = ExplicitBeams::from_truck_config(&truck, None, Vec3::new(20.0, 0.0, -30.0), vel, settings).expect("spawn");
    let low = s.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    for n in &mut s.nodes {
        n.pos.y += 0.02 - low;
    }
    s.roll_tyres(vel);
    let front = s.nodes.iter().map(|n| n.pos.z).fold(f32::MIN, f32::max);
    s.boxes.push(StaticBox::centered(Vec3::new(20.0, 1.0, front + 7.0), Vec3::new(3.0, 2.0, 1.0)));
    s.anti_clip = true;
    s.fixed_contact = true;
    s.finish();
    s
}

fn first_diff(a: &[(&str, Vec<u32>)], b: &[(&str, Vec<u32>)]) -> Option<String> {
    for ((name, x), (_, y)) in a.iter().zip(b) {
        if let Some(i) = x.iter().zip(y).position(|(p, q)| p != q) {
            let count = x.iter().zip(y).filter(|(p, q)| p != q).count();
            return Some(format!("{name}[{i}] ({:#x} vs {:#x}), {count} words differ", x[i], y[i]));
        }
    }
    None
}

/// Triangles whose throttle word is negative (hit at a recent step): the case under test.
fn hit_triangles(words: &[(&str, Vec<u32>)], tris: usize) -> usize {
    let misc = &words.iter().find(|(n, _)| *n == "misc").expect("misc words").1;
    (0..tris).filter(|t| (misc[(1 + t) * 4] as i32) < 0).count()
}

/// The state words plus the rigid coupling's own records (`state_words` stops before them):
/// vehicle 0's proxy bodies, shapes and planes in gMisc and its sums in gAcc, and with
/// vehicle sleep its sleep record.
fn coupled_state(g: &mut CudaExplicitBeams) -> Vec<(&'static str, Vec<u32>)> {
    let mut w = g.state_words().unwrap();
    let c = g.coupling().expect("coupling room");
    let sleep = g.layout().sleep.map(|s| s.base as usize * 4);
    let misc = g.download_words(engine_exec::explicit_plan::BIND_MISC).unwrap();
    let acc = g.download_words(engine_exec::explicit_plan::BIND_ACC).unwrap();
    let at = c.vehicle(0) as usize * 4;
    w.push(("coupling records", misc[at..at + 4 * c.recs() as usize].to_vec()));
    let at = c.acc(0) as usize;
    w.push(("coupling sums", acc[at..at + c.acc_per_vehicle() as usize].to_vec()));
    if let Some(at) = sleep {
        w.push(("sleep record", misc[at..at + 4].to_vec()));
    }
    w
}

#[test]
fn frame_kernel_and_wide_passes_with_and_without_the_list_agree() {
    if !gpu() {
        return;
    }
    let car = sedan_into_wall();
    let tris = car.triangles.len();
    let mut g = CudaExplicitBeams::new(std::slice::from_ref(&car)).expect("CUDA");
    g.set_vehicle_contact(false);
    let (mut negative_at_start, mut hit_frames) = (0usize, 0u32);
    for f in 0..50u32 {
        let snap = g.snapshot().unwrap();
        let start = g.state_words().unwrap();
        negative_at_start = negative_at_start.max(hit_triangles(&start, tris));
        let mut ends = Vec::new();
        // (The last two: the engine's default schedule since 2026-12-01, self split and the
        // fused aux work on; car-step-floor.md §8.4.)
        for (label, wide, list, on) in [
            ("frame kernel", false, false, false),
            ("wide, no list", true, false, false),
            ("wide, list", true, true, false),
            ("frame kernel, self split", false, false, true),
            ("wide, list, fused", true, true, true),
        ] {
            g.restore(&snap).unwrap();
            assert_eq!(g.set_wide(wide), wide, "{label}: the wide passes not taken");
            g.set_wide_list(list);
            g.set_self_split(on);
            g.set_wide_fused(on);
            g.frame(34).unwrap();
            ends.push((label, g.state_words().unwrap()));
        }
        for (label, w) in &ends[1..] {
            if let Some(d) = first_diff(&ends[0].1, w) {
                panic!("frame {f}: {label} differs from the frame kernel: {d} ({negative_at_start} triangles hit before)");
            }
        }
        hit_frames += u32::from(hit_triangles(&ends[0].1, tris) > 0);
    }
    eprintln!("50 frames bit for bit on the five paths; frames ending with self hits {hit_frames}, most triangles hit at a frame's start {negative_at_start}");
    assert!(hit_frames > 0 && negative_at_start > 0, "the panels never met: the case is not tested");
}

/// The same sedan coupled to a rigid box (a proxy) in its path before the wall: the frame
/// kernel against the wide passes with the coupling on (coupled-wide.md). The wide passes
/// run the coupling in their aux pass (coupleStep, driveStep before each step's
/// wide_nodes; the coupling's end after the last step) and the proxies' contacts in
/// wide_nodes; fused, steps 1..'s coupling on the step before's list kernel. Every state
/// word the same (the proxies' bodies and sums among them), frame by frame from one state.
#[test]
fn coupled_frame_kernel_and_wide_passes_agree() {
    use engine_exec::explicit_plan::CouplingCapacity;
    use engine_softbody::explicit_rigid::{ProxyGeom, ProxySet, ProxyShape, RigidProxy};
    use glam::Quat;
    if !gpu() {
        return;
    }
    let car = sedan_into_wall();
    let front = car.nodes.iter().map(|n| (car.origin + n.pos).z).fold(f32::MIN, f32::max);
    let (half, mass) = (Vec3::new(1.2, 0.5, 0.4), 600.0f32);
    let inertia = Vec3::new(
        mass / 3.0 * (half.y * half.y + half.z * half.z),
        mass / 3.0 * (half.x * half.x + half.z * half.z),
        mass / 3.0 * (half.x * half.x + half.y * half.y),
    );
    let mut set = ProxySet {
        bodies: vec![RigidProxy {
            body: 3,
            pos: Vec3::new(20.0, 0.55, front + 2.0),
            rot: Quat::from_rotation_y(0.15),
            vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            inv_mass: 1.0 / mass,
            inv_inertia: Vec3::ONE / inertia,
            share: 1.0,
            count: 0,
        }],
        shapes: vec![ProxyShape::new(0, Vec3::ZERO, Quat::IDENTITY, ProxyGeom::Box { half }, 3, None)],
        frozen: false,
    };
    set.begin_window();
    let cap = CouplingCapacity { bodies: 4, shapes: 8, planes: 64 };
    let mut g = CudaExplicitBeams::with_coupling(std::slice::from_ref(&car), Some(cap)).expect("CUDA");
    g.set_vehicle_contact(false);
    g.write_proxies(0, &set).unwrap();
    g.set_coupling_on(true).unwrap();
    let mut moving = 0u32;
    for f in 0..40u32 {
        let snap = g.snapshot().unwrap();
        let mut ends = Vec::new();
        for (label, wide, list, fused) in [
            ("coupled, frame kernel", false, false, false),
            ("coupled, wide, no list", true, false, false),
            ("coupled, wide, list", true, true, false),
            ("coupled, wide, list, fused", true, true, true),
        ] {
            g.restore(&snap).unwrap();
            assert_eq!(g.set_wide(wide), wide, "{label}: the wide passes not taken");
            g.set_wide_list(list);
            g.set_self_split(false);
            g.set_wide_fused(fused);
            g.frame(34).unwrap();
            ends.push((label, coupled_state(&mut g)));
        }
        for (label, w) in &ends[1..] {
            if let Some(d) = first_diff(&ends[0].1, w) {
                panic!("frame {f}: {label} differs from the coupled frame kernel: {d}");
            }
        }
        let mut now = set.clone();
        g.read_proxies(0, &mut now).unwrap();
        moving += u32::from(now.bodies[0].vel.length() > 1e-4);
    }
    eprintln!("40 coupled frames bit for bit on the four paths; frames ending with the box moving {moving}");
    assert!(moving > 0, "the box was never hit: the coupling is not tested");
}

/// A lone coupled car with vehicle sleep (the ring page's `ring-sedan-sleep` row): the
/// generated sedan parked, a box beside it, on the frame kernel against the wide passes,
/// which hold sleep's rule for a lone vehicle (`FramePlanner::set_wide_sleep`, on by default
/// on the WebGPU host). Every state word the same through the car falling asleep.
#[test]
fn coupled_sleeping_car_frame_kernel_and_wide_passes_agree() {
    use engine_exec::explicit_plan::CouplingCapacity;
    use engine_softbody::explicit_rigid::{ProxyGeom, ProxySet, ProxyShape, RigidProxy};
    use engine_softbody::explicit_sleep::VehicleSleep;
    use engine_softbody_authoring::authoring::{build, style, BuildParams, Resolution};
    use glam::Quat;
    if !gpu() {
        return;
    }
    let truck = build(&style("sedan").unwrap(), &BuildParams { resolution: Resolution::Low, ..Default::default() }).unwrap().truck;
    let settings = ExplicitBeamsSettings { triangle_throttle: false, ..Default::default() };
    let mut car = ExplicitBeams::from_truck_config(&truck, None, Vec3::ZERO, Vec3::ZERO, settings).expect("spawn");
    let low = car.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    for n in &mut car.nodes {
        n.pos.y += 0.005 - low;
    }
    car.anti_clip = true;
    car.fixed_contact = true;
    car.finish();
    let mut set = ProxySet {
        bodies: vec![RigidProxy {
            body: 1,
            pos: Vec3::new(3.0, 0.5, 0.0),
            rot: Quat::IDENTITY,
            vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            inv_mass: 1.0 / 100.0,
            inv_inertia: Vec3::splat(0.06),
            share: 1.0,
            count: 0,
        }],
        shapes: vec![ProxyShape::new(0, Vec3::ZERO, Quat::IDENTITY, ProxyGeom::Box { half: Vec3::splat(0.5) }, 3, None)],
        frozen: false,
    };
    set.begin_window();
    let cap = CouplingCapacity { bodies: 4, shapes: 8, planes: 64 };
    // (Looser than the default so the car sleeps within the test's two seconds.)
    let sleep = VehicleSleep { speed: 5.0, reach: 0.5, dwell: 200 };
    let mut g = CudaExplicitBeams::with_settings(std::slice::from_ref(&car), Some(cap), Some(sleep)).expect("CUDA");
    g.set_vehicle_contact(false);
    g.planner_mut().set_wide_sleep(true);
    g.write_proxies(0, &set).unwrap();
    g.set_coupling_on(true).unwrap();
    assert!(g.sleep_on(), "vehicle sleep on");
    // (Vehicle 0's sleep record: still steps, flags; bit 0 asleep.)
    let rec_of = |w: &[(&str, Vec<u32>)]| w.iter().find(|(n, _)| *n == "sleep record").expect("sleep record").1.clone();
    let (mut asleep, mut still) = (0u32, 0u32);
    for f in 0..120u32 {
        let snap = g.snapshot().unwrap();
        let mut ends = Vec::new();
        for (label, wide) in [("coupled, sleep, frame kernel", false), ("coupled, sleep, wide, list, fused", true)] {
            g.restore(&snap).unwrap();
            assert_eq!(g.set_wide(wide), wide, "{label}: the wide passes not taken");
            g.set_wide_list(true);
            g.set_self_split(false);
            g.set_wide_fused(true);
            g.frame(34).unwrap();
            ends.push((label, coupled_state(&mut g)));
        }
        if let Some(d) = first_diff(&ends[0].1, &ends[1].1) {
            panic!("frame {f}: {} differs from the frame kernel: {d}", ends[1].0);
        }
        let r = rec_of(&ends[0].1);
        asleep += r[1] & 1;
        still = still.max(r[0]);
    }
    eprintln!("120 coupled frames with vehicle sleep bit for bit on both paths; frames ending asleep {asleep}, most still steps {still}");
    assert!(asleep > 0, "the car never slept: sleep's rule is not tested");
}
