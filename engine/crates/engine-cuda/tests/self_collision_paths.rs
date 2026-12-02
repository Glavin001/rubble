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

/// The coupled paths of `car` against the proxies `set` over `frames` frames, each from one
/// state: the frame kernel without the count's records (the reference) against the frame
/// kernel and the wide passes with them, and the fused wide passes without. Frames ending
/// with a proxy body moving.
fn coupled_paths_agree(
    car: &ExplicitBeams,
    set: &engine_softbody::explicit_rigid::ProxySet,
    cap: engine_exec::explicit_plan::CouplingCapacity,
    frames: u32,
) -> u32 {
    let mut g = CudaExplicitBeams::with_coupling(std::slice::from_ref(car), Some(cap)).expect("CUDA");
    g.set_vehicle_contact(false);
    g.write_proxies(0, &set).unwrap();
    g.set_coupling_on(true).unwrap();
    let w_rec = engine_exec::explicit_plan::coupling::W_CPL_REC;
    let rec_base = g.layout().words[w_rec];
    assert_ne!(rec_base, 0, "a fleet with coupling room has the count's records");
    let mut moving = 0u32;
    for f in 0..frames {
        let snap = g.snapshot().unwrap();
        let mut ends = Vec::new();
        for (label, wide, list, fused, rec) in [
            ("coupled, frame kernel, no records", false, false, false, false),
            ("coupled, frame kernel", false, false, false, true),
            ("coupled, wide, no list", true, false, false, true),
            ("coupled, wide, list", true, true, false, true),
            ("coupled, wide, list, fused", true, true, true, true),
            ("coupled, wide, list, fused, no records", true, true, true, false),
        ] {
            g.restore(&snap).unwrap();
            assert_eq!(g.set_wide(wide), wide, "{label}: the wide passes not taken");
            g.set_wide_list(list);
            g.set_self_split(false);
            g.set_wide_fused(fused);
            g.planner_mut().words[w_rec] = if rec { rec_base } else { 0 };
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
        moving += u32::from(now.bodies.iter().any(|b| b.vel.length() > 1e-4));
    }
    moving
}

/// The same sedan coupled to a rigid box (a proxy) in its path before the wall: the frame
/// kernel against the wide passes with the coupling on (coupled-wide.md). The wide passes
/// run the coupling in their aux pass (coupleStep, driveStep before each step's
/// wide_nodes; the coupling's end after the last step) and the proxies' contacts in
/// wide_nodes; fused, steps 1..'s coupling on the step before's list kernel. Every state
/// word the same (the proxies' bodies and sums among them), frame by frame from one state.
/// The reference runs without the count's records (coupling::W_CPL_REC 0: each node phase
/// tests its shapes itself); every other path with them, and the fused one without too.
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
    let moving = coupled_paths_agree(&car, &set, CouplingCapacity { bodies: 4, shapes: 8, planes: 64 }, 40);
    eprintln!("40 coupled frames bit for bit on the six paths (with and without the count's records); frames ending with the box moving {moving}");
    assert!(moving > 0, "the box was never hit: the coupling is not tested");
}

/// The ring's peak, in small: the sedan with two slide nodes (the ETK's kind of car) into a
/// wall of 12 overlapping rigid bricks (bodies of their own) before the static wall, so
/// nodes sit inside one, two, three and more shapes at once (the count's records hold up
/// to three; past that the node phase tests as before). The same six paths, bit for bit.
#[test]
fn coupled_slide_car_into_bricks_paths_agree() {
    use engine_exec::explicit_plan::CouplingCapacity;
    use engine_softbody::explicit_rigid::{ProxyGeom, ProxySet, ProxyShape, RigidProxy};
    use glam::Quat;
    if !gpu() {
        return;
    }
    let car = with_slides(sedan_into_wall());
    let front = car.nodes.iter().map(|n| (car.origin + n.pos).z).fold(f32::MIN, f32::max);
    let (half, mass) = (Vec3::new(0.4, 0.2, 0.25), 40.0f32);
    let inertia = Vec3::new(
        mass / 3.0 * (half.y * half.y + half.z * half.z),
        mass / 3.0 * (half.x * half.x + half.z * half.z),
        mass / 3.0 * (half.x * half.x + half.y * half.y),
    );
    let mut set = ProxySet { bodies: Vec::new(), shapes: Vec::new(), frozen: false };
    for i in 0..12u32 {
        // 4 across, 3 high, each overlapping its neighbours by half a brick.
        let (col, row) = ((i % 4) as f32, (i / 4) as f32);
        set.bodies.push(RigidProxy {
            body: 10 + i,
            pos: Vec3::new(19.0 + 0.4 * col, 0.2 + 0.2 * row, front + 1.5 + 0.1 * (i % 2) as f32),
            rot: Quat::from_rotation_y(0.1 * (i % 3) as f32),
            vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            inv_mass: 1.0 / mass,
            inv_inertia: Vec3::ONE / inertia,
            share: 1.0,
            count: 0,
        });
        set.shapes.push(ProxyShape::new(i, Vec3::ZERO, Quat::IDENTITY, ProxyGeom::Box { half }, 10 + i, None));
    }
    set.begin_window();
    let moving = coupled_paths_agree(&car, &set, CouplingCapacity { bodies: 16, shapes: 16, planes: 64 }, 30);
    eprintln!("30 frames of the slide car into 12 bricks bit for bit on the six paths; frames ending with a brick moving {moving}");
    assert!(moving > 0, "no brick was hit: the coupling is not tested");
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

/// `car` with two slide nodes on a two-segment rail (spec §3.4; the community ETK K-series
/// has two): the rail is two of the car's beams end to end near its middle, each slide node
/// the car's node nearest a segment's middle (off the rail: its spring pulls from the first
/// step), one that holds and one that breaks away (its limit half its first pull).
fn with_slides(mut car: ExplicitBeams) -> ExplicitBeams {
    use engine_softbody::explicit_beams::Beam;
    use engine_softbody::explicit_triggers::{segment_point, RailSegment, SlideNode};
    let beams = car.beams.clone();
    let pos: Vec<Vec3> = car.nodes.iter().map(|n| n.pos).collect();
    let free = |n: u32| car.nodes[n as usize].mass > 0.0;
    let long = |b: &Beam| pos[b.a as usize].distance(pos[b.b as usize]) >= 0.2;
    let mid = pos.iter().copied().sum::<Vec3>() / pos.len() as f32;
    let mut best: Option<(f32, u32, u32)> = None;
    for (i, a) in beams.iter().enumerate() {
        if !long(a) || !free(a.a) || !free(a.b) {
            continue;
        }
        for (j, b) in beams.iter().enumerate() {
            if j == i || b.a != a.b || b.b == a.a || !long(b) || !free(b.b) {
                continue;
            }
            let d = pos[a.b as usize].distance(mid);
            if best.is_none_or(|x| d < x.0) {
                best = Some((d, i as u32, j as u32));
            }
        }
    }
    let (_, a, b) = best.expect("two beams end to end");
    let (ba, bb) = (beams[a as usize], beams[b as usize]);
    car.segments = vec![
        RailSegment { beam: a, prev: None, next: Some(1) },
        RailSegment { beam: b, prev: Some(0), next: None },
    ];
    let ends = [ba.a, ba.b, bb.b];
    let nearest = |seg: &Beam, skip: Option<u32>| {
        let m = (pos[seg.a as usize] + pos[seg.b as usize]) * 0.5;
        (0..pos.len() as u32)
            .filter(|n| !ends.contains(n) && Some(*n) != skip && free(*n))
            .min_by(|x, y| pos[*x as usize].distance(m).total_cmp(&pos[*y as usize].distance(m)))
            .unwrap()
    };
    let s0 = nearest(&ba, None);
    let s1 = nearest(&bb, Some(s0));
    let spring = 5.0e3;
    let (q, _, _) = segment_point(pos[bb.a as usize], pos[bb.b as usize], pos[s1 as usize]);
    let weak = 0.5 * spring * q.distance(pos[s1 as usize]);
    car.slides = vec![
        SlideNode { node: s0, spring, break_force: 1.0e9, tolerance: 0.0, segment: Some(0), broken_away: false },
        SlideNode { node: s1, spring, break_force: weak, tolerance: 0.0, segment: Some(1), broken_away: false },
    ];
    car
}

/// Slide nodes on the wide passes (coupled-wide.md: an aero car whose only aero feature is
/// slide nodes, as the community ETK K-series, runs them): the generated sedan into a wall
/// with two slide nodes, the frame kernel (the aero modules, EB_AERO) against the wide
/// passes (wide_nodes and wide_hits built with EB_SLIDES) without and with the kept list,
/// fused, and the frame kernel's self split. Every state word the same (the slide state
/// and slots among them), frame by frame from one state.
#[test]
fn slide_nodes_frame_kernel_and_wide_passes_agree() {
    if !gpu() {
        return;
    }
    let car = with_slides(sedan_into_wall());
    let mut g = CudaExplicitBeams::new(std::slice::from_ref(&car)).expect("CUDA");
    assert!(g.layout().aero && g.layout().wide_ok, "slide nodes alone: the aero modules and the wide passes");
    g.set_vehicle_contact(false);
    for f in 0..40u32 {
        let snap = g.snapshot().unwrap();
        let mut ends = Vec::new();
        for (label, wide, list, on) in [
            ("slides, frame kernel", false, false, false),
            ("slides, wide, no list", true, false, false),
            ("slides, wide, list", true, true, false),
            ("slides, frame kernel, self split", false, false, true),
            ("slides, wide, list, fused", true, true, true),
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
                panic!("frame {f}: {label} differs from the frame kernel: {d}");
            }
        }
    }
    eprintln!("40 frames with two slide nodes bit for bit on the five paths");
}

/// The generated sedan parked with the same two slide nodes against the CPU reference, on
/// the wide passes and on the frame kernel: 1 s within explicit_parity's bars for a car at
/// rest (rms 3 mm, max 1 cm), and the slide nodes doing work (the held one pulled to its
/// rail: over 1 cm nearer it than without slide nodes, GPU within 1 mm of the CPU; the
/// weak one, at half its first pull, breaks away).
#[test]
fn slide_nodes_on_the_wide_passes_match_cpu() {
    use engine_softbody::explicit_beams::FrameClock;
    use engine_softbody::explicit_triggers::segment_point;
    use engine_softbody_authoring::authoring::{build, style, BuildParams, Resolution};
    if !gpu() {
        return;
    }
    let truck = build(&style("sedan").unwrap(), &BuildParams { resolution: Resolution::Low, ..Default::default() }).unwrap().truck;
    let mut plain = ExplicitBeams::from_truck_config(&truck, None, Vec3::ZERO, Vec3::ZERO, ExplicitBeamsSettings::default()).expect("spawn");
    let low = plain.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    for n in &mut plain.nodes {
        n.pos.y += 0.02 - low;
    }
    plain.finish();
    let car = with_slides(plain.clone());
    let s0 = car.slides[0].node as usize;
    let seg = car.beams[car.segments[0].beam as usize];
    let rail = |p: &[Vec3]| {
        let (q, _, _) = segment_point(p[seg.a as usize], p[seg.b as usize], p[s0]);
        q.distance(p[s0])
    };
    let run = |cpu: &mut ExplicitBeams, wide: bool| {
        let mut g = CudaExplicitBeams::new(std::slice::from_ref(cpu)).expect("CUDA");
        g.set_vehicle_contact(false);
        assert_eq!(g.set_wide(wide), wide, "wide {wide}");
        let mut clock = FrameClock::default();
        for _ in 0..60 {
            cpu.frame();
            g.frame(clock.next()).unwrap();
        }
        g.positions().unwrap().swap_remove(0)
    };
    let mut without = plain.clone();
    let p_without = run(&mut without, true);
    for wide in [true, false] {
        let mut cpu = car.clone();
        let p = run(&mut cpu, wide);
        let cpu_p = cpu.positions();
        let (mut sum, mut max) = (0.0f64, 0.0f32);
        for (a, b) in p.iter().zip(&cpu_p) {
            let d = a.distance(*b);
            sum += f64::from(d) * f64::from(d);
            max = max.max(d);
        }
        let rms = (sum / p.len() as f64).sqrt() as f32;
        let (r_gpu, r_cpu, r_without) = (rail(&p), rail(&cpu_p), rail(&p_without));
        eprintln!(
            "CUDA (wide {wide}) parked with two slide nodes 1 s: rms {:.3} mm max {:.3} mm against the CPU; held node's rail \
             distance GPU {:.2} mm CPU {:.2} mm, {:.2} mm without slide nodes; weak one broke away on the CPU {}",
            rms * 1e3,
            max * 1e3,
            r_gpu * 1e3,
            r_cpu * 1e3,
            r_without * 1e3,
            cpu.slides[1].broken_away
        );
        assert!(rms < 3e-3 && max < 1e-2, "rms {rms} max {max}");
        assert!((r_gpu - r_cpu).abs() < 1e-3, "held node's rail distance GPU {r_gpu} CPU {r_cpu}");
        assert!(r_cpu < r_without - 1e-2, "the held slide node pulled to its rail: {r_cpu} against {r_without}");
        assert!(cpu.slides[1].broken_away, "the weak slide node (half its first pull) breaks away");
    }
}
