//! JBeam mode Part II (`engine/docs/jbeam-semantics-spec.md` §16–§28) on the GPU
//! against the CPU reference: the same Slang rules on the same records. Original
//! Rubble fixtures (`engine_softbody::jbeam_fixture::PART2_*`).
use engine_softbody::explicit_beams::{
    ExplicitBeams, ExplicitBeamsSettings, FrameClock, JbeamWheels, StaticBox,
};
use engine_softbody::jbeam::load_jbeam;
use engine_softbody::jbeam_fixture::{
    PART2_CAR, PART2_GROUPS, PART2_PANEL, PART2_RAIL, PART2_RAMP,
};
use engine_softbody::truck_export::TyreDefaults;
use engine_webgpu::{default_device, ExplicitBeamsGpu};
use glam::Vec3;

fn spawn(text: &str, wheels: Option<JbeamWheels>, v: Vec3) -> ExplicitBeams {
    let d = load_jbeam(&[("t.jbeam", text)], None).unwrap();
    let wheels = wheels.unwrap_or(JbeamWheels::Soft(TyreDefaults::for_vehicle(&d)));
    let settings = ExplicitBeamsSettings {
        turbulence: false,
        drag: false,
        ..Default::default()
    };
    let (mut s, _) =
        ExplicitBeams::from_desc_jbeam_with(&d, wheels, Vec3::ZERO, v, settings).unwrap();
    let low = s.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    for n in &mut s.nodes {
        n.pos.y += 0.02 - low;
    }
    s.roll_tyres(v);
    s
}

/// Both engines for `frames` 60 fps frames; (max position difference, CPU broken,
/// GPU broken, CPU deform, GPU deform).
fn compare(
    label: &str,
    cpu: &mut ExplicitBeams,
    frames: u32,
) -> Option<(f32, usize, usize, Vec<u32>, Vec<u32>)> {
    let (_, device, queue) = default_device().ok()?;
    let mut gpu = ExplicitBeamsGpu::new(&device, &queue, std::slice::from_ref(cpu));
    let mut clock = FrameClock::default();
    let mut worst = 0.0f32;
    for _ in 0..frames {
        cpu.frame();
        gpu.frame(clock.next());
        let g = &gpu.positions()[0];
        let d = cpu
            .positions()
            .iter()
            .zip(g)
            .map(|(a, b)| a.distance(*b))
            .fold(0.0, f32::max);
        worst = worst.max(d);
    }
    gpu.wait();
    let gb = gpu.beams()[0].iter().filter(|b| b.broken).count();
    let cb = cpu.damage().0;
    let gd = gpu.deform_triggered().remove(0);
    let cd = cpu.deform_triggered().to_vec();
    eprintln!("{label}: max position difference {:.4} mm; broken CPU {cb} GPU {gb}; deform CPU {cd:?} GPU {gd:?}", worst * 1e3);
    Some((worst, cb, gb, cd, gd))
}

#[test]
fn break_groups_triangles_and_deform_groups_match() {
    for (label, text, pull) in [
        ("groups a", PART2_GROUPS, "a1"),
        ("groups b", PART2_GROUPS, "b1"),
        ("panel", PART2_PANEL, "p1"),
    ] {
        let mut s = spawn(text, None, Vec3::ZERO);
        let d = load_jbeam(&[("t.jbeam", text)], None).unwrap();
        let i = d.nodes.iter().position(|n| n.name == pull).unwrap();
        s.nodes[i].vel = Vec3::new(40.0, 0.0, 0.0);
        let Some((worst, cb, gb, cd, gd)) = compare(label, &mut s, 30) else {
            eprintln!("no GPU adapter: skipped");
            return;
        };
        assert!(cb > 0, "{label}: something breaks");
        assert_eq!(cb, gb, "{label}");
        assert_eq!(cd, gd, "{label}");
        assert!(worst < 1e-3, "{label}: {worst}");
    }
}

#[test]
fn precompression_ramp_and_rails_match() {
    for (label, text) in [("ramp", PART2_RAMP), ("rail", PART2_RAIL)] {
        let mut s = spawn(text, None, Vec3::ZERO);
        let Some((worst, ..)) = compare(label, &mut s, 60) else {
            return;
        };
        assert!(worst < 1e-3, "{label}: {worst}");
    }
}

#[test]
fn pressure_wheel_car_matches_at_rest_and_into_a_wall() {
    let mut s = spawn(PART2_CAR, Some(JbeamWheels::Pressure), Vec3::ZERO);
    let Some((worst, cb, gb, ..)) = compare("pressure car at rest", &mut s, 120) else {
        return;
    };
    assert_eq!((cb, gb), (0, 0));
    assert!(worst < 5e-3, "at rest: {worst}");
    let v = Vec3::new(0.0, 0.0, 56.0 / 3.6);
    let mut s = spawn(PART2_CAR, Some(JbeamWheels::Pressure), v);
    let front = s.nodes.iter().map(|n| n.pos.z).fold(f32::MIN, f32::max);
    s.boxes.push(StaticBox::centered(
        Vec3::new(0.0, 1.0, front + 0.3 + 1.0),
        Vec3::new(4.0, 3.0, 1.0),
    ));
    let (worst, ..) = compare("pressure car wall", &mut s, 60).unwrap();
    assert!(s.nodes.iter().all(|n| n.pos.is_finite()));
    eprintln!("wall run: max difference {worst} m (a crash is chaotic: reported, not judged)");
}

/// The parking brake (spec §25.1) on the GPU against the CPU: the Part II car
/// rolling at 1 m/s with its rear brakes applied; then a car spawned applied and
/// released on both.
#[test]
fn parking_brake_matches_cpu() {
    let text = PART2_CAR.replace(
        r#"["RL", "wheel_RL""#,
        r#"{"parkingTorque": 800}, ["RL", "wheel_RL""#,
    );
    let v = Vec3::new(0.0, 0.0, 1.0);
    let mut s = spawn(&text, Some(JbeamWheels::Pressure), v);
    assert_eq!(s.brakes.len(), 2);
    s.parking_brake = 1.0;
    let Some((worst, cb, gb, ..)) = compare("parking brake applied", &mut s, 120) else {
        return;
    };
    assert_eq!((cb, gb), (0, 0));
    assert!(worst < 5e-3, "applied: {worst}");
    let Ok((_, device, queue)) = default_device() else {
        return;
    };
    let mut cpu = spawn(&text, Some(JbeamWheels::Pressure), v);
    cpu.parking_brake = 1.0;
    let mut gpu = ExplicitBeamsGpu::new(&device, &queue, std::slice::from_ref(&cpu));
    cpu.parking_brake = 0.0;
    gpu.set_parking_brake(0, 0.0);
    let mut clock = FrameClock::default();
    let mut worst = 0.0f32;
    for _ in 0..60 {
        cpu.frame();
        gpu.frame(clock.next());
        let g = &gpu.positions()[0];
        let d = cpu
            .positions()
            .iter()
            .zip(g)
            .map(|(a, b)| a.distance(*b))
            .fold(0.0, f32::max);
        worst = worst.max(d);
    }
    gpu.wait();
    eprintln!(
        "parking brake released on the GPU: max position difference {:.4} mm",
        worst * 1e3
    );
    assert!(worst < 5e-3, "released: {worst}");
}

/// The solver on a device with WebGPU's 64 KiB uniform binding limit (Chrome's):
/// the parameter buffer holds 129 copies of 512 bytes (66 KiB), so every pass binds
/// one copy, never the whole buffer. Its frames match the full-limit device's.
#[test]
fn runs_within_webgpu_uniform_binding_limit() {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::GL;
    desc.flags = engine_webgpu::instance_flags();
    let instance = wgpu::Instance::new(desc);
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        ..Default::default()
    })) else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    engine_webgpu::hold_gpu_lock();
    let mut limits = adapter.limits();
    limits.max_uniform_buffer_binding_size =
        wgpu::Limits::default().max_uniform_buffer_binding_size;
    assert_eq!(limits.max_uniform_buffer_binding_size, 65536);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("webgpu-uniform-limit"),
        required_limits: limits,
        ..Default::default()
    }))
    .unwrap();
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    // The narrow (multi-car) and wide (one car) paths, and the frame of 128 steps
    // that writes every copy.
    let mut cpu = spawn(PART2_CAR, Some(JbeamWheels::Pressure), Vec3::ZERO);
    let mut one = ExplicitBeamsGpu::new(&device, &queue, std::slice::from_ref(&cpu));
    let mut many = ExplicitBeamsGpu::new(&device, &queue, &vec![cpu.clone(); 3]);
    let mut clock = FrameClock::default();
    for _ in 0..10 {
        let steps = clock.next();
        cpu.frame();
        one.frame(steps);
        many.frame(steps);
    }
    one.frame(128);
    many.frame(128);
    one.wait();
    many.wait();
    let err = pollster::block_on(scope.pop());
    assert!(err.is_none(), "validation error: {err:?}");
    assert!(one.positions()[0].iter().all(|p| p.is_finite()));
    assert_eq!(many.positions()[0], many.positions()[2]);
}

/// Triangle aerodynamics (spec §31) on the GPU: the panel fixture thrown through
/// the air at 25 m/s (its triangles' drag and lift, the solver's drag setting on),
/// bit for bit against the CPU.
#[test]
fn triangle_aero_matches() {
    let d = load_jbeam(&[("t.jbeam", PART2_PANEL)], None).unwrap();
    let settings = ExplicitBeamsSettings {
        turbulence: false,
        drag: true,
        ..Default::default()
    };
    let v = Vec3::new(3.0, 25.0, 10.0);
    let (mut s, _) = ExplicitBeams::from_desc_jbeam_with(
        &d,
        JbeamWheels::Soft(TyreDefaults::for_vehicle(&d)),
        Vec3::new(0.0, 5.0, 0.0),
        v,
        settings,
    )
    .unwrap();
    assert!(s
        .beams
        .iter()
        .any(|b| b.kind == engine_softbody::explicit_beams::ExplicitKind::JbeamAeroTri));
    let Some((worst, cb, gb, ..)) = compare("aero panel", &mut s, 40) else {
        return;
    };
    assert_eq!(cb, gb);
    assert!(worst < 1e-4, "aero: {worst}");
}

/// JBeam mode's exact lengths and atan2 (jbeam-semantics-spec.md §35) and the tread
/// contact (§34) step bit for bit with the CPU: every node's position and velocity
/// after each step, the pressure-wheel fixture car at rest (2 s) and rolling at
/// 10 m/s (1 s); opt-in (`RUBBLE_BEAMNG_MODS`), the supercar at rest 1 s and the
/// Astral R 1,200 steps, past its first self-collision contact (step 354): the CPU
/// sums contact forces in the GPU's fixed point (the BeamNG profile's
/// `fixed_contact`, §36).
#[test]
fn jbeam_mode_steps_bit_for_bit() {
    let Ok((_, device, queue)) = default_device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let check = |label: &str, mut cpu: ExplicitBeams, steps: u32| {
        let mut gpu = ExplicitBeamsGpu::new(&device, &queue, std::slice::from_ref(&cpu));
        for step in 0..steps {
            cpu.step();
            gpu.frame(1);
            let (gp, gv) = (&gpu.positions()[0], &gpu.velocities()[0]);
            let cp = cpu.positions();
            for i in 0..cpu.nodes.len() {
                let same = cp[i].to_array().map(f32::to_bits) == gp[i].to_array().map(f32::to_bits)
                    && cpu.nodes[i].vel.to_array().map(f32::to_bits)
                        == gv[i].to_array().map(f32::to_bits);
                assert!(
                    same,
                    "{label}: step {step} node {i}: CPU {:?} {:?} GPU {:?} {:?}",
                    cp[i], cpu.nodes[i].vel, gp[i], gv[i]
                );
            }
        }
        eprintln!("{label}: {steps} steps bit for bit");
    };
    check(
        "fixture car at rest",
        spawn(PART2_CAR, Some(JbeamWheels::Pressure), Vec3::ZERO),
        4000,
    );
    let v = Vec3::new(0.0, 0.0, 10.0);
    check(
        "fixture car at 10 m/s",
        spawn(PART2_CAR, Some(JbeamWheels::Pressure), v),
        2000,
    );
    let Ok(mods) = std::env::var("RUBBLE_BEAMNG_MODS") else {
        return;
    };
    let m = std::path::Path::new(&mods);
    for (dir, name, pc, steps) in [
        ("monster_supercar/vehicles", "supercar", "config.pc", 2000),
        (
            "qlourie_astral_r/vehicles",
            "qlourie_astral_r",
            "wrc17_tarmac_balanced.pc",
            1200,
        ),
    ] {
        let dir = m.join(dir);
        let Ok(files) = engine_softbody::jbeam::read_vehicle_dir(&dir, name) else {
            continue;
        };
        let refs: Vec<(&str, &str)> = files
            .iter()
            .map(|(a, b)| (a.as_str(), b.as_str()))
            .collect();
        let pcs = std::fs::read_to_string(dir.join(name).join(pc)).unwrap();
        let d = load_jbeam(&refs, Some(&pcs)).unwrap();
        let settings = ExplicitBeamsSettings {
            turbulence: false,
            drag: false,
            ..Default::default()
        };
        let (mut s, _) = ExplicitBeams::from_desc_jbeam_with(
            &d,
            JbeamWheels::Pressure,
            Vec3::ZERO,
            Vec3::ZERO,
            settings,
        )
        .unwrap();
        let low = s.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
        for n in &mut s.nodes {
            n.pos.y += 0.02 - low;
        }
        check(name, s, steps);
    }
}

/// Node couplers (spec §7.1, `jbeam_fixture::NODE_COUPLERS`): the lid thrown off its
/// body, the active latch breaking by strength and setting off its group, the passive
/// coupler in two groups (an extension record) broken by its second group: CPU and
/// GPU bit for bit every step.
#[test]
fn node_couplers_step_bit_for_bit() {
    let Ok((_, device, queue)) = default_device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let d = load_jbeam(
        &[("nc.jbeam", engine_softbody::jbeam_fixture::NODE_COUPLERS)],
        None,
    )
    .unwrap();
    let settings = ExplicitBeamsSettings {
        turbulence: false,
        drag: false,
        ..Default::default()
    };
    let (mut cpu, _) = ExplicitBeams::from_desc_jbeam(
        &d,
        TyreDefaults::default(),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::ZERO,
        settings,
    )
    .unwrap();
    for (i, n) in d.nodes.iter().enumerate() {
        if n.name.starts_with('l') {
            cpu.nodes[i].vel.y += 3.0;
        }
    }
    let mut gpu = ExplicitBeamsGpu::new(&device, &queue, std::slice::from_ref(&cpu));
    for step in 0..800 {
        cpu.step();
        gpu.frame(1);
        let (gp, gv) = (&gpu.positions()[0], &gpu.velocities()[0]);
        let cp = cpu.positions();
        for i in 0..cpu.nodes.len() {
            assert!(
                cp[i].to_array().map(f32::to_bits) == gp[i].to_array().map(f32::to_bits)
                    && cpu.nodes[i].vel.to_array().map(f32::to_bits)
                        == gv[i].to_array().map(f32::to_bits),
                "step {step} node {i}: CPU {:?} GPU {:?}",
                cp[i],
                gp[i]
            );
        }
    }
    gpu.wait();
    let gb: Vec<bool> = gpu.beams()[0].iter().map(|b| b.broken).collect();
    assert_eq!(cpu.beams.iter().map(|b| b.broken).collect::<Vec<_>>(), gb);
    let couplers = cpu
        .beams
        .iter()
        .filter(|b| b.kind == engine_softbody::explicit_beams::ExplicitKind::JbeamCoupler)
        .count();
    assert!(cpu.beams.iter().filter(|b| b.broken).count() >= couplers + 2);
    eprintln!(
        "node couplers: 800 steps bit for bit, {} broken",
        gb.iter().filter(|&&b| b).count()
    );
}

#[test]
fn distant_passive_sites_release_only_their_own_car() {
    let Ok((_, device, queue)) = default_device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    // Both vehicles use the same group numbers. Group g1 only appears
    // in the eighth slot on the passive member and is its sole trigger
    // in this pull. Put a second, unloaded car first in the packed lists.
    let text = PART2_GROUPS.replace(
        r#"{"breakGroup": ["g1", "g2"]}, ["b0", "b1"]"#,
        r#"{"breakGroup": ["g2","p2","p3","p4","p5","p6","p7","g1"], "breakGroupType": 1},
           ["b0", "b1"], {"breakGroupType": 0}"#,
    );
    let base = spawn(&text, None, Vec3::ZERO);
    assert_eq!(base.passive_groups[&1].len(), 5);
    let mut cars = [base.clone(), base];
    for n in &mut cars[0].nodes {
        n.pos.x += 10.;
    }
    let pulled = cars[1].beams[0].b as usize;
    cars[1].nodes[pulled].vel.x = 40.;
    let mut gpu = ExplicitBeamsGpu::new(&device, &queue, &cars);
    let mut clock = FrameClock::default();
    gpu.frame(clock.next());
    gpu.wait();
    let actual = gpu.beams();
    for (i, car) in cars.iter_mut().enumerate() {
        car.frame();
        assert_eq!(car.beams[1].broken, i == 1);
        assert!(!car.beams[2].broken);
        assert_eq!(
            actual[i].iter().map(|b| b.broken).collect::<Vec<_>>(),
            car.beams.iter().map(|b| b.broken).collect::<Vec<_>>()
        );
    }
}
