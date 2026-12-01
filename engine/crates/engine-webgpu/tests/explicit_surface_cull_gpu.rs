//! The surface pass's vehicle cull (`ExplicitBeamsGpu::set_surface_cull`,
//! `FramePlanner::set_surface_cull`: the fast schedules' prep gives a vehicle whose padded
//! nodes' box meets no static slot and no proxy sphere no find or apply work) against the
//! prep without it, both on the fast schedules: each frame from one saved state both
//! ways, every state word, coupling word and node position and velocity the same, the
//! cull's prep launched, and whether the cull was on at the frame's last step
//! (vehicle-perf-first-principles.md, the last section).
//!
//! * a lone car far from its wall slot: culled on every frame; with a static pole far
//!   off (a proxy: the pair path, which the cull leaves alone): not culled;
//! * a lone car into a wall slot: culled while far, not culled once near, the wall met;
//! * a lone car into a free pole: the pole pushed;
//! * a lone car beside a slot parallel to its path, 1 cm and 10 cm from its side (the
//!   band is 2.5 cm): the margin, not culled within it, culled past it;
//! * three cars with vehicle contact, a head-on pair and one alone into its wall.

use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, StaticBox};
use engine_softbody::explicit_rigid::{ProxyGeom, ProxySet, ProxyShape, RigidProxy};
use engine_webgpu::explicit_coupling::{read_proxies, read_words, write_proxies};
use engine_webgpu::{default_device, CouplingCapacity, ExplicitBeamsGpu};
use glam::{Quat, Vec3};

const CAP: CouplingCapacity = CouplingCapacity { bodies: 4, shapes: 8, planes: 128 };
const HALF: Vec3 = Vec3::new(0.1, 0.9, 0.1);
/// The kernel's SURF_CULLED (a culled vehicle's record, .z).
const CULLED: u32 = 0x8000_0000;

fn first_diff(a: &[(&str, Vec<u32>)], b: &[(&str, Vec<u32>)]) -> Option<String> {
    for ((name, x), (_, y)) in a.iter().zip(b) {
        if x.len() != y.len() {
            return Some(format!("{name}: lengths {} and {}", x.len(), y.len()));
        }
        if let Some(i) = x.iter().zip(y).position(|(p, q)| p != q) {
            let count = x.iter().zip(y).filter(|(p, q)| p != q).count();
            return Some(format!("{name}[{i}] ({:#x} vs {:#x}), {count} words differ", x[i], y[i]));
        }
    }
    None
}

fn node_bits(gpu: &ExplicitBeamsGpu) -> Vec<u32> {
    let p = gpu.positions();
    let v = gpu.velocities();
    p.iter().chain(v.iter()).flatten().flat_map(|x| x.to_array().map(f32::to_bits)).collect()
}

/// The repo sedan with surface contact, facing +z (or −z with `back`), its front at
/// `at`, 2 cm off the ground, moving at `speed` along its heading.
fn sedan(at: Vec3, back: bool, speed: f32) -> ExplicitBeams {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/explicit-beams-acceptance/vehicles/rubble_sedan_ror.truck"
    ))
    .expect("sedan");
    let settings = ExplicitBeamsSettings { drag: false, turbulence: false, ..Default::default() };
    let mut s = ExplicitBeams::from_truck(&text, Vec3::ZERO, Vec3::ZERO, settings).unwrap();
    let bounds = |s: &ExplicitBeams| s.nodes.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), n| (a.min(n.pos), b.max(n.pos)));
    let (lo, hi) = bounds(&s);
    let along_x = hi.x - lo.x > hi.z - lo.z;
    let dir = if back { -1.0 } else { 1.0 };
    for n in &mut s.nodes {
        let p = if along_x { Vec3::new(-n.pos.z, n.pos.y, n.pos.x) } else { n.pos };
        n.pos = Vec3::new(dir * p.x, p.y, dir * p.z);
    }
    let (lo, hi) = bounds(&s);
    let front = if back { lo.z } else { hi.z };
    let shift = Vec3::new(at.x - 0.5 * (lo.x + hi.x), at.y + 0.02 - lo.y, at.z - front);
    for n in &mut s.nodes {
        n.pos += shift;
        n.vel = Vec3::new(0.0, 0.0, dir * speed);
    }
    s.ground = at.y;
    s.surface_contact = true;
    s.dissipative_contact = true;
    s
}

fn bounds(s: &ExplicitBeams) -> (Vec3, Vec3) {
    s.nodes.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), n| (a.min(n.pos), b.max(n.pos)))
}

/// A 20 cm box pole at `at`: static (`mass` 0) or free.
fn pole(at: Vec3, mass: f32) -> ProxySet {
    let (inv_mass, inv_inertia) = if mass > 0.0 {
        let h = HALF;
        let i = Vec3::new(h.y * h.y + h.z * h.z, h.x * h.x + h.z * h.z, h.x * h.x + h.y * h.y) * (mass / 3.0);
        (1.0 / mass, Vec3::ONE / i)
    } else {
        (0.0, Vec3::ZERO)
    };
    let mut set = ProxySet {
        bodies: vec![RigidProxy {
            body: 7,
            pos: at,
            rot: Quat::from_rotation_y(0.3),
            vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            inv_mass,
            inv_inertia,
            share: 1.0,
            count: 0,
        }],
        shapes: vec![ProxyShape::new(0, Vec3::ZERO, Quat::IDENTITY, ProxyGeom::Box { half: HALF }, 3, None)],
        frozen: false,
    };
    set.begin_window();
    set
}

/// Per vehicle, whether the last step's prep culled it (its record's .z).
fn culled(gpu: &ExplicitBeamsGpu, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<bool> {
    let nv = gpu.layout().spans.len();
    let at = u64::from(gpu.layout().words[16]) + 1;
    let w = read_words(device, queue, gpu.misc_buffer(), at * 16, nv as u64 * 16);
    (0..nv).map(|v| w[4 * v + 1] == 0 && w[4 * v + 2] == CULLED).collect()
}

/// `frames` frames of `steps` steps, each from one saved state with the cull off then
/// on (continuing from the on half), the fast schedules on both ways: every state,
/// coupling and node word the same, the cull's prep launched every step. Returns, per
/// frame, whether each vehicle was culled at the frame's last step.
fn compare(
    label: &str,
    gpu: &mut ExplicitBeamsGpu,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    frames: u32,
    steps: u32,
    on_path: &dyn Fn(&ExplicitBeamsGpu) -> bool,
) -> Vec<Vec<bool>> {
    gpu.set_surface_fast(true);
    let mut out = Vec::new();
    for f in 0..frames {
        let snap = gpu.snapshot();
        gpu.set_surface_cull(false);
        let before = gpu.surface_cull_launches();
        gpu.frame(steps);
        gpu.wait();
        assert_eq!(gpu.surface_cull_launches(), before, "{label}: frame {f}: the cull ran with it off");
        // (An asleep vehicle's prep does not run: its record is the last one it wrote,
        // which nothing reads until a prep writes it again.)
        let asleep = gpu.sleep_states();
        let stale = |v: usize| asleep.get(v).is_some_and(|s| s.1);
        let c = culled(gpu, device, queue);
        assert!(c.iter().enumerate().all(|(v, &c)| !c || stale(v)), "{label}: frame {f}: a record says culled with the cull off");
        let (old, old_cpl, old_nodes) = (gpu.state_words(), gpu.coupling_words(), node_bits(gpu));
        gpu.restore(&snap);
        gpu.set_surface_cull(true);
        gpu.frame(steps);
        gpu.wait();
        assert!(gpu.surface_fast() && on_path(gpu), "{label}: frame {f}: not the fast schedule");
        assert_eq!(gpu.surface_cull_launches() - before, u64::from(steps), "{label}: frame {f}: the cull's prep launches");
        out.push(culled(gpu, device, queue));
        let (new, new_cpl, new_nodes) = (gpu.state_words(), gpu.coupling_words(), node_bits(gpu));
        if let Some(d) = first_diff(&old, &new).or_else(|| first_diff(&old_cpl, &new_cpl)) {
            panic!("{label}: frame {f}: the cull differs at {d}");
        }
        assert!(old_nodes == new_nodes, "{label}: frame {f}: a node's position or velocity differs");
    }
    eprintln!("{label}: {frames} frames of {steps} steps bit for bit; culled at frame ends {:?}", out.iter().map(|c| c[0]).collect::<Vec<_>>());
    out
}

/// A lone car at 10 m/s on the wide passes, with `boxes` as static slots and a pole of
/// `mass` (0: static) at `pole_at` relative to its front centre (`None`: no proxy; with
/// one the pair path runs, which the cull leaves alone). Returns (culled at each frame's
/// end, the pole's speed, the car's mean speed along its heading).
fn lone(label: &str, boxes: &dyn Fn(Vec3, Vec3) -> Vec<StaticBox>, pole_at: Option<(Vec3, f32)>, frames: u32, steps: u32) -> Option<(Vec<bool>, f32, f32)> {
    let Ok((_, device, queue)) = default_device() else { return None };
    let mut car = sedan(Vec3::new(20.0, 0.0, -30.0), false, 10.0);
    let (lo, hi) = bounds(&car);
    car.boxes = boxes(lo, hi);
    let front = Vec3::new(0.5 * (lo.x + hi.x), 0.9, hi.z);
    let mut gpu = ExplicitBeamsGpu::with_coupling(&device, &queue, std::slice::from_ref(&car), Some(CAP));
    let mut set = pole_at.map(|(at, mass)| pole(front + at, mass));
    if let Some(set) = &set {
        write_proxies(&gpu, &queue, 0, set).unwrap();
    }
    gpu.set_coupling_on(true);
    gpu.set_self_split(true);
    gpu.set_wide_list(true);
    gpu.set_wide_fused(true);
    gpu.set_wide(true);
    let c = compare(label, &mut gpu, &device, &queue, frames, steps, &|g| g.is_wide());
    let pole_speed = set.as_mut().map_or(0.0, |set| {
        read_proxies(&gpu, &device, &queue, 0, set);
        set.bodies[0].vel.length()
    });
    let v = gpu.velocities();
    let mean = v[0].iter().map(|x| x.z).sum::<f32>() / v[0].len() as f32;
    Some((c.into_iter().map(|c| c[0]).collect(), pole_speed, mean))
}

/// A wall slot `ahead` m before the car's front, 4 m wide.
fn wall(ahead: f32) -> impl Fn(Vec3, Vec3) -> Vec<StaticBox> {
    move |lo, hi| vec![StaticBox::centered(Vec3::new(0.5 * (lo.x + hi.x), 1.0, hi.z + ahead + 0.5), Vec3::new(2.0, 1.0, 0.5))]
}

#[test]
fn tiny_lone_car_culled_is_bit_for_bit() {
    lone("tiny lone car", &wall(30.0), None, 2, 4);
}

#[test]
fn lone_car_far_from_everything_is_culled_and_bit_for_bit() {
    let Some((c, _, _)) = lone("lone car far from its slot", &wall(30.0), None, 8, 34) else { return };
    assert!(c.iter().all(|&c| c), "not culled on every frame: {c:?}");
}

#[test]
fn lone_car_with_a_far_static_pole_is_bit_for_bit() {
    // A proxy turns the pair path on: the cull leaves the vehicle to it.
    let Some((c, _, _)) = lone("lone car, a static pole 30 m off", &wall(30.0), Some((Vec3::new(30.0, 0.0, 0.0), 0.0)), 4, 34) else { return };
    assert!(c.iter().all(|&c| !c), "culled with the pair path on: {c:?}");
}

#[test]
fn lone_car_into_a_wall_culled_then_not_is_bit_for_bit() {
    let Some((c, _, speed)) = lone("lone car into a wall 0.5 m ahead", &wall(0.5), None, 12, 34) else { return };
    assert!(c[0], "not culled while far: {c:?}");
    assert!(c.iter().any(|&c| !c), "culled on every frame, the wall met: {c:?}");
    assert!(speed < 5.0, "the car did not meet the wall ({speed} m/s, from 10)");
}

#[test]
fn lone_car_into_a_free_pole_is_bit_for_bit() {
    let Some((_, pole_speed, _)) = lone("lone car into a free 60 kg pole", &wall(30.0), Some((Vec3::new(0.4, 0.0, 0.3), 60.0)), 12, 34) else { return };
    assert!(pole_speed > 0.1, "the pole was not pushed ({pole_speed} m/s)");
}

/// A slot along the car's left side, `gap` m from its nodes' box, over its whole path.
fn beside(gap: f32) -> impl Fn(Vec3, Vec3) -> Vec<StaticBox> {
    move |lo, hi| vec![StaticBox::centered(Vec3::new(lo.x - gap - 0.5, 0.5, 0.5 * (lo.z + hi.z) + 5.0), Vec3::new(0.5, 0.5, 8.0))]
}

#[test]
fn lone_car_passing_near_a_slot_is_bit_for_bit() {
    // The band is 2.5 cm: within it the vehicle box meets the slot and nothing is culled.
    let Some((c, _, _)) = lone("lone car 1 cm beside a slot", &beside(0.01), None, 6, 34) else { return };
    assert!(c.iter().all(|&c| !c), "culled within the band: {c:?}");
    let Some((c, _, _)) = lone("lone car 10 cm beside a slot", &beside(0.10), None, 6, 34) else { return };
    assert!(c[0], "not culled past the band: {c:?}");
}

#[test]
fn fleet_in_contact_culled_is_bit_for_bit() {
    let Ok((_, device, queue)) = default_device() else { return };
    // Two head-on, 1 m apart, and one alone into its own wall.
    let a = sedan(Vec3::new(0.0, 0.0, 0.0), false, 12.0);
    let b = sedan(Vec3::new(0.0, 0.0, 1.0), true, 12.0);
    let mut c = sedan(Vec3::new(12.0, 0.0, 0.0), false, 10.0);
    let (lo, hi) = bounds(&c);
    c.boxes = wall(0.5)(lo, hi);
    let mut gpu = ExplicitBeamsGpu::with_coupling(&device, &queue, &[a, b, c], Some(CAP));
    write_proxies(&gpu, &queue, 0, &pole(Vec3::new(0.7, 0.9, 0.4), 60.0)).unwrap();
    write_proxies(&gpu, &queue, 1, &pole(Vec3::new(-0.7, 0.9, 0.6), 0.0)).unwrap();
    write_proxies(&gpu, &queue, 2, &pole(Vec3::new(30.0, 0.9, 0.3), 0.0)).unwrap();
    gpu.set_coupling_on(true);
    gpu.set_vehicle_contact(true);
    gpu.set_group_split(true);
    gpu.set_self_split(true);
    let label = "three cars, a head-on pair and one alone";
    let mut grouped = 0;
    let mut culls = 0;
    for _ in 0..30 {
        let c = compare(label, &mut gpu, &device, &queue, 1, 17, &|g| g.self_split_used());
        culls += c[0].iter().filter(|&&c| c).count();
        grouped += u32::from(!gpu.contact_group_sizes().is_empty());
    }
    assert!(grouped > 0, "{label}: no contact group formed");
    eprintln!("{label}: a contact group on {grouped} of 30 frames, {culls} vehicle-frames culled at their end");
}

/// A fleet with the coupling on, each car's proxies (`None`: none), self split, vehicle
/// contact and the group split with `contact`, vehicle sleep with `sleep`.
fn fleet(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    cars: &[ExplicitBeams],
    proxies: &[Option<ProxySet>],
    contact: bool,
    sleep: Option<engine_softbody::explicit_sleep::VehicleSleep>,
) -> ExplicitBeamsGpu {
    let mut gpu = match sleep {
        Some(cfg) => ExplicitBeamsGpu::with_sleep(device, queue, cars, Some(CAP), Some(cfg)),
        None => ExplicitBeamsGpu::with_coupling(device, queue, cars, Some(CAP)),
    };
    for (v, p) in proxies.iter().enumerate() {
        if let Some(set) = p {
            write_proxies(&gpu, queue, v, set).unwrap();
        }
    }
    gpu.set_coupling_on(true);
    gpu.set_self_split(true);
    if contact {
        gpu.set_vehicle_contact(true);
        gpu.set_group_split(true);
    }
    if sleep.is_some() {
        assert!(gpu.set_sleep(true), "vehicle sleep: no room");
    }
    gpu
}

/// A lone car's fleet on the wide passes (as `lone`), its slot 30 m ahead.
fn lone_wide(device: &wgpu::Device, queue: &wgpu::Queue, car: &mut ExplicitBeams) -> ExplicitBeamsGpu {
    let (lo, hi) = bounds(car);
    car.boxes = wall(30.0)(lo, hi);
    let mut gpu = fleet(device, queue, std::slice::from_ref(car), &[None], false, None);
    gpu.set_wide_list(true);
    gpu.set_wide_fused(true);
    gpu.set_wide(true);
    gpu
}

#[test]
fn fleet_some_culled_some_not_in_one_frame_is_bit_for_bit() {
    let Ok((_, device, queue)) = default_device() else { return };
    // A head-on pair 1 m apart, each with a free pole beside it (the pair path: never
    // culled), one car into its wall 0.5 m ahead (culled, then not), one far from
    // everything (culled throughout), in the same frames.
    let a = sedan(Vec3::new(0.0, 0.0, 0.0), false, 12.0);
    let b = sedan(Vec3::new(0.0, 0.0, 1.0), true, 12.0);
    let mut c = sedan(Vec3::new(12.0, 0.0, 0.0), false, 10.0);
    let (lo, hi) = bounds(&c);
    c.boxes = wall(0.5)(lo, hi);
    let mut d = sedan(Vec3::new(-12.0, 0.0, 0.0), false, 10.0);
    let (lo, hi) = bounds(&d);
    d.boxes = wall(30.0)(lo, hi);
    let proxies = [Some(pole(Vec3::new(0.7, 0.9, 0.4), 60.0)), Some(pole(Vec3::new(-0.7, 0.9, 0.6), 60.0)), None, None];
    let mut gpu = fleet(&device, &queue, &[a, b, c, d], &proxies, true, None);
    let label = "four cars: a head-on pair with proxies, one into its wall, one far off";
    let (mut mixed, mut wall_met, mut far_culled) = (0, false, 0);
    for f in 0..16 {
        let c = compare(label, &mut gpu, &device, &queue, 1, 17, &|g| g.self_split_used() || g.is_wide()).remove(0);
        assert!(!c[0] && !c[1], "frame {f}: a vehicle on the pair path culled: {c:?}");
        if c.iter().any(|&x| x) && c.iter().any(|&x| !x) {
            mixed += 1;
        }
        wall_met |= !c[2];
        far_culled += u32::from(c[3]);
    }
    assert!(mixed > 0, "{label}: no frame with culled and unculled vehicles together");
    assert!(wall_met, "{label}: the car into its wall was culled on every frame");
    assert_eq!(far_culled, 16, "{label}: the far car was not culled on every frame");
}

#[test]
fn proxy_appearing_near_a_culled_car_is_bit_for_bit() {
    let Ok((_, device, queue)) = default_device() else { return };
    let mut car = sedan(Vec3::new(20.0, 0.0, -30.0), false, 10.0);
    let mut gpu = lone_wide(&device, &queue, &mut car);
    let label = "a free pole appearing in front of a culled car";
    let before = compare(label, &mut gpu, &device, &queue, 3, 34, &|_| true);
    assert!(before.iter().all(|c| c[0]), "{label}: not culled before the pole: {before:?}");
    // Where the car is now: the pole 0.3 m ahead of its front, off its centre line.
    let (lo, hi) = gpu.positions()[0].iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), x| (a.min(*x), b.max(*x)));
    let mut set = pole(Vec3::new(0.5 * (lo.x + hi.x) + 0.4, 0.9, hi.z + 0.3), 60.0);
    write_proxies(&gpu, &queue, 0, &set).unwrap();
    let after = compare(label, &mut gpu, &device, &queue, 8, 34, &|_| true);
    assert!(after.iter().all(|c| !c[0]), "{label}: culled with a proxy (the pair path): {after:?}");
    read_proxies(&gpu, &device, &queue, 0, &mut set);
    let speed = set.bodies[0].vel.length();
    assert!(speed > 0.1, "{label}: the pole was not pushed ({speed} m/s)");
}

#[test]
fn nan_position_is_never_culled_and_bit_for_bit() {
    let Ok((_, device, queue)) = default_device() else { return };
    let mut car = sedan(Vec3::new(20.0, 0.0, -30.0), false, 10.0);
    car.nodes[0].pos.x = f32::NAN;
    let mut gpu = lone_wide(&device, &queue, &mut car);
    let c = compare("a lone car with a node at NaN", &mut gpu, &device, &queue, 2, 4, &|_| true);
    let bad = gpu.positions()[0].iter().filter(|p| !p.is_finite()).count();
    assert!(bad > 0, "the NaN node is finite again: the case did not happen");
    assert!(c.iter().all(|c| !c[0]), "culled with {bad} node positions not finite: {c:?}");
}

#[test]
fn vehicle_sleep_with_the_cull_is_bit_for_bit() {
    let Ok((_, device, queue)) = default_device() else { return };
    // One car parked far from its slot (it falls asleep: the prep skips it), one
    // driving far from its own (culled while awake).
    let mut parked = sedan(Vec3::new(-12.0, 0.0, 0.0), false, 0.0);
    let (lo, hi) = bounds(&parked);
    parked.boxes = wall(30.0)(lo, hi);
    let mut driving = sedan(Vec3::new(12.0, 0.0, 0.0), false, 10.0);
    let (lo, hi) = bounds(&driving);
    driving.boxes = wall(30.0)(lo, hi);
    let cfg = engine_softbody::explicit_sleep::VehicleSleep { speed: 1.0, reach: 0.02, dwell: 150 };
    let mut gpu = fleet(&device, &queue, &[parked, driving], &[None, None], false, Some(cfg));
    let label = "a parked car falling asleep beside a driving one";
    let (mut slept, mut culled_awake) = (false, false);
    for _ in 0..30 {
        let c = compare(label, &mut gpu, &device, &queue, 1, 34, &|_| true).remove(0);
        culled_awake |= c[1];
        slept |= gpu.sleep_states().first().is_some_and(|s| s.1);
    }
    assert!(slept, "{label}: the parked car never fell asleep");
    assert!(culled_awake, "{label}: the driving car was never culled");
}
