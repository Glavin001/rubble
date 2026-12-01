//! The surface pass's merged schedule (`ExplicitBeamsGpu::set_surface_merge`,
//! `FramePlanner::set_surface_merge`: the triangles' and the nodes' finds in one dispatch
//! and their applies in another, nine launches a step in place of eleven) against the
//! eleven launches of the fast schedules, both with the surface pass as pipelines: each
//! frame from one saved state both ways, every state word and every coupling word the
//! same, every node's position and velocity the same bit for bit, and the merged
//! pipelines launched (vehicle-perf-first-principles.md, the last section).
//!
//! * a lone car on flat ground with a static pole far off (the per-element loops run
//!   against the proxy, nothing is met): the wide passes;
//! * a lone car into a static wall slot and a free pole: the wide passes, the wall and
//!   the pole met (the pole pushed);
//! * three cars with vehicle contact, two head-on (a contact group forms) and one alone
//!   into its own wall, each with a pole: self split with vehicle contact.

use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, StaticBox};
use engine_softbody::explicit_rigid::{ProxyGeom, ProxySet, ProxyShape, RigidProxy};
use engine_webgpu::explicit_coupling::{read_proxies, write_proxies};
use engine_webgpu::{default_device, CouplingCapacity, ExplicitBeamsGpu};
use glam::{Quat, Vec3};

const CAP: CouplingCapacity = CouplingCapacity { bodies: 4, shapes: 8, planes: 128 };
const HALF: Vec3 = Vec3::new(0.1, 0.9, 0.1);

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

/// Every node's position and velocity, as bits.
fn node_bits(gpu: &ExplicitBeamsGpu) -> Vec<u32> {
    let p = gpu.positions();
    let v = gpu.velocities();
    p.iter().chain(v.iter()).flatten().flat_map(|x| x.to_array().map(f32::to_bits)).collect()
}

/// The repo sedan with surface contact, facing +z (or −z with `back`), its front at
/// `at`, 2 cm off the ground, moving at `speed` along its heading, with a wall slot
/// `wall` m ahead of its front (0: none).
fn sedan(at: Vec3, back: bool, speed: f32, wall: f32) -> ExplicitBeams {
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
    if wall > 0.0 {
        let c = Vec3::new(at.x, at.y + 1.0, at.z + dir * (wall + 0.5));
        s.boxes.push(StaticBox::centered(c, Vec3::new(2.0, 1.0, 0.5)));
    }
    s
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

/// `frames` frames of `steps` steps, each from one saved state with the merged schedule
/// off then on (continuing from the on half), the fast schedules on both ways: every
/// state, coupling and node word the same. `on_path`: the frame ran the schedule the
/// case is about; asserted on every frame, with the merged pipelines launched.
fn compare(label: &str, gpu: &mut ExplicitBeamsGpu, frames: u32, steps: u32, on_path: &dyn Fn(&ExplicitBeamsGpu) -> bool) {
    gpu.set_surface_fast(true);
    for f in 0..frames {
        let snap = gpu.snapshot();
        gpu.set_surface_merge(false);
        let before = gpu.surface_merged_launches();
        gpu.frame(steps);
        gpu.wait();
        assert_eq!(gpu.surface_merged_launches(), before, "{label}: frame {f}: the merged schedule ran with it off");
        let (old, old_cpl, old_nodes) = (gpu.state_words(), gpu.coupling_words(), node_bits(gpu));
        gpu.restore(&snap);
        gpu.set_surface_merge(true);
        gpu.frame(steps);
        gpu.wait();
        assert!(gpu.surface_fast() && on_path(gpu), "{label}: frame {f}: not the fast schedule");
        // Two merged finds and applies a step, and the merged prep and plan.
        assert_eq!(gpu.surface_merged_launches() - before, 4 * u64::from(steps), "{label}: frame {f}: merged launches");
        let (new, new_cpl, new_nodes) = (gpu.state_words(), gpu.coupling_words(), node_bits(gpu));
        if let Some(d) = first_diff(&old, &new).or_else(|| first_diff(&old_cpl, &new_cpl)) {
            panic!("{label}: frame {f}: the merged schedule differs at {d}");
        }
        assert!(old_nodes == new_nodes, "{label}: frame {f}: a node's position or velocity differs");
    }
    eprintln!("{label}: {frames} frames of {steps} steps bit for bit");
}

/// A lone car on the wide passes with a wall `wall` m ahead (0: none) and a pole of
/// `mass` (0: static) at `pole_at` relative to its front; returns the pole's speed and
/// the car's mean velocity along its heading at the end.
fn lone(label: &str, wall: f32, pole_at: Vec3, mass: f32, frames: u32, steps: u32) -> (f32, f32) {
    let Ok((_, device, queue)) = default_device() else { return (0.0, 0.0) };
    let car = sedan(Vec3::new(20.0, 0.0, -30.0), false, 10.0, wall);
    let front = car.nodes.iter().map(|n| n.pos.z).fold(f32::MIN, f32::max);
    let mut gpu = ExplicitBeamsGpu::with_coupling(&device, &queue, std::slice::from_ref(&car), Some(CAP));
    let mut set = pole(Vec3::new(20.0, 0.9, front) + pole_at, mass);
    write_proxies(&gpu, &queue, 0, &set).unwrap();
    gpu.set_coupling_on(true);
    gpu.set_self_split(true);
    gpu.set_wide_list(true);
    gpu.set_wide_fused(true);
    gpu.set_wide(true);
    compare(label, &mut gpu, frames, steps, &|g| g.is_wide());
    read_proxies(&gpu, &device, &queue, 0, &mut set);
    let v = gpu.velocities();
    let mean = v[0].iter().map(|x| x.z).sum::<f32>() / v[0].len() as f32;
    (set.bodies[0].vel.length(), mean)
}

/// The first check of a new kernel version: two frames of a few steps.
#[test]
fn tiny_lone_car_merged_is_bit_for_bit() {
    lone("tiny lone car", 0.6, Vec3::new(0.4, 0.0, 0.25), 0.0, 2, 4);
}

#[test]
fn lone_car_on_flat_ground_merged_is_bit_for_bit() {
    lone("lone car on flat ground", 0.0, Vec3::new(30.0, 0.0, 0.0), 0.0, 12, 34);
}

#[test]
fn lone_car_into_a_wall_and_a_free_pole_merged_is_bit_for_bit() {
    let (pole_speed, car_speed) = lone("lone car, wall and free 60 kg pole", 0.6, Vec3::new(0.4, 0.0, 0.25), 60.0, 24, 17);
    eprintln!("pole {pole_speed} m/s, car {car_speed} m/s");
    assert!(pole_speed > 0.1, "the pole was not pushed ({pole_speed} m/s)");
    assert!(car_speed < 5.0, "the car did not meet the wall ({car_speed} m/s, from 10)");
}

#[test]
fn fleet_in_contact_merged_is_bit_for_bit() {
    let Ok((_, device, queue)) = default_device() else { return };
    // Two head-on, 1 m apart, and one alone into its own wall.
    let a = sedan(Vec3::new(0.0, 0.0, 0.0), false, 12.0, 0.0);
    let b = sedan(Vec3::new(0.0, 0.0, 1.0), true, 12.0, 0.0);
    let c = sedan(Vec3::new(12.0, 0.0, 0.0), false, 10.0, 0.5);
    let mut gpu = ExplicitBeamsGpu::with_coupling(&device, &queue, &[a, b, c], Some(CAP));
    let mut free = pole(Vec3::new(0.7, 0.9, 0.4), 60.0);
    write_proxies(&gpu, &queue, 0, &free).unwrap();
    write_proxies(&gpu, &queue, 1, &pole(Vec3::new(-0.7, 0.9, 0.6), 0.0)).unwrap();
    write_proxies(&gpu, &queue, 2, &pole(Vec3::new(12.4, 0.9, 0.3), 0.0)).unwrap();
    gpu.set_coupling_on(true);
    gpu.set_vehicle_contact(true);
    gpu.set_group_split(true);
    gpu.set_self_split(true);
    let label = "three cars, a head-on pair and one alone";
    let mut grouped = 0;
    for _ in 0..30 {
        compare(label, &mut gpu, 1, 17, &|g| g.self_split_used());
        grouped += u32::from(!gpu.contact_group_sizes().is_empty());
    }
    assert!(grouped > 0, "{label}: no contact group formed");
    read_proxies(&gpu, &device, &queue, 0, &mut free);
    eprintln!("{label}: a contact group on {grouped} of 30 frames, the pole at {} m/s", free.bodies[0].vel.length());
    assert!(free.bodies[0].vel.length() > 0.1, "{label}: the pole was not pushed");
}
