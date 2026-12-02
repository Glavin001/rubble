//! The engine's default schedule for big vehicles (the wide passes) with the kept pair list
//! (`ExplicitBeamsGpu::set_wide_list`: the list kernel, walk and pairs dispatches) against
//! the same passes without it (the grid walk every step, the reference): each frame from
//! one saved state, off then on, every state word the same. Scenes: generated sedans
//! (the brick ring page's car: `showcaseCar` style sedan, low resolution) parked, 1 and 8 of
//! them; one driving at 15 m/s; one into a wall at 108 km/h with anti-clip (self hits, lists
//! rebuilt); a parked one with vehicle sleep on. docs/measurements/car-step-floor.md §8.

use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, StaticBox};
use engine_webgpu::{default_device, ExplicitBeamsGpu};
use glam::Vec3;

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

fn gen_sedan() -> String {
    use engine_softbody_authoring::authoring::{build, style, BuildParams, Resolution};
    build(&style("sedan").unwrap(), &BuildParams { resolution: Resolution::Low, ..Default::default() })
        .unwrap()
        .truck
}

/// A sedan at `at` with velocity `vel` (wheels rolled), resting 2 cm above the ground;
/// `wall`: a wall 6 m ahead of its front and anti-clip on.
fn sedan(truck: &str, at: Vec3, vel: Vec3, wall: bool) -> ExplicitBeams {
    let settings = ExplicitBeamsSettings { triangle_throttle: false, ..Default::default() };
    let mut s = ExplicitBeams::from_truck_config(truck, None, at, vel, settings).expect("spawn");
    let low = s.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    for n in &mut s.nodes {
        n.pos.y += 0.02 - low;
    }
    s.roll_tyres(vel);
    if wall {
        let front = s.nodes.iter().map(|n| n.pos.z).fold(f32::MIN, f32::max);
        s.boxes.push(StaticBox::centered(Vec3::new(at.x, 1.0, front + 7.0), Vec3::new(3.0, 2.0, 1.0)));
        s.anti_clip = true;
        s.fixed_contact = true;
    }
    s.finish();
    s
}

/// `frames` frames, each from one state with the kept list off then on. Returns the self
/// hits at the frames' last steps and the lists built.
fn compare(label: &str, cars: &[ExplicitBeams], frames: u32, sleep: bool) -> Option<(u64, u64)> {
    let (_, device, queue) = default_device().ok()?;
    let mut gpu = if sleep {
        ExplicitBeamsGpu::with_sleep(&device, &queue, cars, None, Some(Default::default()))
    } else {
        ExplicitBeamsGpu::new(&device, &queue, cars)
    };
    gpu.set_bit_exact(true);
    if sleep {
        assert!(gpu.set_sleep(true), "{label}: no vehicle sleep");
    }
    // (Cars apart: vehicle contact off, so that every frame is a wide frame.)
    gpu.set_vehicle_contact(false);
    assert!(gpu.set_wide(true), "{label}: not on the wide passes");
    let (mut hits, mut built) = (0u64, 0u64);
    for f in 0..frames {
        let snap = gpu.snapshot();
        gpu.set_wide_list(false);
        gpu.frame(34);
        gpu.wait();
        let off = gpu.state_words();
        let off_hits: u64 = gpu.self_hit_counts().iter().map(|&h| u64::from(h)).sum();
        gpu.restore(&snap);
        gpu.set_wide_list(true);
        gpu.take_pair_reuse_stats();
        gpu.frame(34);
        gpu.wait();
        let on = gpu.state_words();
        let on_hits: u64 = gpu.self_hit_counts().iter().map(|&h| u64::from(h)).sum();
        if let Some(d) = first_diff(&off, &on) {
            panic!("{label}: frame {f}: the kept list differs from the walk at {d}");
        }
        assert_eq!(off_hits, on_hits, "{label}: frame {f}: self hits {off_hits} off, {on_hits} on");
        if let Err(e) = gpu.kernel_status() {
            panic!("{label}: frame {f}: {e}");
        }
        hits += on_hits;
        built += gpu.take_pair_reuse_stats()[0];
    }
    eprintln!("{label}: {frames} frames bit for bit; self hits {hits}; lists built {built}");
    Some((hits, built))
}

fn fleet(n: usize, vel: Vec3) -> Vec<ExplicitBeams> {
    let truck = gen_sedan();
    (0..n).map(|i| sedan(&truck, Vec3::new(8.0 * (i % 4) as f32, 0.0, 8.0 * (i / 4) as f32), vel, false)).collect()
}

#[test]
fn tiny_wide_list_is_bit_for_bit() {
    let _ = compare("tiny", &fleet(1, Vec3::ZERO), 2, false);
}

#[test]
fn parked_one_and_eight() {
    if let Some((_, built)) = compare("1 parked", &fleet(1, Vec3::ZERO), 20, false) {
        assert!(built > 0, "no list built");
    }
    let _ = compare("8 parked", &fleet(8, Vec3::ZERO), 20, false);
}

#[test]
fn driving() {
    let _ = compare("driving", &fleet(1, Vec3::new(0.0, 0.0, 15.0)), 30, false);
}

#[test]
fn wall_crash() {
    let car = sedan(&gen_sedan(), Vec3::new(20.0, 0.0, -30.0), Vec3::new(0.0, 0.0, 30.0), true);
    if let Some((hits, built)) = compare("wall crash", std::slice::from_ref(&car), 60, false) {
        assert!(hits > 0, "the panels never met");
        assert!(built > 60, "lists not rebuilt in the crash ({built} builds)");
    }
}

#[test]
fn parked_with_sleep() {
    let _ = compare("parked, vehicle sleep", &fleet(1, Vec3::ZERO), 60, true);
}
