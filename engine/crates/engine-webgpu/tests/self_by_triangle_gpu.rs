//! Self-collision's listed pairs with the anti-clip rule's cheap tests first
//! (`explicit_plan::PERF_SELF_BY_TRIANGLE`, the kernel's `pairCheapKeep`;
//! docs/measurements/car-step-floor.md §6) against the full tests on every listed pair: each
//! frame from one saved state with the switch off then on, every state word the same. A
//! generated sedan crushed into a wall at 72 km/h, so that its panels meet: the test asserts
//! that self-collision hits happened and that the reused pair list was tested, on the
//! engine's default schedule (a workgroup a car) and on the self-collision split (the lab's).

use engine_exec::explicit_plan::PERF_SELF_BY_TRIANGLE;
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
            return Some(format!(
                "{name}[{i}] ({:#x} vs {:#x}), {count} words differ",
                x[i], y[i]
            ));
        }
    }
    None
}

fn gen_sedan() -> String {
    use engine_softbody_authoring::authoring::{build, style, BuildParams, Resolution};
    build(
        &style("sedan").unwrap(),
        &BuildParams {
            resolution: Resolution::Low,
            ..Default::default()
        },
    )
    .unwrap()
    .truck
}

/// The generated sedan with anti-clip at 72 km/h, a wall 2 m ahead of its front.
fn wall_crash() -> ExplicitBeams {
    let at = Vec3::new(20.0, 0.0, -30.0);
    let vel = Vec3::new(0.0, 0.0, 30.0);
    let settings = ExplicitBeamsSettings {
        triangle_throttle: false,
        ..Default::default()
    };
    let mut s =
        ExplicitBeams::from_truck_config(&gen_sedan(), None, at, vel, settings).expect("spawn");
    let low = s.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    for n in &mut s.nodes {
        n.pos.y += 0.02 - low;
    }
    s.roll_tyres(vel);
    let front = s.nodes.iter().map(|n| n.pos.z).fold(f32::MIN, f32::max);
    s.boxes.push(StaticBox::centered(
        Vec3::new(at.x, 1.0, front + 2.0),
        Vec3::new(3.0, 2.0, 1.0),
    ));
    s.anti_clip = true;
    s.fixed_contact = true;
    s.finish();
    s
}

/// `frames` frames of 34 steps, each from one saved state with the switch off then on
/// (continuing from the switch's frame). Returns (self-collision hits at the frames' last
/// steps, lists built, steps that reused one).
fn compare(label: &str, split: bool, frames: u32) -> Option<(u64, u64, u64)> {
    let (_, device, queue) = default_device().ok()?;
    let car = wall_crash();
    let mut gpu = ExplicitBeamsGpu::new(&device, &queue, std::slice::from_ref(&car));
    gpu.set_bit_exact(true);
    gpu.set_wide(false);
    gpu.set_self_split(split);
    gpu.take_pair_reuse_stats();
    let base = gpu.perf_flags() & !PERF_SELF_BY_TRIANGLE;
    let mut hits = 0u64;
    for f in 0..frames {
        let snap = gpu.snapshot();
        gpu.set_perf_flags(base);
        gpu.frame(34);
        gpu.wait();
        let off = gpu.state_words();
        let off_hits: u64 = gpu.self_hit_counts().iter().map(|&h| u64::from(h)).sum();
        gpu.restore(&snap);
        gpu.set_perf_flags(base | PERF_SELF_BY_TRIANGLE);
        gpu.frame(34);
        gpu.wait();
        assert_eq!(
            gpu.perf_flags() & PERF_SELF_BY_TRIANGLE,
            PERF_SELF_BY_TRIANGLE,
            "{label}: the switch did not stay on"
        );
        let on = gpu.state_words();
        let on_hits: u64 = gpu.self_hit_counts().iter().map(|&h| u64::from(h)).sum();
        if let Some(d) = first_diff(&off, &on) {
            panic!("{label}: frame {f}: the cheap tests first differ from the full tests at {d}");
        }
        assert_eq!(
            off_hits, on_hits,
            "{label}: frame {f}: last step's self hits {off_hits} off, {on_hits} on"
        );
        hits += on_hits;
        if let Err(e) = gpu.kernel_status() {
            panic!("{label}: frame {f}: {e}");
        }
    }
    let s = gpu.take_pair_reuse_stats();
    eprintln!(
        "{label}: {frames} frames bit for bit; self hits at the frames' last steps {hits}; lists built {}, steps reused {}, pairs a build {:.0}",
        s[0],
        s[1],
        s[2] as f64 / s[0].max(1) as f64
    );
    Some((hits, s[0], s[1]))
}

fn check(label: &str, r: Option<(u64, u64, u64)>) {
    let Some((hits, built, reused)) = r else {
        return;
    };
    assert!(
        hits > 0,
        "{label}: no self-collision hits: the panels never met"
    );
    assert!(
        built > 0 && reused > 0,
        "{label}: lists built {built}, reused {reused}: the listed pairs were not tested"
    );
}

/// The first check of a new kernel version: a few frames of the crash, the split path.
#[test]
fn tiny_self_by_triangle_is_bit_for_bit() {
    let _ = compare("tiny", true, 2);
}

#[test]
fn wall_crash_self_by_triangle_is_bit_for_bit_split() {
    check(
        "sedan into a wall, self split",
        compare("sedan into a wall, self split", true, 60),
    );
}

#[test]
fn wall_crash_self_by_triangle_is_bit_for_bit_workgroup() {
    check(
        "sedan into a wall, a workgroup a car",
        compare("sedan into a wall, a workgroup a car", false, 60),
    );
}
