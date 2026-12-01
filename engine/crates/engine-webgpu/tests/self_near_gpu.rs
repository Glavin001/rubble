//! Self-collision's near list (`explicit_plan::PERF_SELF_NEAR`, the kernel's
//! explicit_beams_selfsplit.slang; docs/measurements/car-step-floor.md §7) against testing
//! the whole kept pair list: each frame from one saved state with the switch off then on,
//! every state word the same. A generated sedan with anti-clip runs at a wall at 108 km/h
//! (rigid motion, the near list in use), crushes into it (its panels meet: self hits) and
//! rebounds. The test asserts that self hits happened, that near lists were built and tested
//! after the first contact, and that steps which tested the near list found self hits (the
//! wreck at rest against the wall, its panels in contact), on the self split's step
//! dispatches and on the lab's wide passes with the list kernel.

use engine_exec::explicit_plan::PERF_SELF_NEAR;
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

/// The generated sedan with anti-clip at 108 km/h, a wall `gap` m ahead of its front.
/// (150 frames: the wreck comes to rest after about 1.5 s; until then its rebound and
/// spin keep the nodes' relative speeds past the near list's cap.)
fn wall_crash(gap: f32) -> ExplicitBeams {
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
        Vec3::new(at.x, 1.0, front + gap + 1.0),
        Vec3::new(3.0, 2.0, 1.0),
    ));
    s.anti_clip = true;
    s.fixed_contact = true;
    s.finish();
    s
}

struct Run {
    hits: u64,
    near_steps: u64,
    builds_after_contact: u64,
    near_hit_steps: u64,
}

/// `frames` frames of 34 steps, each from one saved state with the switch off then on
/// (continuing from the switch's frame).
fn compare(label: &str, wide: bool, frames: u32) -> Option<Run> {
    let (_, device, queue) = default_device().ok()?;
    let car = wall_crash(6.0);
    let mut gpu = ExplicitBeamsGpu::new(&device, &queue, std::slice::from_ref(&car));
    gpu.set_bit_exact(true);
    gpu.set_self_split(true);
    if wide {
        assert!(gpu.set_wide(true), "{label}: no wide passes");
        gpu.set_wide_list(true);
        gpu.set_wide_fused(true);
    } else {
        gpu.set_wide(false);
    }
    let base = gpu.perf_flags() & !PERF_SELF_NEAR;
    let mut run = Run {
        hits: 0,
        near_steps: 0,
        builds_after_contact: 0,
        near_hit_steps: 0,
    };
    let mut contact = false;
    for f in 0..frames {
        let snap = gpu.snapshot();
        gpu.set_perf_flags(base);
        gpu.frame(34);
        gpu.wait();
        let off = gpu.state_words();
        let off_hits: u64 = gpu.self_hit_counts().iter().map(|&h| u64::from(h)).sum();
        gpu.restore(&snap);
        gpu.set_perf_flags(base | PERF_SELF_NEAR);
        gpu.take_near_stats();
        gpu.take_pair_reuse_stats();
        gpu.frame(34);
        gpu.wait();
        assert_eq!(
            gpu.perf_flags() & PERF_SELF_NEAR,
            PERF_SELF_NEAR,
            "{label}: the switch did not stay on"
        );
        let on = gpu.state_words();
        let on_hits: u64 = gpu.self_hit_counts().iter().map(|&h| u64::from(h)).sum();
        let near = gpu.take_near_stats();
        let lists = gpu.take_pair_reuse_stats();
        if let Some(d) = first_diff(&off, &on) {
            panic!("{label}: frame {f}: the near list differs from the whole list at {d}");
        }
        assert_eq!(
            off_hits, on_hits,
            "{label}: frame {f}: last step's self hits {off_hits} off, {on_hits} on"
        );
        if let Err(e) = gpu.kernel_status() {
            panic!("{label}: frame {f}: {e}");
        }
        if contact {
            run.builds_after_contact += lists[0];
        }
        contact |= on_hits > 0;
        run.hits += on_hits;
        run.near_steps += near[0];
        run.near_hit_steps += near[1];
        if f % 10 == 9 || near[1] > 0 && run.near_hit_steps == near[1] {
            eprintln!(
                "{label}: frame {f}: last step's hits {on_hits}, lists built {}, reused {}, steps on the near list {} (with hits {}), without it {}",
                lists[0], lists[1], near[0], near[1], near[2]
            );
        }
    }
    eprintln!(
        "{label}: {frames} frames bit for bit; self hits at the frames' last steps {}; steps on the near list {}; lists built after the first contact {}; steps on the near list that found hits {}",
        run.hits, run.near_steps, run.builds_after_contact, run.near_hit_steps
    );
    Some(run)
}

fn check(label: &str, r: Option<Run>) {
    let Some(r) = r else {
        return;
    };
    assert!(
        r.hits > 0,
        "{label}: no self-collision hits: the panels never met"
    );
    assert!(r.near_steps > 0, "{label}: the near list was never tested");
    assert!(
        r.builds_after_contact > 0,
        "{label}: no list built after the first contact"
    );
    assert!(
        r.near_hit_steps > 0,
        "{label}: no hits on steps that tested the near list"
    );
}

/// The first check of a new kernel version: a few frames, the split path.
#[test]
fn tiny_self_near_is_bit_for_bit() {
    let _ = compare("tiny", false, 3);
}

#[test]
fn wall_crash_self_near_is_bit_for_bit_split() {
    check(
        "sedan into a wall, self split",
        compare("sedan into a wall, self split", false, 150),
    );
}

#[test]
fn wall_crash_self_near_is_bit_for_bit_wide() {
    check(
        "sedan into a wall, wide passes",
        compare("sedan into a wall, wide passes", true, 150),
    );
}
