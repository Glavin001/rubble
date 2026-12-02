//! `PERF_LEVELS_ONCE_OFFSETS` in the fast setting (bit-exact results off), judged as
//! `fast_arithmetic_gpu.rs` judges the fast setting: by the scene's own last-bit spread.
//! In the fast setting the switch is lossless but not bit for bit (the levels-once module
//! and the group module's levels are compiled apart, so their arithmetic fuses
//! differently), and a crash amplifies last bits. The yardstick: the bit-exact kernel run
//! as spawned and from spawn states no one could tell apart (every node's velocity one
//! unit in the last place up or down, or 1e-5 larger or smaller), the largest node
//! distance any of those ends at from the plain run. The switch's fast-setting difference
//! (on against off) must stay within SPREAD_FACTOR times it, as the fast setting itself
//! must. Scene: two head-on pairs of generated sedans with contact offsets, all mid-crush
//! at once (the scenario matrix's clash rows, where the switch's difference was largest
//! against a single fast-vs-exact sample). vehicle-perf-first-principles.md §8.65.

use engine_exec::explicit_plan::{PERF_LEVELS_ONCE, PERF_LEVELS_ONCE_OFFSETS};
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};
use engine_softbody_authoring::authoring::{build, style, BuildParams, Resolution};
use engine_webgpu::{default_device, ExplicitBeamsGpu};
use glam::Vec3;

/// As fast_arithmetic_gpu.rs.
const SPREAD_FACTOR: f32 = 4.0;
const FLOOR_M: f32 = 0.002;
const NUDGES: u32 = 4;

fn sedan(text: &str, at: Vec3, vel: Vec3) -> ExplicitBeams {
    let settings = ExplicitBeamsSettings {
        drag: false,
        turbulence: false,
        ..Default::default()
    };
    let mut s = ExplicitBeams::from_truck_config(text, None, at, vel, settings).expect("spawn");
    let low = s.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    for n in &mut s.nodes {
        n.pos.y += 0.02 - low;
    }
    s.roll_tyres(vel);
    s.contact_offset = vec![0.04; s.nodes.len()];
    s.finish();
    s
}

/// As fast_arithmetic_gpu.rs's `nudged`.
fn nudged(fleet: &[ExplicitBeams], k: u32) -> Vec<ExplicitBeams> {
    let step = |x: f32, up: bool| {
        if x == 0.0 {
            if up {
                f32::from_bits(1)
            } else {
                -f32::from_bits(1)
            }
        } else if (x > 0.0) == up {
            f32::from_bits(x.to_bits() + 1)
        } else {
            f32::from_bits(x.to_bits() - 1)
        }
    };
    fleet
        .iter()
        .map(|s| {
            let mut s = s.clone();
            for n in &mut s.nodes {
                n.vel = match k {
                    0 => Vec3::new(
                        step(n.vel.x, true),
                        step(n.vel.y, true),
                        step(n.vel.z, true),
                    ),
                    1 => Vec3::new(
                        step(n.vel.x, false),
                        step(n.vel.y, false),
                        step(n.vel.z, false),
                    ),
                    2 => n.vel * (1.0 + 1e-5),
                    _ => n.vel * (1.0 - 1e-5),
                };
            }
            s
        })
        .collect()
}

/// End positions after `frames` frames of `steps` steps; `once`: the switch on.
fn run(
    fleet: &[ExplicitBeams],
    bit_exact: bool,
    once: bool,
    frames: u32,
    steps: u32,
) -> Option<Vec<Vec<Vec3>>> {
    let (_, device, queue) = default_device().ok()?;
    let mut gpu = ExplicitBeamsGpu::with_settings(&device, &queue, fleet, None, None, bit_exact);
    gpu.set_vehicle_contact(true);
    gpu.set_wide(false);
    gpu.set_group_split(true);
    gpu.set_self_split(true);
    let mask = PERF_LEVELS_ONCE | PERF_LEVELS_ONCE_OFFSETS;
    let flags = gpu.perf_flags();
    gpu.set_perf_flags(if once {
        flags | mask
    } else {
        flags & !PERF_LEVELS_ONCE_OFFSETS
    });
    assert_eq!(gpu.perf_flags() & PERF_LEVELS_ONCE != 0, once);
    for _ in 0..frames {
        gpu.frame(steps);
        gpu.wait();
        if let Err(e) = gpu.kernel_status() {
            panic!("kernel status: {e}");
        }
    }
    let pos = gpu.positions();
    assert!(
        pos.iter().flatten().all(|p| p.is_finite()),
        "a position is not finite"
    );
    Some(pos)
}

fn largest(a: &[Vec<Vec3>], b: &[Vec<Vec3>]) -> f32 {
    a.iter()
        .zip(b)
        .flat_map(|(p, q)| p.iter().zip(q).map(|(p, q)| (*p - *q).length()))
        .fold(0.0, f32::max)
}

#[test]
fn levels_once_offsets_fast_setting_within_its_last_bit_spread() {
    let text = build(
        &style("sedan").unwrap(),
        &BuildParams {
            resolution: Resolution::Low,
            ..Default::default()
        },
    )
    .unwrap()
    .truck;
    let probe = sedan(&text, Vec3::ZERO, Vec3::ZERO);
    let (lo, hi) = probe.nodes.iter().fold((f32::MAX, f32::MIN), |(l, h), n| {
        (l.min(n.pos.z), h.max(n.pos.z))
    });
    let len = hi - lo;
    // Two pairs 8 m apart sideways, each pair 0.3 m apart nose to nose, 50 km/h each.
    let v = 50.0 / 3.6;
    let fleet: Vec<ExplicitBeams> = (0..4)
        .map(|i| {
            let x = 8.0 * (i / 2) as f32;
            if i % 2 == 0 {
                sedan(
                    &text,
                    Vec3::new(x, 0.0, -(len + 0.3)),
                    Vec3::new(0.0, 0.0, v),
                )
            } else {
                sedan(&text, Vec3::new(x, 0.0, 0.0), Vec3::new(0.0, 0.0, -v))
            }
        })
        .collect();
    let (frames, steps) = (30, 34);
    let Some(exact) = run(&fleet, true, true, frames, steps) else {
        eprintln!("no GPU: skipped");
        return;
    };
    let spread = (0..NUDGES)
        .map(|k| {
            largest(
                &exact,
                &run(&nudged(&fleet, k), true, true, frames, steps).unwrap(),
            )
        })
        .fold(0.0f32, f32::max);
    let on = run(&fleet, false, true, frames, steps).unwrap();
    let off = run(&fleet, false, false, frames, steps).unwrap();
    let on2 = run(&fleet, false, true, frames, steps).unwrap();
    let d = largest(&on, &off);
    eprintln!(
        "two head-on pairs, {frames} frames of {steps} steps: fast on vs off {:.3} mm; fast on vs bit-exact {:.3} mm; fast off vs bit-exact {:.3} mm; \
         last-bit spread (bit-exact, {NUDGES} nudges) {:.3} mm; fast on run to run {:.3} mm",
        d * 1e3,
        largest(&on, &exact) * 1e3,
        largest(&off, &exact) * 1e3,
        spread * 1e3,
        largest(&on, &on2) * 1e3
    );
    assert_eq!(
        largest(&on, &on2),
        0.0,
        "the fast setting is deterministic run to run"
    );
    let tol = (SPREAD_FACTOR * spread).max(FLOOR_M);
    assert!(
        d <= tol,
        "the switch's fast-setting difference {:.3} mm past {:.3} mm",
        d * 1e3,
        tol * 1e3
    );
}
