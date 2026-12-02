//! A contact group's levels with each hit worked out once (`explicit_plan::PERF_LEVELS_ONCE`,
//! fleetLevelsOnce) on an upload with contact offsets (`ExplicitBeams::contact_offset`, as
//! the generated cars carry), which runs it only with `PERF_LEVELS_ONCE_OFFSETS` (on by
//! default since §8.65): every frame from one saved state with the switch off (the hits by
//! latency, fleetLevelsLat, the opt-out) then on, every state word the same.
//! vehicle-perf-first-principles.md §8.65. In a file of its own: a process of its own (two
//! flag-toggling tests side by side in one process diverge, §8.25's open finding).

use engine_exec::explicit_plan::{PERF_LEVELS_ONCE, PERF_LEVELS_ONCE_OFFSETS};
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};
use engine_softbody_authoring::authoring::{build, style, BuildParams, Resolution};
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

/// The generated sedan (low resolution) at `at`, moving at `vel`, its lowest node 2 cm off
/// the ground, every node's contact offset `off` (the generated files' own where they
/// have them and `off` is 0).
fn sedan(text: &str, at: Vec3, vel: Vec3, off: f32) -> ExplicitBeams {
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
    if off > 0.0 {
        s.contact_offset = vec![off; s.nodes.len()];
    }
    s.finish();
    s
}

/// Each frame both ways from one state; returns (frames with a group, most hits an owner,
/// highest level, most hits a group in a frame's last pass: past the workgroup's 256 lanes
/// fleetLevelsOnceTry takes fleetLevelsLat's levels in its own body, the `lat` way).
fn levels_once_matches(
    label: &str,
    fleet: Vec<ExplicitBeams>,
    frames: u32,
    steps: u32,
    self_split: bool,
) -> Option<[u32; 4]> {
    let (_, device, queue) = default_device().ok()?;
    assert!(
        fleet.iter().all(|v| !v.contact_offset.is_empty()),
        "{label}: every car has contact offsets"
    );
    let mut gpu = ExplicitBeamsGpu::new(&device, &queue, &fleet);
    gpu.set_bit_exact(true);
    gpu.set_vehicle_contact(true);
    gpu.set_wide(false);
    gpu.set_group_split(true);
    gpu.set_self_split(self_split);
    let flags = gpu.perf_flags();
    // (The default since §8.65's evidence: an upload with offsets runs levels-once.)
    assert_eq!(
        flags & (PERF_LEVELS_ONCE | PERF_LEVELS_ONCE_OFFSETS),
        PERF_LEVELS_ONCE | PERF_LEVELS_ONCE_OFFSETS,
        "{label}: levels-once on by default with offsets"
    );
    let mask = PERF_LEVELS_ONCE | PERF_LEVELS_ONCE_OFFSETS;
    let (mut grouped, mut hits, mut top, mut group_hits) = (0u32, 0u32, 0u32, 0u32);
    for f in 0..frames {
        gpu.wait();
        let snap = gpu.snapshot();
        gpu.set_perf_flags(flags & !mask);
        assert_eq!(gpu.perf_flags() & PERF_LEVELS_ONCE, 0);
        gpu.frame(steps);
        gpu.wait();
        // (The vehicle-contact plan's records masked: planning state, outside the lab's
        // verdict too: `vv_record_words`; a car's "too big for the grid" flag depends on which
        // vehicle overflowed a bucket first.)
        let plan = gpu.vv_record_words();
        let mask_plan = |mut w: Vec<(&'static str, Vec<u32>)>| {
            for (name, v) in &mut w {
                if *name == "misc" && plan.end <= v.len() {
                    v[plan.clone()].fill(0);
                }
            }
            w
        };
        let off = mask_plan(gpu.state_words());
        let sizes = gpu.contact_group_sizes();
        gpu.restore(&snap);
        gpu.set_perf_flags(flags | mask);
        assert_eq!(
            gpu.perf_flags() & mask,
            mask,
            "{label}: the switch keeps levels-once with offsets"
        );
        gpu.frame(steps);
        gpu.wait();
        let on = mask_plan(gpu.state_words());
        if let Some(d) = first_diff(&off, &on) {
            panic!("{label} (self split {self_split}): frame {f} (groups {sizes:?}): levels-once with offsets differs at {d}");
        }
        if let Some(e) = gpu.take_contact_errors().into_iter().next() {
            panic!("{label}: frame {f}: {e}");
        }
        let counts = gpu.contact_group_counts();
        hits = hits.max(
            counts
                .iter()
                .flat_map(|g| g.2.iter().map(|m| m[1]))
                .max()
                .unwrap_or(0),
        );
        group_hits = group_hits.max(
            counts
                .iter()
                .map(|g| g.2.iter().map(|m| m[1]).sum::<u32>())
                .max()
                .unwrap_or(0),
        );
        top = top.max(gpu.contact_levels().iter().map(|p| p.1).max().unwrap_or(0));
        grouped += u32::from(!sizes.is_empty());
    }
    gpu.set_perf_flags(flags);
    eprintln!(
        "{label} (self split {self_split}): {frames} frames bit for bit, {grouped} with a group, most hits an owner {hits}, \
         highest level {top}, most hits a group {group_hits}"
    );
    Some([grouped, hits, top, group_hits])
}

/// A column of ten pushed from behind (a chain of owners, many levels), 4 cm offsets on
/// every node, with and without self split.
#[test]
fn levels_once_with_contact_offsets_is_bit_for_bit() {
    let text = build(
        &style("sedan").unwrap(),
        &BuildParams {
            resolution: Resolution::Low,
            ..Default::default()
        },
    )
    .unwrap()
    .truck;
    let probe = sedan(&text, Vec3::ZERO, Vec3::ZERO, 0.0);
    let (lo, hi) = probe.nodes.iter().fold((f32::MAX, f32::MIN), |(l, h), n| {
        (l.min(n.pos.z), h.max(n.pos.z))
    });
    let pitch = hi - lo + 0.3;
    let column = |n: usize, speed: f32| -> Vec<ExplicitBeams> {
        (0..n)
            .map(|i| {
                sedan(
                    &text,
                    Vec3::new(0.0, 0.0, i as f32 * pitch),
                    if i == 0 {
                        Vec3::new(0.0, 0.0, speed)
                    } else {
                        Vec3::ZERO
                    },
                    0.04,
                )
            })
            .collect()
    };
    for self_split in [true, false] {
        let Some([grouped, hits, top, _]) = levels_once_matches(
            "a column of ten with offsets",
            column(10, 15.0),
            40,
            17,
            self_split,
        ) else {
            eprintln!("no GPU: skipped");
            return;
        };
        assert!(
            grouped > 10 && hits > 0 && top >= 3,
            "a deep group formed and hit ({grouped} frames, {hits} hits, level {top})"
        );
    }
}

/// Two columns of ten driven into each other at 25 m/s each, 4 cm offsets on every node:
/// a group with more hits than the workgroup's lanes, where fleetLevelsOnceTry takes
/// fleetLevelsLat's levels in its own body (the `lat` way: one vvApplyOrdered call site
/// with the lane's way, kernel-compile-time.md 2026-12-01).
#[test]
fn levels_once_with_offsets_past_the_lanes_is_bit_for_bit() {
    let text = build(
        &style("sedan").unwrap(),
        &BuildParams {
            resolution: Resolution::Low,
            ..Default::default()
        },
    )
    .unwrap()
    .truck;
    let probe = sedan(&text, Vec3::ZERO, Vec3::ZERO, 0.0);
    let (lo, hi) = probe.nodes.iter().fold((f32::MAX, f32::MIN), |(l, h), n| {
        (l.min(n.pos.z), h.max(n.pos.z))
    });
    let pitch = hi - lo + 0.1;
    let fleet: Vec<ExplicitBeams> = (0..20)
        .map(|i| {
            let (z, v) = if i < 10 {
                (-(i as f32 + 1.0) * pitch, 25.0)
            } else {
                ((i - 10) as f32 * pitch + 0.2, -25.0)
            };
            sedan(&text, Vec3::new(0.0, 0.0, z), Vec3::new(0.0, 0.0, v), 0.04)
        })
        .collect();
    let Some([grouped, _, _, group_hits]) =
        levels_once_matches("two columns of ten head-on", fleet, 40, 17, true)
    else {
        eprintln!("no GPU: skipped");
        return;
    };
    assert!(grouped > 10, "a group formed ({grouped} frames)");
    assert!(
        group_hits > 256,
        "a group past the lanes' 256 hits (most {group_hits})"
    );
}

/// Nine cars on a 3 × 3 grid driven at its centre (8 m/s each), 4 cm offsets: owners with
/// several partners at once, where each hit's two-body slot (its rank among the hit
/// vehicle's partners) comes from lvSlotTable's table rather than its lane's walk of the
/// owner's adjacency, and the levels' partner masks from the same pass
/// (docs/measurements/hit-application.md): bit for bit against the older levels path.
#[test]
fn levels_once_slot_table_many_partners_is_bit_for_bit() {
    let text = build(
        &style("sedan").unwrap(),
        &BuildParams {
            resolution: Resolution::Low,
            ..Default::default()
        },
    )
    .unwrap()
    .truck;
    let probe = sedan(&text, Vec3::ZERO, Vec3::ZERO, 0.0);
    let span = |f: fn(&Vec3) -> f32| {
        probe.nodes.iter().fold((f32::MAX, f32::MIN), |(l, h), n| (l.min(f(&n.pos)), h.max(f(&n.pos))))
    };
    let ((x0, x1), (z0, z1)) = (span(|p| p.x), span(|p| p.z));
    let (px, pz) = (x1 - x0 + 0.15, z1 - z0 + 0.15);
    let fleet: Vec<ExplicitBeams> = (0..9)
        .map(|i| {
            let (a, b) = ((i % 3) as f32 - 1.0, (i / 3) as f32 - 1.0);
            let to = Vec3::new(-a, 0.0, -b);
            let v = if to.length() > 0.0 { to.normalize() * 8.0 } else { Vec3::ZERO };
            sedan(&text, Vec3::new(a * px, 0.0, b * pz), v, 0.04)
        })
        .collect();
    let Some([grouped, hits, _, group_hits]) =
        levels_once_matches("nine cars driven together", fleet, 40, 17, true)
    else {
        eprintln!("no GPU: skipped");
        return;
    };
    assert!(
        grouped > 10 && hits > 0 && group_hits > 8,
        "a group of several partners formed and hit ({grouped} frames, {hits} hits an owner, {group_hits} a group)"
    );
}
