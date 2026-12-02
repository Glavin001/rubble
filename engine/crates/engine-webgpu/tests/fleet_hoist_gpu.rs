//! Car-against-car detection hoisted out of the substep loop (`explicit_plan::PERF2_FLEET_HOIST`;
//! engine/docs/hoisted-detection.md, explicit_beams_fleet_hoist.slang): the kept list built with a
//! margin, each node's slack, the stale groups built again on the GPU. A change of which passes build
//! a list, not of what is tested: every frame from one saved state with the switch off then on, every
//! state word the same, with the invariant check on (`set_fleet_hoist_check`: the pairs inside
//! today's box test counted by today's walk and by the kept list's tests into a compared word, so a
//! pair the list missed differs even when it would not have hit).
//!
//! Scenes (generated sedans, low resolution, frames of 34 substeps as the pages run):
//! - a pile: nine parked side by side, nine dropped on them sliding off (approach, touch, rest,
//!   separate); asserted: lists built and reused on more passes than built;
//! - a crash at speed: two sedans head-on at 15 m/s each; asserted: the trigger fired (a list built
//!   again while one was held) and a frame built more than once (a rebuild mid-frame).
//! In a file of its own: a process of its own (fleet_contact_gpu's note).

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
            return Some(format!("{name}[{i}] ({:#x} vs {:#x}), {count} words differ", x[i], y[i]));
        }
    }
    None
}

fn sedan(text: &str, at: Vec3, lift: f32, vel: Vec3) -> ExplicitBeams {
    let settings = ExplicitBeamsSettings { drag: false, turbulence: false, ..Default::default() };
    let mut s = ExplicitBeams::from_truck_config(text, None, at, vel, settings).expect("spawn");
    let low = s.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    for n in &mut s.nodes {
        n.pos.y += lift - low;
    }
    s.roll_tyres(vel);
    s.finish();
    s
}

fn extent(text: &str) -> (f32, f32, f32) {
    let probe = sedan(text, Vec3::ZERO, 0.02, Vec3::ZERO);
    let ext = |f: &dyn Fn(Vec3) -> f32| probe.nodes.iter().map(|n| f(n.pos)).fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v), h.max(v)));
    let (x0, x1) = ext(&|p| p.x);
    let (y0, y1) = ext(&|p| p.y);
    let (z0, z1) = ext(&|p| p.z);
    (x1 - x0, y1 - y0, z1 - z0)
}

fn pile(text: &str) -> Vec<ExplicitBeams> {
    let (dx, dy, dz) = extent(text);
    let (px, pz) = (dx + 0.15, dz + 0.15);
    let mut fleet = Vec::new();
    for layer in 0..2 {
        for i in -1i32..=1 {
            for k in -1i32..=1 {
                let at = Vec3::new(i as f32 * px, 0.0, k as f32 * pz);
                let (lift, vel) = if layer == 0 { (0.02, Vec3::ZERO) } else { (dy + 0.27, Vec3::new(1.5 * i as f32, 0.0, 1.0 * k as f32)) };
                fleet.push(sedan(text, at, lift, vel));
            }
        }
    }
    fleet
}

/// Two sedans head-on along their length (z), 1 m apart, 15 m/s each.
fn crash(text: &str) -> Vec<ExplicitBeams> {
    let (_, _, dz) = extent(text);
    let gap = dz + 1.0;
    vec![sedan(text, Vec3::new(0.0, 0.0, -gap / 2.0), 0.02, Vec3::new(0.0, 0.0, 15.0)), sedan(text, Vec3::new(0.0, 0.0, gap / 2.0), 0.02, Vec3::new(0.0, 0.0, -15.0))]
}

/// Each frame from one saved state with `PERF2_FLEET_HOIST` off, then on: every state word the same.
/// Returns the frames with a contact group, and per frame the switch side's (builds, reused passes).
fn hoist_matches(name: &str, fleet: Vec<ExplicitBeams>, frames: u32, steps: u32) -> Option<(u32, Vec<(u64, u64)>)> {
    use engine_exec::explicit_plan::{PERF2_FLEET_HOIST, PERF_FLEET_KEEP};
    // (The invariant check: a planner setting from the environment, `set_fleet_hoist_check`.)
    std::env::set_var("RUBBLE_FLEET_HOIST_CHECK", "1");
    let (_, device, queue) = default_device().ok()?;
    let mut gpu = ExplicitBeamsGpu::new(&device, &queue, &fleet);
    gpu.set_vehicle_contact(true);
    gpu.set_wide(false);
    gpu.set_group_split(true);
    gpu.set_self_split(true);
    gpu.set_perf_flags(gpu.perf_flags() | PERF_FLEET_KEEP);
    let flags2 = gpu.perf_flags2();
    let mut grouped = 0u32;
    let mut per_frame = Vec::new();
    for f in 0..frames {
        gpu.wait();
        let snap = gpu.snapshot();
        let mut words = Vec::new();
        let mut on_stats = (0, 0);
        for on in [false, true] {
            if on {
                gpu.restore(&snap);
            }
            gpu.take_fleet_keep_stats();
            gpu.set_perf_flags2(if on { flags2 | PERF2_FLEET_HOIST } else { flags2 & !PERF2_FLEET_HOIST });
            gpu.frame(steps);
            gpu.wait();
            // (VV_FLAGS.x, the vehicle grid's "big" flag, follows atomic order in a dense pile:
            // fleet_keep_pile_gpu's finding. Masked; every other word compared.)
            let mut w = gpu.state_words();
            let vv = gpu.vv_record_words();
            for (n, v) in &mut w {
                if *n == "misc" {
                    for k in (vv.start + 16..vv.end).step_by(24) {
                        v[k] = 0;
                    }
                }
            }
            assert!(w.iter().any(|(n, v)| *n == "hoist check" && v.len() == 1), "{name}: the invariant check's word is compared");
            words.push(w);
            let k = gpu.take_fleet_keep_stats();
            if on {
                on_stats = (k[0], k[1]);
            }
        }
        let sizes = gpu.contact_group_sizes();
        if let Some(d) = first_diff(&words[0], &words[1]) {
            panic!("{name}: frame {f} (groups {sizes:?}): PERF2_FLEET_HOIST on differs from off at {d}");
        }
        if let Some(e) = gpu.take_contact_errors().into_iter().next() {
            panic!("{name}: frame {f}: {e}");
        }
        grouped += u32::from(sizes.iter().any(|&s| s > 1));
        per_frame.push(on_stats);
    }
    gpu.set_perf_flags2(flags2);
    let (b, r) = per_frame.iter().fold((0, 0), |(b, r), &(x, y)| (b + x, r + y));
    eprintln!("{name}: {frames} frames bit for bit (check on), {grouped} with a group of two or more; hoisted builds {b}, passes reused {r}; per frame {per_frame:?}");
    Some((grouped, per_frame))
}

fn sedan_text() -> String {
    build(&style("sedan").unwrap(), &BuildParams { resolution: Resolution::Low, ..Default::default() }).unwrap().truck
}

#[test]
fn hoisted_detection_on_a_pile_is_bit_for_bit() {
    let Some((grouped, per)) = hoist_matches("pile of 18", pile(&sedan_text()), 50, 34) else { return };
    let (b, r) = per.iter().fold((0, 0), |(b, r), &(x, y)| (b + x, r + y));
    assert!(grouped > 20, "a pile formed ({grouped} frames grouped)");
    assert!(b >= 2 && r > b, "lists were built ({b}) and reused on more passes ({r})");
}

#[test]
fn hoisted_detection_in_a_crash_rebuilds_mid_frame() {
    let Some((grouped, per)) = hoist_matches("head-on at 30 m/s", crash(&sedan_text()), 30, 34) else { return };
    assert!(grouped > 5, "the cars met ({grouped} frames grouped)");
    let b: u64 = per.iter().map(|p| p.0).sum();
    assert!(b >= 2, "the trigger fired: the list was built again ({b} builds)");
    assert!(per.iter().any(|p| p.0 >= 2), "a frame built its list more than once (a rebuild mid-frame): {per:?}");
}
