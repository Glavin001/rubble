//! Vehicle contact with every vehicle's own step on the wide passes
//! (`explicit_plan::PERF2_MEMBERS_WIDE`, `explicit_plan::members_wide`;
//! vehicle-perf-first-principles.md §8.68) against the frame it replaces (every vehicle a
//! workgroup a step): each frame from one saved state with the switch off then on, every
//! state word and every coupling word the same, the contact errors the same, and the
//! schedule taken.
//!
//! The generated sedan (low resolution), self split with vehicle contact:
//! * a column pushed from behind, with contact offsets (the generated car's own paint
//!   offsets, and 4 cm on every node): groups of two and more, offsets at each step's end;
//! * the same without offsets;
//! * a head-on pair and one alone with centred damping (the members' box again after the
//!   centred correction).
//!
//! In a file of its own: a process of its own (flag-toggling tests side by side in one
//! process diverge, §8.25's open finding).

use engine_exec::explicit_plan::PERF2_MEMBERS_WIDE;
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

fn sedan_text() -> String {
    build(&style("sedan").unwrap(), &BuildParams { resolution: Resolution::Low, ..Default::default() }).unwrap().truck
}

/// The generated sedan at `at` facing +z (`back`: −z), moving at `vel`, its lowest node
/// 2 cm off the ground; `off`: every node's contact offset (0: the file's own; negative:
/// none); `centred`: centred damping.
fn sedan(text: &str, at: Vec3, back: bool, vel: Vec3, off: f32, centred: bool) -> ExplicitBeams {
    let settings = ExplicitBeamsSettings { drag: false, turbulence: false, centred_damping: centred, ..Default::default() };
    let mut s = ExplicitBeams::from_truck_config(text, None, Vec3::ZERO, Vec3::ZERO, settings).expect("spawn");
    let low = s.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    for n in &mut s.nodes {
        let p = if back { Vec3::new(-n.pos.x, n.pos.y, -n.pos.z) } else { n.pos };
        n.pos = at + Vec3::new(p.x, p.y + 0.02 - low, p.z);
        n.vel = vel;
    }
    s.roll_tyres(vel);
    if off > 0.0 {
        s.contact_offset = vec![off; s.nodes.len()];
    } else if off < 0.0 {
        s.contact_offset.clear();
    }
    s.finish();
    s
}

/// What the on halves were: frames on the members' schedule, frames with a group of two
/// or more.
#[derive(Default, Debug)]
struct Taken {
    members: u32,
    grouped: u32,
}

/// `frames` frames of `steps` steps, each from one saved state with the switch off then
/// on: every state and coupling word the same, and the same contact errors.
fn compare(label: &str, fleet: Vec<ExplicitBeams>, frames: u32, steps: u32) -> Option<Taken> {
    let (_, device, queue) = default_device().ok()?;
    let mut gpu = ExplicitBeamsGpu::new(&device, &queue, &fleet);
    gpu.set_bit_exact(true);
    gpu.set_vehicle_contact(true);
    gpu.set_group_split(true);
    gpu.set_self_split(true);
    gpu.set_wide_list(true);
    gpu.set_wide_fused(true);
    gpu.set_wide(true);
    let flags = gpu.perf_flags2();
    assert_ne!(flags & PERF2_MEMBERS_WIDE, 0, "{label}: on by default");
    let flags = flags & !PERF2_MEMBERS_WIDE;
    let mut taken = Taken::default();
    for f in 0..frames {
        gpu.wait();
        let snap = gpu.snapshot();
        gpu.set_perf_flags2(flags);
        gpu.frame(steps);
        gpu.wait();
        assert!(!gpu.members_wide_used(), "{label}: frame {f}: the members' schedule with the switch off");
        let (off, off_cpl, off_err) = (gpu.state_words(), gpu.coupling_words(), gpu.take_contact_errors());
        gpu.restore(&snap);
        gpu.set_perf_flags2(flags | PERF2_MEMBERS_WIDE);
        gpu.frame(steps);
        gpu.wait();
        let sizes = gpu.contact_group_sizes();
        taken.members += u32::from(gpu.members_wide_used());
        taken.grouped += u32::from(!sizes.is_empty());
        let (on, on_cpl, on_err) = (gpu.state_words(), gpu.coupling_words(), gpu.take_contact_errors());
        if let Some(d) = first_diff(&off, &on).or_else(|| first_diff(&off_cpl, &on_cpl)) {
            panic!("{label}: frame {f} (groups {sizes:?}, members' schedule {}): differs at {d}", gpu.members_wide_used());
        }
        assert_eq!(off_err, on_err, "{label}: frame {f}: the contact errors");
    }
    gpu.set_perf_flags2(flags | PERF2_MEMBERS_WIDE);
    eprintln!("{label}: {frames} frames of {steps} steps bit for bit; {taken:?}");
    Some(taken)
}

/// A column of `n` with the rear one pushed at 15 m/s (a chain of owners).
fn column(text: &str, n: usize, off: f32) -> Vec<ExplicitBeams> {
    let probe = sedan(text, Vec3::ZERO, false, Vec3::ZERO, 0.0, false);
    let (lo, hi) = probe.nodes.iter().fold((f32::MAX, f32::MIN), |(l, h), n| (l.min(n.pos.z), h.max(n.pos.z)));
    let pitch = hi - lo + 0.3;
    (0..n)
        .map(|i| sedan(text, Vec3::new(0.0, 0.0, i as f32 * pitch), false, if i == 0 { Vec3::new(0.0, 0.0, 15.0) } else { Vec3::ZERO }, off, false))
        .collect()
}

/// The first check of a new kernel version: two frames of four steps.
#[test]
fn tiny_pair_on_the_members_schedule_is_bit_for_bit() {
    let text = sedan_text();
    let Some(t) = compare("a tiny pair", column(&text, 2, 0.0), 2, 4) else { return };
    assert_eq!(t.members, 2);
}

#[test]
fn a_column_with_contact_offsets_is_bit_for_bit() {
    let text = sedan_text();
    let Some(t) = compare("a column of four, 4 cm offsets", column(&text, 4, 0.04), 40, 17) else { return };
    assert_eq!(t.members, 40);
    assert!(t.grouped > 10, "groups of two or more formed ({t:?})");
}

#[test]
fn a_column_without_contact_offsets_is_bit_for_bit() {
    let text = sedan_text();
    let Some(t) = compare("a column of four, no offsets", column(&text, 4, -1.0), 40, 17) else { return };
    assert_eq!(t.members, 40);
    assert!(t.grouped > 10, "groups of two or more formed ({t:?})");
}

#[test]
fn a_head_on_pair_and_one_alone_with_centred_damping_is_bit_for_bit() {
    let text = sedan_text();
    let fleet = vec![
        sedan(&text, Vec3::new(0.0, 0.0, 0.0), false, Vec3::new(0.0, 0.0, 12.0), 0.0, true),
        sedan(&text, Vec3::new(0.0, 0.0, 6.5), true, Vec3::new(0.0, 0.0, -12.0), 0.0, true),
        sedan(&text, Vec3::new(14.0, 0.0, 0.0), false, Vec3::new(0.0, 0.0, 10.0), 0.0, true),
    ];
    let Some(t) = compare("a head-on pair and one alone, centred damping", fleet, 40, 17) else { return };
    assert_eq!(t.members, 40);
    assert!(t.grouped > 0, "a group formed ({t:?})");
}
