//! An owner past its pair list's room (more than the kernel's `TRI_PAIR_CAP`, 32,768
//! listed (triangle, contact point) pairs in one pass) on the fleet-wide front: its
//! listed triangles are tested inline in the pairs' dispatch. Found on the lab's 20-car
//! mountain at t 25.4 s, where a torn panel's collision triangle (no kill beam) stretched
//! hundreds of metres across the pile and one thread a triangle walked thousands of
//! candidates in a chain: 7.6 ms a pass, 270 to 300 ms a frame
//! (engine/docs/measurements/mountain20-spikes.md). The inline tests now take the walk's
//! parts. Here a column of six sedans and, on the first, ghost triangles of the same kind
//! (nodes torn off and dragged along the column, their triangles kept): every frame from
//! one saved state with the fleet-wide front off (the group's own front and tests, whose
//! pair list has its own room and fallback) and then on, every state word the same, and
//! the first car's listed pairs past the room. In a file of its own: a process of its own
//! (see the note on `group_split_gpu`'s tests run beside another flag-toggling test,
//! vehicle-perf-first-principles.md §8.25).

use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};
use engine_softbody_authoring::authoring::{build, style, BuildParams};
use engine_webgpu::{default_device, ExplicitBeamsGpu};
use glam::Vec3;

/// The kernel's `TRI_PAIR_CAP` (explicit_beams_triangles.slang).
const TRI_PAIR_CAP: u32 = 32768;
const FRAMES: u32 = 30;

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

fn sedan(text: &str, at: Vec3, vel: Vec3) -> ExplicitBeams {
    let settings = ExplicitBeamsSettings { drag: false, turbulence: false, ..Default::default() };
    let mut s = ExplicitBeams::from_truck_config(text, None, at, vel, settings).expect("spawn");
    let low = s.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    for n in &mut s.nodes {
        n.pos.y += 0.02 - low;
    }
    s.roll_tyres(vel);
    s.finish();
    s
}

/// The car torn at `cut` m from its end facing the column: the nodes past it, a piece,
/// moved by `shift` (its own beams kept, the beams across the cut broken) and every
/// collision triangle across the cut kept alive (its kill beams cleared), as the mountain's
/// torn panels: triangles from the car to tens of metres down the column.
fn tear(s: &mut ExplicitBeams, cut: f32, shift: Vec3) -> usize {
    let front = s.nodes.iter().map(|n| n.pos.z).fold(f32::MIN, f32::max);
    let torn: Vec<bool> = s.nodes.iter().map(|n| n.pos.z > front - cut).collect();
    for (n, &t) in s.nodes.iter_mut().zip(&torn) {
        if t {
            n.pos += shift;
        }
    }
    for b in &mut s.beams {
        if torn[b.a as usize] != torn[b.b as usize] {
            b.broken = true;
        }
    }
    let mut across = 0;
    for (t, tri) in s.triangles.iter().enumerate() {
        let k = tri.nodes.iter().filter(|&&n| torn[n as usize]).count();
        if k > 0 && k < 3 {
            across += 1;
            if let Some(kb) = s.tri_breaks.get_mut(t) {
                *kb = [u32::MAX; 4];
            }
        }
    }
    across
}

#[test]
fn owner_past_its_pair_room_is_bit_for_bit() {
    use engine_exec::explicit_plan::{PERF_FLEET_FRONT, PERF_FLEET_KEEP};
    let text = build(&style("sedan").unwrap(), &BuildParams::default()).unwrap().truck;
    let probe = sedan(&text, Vec3::ZERO, Vec3::ZERO);
    let (lo, hi) = probe.nodes.iter().fold((f32::MAX, f32::MIN), |(l, h), n| (l.min(n.pos.z), h.max(n.pos.z)));
    let pitch = hi - lo + 0.3;
    // (The column driving into the first car at 4 m/s, as a pile's cars meet: the front
    // offers its points to the owners.)
    let mut fleet: Vec<ExplicitBeams> = (0..6)
        .map(|i| sedan(&text, Vec3::new(0.0, 0.0, i as f32 * pitch), if i == 0 { Vec3::ZERO } else { Vec3::new(0.0, 0.0, -4.0) }))
        .collect();
    // (Car 0's front 0.6 m torn off and carried past the column's far end, 3 m aside.)
    let across = tear(&mut fleet[0], 0.6, Vec3::new(3.0, 0.5, 6.5 * pitch));
    assert!(across > 20, "triangles across the cut: {across}");
    let Ok((_, device, queue)) = default_device() else { return };
    let mut gpu = ExplicitBeamsGpu::new(&device, &queue, &fleet);
    gpu.set_vehicle_contact(true);
    gpu.set_wide(false);
    gpu.set_group_split(true);
    gpu.set_self_split(true);
    // (The front's own pairs, as the mountain's pass took them: the kept candidates, on by
    // default, have a room and a fallback of their own and had fallen back there.)
    let flags = gpu.perf_flags() & !PERF_FLEET_KEEP;
    assert!(flags & PERF_FLEET_FRONT != 0, "the fleet-wide front is on by default");
    let (mut past, mut most, mut hits) = (0u32, 0u32, 0u32);
    for f in 0..FRAMES {
        gpu.wait();
        let snap = gpu.snapshot();
        gpu.set_perf_flags(flags & !PERF_FLEET_FRONT);
        gpu.frame(17);
        gpu.wait();
        let off = gpu.state_words();
        gpu.restore(&snap);
        gpu.set_perf_flags(flags);
        gpu.frame(17);
        gpu.wait();
        let on = gpu.state_words();
        let counts = gpu.contact_group_counts();
        if let Some(d) = first_diff(&off, &on) {
            panic!("frame {f}: the fleet-wide front differs from the group's at {d}; counts {counts:?}");
        }
        if let Some(e) = gpu.take_contact_errors().into_iter().next() {
            panic!("frame {f}: {e}");
        }
        if std::env::var("PAIR_ROOM_VERBOSE").is_ok() {
            eprintln!("frame {f}: groups {:?}; counts {counts:?}", gpu.contact_group_sizes());
        }
        let pairs = counts.iter().flat_map(|g| g.2.iter().map(|m| m[0])).max().unwrap_or(0);
        most = most.max(pairs);
        past += u32::from(pairs > TRI_PAIR_CAP);
        hits = hits.max(counts.iter().flat_map(|g| g.2.iter().map(|m| m[1])).max().unwrap_or(0));
    }
    gpu.set_perf_flags(flags | PERF_FLEET_KEEP);
    eprintln!("{FRAMES} frames bit for bit; {past} with an owner past its pair room (most {most} listed pairs), most hits an owner {hits}");
    assert!(past > 0, "an owner went past its pair list's room ({most} pairs at most, the room {TRI_PAIR_CAP})");
}
