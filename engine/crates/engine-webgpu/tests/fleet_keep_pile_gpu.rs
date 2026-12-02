//! The kept candidates on piles (`explicit_plan::PERF2_FLEET_KEEP_PILE`; the kernels' fkPile,
//! engine/docs/measurements/fleet-tests-scale.md): a build covers every partner the plan
//! gives a vehicle (up to the partners' room) in place of eight, so a pile keeps its list. A
//! change of which passes reuse a list, not of what is tested: every frame from one saved
//! state with the switch off (the kept candidates as they are, eight partners a build) then
//! on, every state word the same. The scene: nine generated sedans parked side by side and
//! nine more dropped on them, sliding off to the sides (cars approaching, touching, resting
//! on each other and separating; the middle cars with more than eight partners). Asserted:
//! groups formed and hit; with self-collision split (the lab's path) the list was built again and
//! reused with the switch, more often than without it. In a file of its own: a process of its own (fleet_contact_gpu's note).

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

/// The generated sedan (low resolution), its lowest node `lift` metres off the ground at
/// `at` (x, z), moving at `vel`.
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

/// Nine sedans parked 15 cm apart in a 3 × 3 block and nine more on them, dropped from 25 cm
/// above their roofs, the outer columns sliding outwards and the front and back rows away
/// from the middle: they land on the block, rest on it and slide off its sides.
fn pile(text: &str) -> Vec<ExplicitBeams> {
    let probe = sedan(text, Vec3::ZERO, 0.02, Vec3::ZERO);
    let ext = |f: &dyn Fn(Vec3) -> f32| probe.nodes.iter().map(|n| f(n.pos)).fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v), h.max(v)));
    let (x0, x1) = ext(&|p| p.x);
    let (y0, y1) = ext(&|p| p.y);
    let (z0, z1) = ext(&|p| p.z);
    let (px, pz) = (x1 - x0 + 0.15, z1 - z0 + 0.15);
    let mut fleet = Vec::new();
    for layer in 0..2 {
        for i in -1i32..=1 {
            for k in -1i32..=1 {
                let at = Vec3::new(i as f32 * px, 0.0, k as f32 * pz);
                let (lift, vel) = if layer == 0 { (0.02, Vec3::ZERO) } else { (y1 - y0 + 0.27, Vec3::new(1.5 * i as f32, 0.0, 1.0 * k as f32)) };
                fleet.push(sedan(text, at, lift, vel));
            }
        }
    }
    fleet
}

/// Each frame from one saved state with `PERF2_FLEET_KEEP_PILE` off, then on: every state word
/// the same. Returns the frames with a contact group, the largest group, the most hits an
/// owner listed in a frame's last pass, and the kept candidates' counts of each side
/// (`ExplicitBeamsGpu::take_fleet_keep_stats`: builds, reused passes, pairs kept, passes on
/// the front's own path, ...), summed over the frames.
fn keep_pile_matches(fleet: Vec<ExplicitBeams>, frames: u32, steps: u32, self_split: bool) -> Option<([u32; 3], [[u64; 10]; 2])> {
    use engine_exec::explicit_plan::{PERF2_FLEET_HOIST, PERF2_FLEET_KEEP_PILE, PERF_FLEET_KEEP};
    let (_, device, queue) = default_device().ok()?;
    let mut gpu = ExplicitBeamsGpu::new(&device, &queue, &fleet);
    gpu.set_vehicle_contact(true);
    gpu.set_wide(false);
    gpu.set_group_split(true);
    gpu.set_self_split(self_split);
    gpu.set_perf_flags(gpu.perf_flags() | PERF_FLEET_KEEP);
    // (PERF2_FLEET_HOIST off: it covers piles as this switch does, so with it on both halves
    // would keep their lists alike; fleet_hoist_gpu is its own test.)
    let flags2 = gpu.perf_flags2() & !PERF2_FLEET_HOIST;
    let mask = PERF2_FLEET_KEEP_PILE;
    let (mut grouped, mut largest, mut hits) = (0u32, 0u32, 0u32);
    let mut kept = [[0u64; 10]; 2];
    for f in 0..frames {
        gpu.wait();
        let snap = gpu.snapshot();
        let mut words = Vec::new();
        for (side, on) in [false, true].into_iter().enumerate() {
            if on {
                gpu.restore(&snap);
            }
            // (The counts are in the snapshot: this frame's alone.)
            gpu.take_fleet_keep_stats();
            gpu.set_perf_flags2(if on { flags2 | mask } else { flags2 & !mask });
            gpu.frame(steps);
            gpu.wait();
            // (Each vehicle's plan flag word VV_FLAGS.x, "big" in the vehicle grid, is
            // planning state whose value follows atomic order when a grid bucket holds more
            // than VV_SLOTS vehicles, as this dense pile's do: run to run it differs with the
            // same flags on both sides. Masked; every other word compared.)
            let mut w = gpu.state_words();
            let vv = gpu.vv_record_words();
            for (name, v) in &mut w {
                if *name == "misc" {
                    for k in (vv.start + 16..vv.end).step_by(24) {
                        v[k] = 0;
                    }
                }
            }
            words.push(w);
            let k = gpu.take_fleet_keep_stats();
            for i in 0..10 {
                kept[side][i] = if matches!(i, 4 | 7 | 8) { kept[side][i].max(k[i]) } else { kept[side][i] + k[i] };
            }
        }
        let sizes = gpu.contact_group_sizes();
        if let Some(d) = first_diff(&words[0], &words[1]) {
            panic!("pile (self split {self_split}): frame {f} (groups {sizes:?}): PERF2_FLEET_KEEP_PILE on differs from off at {d}; kept {kept:?}");
        }
        if let Some(e) = gpu.take_contact_errors().into_iter().next() {
            panic!("pile: frame {f}: {e}");
        }
        hits = hits.max(gpu.contact_group_counts().iter().flat_map(|g| g.2.iter().map(|m| m[1])).max().unwrap_or(0));
        grouped += u32::from(!sizes.is_empty());
        largest = largest.max(sizes.iter().copied().max().unwrap_or(0));
    }
    gpu.set_perf_flags2(flags2);
    eprintln!(
        "pile of 18 (self split {self_split}): {frames} frames bit for bit, {grouped} with a contact group (largest {largest}), most hits an owner {hits}; kept candidates off {:?}, on {:?} (builds, passes reused, pairs kept, passes on the front's own path, most an owner, builds for a calm node, for cover, ...)",
        kept[0], kept[1]
    );
    Some(([grouped, largest, hits], kept))
}

#[test]
fn kept_candidates_on_a_pile_are_bit_for_bit() {
    let text = build(&style("sedan").unwrap(), &BuildParams { resolution: Resolution::Low, ..Default::default() }).unwrap().truck;
    for self_split in [true, false] {
        let Some(([grouped, largest, hits], kept)) = keep_pile_matches(pile(&text), 80, 17, self_split) else { return };
        assert!(grouped > 20 && largest >= 10 && hits > 0, "a pile formed and hit ({grouped} frames grouped, largest {largest}, {hits} hits)");
        // (With self-collision split, the lab's path, the pile keeps its list, built again as
        // it settles and slides apart. Without it this pile's lists pass an owner's share of
        // the room, so it takes today's front, which the frames above hold bit for bit too.)
        let [off, on] = kept;
        if self_split {
            assert!(on[0] >= 2 && on[1] > on[0], "with the switch the list was built ({}) and reused more often than built ({})", on[0], on[1]);
            assert!(on[1] > off[1], "with the switch the pile reused its list on more passes ({}) than without ({})", on[1], off[1]);
        }
    }
}
