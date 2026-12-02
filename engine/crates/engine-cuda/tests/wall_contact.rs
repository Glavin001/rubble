//! The wall-contact switches on CUDA against the CPU reference
//! (`engine_softbody::explicit_shift`, `explicit_guard`; jbeam-semantics-spec.md §38.9):
//! engine-webgpu's `explicit_wall_contact_gpu` on the CUDA executor, and a sedan's wall
//! crash for the paths its three-node structure has none of (self contact's budgeted
//! step, the guard in a whole car's node pass), and the anti-roll bar's series rule
//! (`explicit_bar`) on the generated sedan landing one side first.
//!
//! * `weighted_split`: the pressed node leaves at 5 m/s with the equal split, stays with
//!   the split by weights, on the GPU as on the CPU;
//! * `static_guard`: pressed with 80 kN it ends 17 mm inside the wall, with the guard never
//!   inside, on the GPU as on the CPU;
//! * `budgeted_shift`: once inside (no guard) the position steps differ by the rule: the
//!   GPU follows the CPU under either.
//!
//! The GPU runs beside the CPU from one start and is compared at every second step. The
//! switches off is the same test of the default path, and the bound a run with them on
//! is held to on a whole car (a crash parts the two by rounding alone).
//!
//! GPU tests run when `ENGINE_CUDA_DEVICE=1`; without it they skip. Its modules are not
//! CI's (`ci_explicit_modules.txt`): build with those `wall_contact_modules` prints,
//!   ENGINE_CUDA_EXPLICIT_MODULES=... tools/modal/run_cuda_tests.sh --tests wall_contact

use engine_cuda::CudaExplicitBeams;
use engine_softbody::explicit_beams::{
    ExplicitBeams, ExplicitBeamsSettings, StaticBox, NODE_IMMOVABLE, NODE_NO_GROUND,
};
use engine_softbody::procedural::{car_truck_bare, CarParams};
use glam::Vec3;

const WALL_Z: f32 = 1.0;
/// [weighted split, static guard, budgeted step].
type Switches = [bool; 3];

fn gpu() -> bool {
    if std::env::var("ENGINE_CUDA_DEVICE").as_deref() != Ok("1") {
        eprintln!("skipped: set ENGINE_CUDA_DEVICE=1 on an NVIDIA host (built with nvcc)");
        return false;
    }
    assert!(CudaExplicitBeams::available(), "ENGINE_CUDA_DEVICE=1 but no NVIDIA driver/device loaded");
    true
}

fn contact(s: &mut ExplicitBeams, [weighted, guard, budgeted]: Switches) {
    s.two_body_contact = true;
    s.fixed_contact = true;
    s.dissipative_contact = true;
    s.surface_contact = true;
    s.collision_range = 0.025;
    (s.weighted_split, s.static_guard, s.budgeted_shift) = (weighted, guard, budgeted);
}

/// Node 1 (0.5 kg) 3 mm off the wall, pressed with `push` kN by a beam from the immovable
/// node 0; node 2 (1 kg) 0.1 mm across the wall's face, a light beam between 1 and 2.
fn pressed(on: Switches, push: f32) -> ExplicitBeams {
    let text = "pressed\nglobals\n3, 0, tracks/semi\nnodes\n0, 0.0, 0.0, 0.5\n1, 0.0, 0.0, 0.997\n2, 0.3, 0.0, 1.0001\n\
beams\n0, 1\n1, 2\nend\n";
    let settings = ExplicitBeamsSettings {
        fast_inv_sqrt: false,
        drag: false,
        turbulence: false,
        triangle_throttle: false,
        centred_damping: false,
        centred_objective: false,
    };
    let mut s = ExplicitBeams::from_truck(text, Vec3::new(0.0, 2.0, 0.0), Vec3::ZERO, settings).unwrap();
    s.ground = -1.0e4;
    contact(&mut s, on);
    s.nodes[0].flags |= NODE_IMMOVABLE | NODE_NO_GROUND;
    for (n, m) in s.nodes.iter_mut().zip([1.0, 0.5, 1.0]) {
        n.mass = m;
    }
    (s.beams[0].k, s.beams[0].c, s.beams[0].rest) = (1.0e6, 0.0, 0.497 + push * 1.0e-3);
    (s.beams[1].k, s.beams[1].c) = (1.0e4, 0.0);
    s.boxes.push(StaticBox::centered(Vec3::new(0.0, 2.0, WALL_Z + 1.0), Vec3::new(3.0, 3.0, 1.0)));
    s
}

/// The procedural sedan 5 cm from a wall at 56 km/h (explicit_parity's crash), with
/// surface contact and the switches `on`.
fn sedan_crash(on: Switches) -> ExplicitBeams {
    let text = car_truck_bare(&CarParams { minimass: 10.0, ..CarParams::sedan() });
    let settings = ExplicitBeamsSettings { turbulence: false, ..Default::default() };
    let v = Vec3::new(0.0, 0.0, 56.0 / 3.6);
    let probe = ExplicitBeams::from_truck(&text, Vec3::ZERO, v, settings).unwrap();
    let low = probe.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    let mut s = ExplicitBeams::from_truck(&text, Vec3::new(0.0, 0.01 - low, 0.0), v, settings).unwrap();
    let front = s.positions().iter().map(|p| p.z).fold(f32::MIN, f32::max);
    s.boxes.push(StaticBox::centered(Vec3::new(0.0, 1.0, front + 0.05 + 1.0), Vec3::new(3.0, 2.0, 1.0)));
    contact(&mut s, on);
    s
}

/// The generated sedan (raycast wheels, anti-roll bars, a collision skin) with its lowest
/// node `up` above the ground, moving at `v`.
fn generated(up: f32, v: Vec3) -> ExplicitBeams {
    use engine_softbody_authoring::authoring::rig;
    let built = rig::rig_vehicle("sedan", None, None).expect("rig the generated sedan");
    let files = rig::mod_files(&built);
    let txt: Vec<(String, String)> = files.iter().filter(|(p, _)| p.ends_with(".jbeam")).map(|(p, b)| (p.clone(), String::from_utf8_lossy(b).into_owned())).collect();
    let pc = files.iter().find(|(p, _)| p.ends_with(".pc")).map(|(_, b)| String::from_utf8_lossy(b).into_owned());
    let refs: Vec<(&str, &str)> = txt.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    let d = engine_softbody::jbeam::load_jbeam(&refs, pc.as_deref()).expect("load");
    let low = d.nodes.iter().map(|n| n.position[1]).fold(f32::MAX, f32::min);
    let settings = engine_softbody_authoring::vehicle_compare::settings();
    ExplicitBeams::from_desc_jbeam_raycast(&d, Vec3::new(0.0, up - low, 0.0), v, settings).expect("spawn").0
}

/// The generated sedan 0.25 m above the ground, rolling at `roll` rad/s so one side lands
/// first: its bars work with no wheel, one wheel and both wheels of an axle on the
/// ground. `series`: [`ExplicitBeams::series_bar`].
fn sedan_landing(series: bool, roll: f32) -> ExplicitBeams {
    let mut s = generated(0.25, Vec3::ZERO);
    s.surface_contact = true;
    s.series_bar = series;
    s.finish();
    assert!(s.drive.as_ref().is_some_and(|d| !d.config.anti_roll.is_empty()), "the generated sedan has anti-roll bars: the case this test stands on");
    for n in &mut s.nodes {
        n.vel.y += roll * n.pos.x;
    }
    s
}

/// The generated sedan 5 cm from a wall at 56 km/h, surface contact and the switches `on`:
/// its skin meets the wall in the surface pass, where the switches act.
fn skin_crash(on: Switches) -> ExplicitBeams {
    let mut s = generated(0.02, Vec3::Z * (56.0 / 3.6));
    let front = s.positions().iter().map(|p| p.z).fold(f32::MIN, f32::max);
    s.boxes.push(StaticBox::centered(Vec3::new(0.0, 1.0, front + 0.05 + 1.0), Vec3::new(3.0, 2.0, 1.0)));
    s.surface_contact = true;
    (s.weighted_split, s.static_guard, s.budgeted_shift) = (on[0], on[1], on[2]);
    s.finish();
    s
}

struct Outcome {
    /// The largest node distance between the GPU and the CPU at a frame's end (m).
    apart: f32,
    /// Frames at whose end every position was the same bit for bit.
    same: u32,
    /// The GPU's node 1: its greatest speed toward the wall (m/s) and how far inside the
    /// wall it got at most (m; 0: never), each at a frame's end.
    speed: f32,
    deep: f32,
    /// The same of the CPU's.
    cpu_speed: f32,
    cpu_deep: f32,
}

/// `frames` frames of two steps of `cpu` and of the GPU beside it, from one start (a
/// vehicle's contact state between steps, its hits and position steps, is not part of an
/// upload: a GPU started mid-run from the CPU's state would lack it).
fn run(mut cpu: ExplicitBeams, frames: u32, wide: bool) -> Outcome {
    let mut o = Outcome { apart: 0.0, same: 0, speed: 0.0, deep: 0.0, cpu_speed: 0.0, cpu_deep: 0.0 };
    let mut gpu = CudaExplicitBeams::new(std::slice::from_ref(&cpu)).unwrap();
    gpu.set_wide(wide);
    for _ in 0..frames {
        gpu.frame(2).unwrap();
        gpu.wait().unwrap();
        let (end, vel) = (gpu.positions().unwrap().remove(0), gpu.velocities().unwrap().remove(0));
        cpu.step();
        cpu.step();
        let c = cpu.positions();
        o.apart = end.iter().zip(&c).map(|(a, b)| (*a - *b).length()).fold(o.apart, f32::max);
        o.same += u32::from(end.iter().zip(&c).all(|(a, b)| a.to_array().map(f32::to_bits) == b.to_array().map(f32::to_bits)));
        (o.speed, o.deep) = (o.speed.max(vel[1].z), o.deep.max(end[1].z - WALL_Z));
        (o.cpu_speed, o.cpu_deep) = (o.cpu_speed.max(cpu.nodes[1].vel.z), o.cpu_deep.max(c[1].z - WALL_Z));
    }
    o
}

fn check(label: &str, on: Switches, push: f32, frames: u32) -> Outcome {
    let o = run(pressed(on, push), frames, false);
    eprintln!(
        "{label} ({push} kN, {frames} frames): GPU and CPU at most {:.3e} mm apart at a frame's end, {} frames bit for bit; pressed node {:.2} m/s toward the wall (CPU {:.2}), {:.2} mm inside it at most (CPU {:.2})",
        o.apart * 1e3, o.same, o.speed, o.cpu_speed, o.deep * 1e3, o.cpu_deep * 1e3
    );
    // What the kernels compute for a frame's hits is the CPU's (float rounding only).
    assert!(o.apart < 1e-5, "{label}: a frame ends {} m from the CPU", o.apart);
    o
}

/// The modules these tests load (CPU only), for `ENGINE_CUDA_EXPLICIT_MODULES`.
#[test]
fn wall_contact_modules() {
    let mut need = std::collections::BTreeSet::new();
    need.extend(CudaExplicitBeams::modules_for(&[sedan_landing(true, 1.0)], None));
    need.extend(CudaExplicitBeams::modules_for(&[skin_crash([true; 3])], None));
    for on in [[false; 3], [true; 3]] {
        need.extend(CudaExplicitBeams::modules_for(&[pressed(on, 10.0)], None));
        need.extend(CudaExplicitBeams::modules_for(&[sedan_crash(on)], None));
    }
    eprintln!("ENGINE_CUDA_EXPLICIT_MODULES={}", need.into_iter().collect::<Vec<_>>().join(","));
}

/// The first check of a new kernel version: a few frames with every switch.
#[test]
fn tiny_wall_contact_switches_match_the_cpu() {
    if !gpu() {
        return;
    }
    check("tiny, every switch", [true; 3], 10.0, 4);
}

#[test]
fn the_split_by_weights_holds_the_pressed_node_on_cuda() {
    if !gpu() {
        return;
    }
    let equal = check("equal split", [false; 3], 10.0, 6);
    let weighted = check("weighted split", [true, false, false], 10.0, 6);
    assert!(equal.speed > 2.0, "the equal split lets the node go on the GPU too ({} m/s): the case this test stands on", equal.speed);
    assert!(weighted.speed < 0.5, "by weights the node left at {} m/s on the GPU", weighted.speed);
}

#[test]
fn the_guard_keeps_the_pressed_node_out_of_the_wall_on_cuda() {
    if !gpu() {
        return;
    }
    let open = check("no guard", [false; 3], 80.0, 100);
    let guarded = check("static guard", [false, true, false], 80.0, 100);
    let all = check("all three", [true; 3], 80.0, 100);
    assert!(open.deep > 0.005, "without the guard the node gets {} m inside on the GPU: the case this test stands on", open.deep);
    assert!(guarded.deep <= 0.0 && all.deep <= 0.0, "a guarded node was {} m / {} m inside the wall on the GPU", guarded.deep, all.deep);
}

#[test]
fn the_budgeted_step_follows_the_cpu_where_the_rules_differ() {
    if !gpu() {
        return;
    }
    // Without the guard the node gets inside, where it is in more hits and the position
    // steps are large: the GPU follows the CPU under each rule.
    let default = check("default step", [false; 3], 40.0, 100);
    let budgeted = check("budgeted step", [false, false, true], 40.0, 100);
    check("budgeted step, split by weights", [true, false, true], 40.0, 100);
    // (On this structure the two rules give the same run, 6.96 mm and 19.91 m/s: what the
    // rule changes is tested on the sedan below.)
    let _ = (default, budgeted);
}

/// A whole car: the sedan's first 60 ms against the wall (120 steps), in the frame
/// kernel and in the wide passes, the GPU beside the CPU.
fn sedan_wall(on: Switches) -> f32 {
    let mut worst = 0.0f32;
    for wide in [false, true] {
        let o = run(sedan_crash(on), 60, wide);
        eprintln!(
            "sedan into the wall, switches {on:?} (wide {wide}), 60 frames of two steps: GPU and CPU at most {:.3e} mm apart at a frame's end, {} frames bit for bit",
            o.apart * 1e3, o.same
        );
        worst = worst.max(o.apart);
    }
    worst
}

const NAMED: [(&str, Switches); 2] = [("the budgeted step", [false, false, true]), ("all three", [true; 3])];

/// The case the generated sedan's crash stands on (CPU only): the budgeted step changes
/// it (a node by 58 mm in 60 ms), so a kernel that ignored the rule would part from the
/// CPU. The split by weights and the guard change nothing in these 60 ms (their case is
/// the pressed node above), and none of the three changes the procedural sedan's crash
/// below: its test is of the default path and of the switches' code doing no harm where
/// they have nothing to do.
#[test]
fn the_budgeted_step_changes_the_generated_sedan_s_wall_crash() {
    let end = |on: Switches| {
        let mut s = skin_crash(on);
        (0..120).for_each(|_| s.step());
        s.positions()
    };
    let off = end([false; 3]);
    let mut same = Vec::new();
    for (name, on) in NAMED {
        let moved = off.iter().zip(&end(on)).map(|(a, b)| (*a - *b).length()).fold(0.0, f32::max);
        eprintln!("generated sedan into the wall, 120 steps: {name} moves a node by at most {:.3} mm", moved * 1e3);
        if !(moved > 1e-6) {
            same.push(name);
        }
    }
    assert!(same.is_empty(), "these change nothing in the generated sedan's crash: {same:?}");
}

/// The generated sedan's first 60 ms against the wall, the GPU beside the CPU, with the
/// switches off, with the budgeted step and with all three, bit for bit at every frame.
/// (The wide passes, the executor's default and the World's: with `set_wide(false)`, one
/// frame kernel a vehicle, the generated sedan's crash parts from the CPU by 185 mm with
/// every switch off; that path is not looked into here.)
#[test]
fn the_generated_sedan_s_wall_crash_follows_the_cpu_with_the_budgeted_step() {
    if !gpu() {
        return;
    }
    let off = run(skin_crash([false; 3]), 60, true);
    eprintln!("generated sedan into the wall, 60 frames of two steps, switches off: GPU and CPU at most {:.3e} mm apart at a frame's end, {} frames bit for bit", off.apart * 1e3, off.same);
    let mut far = Vec::new();
    for (name, on) in NAMED {
        let o = run(skin_crash(on), 60, true);
        eprintln!("  with {name}: {:.3e} mm apart, {} frames bit for bit", o.apart * 1e3, o.same);
        if o.same != 60 {
            far.push(name);
        }
    }
    assert!(off.same == 60 && far.is_empty(), "not bit for bit with the CPU: switches off {} of 60 frames; with {far:?} fewer", off.same);
}

/// The default path with surface contact (the scenario matrix's rows have none).
#[test]
fn a_sedan_s_wall_crash_follows_the_cpu() {
    if !gpu() {
        return;
    }
    let apart = sedan_wall([false; 3]);
    assert!(apart < 0.02, "the sedan ends a frame {apart} m from the CPU");
}

/// Each switch alone on the whole car (a fault names its switch).
#[test]
fn a_sedan_s_wall_crash_follows_the_cpu_split_by_weights() {
    if !gpu() {
        return;
    }
    let apart = sedan_wall([true, false, false]);
    assert!(apart < 0.02, "the sedan ends a frame {apart} m from the CPU");
}

#[test]
fn a_sedan_s_wall_crash_follows_the_cpu_with_the_guard() {
    if !gpu() {
        return;
    }
    let apart = sedan_wall([false, true, false]);
    assert!(apart < 0.02, "the sedan ends a frame {apart} m from the CPU");
}

#[test]
fn a_sedan_s_wall_crash_follows_the_cpu_with_the_budgeted_step() {
    if !gpu() {
        return;
    }
    let apart = sedan_wall([false, false, true]);
    assert!(apart < 0.02, "the sedan ends a frame {apart} m from the CPU");
}

/// With all three switches: no further from the CPU than the default path's bound.
#[test]
fn a_sedan_s_wall_crash_follows_the_cpu_with_every_switch() {
    if !gpu() {
        return;
    }
    let apart = sedan_wall([true; 3]);
    assert!(apart < 0.02, "with the switches the sedan ends a frame {apart} m from the CPU");
}

/// The anti-roll bar's series rule: the sedan's landing, 0.3 s in frames of two steps,
/// the GPU beside the CPU (the wide passes), with the rule off and on, bit for bit at
/// every frame. The rule changes the landing (the case).
#[test]
fn the_series_bar_follows_the_cpu_through_a_landing() {
    if !gpu() {
        return;
    }
    let (off, on) = (run(sedan_landing(false, 1.0), 300, true), run(sedan_landing(true, 1.0), 300, true));
    let end = |series: bool| {
        let mut s = sedan_landing(series, 1.0);
        (0..600).for_each(|_| s.step());
        s.positions()
    };
    let moved = end(false).iter().zip(&end(true)).map(|(a, b)| (*a - *b).length()).fold(0.0, f32::max);
    eprintln!(
        "sedan landing one side first, 300 frames of two steps: GPU and CPU at most {:.3e} mm apart at a frame's end with the bar's default rule ({} frames bit for bit), {:.3e} mm with the series rule ({} bit for bit); the rule moves the car's end state by {:.2} mm",
        off.apart * 1e3, off.same, on.apart * 1e3, on.same, moved * 1e3
    );
    assert!(moved > 1e-4, "the series rule changes nothing in this landing ({moved} m): the case this test stands on");
    assert!(off.same == 300 && on.same == 300, "not bit for bit with the CPU: {} of 300 frames with the default rule, {} with the series rule", off.same, on.same);
}

/// Diagnosis (prints only): where the generated sedan's CUDA run first parts from the
/// CPU's, step by step, in runs that add one thing at a time.
#[test]
fn diagnose_generated_sedan_parity() {
    if !gpu() {
        return;
    }
    let cases: Vec<(&str, Box<dyn Fn() -> ExplicitBeams>)> = vec![
        ("flight, ground far below", Box::new(|| { let mut s = generated(0.25, Vec3::ZERO); s.ground = -1.0e4; s.surface_contact = true; s.finish(); s })),
        ("flight at 15 m/s, ground far below", Box::new(|| { let mut s = generated(0.25, Vec3::Z * 15.0); s.ground = -1.0e4; s.surface_contact = true; s.finish(); s })),
        ("dropped 2 cm onto the ground", Box::new(|| { let mut s = generated(0.02, Vec3::ZERO); s.surface_contact = true; s.finish(); s })),
        ("rolling at 15 m/s on the ground", Box::new(|| { let mut s = generated(0.02, Vec3::Z * 15.0); s.surface_contact = true; s.finish(); s })),
        ("into the wall, surface contact", Box::new(|| skin_crash([false; 3]))),
    ];
    for (name, make) in cases {
      for (wide, per) in [(true, 1u32), (true, 2), (true, 34), (false, 1), (false, 2)] {
        let mut cpu = make();
        let mut gpu = CudaExplicitBeams::new(std::slice::from_ref(&cpu)).unwrap();
        gpu.set_wide(wide);
        let (mut first, mut apart) = (None, 0.0f32);
        for step in 0..(238 / per) {
            gpu.frame(per).unwrap();
            gpu.wait().unwrap();
            (0..per).for_each(|_| cpu.step());
            let (g, c) = (gpu.positions().unwrap().remove(0), cpu.positions());
            let d: Vec<f32> = g.iter().zip(&c).map(|(a, b)| (*a - *b).length()).collect();
            let bits = g.iter().zip(&c).position(|(a, b)| a.to_array().map(f32::to_bits) != b.to_array().map(f32::to_bits));
            if first.is_none() {
                if let Some(i) = bits {
                    let n = d.iter().filter(|x| **x > 0.0).count();
                    first = Some(format!("frame {step}: node {i} of {} first ({n} differ, at most {:.3e} mm; flags {:#x}, mass {:.2} kg, y {:.3} m)", g.len(), d.iter().cloned().fold(0.0, f32::max) * 1e3, cpu.nodes[i].flags, cpu.nodes[i].mass, c[i].y));
                }
            }
            apart = d.iter().cloned().fold(apart, f32::max);
        }
        eprintln!("DIAG {name}, wide {wide}, {per} steps a frame: {}; after 238 steps at most {:.3e} mm apart", first.unwrap_or_else(|| "bit for bit throughout".into()), apart * 1e3);
      }
    }
}
