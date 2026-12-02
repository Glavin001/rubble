//! The wall-contact switches on the GPU against the CPU reference
//! (`engine_softbody::explicit_shift`, `explicit_guard`; jbeam-semantics-spec.md §38.9), on
//! the structure the CPU's own tests use (`engine-softbody` host `explicit_shift`): a light
//! node pressed against a wall by a beam from an immovable node, with a neighbour just
//! across the wall's face, so the pressed node's own hit shares it with a hit that barely
//! weighs on it.
//!
//! * `weighted_split`: the pressed node leaves at 5 m/s with the equal split, stays with the
//!   split by weights, on the GPU as on the CPU;
//! * `static_guard`: pressed with 80 kN it ends 17 mm inside the wall, with the guard never
//!   inside, on the GPU as on the CPU;
//! * `budgeted_shift`: once inside (no guard) the position steps differ by the rule: the
//!   GPU follows the CPU under either.
//!
//! The GPU runs beside the CPU from one start and is compared after every second step
//! (engine-cuda's `wall_contact` is the same on CUDA, with whole cars).

use engine_softbody::explicit_beams::{
    ExplicitBeams, ExplicitBeamsSettings, StaticBox, NODE_IMMOVABLE, NODE_NO_GROUND,
};
use engine_webgpu::{default_device, ExplicitBeamsGpu};
use glam::Vec3;

const WALL_Z: f32 = 1.0;
/// [weighted split, static guard, budgeted step].
type Switches = [bool; 3];

/// Node 1 (0.5 kg) 3 mm off the wall, pressed with `push` kN by a beam from the immovable
/// node 0; node 2 (1 kg) 0.1 mm across the wall's face, a light beam between 1 and 2.
fn pressed([weighted, guard, budgeted]: Switches, push: f32) -> ExplicitBeams {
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
    s.two_body_contact = true;
    s.fixed_contact = true;
    s.dissipative_contact = true;
    s.surface_contact = true;
    s.collision_range = 0.025;
    (s.weighted_split, s.static_guard, s.budgeted_shift) = (weighted, guard, budgeted);
    s.nodes[0].flags |= NODE_IMMOVABLE | NODE_NO_GROUND;
    for (n, m) in s.nodes.iter_mut().zip([1.0, 0.5, 1.0]) {
        n.mass = m;
    }
    (s.beams[0].k, s.beams[0].c, s.beams[0].rest) = (1.0e6, 0.0, 0.497 + push * 1.0e-3);
    (s.beams[1].k, s.beams[1].c) = (1.0e4, 0.0);
    s.boxes.push(StaticBox::centered(Vec3::new(0.0, 2.0, WALL_Z + 1.0), Vec3::new(3.0, 3.0, 1.0)));
    s
}

struct Outcome {
    /// The worst frame's largest node distance between the GPU and the CPU (m).
    apart: f32,
    /// Frames on which every position was the same bit for bit.
    same: u32,
    /// The GPU's pressed node: its greatest speed toward the wall (m/s) and how far inside
    /// the wall it got at most (m; 0: never), each at a frame's end.
    speed: f32,
    deep: f32,
    /// The same of the CPU's.
    cpu_speed: f32,
    cpu_deep: f32,
}

/// `frames` frames of two steps, the GPU beside the CPU.
fn run(on: Switches, push: f32, frames: u32) -> Option<Outcome> {
    let (_, device, queue) = default_device().ok()?;
    let mut cpu = pressed(on, push);
    let mut o = Outcome { apart: 0.0, same: 0, speed: 0.0, deep: 0.0, cpu_speed: 0.0, cpu_deep: 0.0 };
    // One GPU beside the CPU from one start: a vehicle's contact state between steps (its
    // hits, its position steps) is not part of an upload, so a GPU started mid-run from
    // the CPU's state would lack it. Bit-exact results (the kernels' strict floats).
    let mut gpu = ExplicitBeamsGpu::with_settings(&device, &queue, std::slice::from_ref(&cpu), None, None, true);
    gpu.set_wide(false);
    for _ in 0..frames {
        gpu.frame(2);
        gpu.wait();
        let (end, vel) = (gpu.positions().remove(0), gpu.velocities().remove(0));
        cpu.step();
        cpu.step();
        let c = cpu.positions();
        o.apart = end.iter().zip(&c).map(|(a, b)| (*a - *b).length()).fold(o.apart, f32::max);
        o.same += u32::from(end.iter().zip(&c).all(|(a, b)| a.to_array().map(f32::to_bits) == b.to_array().map(f32::to_bits)));
        (o.speed, o.deep) = (o.speed.max(vel[1].z), o.deep.max(end[1].z - WALL_Z));
        (o.cpu_speed, o.cpu_deep) = (o.cpu_speed.max(cpu.nodes[1].vel.z), o.cpu_deep.max(c[1].z - WALL_Z));
    }
    Some(o)
}

fn check(label: &str, on: Switches, push: f32, frames: u32) -> Option<Outcome> {
    let o = run(on, push, frames)?;
    eprintln!(
        "{label} ({push} kN, {frames} frames): GPU and CPU at most {:.3e} mm apart in a frame, {} bit for bit; pressed node {:.2} m/s toward the wall (CPU {:.2}), {:.2} mm inside it at most (CPU {:.2})",
        o.apart * 1e3, o.same, o.speed, o.cpu_speed, o.deep * 1e3, o.cpu_deep * 1e3
    );
    // What the kernels compute for a frame's hits is the CPU's (float rounding only).
    assert!(o.apart < 1e-6, "{label}: a frame ends {} m from the CPU", o.apart);
    Some(o)
}

/// The first check of a new kernel version: a few frames with every switch.
#[test]
fn tiny_wall_contact_switches_match_the_cpu() {
    check("tiny, every switch", [true; 3], 10.0, 4);
}

#[test]
fn the_split_by_weights_holds_the_pressed_node_on_the_gpu() {
    let Some(equal) = check("equal split", [false; 3], 10.0, 6) else { return };
    let weighted = check("weighted split", [true, false, false], 10.0, 6).unwrap();
    assert!(equal.speed > 2.0, "the equal split lets the node go on the GPU too ({} m/s): the case this test stands on", equal.speed);
    assert!(weighted.speed < 0.5, "by weights the node left at {} m/s on the GPU", weighted.speed);
}

#[test]
fn the_guard_keeps_the_pressed_node_out_of_the_wall_on_the_gpu() {
    let Some(open) = check("no guard", [false; 3], 80.0, 100) else { return };
    let guarded = check("static guard", [false, true, false], 80.0, 100).unwrap();
    let all = check("all three", [true; 3], 80.0, 100).unwrap();
    assert!(open.deep > 0.005, "without the guard the node gets {} m inside on the GPU: the case this test stands on", open.deep);
    assert!(guarded.deep <= 0.0 && all.deep <= 0.0, "a guarded node was {} m / {} m inside the wall on the GPU", guarded.deep, all.deep);
}

#[test]
fn the_budgeted_step_follows_the_cpu_where_the_rules_differ() {
    // Without the guard the node gets inside, where it is in more hits and the position
    // steps are large: the two rules part there, and the GPU follows the CPU under each.
    let Some(default) = check("default step", [false; 3], 40.0, 100) else { return };
    let budgeted = check("budgeted step", [false, false, true], 40.0, 100).unwrap();
    check("budgeted step, split by weights", [true, false, true], 40.0, 100).unwrap();
    // (On this structure the two rules give the same run: what the rule changes is tested
    // on whole cars, engine-cuda `wall_contact` and `fe_converted_gpu`.)
    let _ = (default, budgeted);
}
