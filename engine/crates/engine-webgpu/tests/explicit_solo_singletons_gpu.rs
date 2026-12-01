//! Lone vehicles on the solo frame (`set_solo_singletons`) give the same results bit for
//! bit as contact groups of one on the wgpu host's unsplit contact path (the split group
//! path and self split off).
//!
//! * `solo_singletons_bit_for_bit_on_wgpu`: a real contact group (two sedans in a rear-end
//!   crash) and three sedans apart, two instances in lockstep, every node's position and
//!   velocity after every frame.
//! * The cases below, each frame from one saved state with the setting off then on
//!   (continuing from the on half), every state word and every coupling word compared, and
//!   each asserting that its case happened (the plan's groups of two or more, read from
//!   the off half and the same in the on half):
//!   - a lone car that becomes a member (it passes a parked car within the contact
//!     margin) and a member that is alone again (it has passed), beside a crash pair;
//!   - vehicle sleep on (lone parked cars fall asleep beside a crash pair);
//!   - a rigid pole (coupling proxies) in a lone car's path;
//!   - surface contact on;
//!   - 12 and 72 cars (past 8 and past 64);
//!   - a fleet where every car is alone, and one where none is.

use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};
use engine_softbody::explicit_rigid::{ProxyGeom, ProxySet, ProxyShape, RigidProxy};
use engine_softbody::explicit_sleep::VehicleSleep;
use engine_softbody::procedural::{car_truck_bare, CarParams};
use engine_webgpu::explicit_coupling::write_proxies;
use engine_webgpu::{default_device, CouplingCapacity, ExplicitBeamsGpu};
use glam::{Quat, Vec3};

fn settings() -> ExplicitBeamsSettings {
    ExplicitBeamsSettings {
        turbulence: false,
        ..Default::default()
    }
}

fn fleet() -> Vec<ExplicitBeams> {
    let text = car_truck_bare(&CarParams {
        minimass: 10.0,
        ..CarParams::sedan()
    });
    let probe = ExplicitBeams::from_truck(&text, Vec3::ZERO, Vec3::ZERO, settings()).unwrap();
    let low = probe.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    let (zmin, zmax) = probe.nodes.iter().fold((f32::MAX, f32::MIN), |(a, b), n| {
        (a.min(n.pos.z), b.max(n.pos.z))
    });
    let at = |x: f32, z: f32, v: Vec3| {
        let mut s =
            ExplicitBeams::from_truck(&text, Vec3::new(x, 0.01 - low, z), v, settings()).unwrap();
        s.roll_tyres(v);
        s
    };
    let v = Vec3::new(0.0, 0.0, 10.0);
    vec![
        at(0.0, zmax - zmin + 0.3, Vec3::ZERO),
        at(0.0, 0.0, v),
        at(8.0, 0.0, Vec3::ZERO),
        at(16.0, 0.0, v),
        at(24.0, 0.0, Vec3::ZERO),
    ]
}

#[test]
fn solo_singletons_bit_for_bit_on_wgpu() {
    let f = fleet();
    let Ok((_, device, queue)) = default_device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let mut off = ExplicitBeamsGpu::new(&device, &queue, &f);
    let mut on = ExplicitBeamsGpu::new(&device, &queue, &f);
    off.set_solo_singletons(false);
    on.set_solo_singletons(true);
    let bits = |a: Vec3| a.to_array().map(f32::to_bits);
    for frame in 0..90 {
        off.frame(34);
        on.frame(34);
        off.wait();
        on.wait();
        let (pa, va) = (off.positions(), off.velocities());
        let (pb, vb) = (on.positions(), on.velocities());
        for v in 0..f.len() {
            let bad = (0..pa[v].len())
                .filter(|&i| bits(pa[v][i]) != bits(pb[v][i]) || bits(va[v][i]) != bits(vb[v][i]))
                .count();
            assert_eq!(bad, 0, "frame {frame}, vehicle {v}: {bad} nodes differ");
        }
    }
    let z = |p: &[Vec3]| p.iter().map(|x| x.z).sum::<f32>() / p.len() as f32;
    let p = on.positions();
    let pushed = z(&p[0]) - z(&f[0].nodes.iter().map(|n| n.pos).collect::<Vec<_>>());
    let still = z(&p[2]) - z(&f[2].nodes.iter().map(|n| n.pos).collect::<Vec<_>>());
    assert!(pushed > 0.05, "the front car moved {pushed} m: no crash");
    assert!(still.abs() < 0.02, "the lone parked car moved {still} m");
}

// ---- The cases, each frame from one state both ways. ----

const CAP: CouplingCapacity = CouplingCapacity {
    bodies: 4,
    shapes: 8,
    planes: 128,
};

/// The procedural sedan (as [`fleet`]'s), its centre line at `x`, its rear at `z`, moving
/// at `speed` along +z with its tyres rolling; `surface`: with surface contact.
fn car(x: f32, z: f32, speed: f32, surface: bool) -> ExplicitBeams {
    let text = car_truck_bare(&CarParams {
        minimass: 10.0,
        ..CarParams::sedan()
    });
    let probe = ExplicitBeams::from_truck(&text, Vec3::ZERO, Vec3::ZERO, settings()).unwrap();
    let low = probe.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    let (lo, hi) = probe
        .nodes
        .iter()
        .fold((Vec3::MAX, Vec3::MIN), |(a, b), n| {
            (a.min(n.pos), b.max(n.pos))
        });
    let v = Vec3::new(0.0, 0.0, speed);
    let at = Vec3::new(x - 0.5 * (lo.x + hi.x), 0.01 - low, z - lo.z);
    let mut s = ExplicitBeams::from_truck(&text, at, v, settings()).unwrap();
    s.roll_tyres(v);
    s.surface_contact = surface;
    s
}

/// The sedan's length and width (m).
fn size() -> (f32, f32) {
    let c = car(0.0, 0.0, 0.0, false);
    let (lo, hi) = c.nodes.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), n| {
        (a.min(n.pos), b.max(n.pos))
    });
    (hi.z - lo.z, hi.x - lo.x)
}

/// A rear-end pair at `x`: a parked car with its rear at `z` + the car's length + 0.3 m,
/// and a car at 10 m/s behind it (they meet in the first frames).
fn crash_pair(x: f32, z: f32, surface: bool) -> [ExplicitBeams; 2] {
    let (len, _) = size();
    [
        car(x, z + len + 0.3, 0.0, surface),
        car(x, z, 10.0, surface),
    ]
}

/// A static 20 cm box pole at `at` (a rigid body's proxy).
fn pole(at: Vec3) -> ProxySet {
    let mut set = ProxySet {
        bodies: vec![RigidProxy {
            body: 7,
            pos: at,
            rot: Quat::IDENTITY,
            vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            inv_mass: 0.0,
            inv_inertia: Vec3::ZERO,
            share: 1.0,
            count: 0,
        }],
        shapes: vec![ProxyShape::new(
            0,
            Vec3::ZERO,
            Quat::IDENTITY,
            ProxyGeom::Box {
                half: Vec3::new(0.1, 0.9, 0.1),
            },
            3,
            None,
        )],
        frozen: false,
    };
    set.begin_window();
    set
}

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

/// Every state word but the plan's marks that differ by design between the settings, and
/// per vehicle its (VV_FLAGS.y, VV_MEMBER.x) as read:
/// * VV_FLAGS.y (record 4): how the plan stepped the vehicle, 1 in a group, 0 on the solo
///   frame (the group index beside it is masked by `state_words`): always masked;
/// * VV_MEMBER.x (record 5): a member's rank in its group, which a group's step writes for
///   its members before any is read. Masked only for a vehicle on the solo frame (its .y
///   0), which keeps the rank it left its group with where a group of one gets 0
///   (`solo_rejoin`: such a vehicle in a group again, with another rank and partner).
///
/// Every other harness keeps all the vehicle-contact records outside the verdict
/// (`vv_record_words`); this masks only these words.
fn words(gpu: &ExplicitBeamsGpu) -> (Vec<(&'static str, Vec<u32>)>, Vec<(u32, u32)>) {
    let mut w = gpu.state_words();
    // (Records of 4 words, VV_RECS = 6 a vehicle.)
    let base = gpu.vv_record_words().start;
    let mut marks = Vec::new();
    for (name, v) in &mut w {
        if *name == "misc" {
            for k in 0..gpu.vehicle_count() {
                let (flag, rank) = (base + (k * 6 + 4) * 4 + 1, base + (k * 6 + 5) * 4);
                marks.push((v[flag], v[rank]));
                if v[flag] == 0 {
                    v[rank] = 0;
                }
                v[flag] = 0;
            }
        }
    }
    w.extend(gpu.coupling_words());
    (w, marks)
}

/// What the frames of [`compare`] held: per frame the vehicles in groups of two or more.
#[derive(Default, Debug)]
struct Seen {
    members: Vec<u32>,
    /// Per frame, per vehicle (VV_FLAGS.y, VV_MEMBER.x) of the half with the setting on.
    marks: Vec<Vec<(u32, u32)>>,
}

impl Seen {
    /// Frames the setting's half stepped every vehicle on the solo frame (no pair).
    fn solo(&self) -> usize {
        self.marks
            .iter()
            .filter(|m| m.iter().all(|v| v.0 == 0))
            .count()
    }
}

/// `frames` frames of 34 steps, each from one saved state with the setting off then on
/// (continuing from the on half): every state and coupling word the same, and the plan's
/// groups of two or more the same both ways.
fn compare(label: &str, gpu: &mut ExplicitBeamsGpu, frames: u32) -> Seen {
    gpu.set_group_split(false);
    gpu.set_self_split(false);
    assert!(
        gpu.contact_active(),
        "{label}: vehicle contact is not active"
    );
    let mut seen = Seen::default();
    for f in 0..frames {
        let snap = gpu.snapshot();
        gpu.set_solo_singletons(false);
        gpu.frame(34);
        gpu.wait();
        let ((old, _), mut old_groups) = (words(gpu), gpu.contact_group_sizes());
        gpu.restore(&snap);
        gpu.set_solo_singletons(true);
        gpu.frame(34);
        gpu.wait();
        let ((new, marks), mut new_groups) = (words(gpu), gpu.contact_group_sizes());
        seen.marks.push(marks);
        if let Some(d) = first_diff(&old, &new) {
            panic!("{label}: frame {f}: lone vehicles on the solo frame differ at {d}");
        }
        old_groups.sort_unstable();
        new_groups.sort_unstable();
        assert_eq!(
            old_groups, new_groups,
            "{label}: frame {f}: the groups of two or more differ"
        );
        seen.members.push(old_groups.iter().sum());
    }
    eprintln!(
        "{label}: {frames} frames bit for bit; members per frame {:?}",
        seen.members
    );
    seen
}

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    match default_device() {
        Ok((_, d, q)) => Some((d, q)),
        Err(_) => {
            eprintln!("no GPU: skipped");
            None
        }
    }
}

/// The repository's sedan (`rubble_sedan_ror.truck`: with wheels, so it coasts; the bare
/// procedural car slides to a stop within a metre) facing +z, its centre line at `x`, its
/// rear at `z`, moving at `speed` along z.
fn coaster(x: f32, z: f32, speed: f32) -> ExplicitBeams {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/explicit-beams-acceptance/vehicles/rubble_sedan_ror.truck"
    ))
    .expect("sedan");
    let mut s = ExplicitBeams::from_truck(&text, Vec3::ZERO, Vec3::ZERO, settings()).unwrap();
    let bounds = |s: &ExplicitBeams| {
        s.nodes.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), n| {
            (a.min(n.pos), b.max(n.pos))
        })
    };
    let (lo, hi) = bounds(&s);
    if hi.x - lo.x > hi.z - lo.z {
        for n in &mut s.nodes {
            n.pos = Vec3::new(-n.pos.z, n.pos.y, n.pos.x);
        }
    }
    let (lo, hi) = bounds(&s);
    let v = Vec3::new(0.0, 0.0, speed);
    let shift = Vec3::new(x - 0.5 * (lo.x + hi.x), 0.02 - lo.y, z - lo.z);
    for n in &mut s.nodes {
        n.pos += shift;
        n.vel = v;
    }
    s.roll_tyres(v);
    s
}

/// The repository sedan's length (m).
fn coaster_len() -> f32 {
    let c = coaster(0.0, 0.0, 0.0);
    let (lo, hi) = c.nodes.iter().fold((f32::MAX, f32::MIN), |(a, b), n| {
        (a.min(n.pos.z), b.max(n.pos.z))
    });
    hi - lo
}

/// Members that become alone, then lone cars that become members: a pair 0.3 m apart
/// driving apart at 5 m/s each (a group, then two lone cars once past the 1 m margin), and
/// a pair 10 m apart closing at 4 m/s each (two lone cars, then a group, then a crash).
#[test]
fn solo_join_and_leave() {
    let Some((device, queue)) = device() else {
        return;
    };
    let len = coaster_len();
    let cars = [
        coaster(0.0, 0.0, -5.0),
        coaster(0.0, len + 0.3, 5.0),
        coaster(12.0, 0.0, 4.0),
        coaster(12.0, len + 10.0, -4.0),
    ];
    let mut gpu = ExplicitBeamsGpu::new(&device, &queue, &cars);
    let seen = compare("join and leave", &mut gpu, 120);
    assert!(
        seen.solo() > 0,
        "no frame on the solo frame between the pairs"
    );
    let m = &seen.members;
    assert_eq!(m[0], 2, "the leaving pair did not start as a group: {m:?}");
    let left = m
        .iter()
        .position(|&k| k == 0)
        .expect("the leaving pair never parted");
    assert!(
        m[left..].contains(&2),
        "the closing pair never joined a group: {m:?}"
    );
    assert!(
        m.iter().all(|&k| k <= 2),
        "both pairs in groups at once: {m:?}"
    );
}

/// A member that leaves its group, runs alone (on the solo frame, its rank stale), then
/// joins another group with another partner and another rank: car 1 starts 0.3 m behind
/// parked car 0 (a group {0, 1}: rank 1), backs away at 4 m/s, then meets car 2 coming
/// at 2 m/s from 12 m behind (a group {1, 2}: rank 0); car 3 parked alone (CUDA's
/// `explicit_ab --scenario rejoin`).
#[test]
fn solo_rejoin() {
    let Some((device, queue)) = device() else {
        return;
    };
    let len = coaster_len();
    let cars = [
        coaster(0.0, len + 0.3, 0.0),
        coaster(0.0, 0.0, -4.0),
        coaster(0.0, -(len + 12.0), 2.0),
        coaster(10.0, 0.0, 0.0),
    ];
    let mut gpu = ExplicitBeamsGpu::new(&device, &queue, &cars);
    let seen = compare("rejoin", &mut gpu, 150);
    let one: Vec<(u32, u32)> = seen.marks.iter().map(|m| m[1]).collect();
    assert_eq!(
        one[0],
        (1, 1),
        "car 1 did not start in a group with car 0 at rank 1: {one:?}"
    );
    let alone = one
        .iter()
        .position(|m| m.0 == 0)
        .expect("car 1 never ran alone");
    let back = alone
        + one[alone..]
            .iter()
            .position(|m| m.0 == 1)
            .expect("car 1 never joined a group again");
    assert_eq!(
        one[back].1, 0,
        "car 1 rejoined with rank {} (expected 0, with car 2): {one:?}",
        one[back].1
    );
    let partner = seen.marks[back][2].0;
    assert_eq!(
        partner, 1,
        "car 2 was not in a group when car 1 rejoined: {one:?}"
    );
    assert_eq!(
        seen.marks[back][0].0, 0,
        "car 0 was in a group when car 1 rejoined"
    );
}

/// Vehicle sleep on: three lone parked cars and one driving, no pair: the solo frame
/// steps them and the parked ones fall asleep.
#[test]
fn solo_with_vehicle_sleep() {
    let Some((device, queue)) = device() else {
        return;
    };
    let cars = vec![
        car(0.0, 0.0, 0.0, false),
        car(10.0, 0.0, 0.0, false),
        car(20.0, 0.0, 0.0, false),
        coaster(30.0, 0.0, 6.0),
    ];
    let mut gpu =
        ExplicitBeamsGpu::with_sleep(&device, &queue, &cars, None, Some(VehicleSleep::default()));
    let (mut asleep, mut solo) = (0, 0);
    for _ in 0..8 {
        let seen = compare("vehicle sleep", &mut gpu, 25);
        solo += seen.solo();
        asleep = asleep.max(gpu.sleep_states().iter().filter(|s| s.1).count());
    }
    assert!(asleep >= 2, "the parked cars never slept ({asleep} asleep)");
    assert_eq!(
        solo, 200,
        "frames off the solo frame: {} of 200 on it",
        solo
    );
}

/// A rigid pole (a body's proxy) in a lone coasting car's path, another lone car parked.
#[test]
fn solo_with_rigid_coupling() {
    let Some((device, queue)) = device() else {
        return;
    };
    let len = coaster_len();
    let cars = vec![coaster(0.0, 0.0, 8.0), coaster(20.0, 0.0, 0.0)];
    let mut gpu = ExplicitBeamsGpu::with_coupling(&device, &queue, &cars, Some(CAP));
    write_proxies(&gpu, &queue, 0, &pole(Vec3::new(0.3, 0.9, len + 1.0))).unwrap();
    gpu.set_coupling_on(true);
    let n = cars[0].nodes.len() as f32;
    let v0 = gpu.velocities()[0].iter().map(|v| v.z).sum::<f32>() / n;
    let seen = compare("rigid pole", &mut gpu, 45);
    let v1 = gpu.velocities()[0].iter().map(|v| v.z).sum::<f32>() / n;
    // (A coasting car keeps its speed: the rejoin case's cars hold 4 m/s for seconds.)
    assert!(
        v1 < 0.5 * v0,
        "the lone car did not hit the pole ({v0} -> {v1} m/s)"
    );
    assert_eq!(seen.solo(), 45, "frames off the solo frame");
}

/// Surface contact on: three lone cars, two driving, no pair.
#[test]
fn solo_with_surface_contact() {
    let Some((device, queue)) = device() else {
        return;
    };
    let cars = vec![
        car(0.0, 0.0, 10.0, true),
        car(10.0, 0.0, 0.0, true),
        car(20.0, 0.0, 10.0, true),
    ];
    let mut gpu = ExplicitBeamsGpu::new(&device, &queue, &cars);
    let seen = compare("surface contact", &mut gpu, 45);
    assert_eq!(seen.solo(), 45, "frames off the solo frame");
}

/// `n` cars: `pairs` crash pairs, the others lone (half of them driving), 8 m apart.
fn many(label: &str, n: usize, pairs: usize, frames: u32) {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut cars = Vec::new();
    for p in 0..pairs {
        cars.extend(crash_pair(8.0 * p as f32, 0.0, false));
    }
    let lone = n - cars.len();
    for k in 0..lone {
        let speed = if k % 2 == 0 { 10.0 } else { 0.0 };
        cars.push(car(
            8.0 * (k % 12) as f32,
            20.0 + 12.0 * (k / 12) as f32,
            speed,
            false,
        ));
    }
    let mut gpu = ExplicitBeamsGpu::new(&device, &queue, &cars);
    let seen = compare(label, &mut gpu, frames);
    // With a pair in the frame every vehicle stays in a group (the lone ones as groups of
    // one, as without the setting); with none every vehicle is on the solo frame.
    if pairs == 0 {
        assert_eq!(
            seen.solo(),
            frames as usize,
            "{label}: frames off the solo frame"
        );
    } else {
        assert!(
            seen.marks.iter().flatten().all(|m| m.0 == 1),
            "{label}: a vehicle on the solo frame beside a pair"
        );
    }
    if pairs == 0 {
        assert!(
            seen.members.iter().all(|&k| k == 0),
            "{label}: a group formed: {:?}",
            seen.members
        );
    } else {
        let want = 2 * pairs as u32;
        assert!(
            seen.members.iter().any(|&k| k == want),
            "{label}: the pairs never formed their groups: {:?}",
            seen.members
        );
    }
}

#[test]
fn solo_twelve_cars() {
    many("12 cars, 2 pairs", 12, 2, 30);
}

#[test]
fn solo_seventy_two_cars() {
    many("72 cars, 4 pairs", 72, 4, 30);
}

#[test]
fn solo_every_car_alone() {
    many("8 cars, every one alone", 8, 0, 30);
}

/// Every car a member: four pairs parked bumper to bumper.
#[test]
fn solo_no_car_alone() {
    let Some((device, queue)) = device() else {
        return;
    };
    let (len, _) = size();
    let mut cars = Vec::new();
    for p in 0..4 {
        let x = 8.0 * p as f32;
        cars.push(car(x, 0.0, 0.0, false));
        cars.push(car(x, len + 0.3, 0.0, false));
    }
    let mut gpu = ExplicitBeamsGpu::new(&device, &queue, &cars);
    let seen = compare("no car alone", &mut gpu, 30);
    assert!(
        seen.members.iter().all(|&k| k == 8),
        "a car was alone: {:?}",
        seen.members
    );
}
