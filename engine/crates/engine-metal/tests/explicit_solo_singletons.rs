//! Lone vehicles on the solo frame (`set_solo_singletons`, off by default) give the same
//! results bit for bit as contact groups of one: a fleet with a real contact group (two
//! sedans in a rear-end crash) and three sedans parked apart, every node's position and
//! velocity compared after every frame, switch off against switch on.

use engine_metal::MetalExplicitBeams;
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};
use engine_softbody::procedural::{car_truck_bare, CarParams};
use glam::Vec3;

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
        // A real group: the rear car runs into the front one.
        at(0.0, zmax - zmin + 0.3, Vec3::ZERO),
        at(0.0, 0.0, v),
        // Lone cars, 8 m apart: groups of one, or solo with the switch.
        at(8.0, 0.0, Vec3::ZERO),
        at(16.0, 0.0, v),
        at(24.0, 0.0, Vec3::ZERO),
    ]
}

#[test]
fn solo_singletons_bit_for_bit() {
    let f = fleet();
    let Ok(mut off) = MetalExplicitBeams::new(&f) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    let mut on = MetalExplicitBeams::new(&f).unwrap();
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
    // The pair really met (a contact group, not five lone cars): the parked front car was
    // pushed forward; the parked lone car did not move.
    let z = |p: &[Vec3]| p.iter().map(|x| x.z).sum::<f32>() / p.len() as f32;
    let p = on.positions();
    let pushed = z(&p[0]) - z(&f[0].nodes.iter().map(|n| n.pos).collect::<Vec<_>>());
    let still = z(&p[2]) - z(&f[2].nodes.iter().map(|n| n.pos).collect::<Vec<_>>());
    assert!(pushed > 0.05, "the front car moved {pushed} m: no crash");
    assert!(still.abs() < 0.02, "the lone parked car moved {still} m");
}

// ---- The cases of engine-webgpu's tests/explicit_solo_singletons_gpu.rs on Metal (no
// vehicle sleep on this host), two instances in lockstep, each with a geometric check
// that its case happened (the plan pairs two vehicles whose frame bounds come within the
// contact margin, 1 m). ----

const CAP: engine_exec::explicit_plan::CouplingCapacity =
    engine_exec::explicit_plan::CouplingCapacity {
        bodies: 4,
        shapes: 8,
        planes: 128,
    };

/// The procedural sedan, its centre line at `x`, its rear at `z`, moving at `speed` along
/// +z with its tyres rolling; `surface`: with surface contact.
fn car(x: f32, z: f32, speed: f32, surface: bool) -> ExplicitBeams {
    let text = car_truck_bare(&CarParams {
        minimass: 10.0,
        ..CarParams::sedan()
    });
    let probe = ExplicitBeams::from_truck(&text, Vec3::ZERO, Vec3::ZERO, settings()).unwrap();
    let (lo, hi) = probe
        .nodes
        .iter()
        .fold((Vec3::MAX, Vec3::MIN), |(a, b), n| {
            (a.min(n.pos), b.max(n.pos))
        });
    let v = Vec3::new(0.0, 0.0, speed);
    let at = Vec3::new(x - 0.5 * (lo.x + hi.x), 0.01 - lo.y, z - lo.z);
    let mut s = ExplicitBeams::from_truck(&text, at, v, settings()).unwrap();
    s.roll_tyres(v);
    s.surface_contact = surface;
    s
}

fn size() -> (f32, f32) {
    let c = car(0.0, 0.0, 0.0, false);
    let (lo, hi) = c.nodes.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), n| {
        (a.min(n.pos), b.max(n.pos))
    });
    (hi.z - lo.z, hi.x - lo.x)
}

fn crash_pair(x: f32, z: f32, surface: bool) -> [ExplicitBeams; 2] {
    let (len, _) = size();
    [
        car(x, z + len + 0.3, 0.0, surface),
        car(x, z, 10.0, surface),
    ]
}

/// Two node boxes this close (m) have met: contact keeps the surfaces from crossing, so
/// touching boxes stay a contact distance apart.
const MET: f32 = 0.05;

/// The gap between two vehicles' node boxes (0 when they overlap).
fn gap(a: &[Vec3], b: &[Vec3]) -> f32 {
    let bx = |p: &[Vec3]| {
        p.iter()
            .fold((Vec3::MAX, Vec3::MIN), |(l, h), q| (l.min(*q), h.max(*q)))
    };
    let ((la, ha), (lb, hb)) = (bx(a), bx(b));
    (la - hb).max(lb - ha).max(Vec3::ZERO).length()
}

/// `frames` frames of 34 steps on two hosts in lockstep, the setting off and on, every
/// node's position and velocity the same after each; per frame the box gap of each
/// listed pair of vehicles.
fn lockstep(
    label: &str,
    off: &mut MetalExplicitBeams,
    on: &mut MetalExplicitBeams,
    frames: u32,
    pairs: &[(usize, usize)],
) -> Vec<Vec<f32>> {
    off.set_solo_singletons(false);
    on.set_solo_singletons(true);
    assert!(
        on.contact_active(),
        "{label}: vehicle contact is not active"
    );
    let bits = |a: Vec3| a.to_array().map(f32::to_bits);
    let mut gaps = vec![Vec::new(); pairs.len()];
    for frame in 0..frames {
        off.frame(34);
        on.frame(34);
        off.wait();
        on.wait();
        let (pa, va) = (off.positions(), off.velocities());
        let (pb, vb) = (on.positions(), on.velocities());
        for v in 0..pa.len() {
            let bad = (0..pa[v].len())
                .filter(|&i| bits(pa[v][i]) != bits(pb[v][i]) || bits(va[v][i]) != bits(vb[v][i]))
                .count();
            assert_eq!(
                bad, 0,
                "{label}: frame {frame}, vehicle {v}: {bad} nodes differ"
            );
        }
        for (k, &(a, b)) in pairs.iter().enumerate() {
            gaps[k].push(gap(&pb[a], &pb[b]));
        }
    }
    gaps
}

fn hosts(
    cars: &[ExplicitBeams],
    coupling: bool,
) -> Option<(MetalExplicitBeams, MetalExplicitBeams)> {
    let make = || {
        if coupling {
            MetalExplicitBeams::with_coupling(cars, Some(CAP))
        } else {
            MetalExplicitBeams::new(cars)
        }
    };
    match (make(), make()) {
        (Ok(a), Ok(b)) => Some((a, b)),
        _ => {
            eprintln!("no Metal device: skipped");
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

/// Members that become alone, then lone cars that become members: a pair 0.3 m apart
/// driving apart at 5 m/s each (within the 1 m margin, then past it), and a pair 10 m apart
/// closing at 4 m/s each (apart, then within the margin).
#[test]
fn solo_join_and_leave() {
    let len = {
        let c = coaster(0.0, 0.0, 0.0);
        let (lo, hi) = c.nodes.iter().fold((f32::MAX, f32::MIN), |(a, b), n| {
            (a.min(n.pos.z), b.max(n.pos.z))
        });
        hi - lo
    };
    let cars = vec![
        coaster(0.0, 0.0, -5.0),
        coaster(0.0, len + 0.3, 5.0),
        coaster(12.0, 0.0, 4.0),
        coaster(12.0, len + 10.0, -4.0),
    ];
    let Some((mut off, mut on)) = hosts(&cars, false) else {
        return;
    };
    let g = lockstep("join and leave", &mut off, &mut on, 120, &[(0, 1), (2, 3)]);
    assert!(g[0][0] < 1.0, "the leaving pair started apart: {:?}", g[0]);
    assert!(
        g[0].iter().any(|&d| d > 1.5),
        "the leaving pair never parted: {:?}",
        g[0]
    );
    assert!(
        g[1][0] > 1.5,
        "the closing pair started within the margin: {:?}",
        g[1]
    );
    assert!(
        g[1].iter().any(|&d| d < 1.0),
        "the closing pair never came within the margin: {:?}",
        g[1]
    );
}

/// A rigid pole (a body's proxy) in a lone coasting car's path, another lone car parked:
/// no pair, so the solo frame steps both (a coasting car keeps its speed).
#[test]
fn solo_with_rigid_coupling() {
    use engine_softbody::explicit_rigid::{ProxyGeom, ProxySet, ProxyShape, RigidProxy};
    let c = coaster(0.0, 0.0, 8.0);
    let len = {
        let (lo, hi) = c.nodes.iter().fold((f32::MAX, f32::MIN), |(a, b), n| {
            (a.min(n.pos.z), b.max(n.pos.z))
        });
        hi - lo
    };
    let cars = vec![c, coaster(20.0, 0.0, 0.0)];
    let Some((mut off, mut on)) = hosts(&cars, true) else {
        return;
    };
    let mut set = ProxySet {
        bodies: vec![RigidProxy {
            body: 7,
            pos: Vec3::new(0.3, 0.9, len + 1.0),
            rot: glam::Quat::IDENTITY,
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
            glam::Quat::IDENTITY,
            ProxyGeom::Box {
                half: Vec3::new(0.1, 0.9, 0.1),
            },
            3,
            None,
        )],
        frozen: false,
    };
    set.begin_window();
    for g in [&mut off, &mut on] {
        g.write_proxies(0, &set).unwrap();
        g.set_coupling_on(true);
    }
    let g = lockstep("rigid pole", &mut off, &mut on, 45, &[(0, 1)]);
    let vz = on.velocities()[0].iter().map(|v| v.z).sum::<f32>() / cars[0].nodes.len() as f32;
    assert!(vz < 4.0, "the lone car did not hit the pole ({vz} m/s)");
    assert!(
        g[0].iter().all(|&d| d > 1.5),
        "the two lone cars came within the margin"
    );
}

#[test]
fn solo_with_surface_contact() {
    // Three lone cars, no pair (the solo frame steps them).
    let cars = vec![
        car(0.0, 0.0, 10.0, true),
        car(10.0, 0.0, 0.0, true),
        car(20.0, 0.0, 10.0, true),
    ];
    let Some((mut off, mut on)) = hosts(&cars, false) else {
        return;
    };
    let g = lockstep("surface contact", &mut off, &mut on, 45, &[(0, 1), (1, 2)]);
    assert!(
        g.iter().flatten().all(|&d| d > 1.5),
        "lone cars came within the margin"
    );
}

fn many(label: &str, n: usize, pairs: usize, frames: u32) {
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
    let Some((mut off, mut on)) = hosts(&cars, false) else {
        return;
    };
    let watch: Vec<(usize, usize)> = (0..pairs).map(|p| (2 * p, 2 * p + 1)).collect();
    let g = lockstep(label, &mut off, &mut on, frames, &watch);
    for (p, gaps) in g.iter().enumerate() {
        assert!(gaps.iter().any(|&d| d < MET), "{label}: pair {p} never met");
    }
    // The lone cars stay farther apart than the margin from every other car.
    let p = on.positions();
    for a in 2 * pairs..n {
        for b in 0..n {
            if a != b {
                assert!(
                    gap(&p[a], &p[b]) > 1.0,
                    "{label}: lone cars {a} and {b} came within the margin"
                );
            }
        }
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

/// Every car a member: four pairs parked bumper to bumper (0.3 m apart, within the margin).
#[test]
fn solo_no_car_alone() {
    let (len, _) = size();
    let mut cars = Vec::new();
    for p in 0..4 {
        let x = 8.0 * p as f32;
        cars.push(car(x, 0.0, 0.0, false));
        cars.push(car(x, len + 0.3, 0.0, false));
    }
    let Some((mut off, mut on)) = hosts(&cars, false) else {
        return;
    };
    let watch: Vec<(usize, usize)> = (0..4).map(|p| (2 * p, 2 * p + 1)).collect();
    let g = lockstep("no car alone", &mut off, &mut on, 30, &watch);
    assert!(
        g.iter().all(|gaps| gaps.iter().all(|&d| d < 1.0)),
        "a car was alone: {g:?}"
    );
}
