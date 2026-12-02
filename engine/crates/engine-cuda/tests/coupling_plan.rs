//! `cpl_plan` on CUDA, the same state planned three ways (`CudaWorld::debug_plan`): the
//! lanes over the scan of every collider, the lanes over `cpl_query`'s candidates (the
//! plan's mode 1; written shuffled and twice over, as the resting entry and the moving
//! list can both hold a collider) and lane 0's serial walk (the plan's original form).
//! Every record must agree word for word, and no status bit may be set, in three scenes (a body a
//! box; convex bodies of three hulls each; box colliders added to earlier bodies, so the
//! bodies are out of collider order) and at shape counts on both sides of the plan's
//! walk-or-sort thresholds (16 candidates, 128 shapes). And `cpl_emit` against its
//! reference walk on the same plans (`cuda_emit_is_its_reference_walk`). And `cpl_scan`
//! (a thread a collider lists the candidates, the plan's mode 2, what `CudaWorld` runs past 4096 colliders)
//! against the plan's own scan, also among thousands of far colliders, a third of them
//! awake and moving, near two vehicles (`cuda_wide_scan_is_the_plans_scan`).
//!
//! GPU tests run when `ENGINE_CUDA_DEVICE=1` (an NVIDIA host with nvcc at build time).

use engine_cuda::{CouplingDef, CudaSim, CudaWorld};
use engine_exec::explicit_plan::CouplingCapacity;
use engine_schema::convex::{ConvexHull, HullArena};
use engine_schema::{AvbdParams, BodyFlags, BodyState, Collider, ShapeType, WorldCapacity};
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, GRAVITY};
use engine_softbody::procedural::{car_truck_bare, CarParams};
use glam::{Quat, Vec3};

fn gpu() -> bool {
    if std::env::var("ENGINE_CUDA_DEVICE").as_deref() != Ok("1") {
        eprintln!("skipped: set ENGINE_CUDA_DEVICE=1 on an NVIDIA host (built with nvcc)");
        return false;
    }
    assert!(
        CudaWorld::has_ptx(),
        "ENGINE_CUDA_DEVICE=1 but no device code for the World"
    );
    assert!(
        CudaWorld::available(),
        "ENGINE_CUDA_DEVICE=1 but no NVIDIA driver/device"
    );
    true
}

fn sedan() -> ExplicitBeams {
    let text = car_truck_bare(&CarParams {
        minimass: 10.0,
        ..CarParams::sedan()
    });
    let settings = ExplicitBeamsSettings {
        turbulence: false,
        drag: false,
        ..Default::default()
    };
    let mut car = ExplicitBeams::from_truck(&text, Vec3::ZERO, Vec3::ZERO, settings).unwrap();
    car.ground = -1.0e4;
    car
}

/// Point `i` of `total` on a lattice over the box lo..hi.
fn lattice(lo: Vec3, hi: Vec3, i: u32, total: u32) -> Vec3 {
    let side = (total.max(1) as f32).cbrt().ceil().max(1.0) as u32;
    let (x, y, z) = (i % side, (i / side) % side, i / (side * side));
    let t = |c: u32| (c as f32 + 0.5) / side as f32;
    lo + (hi - lo) * Vec3::new(t(x), t(y), t(z))
}

fn fixed(pos: Vec3) -> BodyState {
    let mut s = BodyState::dynamic(pos, Quat::IDENTITY, 0.0, Vec3::ZERO);
    s.inv_mass = 0.0;
    s.inv_inertia = [0.0; 3];
    s.flags = 0;
    s
}

fn box_collider(body: u32, at: Vec3) -> Collider {
    let half = Vec3::new(0.1, 0.05, 0.2);
    Collider {
        body,
        shape: ShapeType::Box as u32,
        material: 0,
        generation: 0,
        local_pos: at.to_array(),
        density: 0.0,
        local_rot: [0.0, 0.0, 0.0, 1.0],
        params: [half.x, half.y, half.z, half.length()],
    }
}

/// K colliders inside the sedan's box, as `examples/plan_cost.rs` builds them, then `far`
/// free bricks from just past the box's +x side over `span` m: every third awake and moving
/// (up to 8 m/s along x, so the window's travel decides some), the rest asleep. `cars`
/// the vehicles (the first's box holds the K).
fn world(cars: &[ExplicitBeams], scene: &str, k: u32, far: u32, span: f32) -> CudaWorld {
    let car = &cars[0];
    let room = (4096 + far).next_power_of_two();
    let cap = WorldCapacity {
        max_bodies: room,
        max_colliders: room,
        max_contacts: 1 << 16,
        max_joints: 64,
        max_candidates: 1 << 17,
        max_colors: 32,
        max_commands: 64,
        max_hull_vertices: 1 << 17,
    };
    let (lo, hi) = car.nodes.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), n| {
        (a.min(n.pos), b.max(n.pos))
    });
    let mut sim = CudaSim::new(cap).expect("CUDA device");
    sim.set_params(AvbdParams {
        gravity_y: GRAVITY,
        ..AvbdParams::default()
    });
    let mut arena = HullArena::new();
    if scene == "boxes" || scene == "bricks" {
        let bodies: Vec<BodyState> = (0..k)
            .map(|i| {
                let at = lattice(lo, hi, i, k);
                if scene == "boxes" {
                    fixed(at)
                } else {
                    // A free 2 kg brick (the ring's: the emit sums its shapes).
                    let e = Vec3::new(0.2, 0.1, 0.4);
                    let i = Vec3::new(e.y * e.y + e.z * e.z, e.x * e.x + e.z * e.z, e.x * e.x + e.y * e.y) * (2.0 / 12.0);
                    BodyState::dynamic(at, Quat::IDENTITY, 2.0, i)
                }
            })
            .collect();
        sim.add_bodies(&bodies);
        let cols: Vec<Collider> = (0..k).map(|i| box_collider(i, Vec3::ZERO)).collect();
        sim.add_colliders(&cols);
    } else {
        let (convex, boxes) = if scene == "compound" {
            (k / 3, 0)
        } else {
            (k / 6, k - 3 * (k / 6))
        };
        let nb = if boxes > 0 { (k / 8).max(1) } else { 0 };
        let box_bodies: Vec<BodyState> = (0..nb).map(|i| fixed(lattice(lo, hi, i, nb))).collect();
        let first = sim.add_bodies(&box_bodies).start;
        let hulls: Vec<ConvexHull> = (0..3)
            .map(|j| {
                let c = ConvexHull::cuboid(Vec3::new(0.1, 0.05, 0.2));
                let shift = Vec3::new(0.25 * j as f32, 0.0, 0.0);
                let pts: Vec<Vec3> = c.vertices.iter().map(|p| *p + shift).collect();
                ConvexHull::from_points(&pts).expect("hull")
            })
            .collect();
        for i in 0..convex {
            let at = lattice(lo, hi, i, convex);
            sim.add_convex_body(&mut arena, &hulls, at, Quat::IDENTITY, 500.0)
                .expect("convex body");
        }
        let cols: Vec<Collider> = (0..boxes)
            .map(|j| {
                let at = Vec3::new(0.0, 0.01 * (j % 7) as f32, 0.0);
                box_collider(first + (j * 5) % nb.max(1), at)
            })
            .collect();
        sim.add_colliders(&cols);
    }
    if far > 0 {
        let e = Vec3::new(0.2, 0.1, 0.4);
        let inertia = Vec3::new(e.y * e.y + e.z * e.z, e.x * e.x + e.z * e.z, e.x * e.x + e.y * e.y) * (2.0 / 12.0);
        let flo = Vec3::new(hi.x + 0.3, lo.y - 1.0, lo.z - 1.0);
        let fhi = Vec3::new(hi.x + span, hi.y + 1.0, hi.z + 1.0);
        let bodies: Vec<BodyState> = (0..far)
            .map(|i| {
                let mut b = BodyState::dynamic(lattice(flo, fhi, i, far), Quat::IDENTITY, 2.0, inertia);
                if i % 3 == 0 {
                    b.linear_vel = [-((i % 9) as f32), 0.0, 0.0];
                    b.angular_vel = [0.0, (i % 4) as f32, 0.0];
                } else {
                    b.flags = (b.flags & !(BodyFlags::Awake as u32)) | BodyFlags::Sleeping as u32;
                }
                b
            })
            .collect();
        let first = sim.add_bodies(&bodies).start;
        let cols: Vec<Collider> = (0..far).map(|i| box_collider(first + i, Vec3::ZERO)).collect();
        sim.add_colliders(&cols);
    }
    let def = CouplingDef {
        capacity: CouplingCapacity {
            bodies: 1024,
            shapes: 1024,
            planes: 16384,
        },
        ..CouplingDef::default()
    };
    CudaWorld::new(sim, cars, &def).expect("CudaWorld")
}

#[test]
fn cuda_plan_lanes_query_and_serial_agree() {
    if !gpu() {
        return;
    }
    let car = sedan();
    for scene in ["boxes", "bricks", "compound", "mixed"] {
        for k in [12u32, 40, 200, 600, 1000] {
            let mut w = world(std::slice::from_ref(&car), scene, k, 0, 0.0);
            let (_, scan, scan_work) = w.debug_plan(34, None, false, false, 1).unwrap();
            let shapes = scan[1];
            assert!(shapes > 0, "{scene} K {k}: no shape in the vehicle's box");
            // The colliders the scan kept, shuffled (an LCG), once and twice over.
            let l = w.coupling_layout();
            let shape0 = (1 + l.cap.bodies * 5) as usize;
            let mut order: Vec<u32> = (0..shapes as usize)
                .map(|s| scan[4 * (shape0 + 7 * s) + 2])
                .collect();
            let mut s = 12345u64 + u64::from(k);
            for i in (1..order.len()).rev() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                order.swap(i, (s >> 33) as usize % (i + 1));
            }
            let twice: Vec<u32> = order.iter().chain(order.iter().rev()).copied().collect();
            let (_, q, qw) = w.debug_plan(34, Some(&[order]), false, false, 1).unwrap();
            let (_, q2, q2w) = w.debug_plan(34, Some(&[twice]), false, false, 1).unwrap();
            let (_, ser, ser_work) = w.debug_plan(34, None, false, true, 1).unwrap();
            let (_, wide, wide_work) = w.debug_plan(34, None, true, false, 1).unwrap();
            assert_eq!(scan_work[1], 0, "{scene} K {k}: status");
            for (name, rec, work) in [
                ("query", &q, &qw),
                ("query twice over", &q2, &q2w),
                ("serial walk", &ser, &ser_work),
                ("cpl_scan", &wide, &wide_work),
            ] {
                let diff = (0..scan.len()).filter(|&i| scan[i] != rec[i]).count();
                assert_eq!(diff, 0, "{scene} K {k}: {name}: {diff} record words differ");
                assert_eq!(work[1], 0, "{scene} K {k}: {name}: status");
            }
        }
    }
}

/// `cpl_emit` (a lane a proxy body over its shape range, each sum once) against its
/// reference walk (every shape against those before it, every sum over every shape; on
/// one lane and on every lane) on the same plan's records with test impulses
/// (`emit_test_records`: about half the shapes), also as after a split (a proxy body's
/// shapes on several bodies, interleaved; some bodies' shape ranges 0, every shape). The
/// records, sorted by key, agree word for word, and no status bit is set.
#[test]
fn cuda_emit_is_its_reference_walk() {
    if !gpu() {
        return;
    }
    use engine_exec::explicit_plan::coupling::world::{EMIT_TEST_MOVED, EMIT_TEST_NO_RANGES};
    let car = sedan();
    let mut moved_pairs = 0;
    for scene in ["boxes", "bricks", "compound", "mixed"] {
        for k in [12u32, 40, 200, 600] {
            let mut w = world(std::slice::from_ref(&car), scene, k, 0, 0.0);
            let (_, scan, _) = w.debug_plan(34, None, false, false, 1).unwrap();
            assert!(scan[1] > 0, "{scene} K {k}: no shape in the vehicle's box");
            for how in [0, EMIT_TEST_MOVED, EMIT_TEST_MOVED | EMIT_TEST_NO_RANGES] {
                let t = Some((0xE417 + u64::from(k), how));
                let (_, one, s1) = w.debug_emit_records(34, 1, t, 1).unwrap();
                let (_, lanes, s2) = w.debug_emit_records(34, 2, t, 1).unwrap();
                let (_, new, s0) = w.debug_emit_records(34, 0, t, 1).unwrap();
                assert_eq!((s0, s1, s2), (0, 0, 0), "{scene} K {k} how {how}: status");
                assert_eq!(lanes, one, "{scene} K {k} how {how}: the walk on every lane");
                assert_eq!(new, one, "{scene} K {k} how {how}: the emit is not the walk");
                if scene != "boxes" {
                    assert!(!one.is_empty(), "{scene} K {k} how {how}: no record");
                }
                if how != 0 {
                    moved_pairs += one.len();
                }
            }
        }
    }
    assert!(moved_pairs > 100, "the moved runs emitted records");
}

/// `cpl_scan` (a thread a collider lists every vehicle's candidates; the plan takes them
/// as `cpl_query`'s) against the plan's own scan of every collider and its serial walk:
/// every record word for word (both vehicles' regions) and the share counts and status,
/// with K colliders in the first car's box and 6000 or 20000 free bricks beside it, a
/// third of them awake and moving toward it (over 15 % of the bodies awake: the steps
/// where the WebGPU World has no resting table), and a second car 2 m into those bricks.
/// Last, 20000 bricks packed into 30 m: the second car meets more than its shapes room,
/// and both ways fail with the same status (ST_SHAPES) and nothing else.
#[test]
fn cuda_wide_scan_is_the_plans_scan() {
    if !gpu() {
        return;
    }
    let car = sedan();
    let (lo, hi) = car.nodes.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), n| {
        (a.min(n.pos), b.max(n.pos))
    });
    let mut second = car.clone();
    for n in &mut second.nodes {
        n.pos.x += hi.x - lo.x + 2.0;
    }
    let cars = [car, second];
    let mut found = [0u32; 2];
    for scene in ["bricks", "compound", "mixed"] {
        for (k, far, span) in [(12u32, 6000u32, 30.0), (200, 6000, 30.0), (1000, 20000, 100.0), (40, 20000, 30.0)] {
            let mut w = world(&cars, scene, k, far, span);
            let (_, scan, scan_work) = w.debug_plan(34, None, false, false, 1).unwrap();
            let (_, wide, wide_work) = w.debug_plan(34, None, true, false, 1).unwrap();
            let (_, ser, ser_work) = w.debug_plan(34, None, false, true, 1).unwrap();
            let l = w.coupling_layout();
            let shapes = |rec: &[u32], v: u32| rec[4 * (l.vehicle(v) - l.misc_base) as usize + 1];
            println!(
                "{scene} K {k} far {far}: shapes {} and {}",
                shapes(&scan, 0),
                shapes(&scan, 1)
            );
            assert!(shapes(&scan, 0) >= k.min(12), "{scene} K {k}: the first car's shapes");
            if span < 100.0 && far > 6000 {
                // Past the room: the records are the first that fit, in any order (the
                // step fails); the status is the same.
                assert_eq!(scan_work[1], 1, "{scene} K {k} far {far}: the scan's status");
                assert_eq!(wide_work[1], scan_work[1], "{scene} K {k} far {far}: cpl_scan's status");
                continue;
            }
            found[0] += shapes(&scan, 0);
            found[1] += shapes(&scan, 1);
            assert_eq!(scan_work[1], 0, "{scene} K {k} far {far}: status");
            for (name, rec, work) in [("cpl_scan", &wide, &wide_work), ("serial walk", &ser, &ser_work)] {
                let diff = (0..scan.len()).filter(|&i| scan[i] != rec[i]).count();
                assert_eq!(diff, 0, "{scene} K {k} far {far}: {name}: {diff} record words differ");
                assert_eq!(*work, scan_work, "{scene} K {k} far {far}: {name}: share counts or status");
            }
        }
    }
    assert!(found[1] > 0, "the second car met the far bricks");
}
