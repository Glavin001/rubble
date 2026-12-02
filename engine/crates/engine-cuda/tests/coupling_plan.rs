//! `cpl_plan` on CUDA, the same state planned three ways (`CudaWorld::debug_plan`): the
//! lanes over the scan of every collider, the lanes over `cpl_query`'s candidates (the
//! plan's mode 1; written shuffled and twice over, as the resting entry and the moving
//! list can both hold a collider) and lane 0's serial walk (the plan's original form).
//! Every record must agree word for word, and no status bit may be set, in three scenes (a body a
//! box; convex bodies of three hulls each; box colliders added to earlier bodies, so the
//! bodies are out of collider order) and at shape counts on both sides of the plan's
//! walk-or-sort thresholds (16 candidates, 128 shapes).
//!
//! GPU tests run when `ENGINE_CUDA_DEVICE=1` (an NVIDIA host with nvcc at build time).

use engine_cuda::{CouplingDef, CudaSim, CudaWorld};
use engine_exec::explicit_plan::CouplingCapacity;
use engine_schema::convex::{ConvexHull, HullArena};
use engine_schema::{AvbdParams, BodyState, Collider, ShapeType, WorldCapacity};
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

/// K colliders inside the sedan's box, as `examples/plan_cost.rs` builds them.
fn world(car: &ExplicitBeams, scene: &str, k: u32) -> CudaWorld {
    let cap = WorldCapacity {
        max_bodies: 4096,
        max_colliders: 4096,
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
    if scene == "boxes" {
        let bodies: Vec<BodyState> = (0..k).map(|i| fixed(lattice(lo, hi, i, k))).collect();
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
    let def = CouplingDef {
        capacity: CouplingCapacity {
            bodies: 1024,
            shapes: 1024,
            planes: 16384,
        },
        ..CouplingDef::default()
    };
    CudaWorld::new(sim, std::slice::from_ref(car), &def).expect("CudaWorld")
}

#[test]
fn cuda_plan_lanes_query_and_serial_agree() {
    if !gpu() {
        return;
    }
    let car = sedan();
    for scene in ["boxes", "compound", "mixed"] {
        for k in [12u32, 40, 200, 600] {
            let mut w = world(&car, scene, k);
            let (_, scan, scan_work) = w.debug_plan(34, None, false, 1).unwrap();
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
            let (_, q, qw) = w.debug_plan(34, Some(&[order]), false, 1).unwrap();
            let (_, q2, q2w) = w.debug_plan(34, Some(&[twice]), false, 1).unwrap();
            let (_, ser, ser_work) = w.debug_plan(34, None, true, 1).unwrap();
            assert_eq!(scan_work[1], 0, "{scene} K {k}: status");
            for (name, rec, work) in [
                ("query", &q, &qw),
                ("query twice over", &q2, &q2w),
                ("serial walk", &ser, &ser_work),
            ] {
                let diff = (0..scan.len()).filter(|&i| scan[i] != rec[i]).count();
                assert_eq!(diff, 0, "{scene} K {k}: {name}: {diff} record words differ");
                assert_eq!(work[1], 0, "{scene} K {k}: {name}: status");
            }
        }
    }
}
