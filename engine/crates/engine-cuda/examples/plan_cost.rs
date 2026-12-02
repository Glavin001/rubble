//! What the coupling's plan (`cpl_plan`, `vehicle_coupling_query.slang`) costs on CUDA
//! against the number of shapes in a vehicle's swept box (perf burn-down D1), and what it
//! writes, as a hash to compare two builds on the same states.
//!
//! A procedural sedan with K colliders inside its box, so every one is a proxy. Scenes:
//!
//! * `boxes`: K static boxes (bricks, the ring's shape), a body each;
//! * `bricks`: the same free (2 kg each, as the ring's bricks: the emit sums them);
//! * `compound`: K/3 dynamic convex bodies of three box hulls each (hull planes; a body's
//!   shapes adjacent in collider order);
//! * `mixed`: compound bodies for half the colliders, then box colliders on K/8 bodies
//!   added before them, each body's boxes scattered (bodies out of collider order).
//!
//! For each scene and K: `cpl_plan` alone, timed by events around its launch
//! (`CudaWorld::debug_plan`), median and best of `--reps` launches:
//!
//! * `scan`: mode 0, the plan's own scan of every collider in its group;
//! * `cpl_scan+plan`: mode 2, `cpl_scan` (a thread a collider) lists the candidates, then
//!   the plan takes them (what `CudaWorld` runs past 4096 colliders), the two launches
//!   timed together;
//! * `query`: mode 1 (what the wgpu World runs with its resting table), the K candidates
//!   as `cpl_query` leaves them (in a shuffled order);
//! * `query x2`: the same with every candidate listed twice (a collider in both the
//!   resting table and the moving or moved list);
//! * `serial`: the scan with the plan's lane-0 walk (`serialPlan`, the reference);
//! * `emit old` / `emit new`: `cpl_emit` over the scan's records given test impulses on
//!   about half the shapes (`emit_test_records`), as its reference walk on every lane
//!   (every shape against those before it, every sum over every shape: the emit before
//!   it took each proxy body's shape range) and as the emit (a lane a proxy body);
//!   `moved old` / `moved new`: the same as after a split (a proxy body's shapes on
//!   several bodies, interleaved); `no range`: also every fourth body's shape range 0
//!   (as a host writes it, every shape: the GPU plan never does); `recs` the records of each.
//!
//! Every run's records are compared with the scan's, word for word (the plan's output
//! does not depend on the candidates' order or copies), and `hash` is the records' and
//! share counts' FNV hash: two builds print the same hashes when they plan the same. The
//! emit's records, both ways and on one lane, are compared word for word (sorted by key)
//! and `emit hash` is their FNV hash (both runs').
//!
//! `--k 0,8,...` the K values; `--reps N` (default 50); `--scenes
//! boxes,bricks,compound,mixed`; `--far N,...` (default 0): also N free bricks far from the
//! vehicle (asleep, on a lattice 50 m away, none in its box: the ring's other bricks), so
//! the scan's cost a collider shows against the query's, on the same records.

use engine_cuda::{CouplingDef, CudaSim, CudaWorld};
use engine_exec::explicit_plan::coupling::world as cw;
use engine_exec::explicit_plan::CouplingCapacity;
use engine_schema::convex::{ConvexHull, HullArena};
use engine_schema::{AvbdParams, BodyFlags, BodyState, Collider, ShapeType, WorldCapacity};
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, GRAVITY};
use engine_softbody::procedural::{car_truck_bare, CarParams};
use glam::{Quat, Vec3};

fn arg(name: &str) -> Option<String> {
    let a: Vec<String> = std::env::args().collect();
    a.iter()
        .position(|x| x == name)
        .and_then(|i| a.get(i + 1).cloned())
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

/// A free 2 kg brick of half extents `half` (the ring's bricks: dynamic, so the emit
/// sums their shapes).
fn brick(pos: Vec3, half: Vec3) -> BodyState {
    let m = 2.0;
    let e = half * 2.0;
    let inertia = Vec3::new(e.y * e.y + e.z * e.z, e.x * e.x + e.z * e.z, e.x * e.x + e.y * e.y) * (m / 12.0);
    BodyState::dynamic(pos, Quat::IDENTITY, m, inertia)
}

fn box_collider(body: u32, half: Vec3, at: Vec3) -> Collider {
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

/// Three box hulls side by side.
fn three_hulls() -> Vec<ConvexHull> {
    (0..3)
        .map(|k| {
            let c = ConvexHull::cuboid(Vec3::new(0.1, 0.05, 0.2));
            let shift = Vec3::new(0.25 * k as f32, 0.0, 0.0);
            let pts: Vec<Vec3> = c.vertices.iter().map(|p| *p + shift).collect();
            ConvexHull::from_points(&pts).expect("hull")
        })
        .collect()
}

fn world(car: &ExplicitBeams, scene: &str, k: u32, far: u32) -> anyhow::Result<CudaWorld> {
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
    let half = Vec3::new(0.1, 0.05, 0.2);
    let mut arena = HullArena::new();
    match scene {
        "boxes" | "bricks" => {
            let bodies: Vec<BodyState> = (0..k)
                .map(|i| {
                    let at = lattice(lo, hi, i, k);
                    if scene == "boxes" {
                        fixed(at)
                    } else {
                        brick(at, half)
                    }
                })
                .collect();
            sim.add_bodies(&bodies);
            let cols: Vec<Collider> = (0..k).map(|i| box_collider(i, half, Vec3::ZERO)).collect();
            sim.add_colliders(&cols);
        }
        "compound" | "mixed" => {
            let (convex, boxes) = if scene == "compound" {
                (k / 3, 0)
            } else {
                (k / 6, k - 3 * (k / 6))
            };
            let nb = if boxes > 0 { (k / 8).max(1) } else { 0 };
            // The box bodies first (their colliders come last).
            let box_bodies: Vec<BodyState> =
                (0..nb).map(|i| fixed(lattice(lo, hi, i, nb))).collect();
            let first = sim.add_bodies(&box_bodies).start;
            let hulls = three_hulls();
            for i in 0..convex {
                sim.add_convex_body(
                    &mut arena,
                    &hulls,
                    lattice(lo, hi, i, convex),
                    Quat::IDENTITY,
                    500.0,
                )?;
            }
            let cols: Vec<Collider> = (0..boxes)
                .map(|j| {
                    box_collider(
                        first + (j * 5) % nb.max(1),
                        half,
                        Vec3::new(0.0, 0.01 * (j % 7) as f32, 0.0),
                    )
                })
                .collect();
            sim.add_colliders(&cols);
        }
        _ => anyhow::bail!("scene {scene}: boxes, bricks, compound or mixed"),
    }
    if far > 0 {
        // Asleep free bricks on a lattice 50..150 m from the vehicle's box.
        let flo = Vec3::new(hi.x + 50.0, lo.y, lo.z);
        let fhi = flo + Vec3::splat(100.0);
        let bodies: Vec<BodyState> = (0..far)
            .map(|i| {
                let mut b = brick(lattice(flo, fhi, i, far), half);
                b.flags = (b.flags & !(BodyFlags::Awake as u32)) | BodyFlags::Sleeping as u32;
                b
            })
            .collect();
        let first = sim.add_bodies(&bodies).start;
        let cols: Vec<Collider> = (0..far)
            .map(|i| box_collider(first + i, half, Vec3::ZERO))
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
    CudaWorld::new(sim, std::slice::from_ref(car), &def)
}

fn stats(t: &[f64]) -> (f64, f64) {
    let mut s = t.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (s[s.len() / 2] * 1e3, s[0] * 1e3)
}

fn fnv(words: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in words {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

/// The emit over the scan's records with test impulses (`emit_test_records`, three ways):
/// its reference walk on every lane (old) and the emit (new), timed, and the walk on one
/// lane; every record word for word. Each run's times, its record counts and their hash.
fn emits(w: &mut CudaWorld, scene: &str, k: u32, reps: u32) -> anyhow::Result<(Vec<Vec<f64>>, Vec<usize>, u64)> {
    // The emit over the lanes' records.
    let _ = w.debug_plan(34, None, false, false, 1)?;
    let mut emit = Vec::new();
    let mut emitted = Vec::new();
    let mut counts = Vec::new();
    for how in [0, cw::EMIT_TEST_MOVED, cw::EMIT_TEST_MOVED | cw::EMIT_TEST_NO_RANGES] {
        let t = Some((0x5EED + u64::from(k), how));
        let (told, old, s_old) = w.debug_emit_records(34, 2, t, reps)?;
        let (tnew, new, s_new) = w.debug_emit_records(34, 0, t, reps)?;
        let (_, one_lane, s_one) = w.debug_emit_records(34, 1, t, 1)?;
        anyhow::ensure!(
            s_old == 0 && s_new == 0 && s_one == 0,
            "{scene} K {k} how {how}: emit status {s_old:#x} {s_new:#x} {s_one:#x}"
        );
        anyhow::ensure!(
            old == one_lane,
            "{scene} K {k} how {how}: the walk's records on every lane are not one lane's"
        );
        if new != one_lane {
            let diff = new.len().max(one_lane.len());
            for i in 0..diff {
                if new.get(i) != one_lane.get(i) {
                    println!("  emit record {i}: walk {:x?} emit {:x?}", one_lane.get(i), new.get(i));
                    break;
                }
            }
            anyhow::bail!(
                "{scene} K {k} how {how}: the emit's records ({}) are not the walk's ({})",
                new.len(),
                one_lane.len()
            );
        }
        emit.push(told);
        emit.push(tnew);
        counts.push(new.len());
        emitted.extend(new.iter().flatten().copied());
    }
    Ok((emit, counts, fnv(&emitted)))
}

fn main() -> anyhow::Result<()> {
    anyhow::ensure!(CudaWorld::available(), "no CUDA device or no device code");
    let ks: Vec<u32> = arg("--k")
        .unwrap_or_else(|| "0,8,32,58,128,256,512,1000".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let reps: u32 = arg("--reps").and_then(|v| v.parse().ok()).unwrap_or(50);
    let scenes = arg("--scenes").unwrap_or_else(|| "boxes,bricks,compound,mixed".into());
    let fars: Vec<u32> = arg("--far")
        .unwrap_or_else(|| "0".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let car = sedan();
    println!("cpl_plan alone, GPU us a launch (median / best of {reps}), one vehicle");
    for (scene, far) in scenes
        .split(',')
        .flat_map(|s| fars.iter().map(move |&f| (s, f)))
    {
        println!("scene {scene}, {far} far colliders");
        println!(
            "{:>6} {:>7} {:>7} {:>7} | {:>15} | {:>15} | {:>15} | {:>15} | {:>17} | {:>15} | {:>15} | {:>15} | {:>15} | {:>15} | {:>15} | {:>17} | hash             | emit hash",
            "K", "shapes", "bodies", "planes", "scan", "cpl_scan+plan", "query", "query x2", "serial", "emit old", "emit new", "moved old", "moved new", "no range old", "no range new", "recs"
        );
        for &k in &ks {
            let mut w = world(&car, scene, k, far)?;
            let colliders = w.sim().collider_count();
            let (ts, scan, scan_work) = w.debug_plan(34, None, false, false, reps)?;
            // Vehicle 0's header record (bodies, shapes, planes, 0) opens the region.
            let (bodies, shapes, planes) = (scan[0], scan[1], scan[2]);
            // The share counts after one plan (the scan's reps add theirs up).
            let (_, one, one_work) = w.debug_plan(34, None, false, false, 1)?;
            // cpl_scan's candidates (a thread a collider), then the plan: timed together.
            let (tw, wide, wide_work) = w.debug_plan(34, None, true, false, reps)?;
            let (_, wide1, wide1w) = w.debug_plan(34, None, true, false, 1)?;
            anyhow::ensure!(
                wide1 == one && wide1w == one_work && wide_work[1] == 0,
                "{scene} K {k}: cpl_scan's plan is not the scan's"
            );
            anyhow::ensure!(
                one == scan,
                "{scene} K {k}: one plan's records are not the reps'"
            );
            let hash = fnv(&[one.as_slice(), &one_work].concat());
            // The colliders the scan kept (cpl_query lists only colliders that pass the
            // same exact test), in a fixed shuffle (an LCG), as cpl_query lists them.
            let l = w.coupling_layout();
            let shape0 = (1 + l.cap.bodies * 5) as usize;
            let mut order: Vec<u32> = (0..shapes as usize)
                .map(|s| scan[4 * (shape0 + 7 * s) + 2])
                .collect();
            anyhow::ensure!(
                order.iter().all(|&c| c < colliders),
                "{scene} K {k}: a shape's collider"
            );
            let mut s = 12345u64;
            for i in (1..order.len()).rev() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                order.swap(i, (s >> 33) as usize % (i + 1));
            }
            let twice: Vec<u32> = order.iter().chain(order.iter().rev()).copied().collect();
            let (tq, q, qw) = w.debug_plan(34, Some(&[order.clone()]), false, false, reps)?;
            let (tq2, q2, _) = w.debug_plan(34, Some(&[twice]), false, false, reps)?;
            let (_, q1, q1w) = w.debug_plan(34, Some(&[order]), false, false, 1)?;
            let (tser, ser, ser_work) = w.debug_plan(34, None, false, true, reps)?;
            let (_, ser1, ser1w) = w.debug_plan(34, None, false, true, 1)?;
            let (emit, counts, emit_hash) = emits(&mut w, scene, k, reps)?;
            for (name, other) in [("query", &q), ("query x2", &q2), ("serial", &ser), ("cpl_scan", &wide)] {
                let diff: Vec<usize> = (0..scan.len()).filter(|&i| scan[i] != other[i]).collect();
                if !diff.is_empty() {
                    let l = w.coupling_layout();
                    let rec0 = (l.cap.bodies * 5 + 1) as usize;
                    let shape0 = rec0 + (l.cap.shapes * 7) as usize;
                    let what = |i: usize| {
                        let r = i / 4;
                        if r == 0 {
                            "header".to_string()
                        } else if r < rec0 {
                            format!("body {} rec {}", (r - 1) / 5, (r - 1) % 5)
                        } else if r < shape0 {
                            format!("shape {} rec {}", (r - rec0) / 7, (r - rec0) % 7)
                        } else {
                            format!("plane {}", r - shape0)
                        }
                    };
                    for &i in diff.iter().take(8) {
                        println!(
                            "  {name}: word {i} ({} w{}): scan {:#x} {name} {:#x}",
                            what(i),
                            i % 4,
                            scan[i],
                            other[i]
                        );
                    }
                    println!(
                        "  {name}: {} words differ; status scan {:#x} query {:#x}",
                        diff.len(),
                        scan_work[1],
                        qw[1]
                    );
                }
            }
            anyhow::ensure!(
                q == scan && q2 == scan && wide == scan,
                "{scene} K {k}: the query's records are not the scan's"
            );
            anyhow::ensure!(
                ser == scan,
                "{scene} K {k}: the serial walk's records are not the lanes'"
            );
            anyhow::ensure!(
                q1 == one && q1w == one_work,
                "{scene} K {k}: the query's share counts are not the scan's"
            );
            anyhow::ensure!(
                ser1 == one && ser1w == one_work,
                "{scene} K {k}: the serial walk's share counts are not the lanes'"
            );
            anyhow::ensure!(
                scan_work[1] == 0 && ser_work[1] == 0 && qw[1] == 0,
                "{scene} K {k}: status {:#x}",
                scan_work[1]
            );
            let f = |t: &[f64]| {
                let (m, b) = stats(t);
                format!("{m:>7.1} / {b:>6.1}")
            };
            println!(
                "{k:>6} {shapes:>7} {bodies:>7} {planes:>7} | {} | {} | {} | {} | {:>17} | {} | {} | {} | {} | {} | {} | {:>5} {:>5} {:>5} | {hash:016x} | {emit_hash:016x}",
                f(&ts),
                f(&tw),
                f(&tq),
                f(&tq2),
                f(&tser),
                f(&emit[0]),
                f(&emit[1]),
                f(&emit[2]),
                f(&emit[3]),
                f(&emit[4]),
                f(&emit[5]),
                counts[0],
                counts[1],
                counts[2]
            );
        }
    }
    Ok(())
}
