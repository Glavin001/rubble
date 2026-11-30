//! The host's events on the GPU fracture world (stress-layout `host_events`), checked on
//! physical invariants of a table: a 4 x 4 slab of 0.25 m concrete cells on four columns of
//! three cells, each column's foot a support, 0.5 m above nothing (no ground).
//!
//! - Remove every column's top cell: the slab is free and falls at g; the removed mass left
//!   (the call's account, the GPU's count of parked bodies, the slab body's mass).
//! - Turn every foot's support off: the whole table falls at g.
//! - A per-chunk load on a free slab equal to its weight: it falls at 2 g.
//! - The load path: the four feet carry the table's weight (the bonds' vertical forces); after
//!   one column's top cell is removed the other three carry the rest, and the removed cell's
//!   own column carries only its stub; a per-chunk load adds itself to the feet.
//!
//!   cargo test --release -p stress-rubble --test host_events_gpu
#![cfg(feature = "gpu")]

use stress_gpu::fracture::ChunkLoad;
use stress_gpu::gpu::Gpu;
use stress_ref::builders::{auto_bonds, body, chunk, grid, new_scene};
use stress_ref::capability::Profile;
use stress_ref::math::Vec3;
use stress_ref::scene::{Scene, Support};
use stress_rubble::threshold::{FractureOptions, ThresholdWorld};

const CELL: f64 = 0.25;
const SLAB: usize = 16;

/// The table: the slab's 16 chunks first, then per column (corners in slab order) its foot,
/// middle and top.
fn table() -> Scene {
    let mut s = new_scene("table", "a slab on four columns, feet supported, no ground");
    s.materials.insert("concrete".into(), stress_ref::builders::oracle_concrete(None));
    let z0 = 0.5;
    let mut chunks = grid(Vec3::new(0.0, 0.0, z0 + 3.0 * CELL), [4, 4, 1], Vec3::splat(CELL), "concrete");
    for (i, j) in [(0, 0), (3, 0), (0, 3), (3, 3)] {
        for k in 0..3 {
            let mut c = chunk(Vec3::new((i as f64 + 0.5) * CELL, (j as f64 + 0.5) * CELL, z0 + (k as f64 + 0.5) * CELL), Vec3::splat(0.5 * CELL), "concrete");
            if k == 0 {
                c.support = Support::Fixed;
            }
            chunks.push(c);
        }
    }
    let bonds = auto_bonds(&chunks, |_, _| "concrete".into());
    s.bodies.push(body("table", chunks, bonds));
    s.sim.duration = 1.0;
    s
}

fn foot(col: usize) -> u32 {
    (SLAB + 3 * col) as u32
}
fn top(col: usize) -> u32 {
    (SLAB + 3 * col + 2) as u32
}

fn world(gpu: &Gpu, profile: Profile) -> ThresholdWorld {
    let mut s = table().with_derived();
    s.sim.methods = stress_ref::scene::Methods::established();
    profile.apply_scene(&mut s);
    ThresholdWorld::with_impactors_host(gpu, &s, profile, FractureOptions::default(), false, Some(Default::default())).expect("world")
}

fn step(gpu: &Gpu, w: &mut ThresholdWorld, frames: usize) {
    for _ in 0..frames {
        w.step_frame(gpu).expect("frame");
    }
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
}

/// The mean height of `chunks` (the stress frame's z).
fn height(gpu: &Gpu, w: &ThresholdWorld, chunks: &[u32]) -> f64 {
    let c = w.chunk_centres(gpu);
    chunks.iter().map(|&k| c[k as usize].0[2]).sum::<f64>() / chunks.len() as f64
}

/// The drop of a body released at rest after `frames` steps of the engine at `g` (its
/// semi-implicit Euler: v += g dt, x += v dt each step), and the drop of free fall.
fn drops(frames: usize, dt: f64, g: f64) -> (f64, f64) {
    let n = frames as f64;
    (g * dt * dt * n * (n + 1.0) / 2.0, 0.5 * g * (n * dt).powi(2))
}

fn chunk_mass(w: &ThresholdWorld, k: u32) -> f64 {
    w.tables.chunks[k as usize][0][3] as f64
}

fn slab() -> Vec<u32> {
    (0..SLAB as u32).collect()
}

#[test]
fn removing_every_column_top_drops_the_slab_at_g_and_its_mass_leaves() {
    let gpu = Gpu::new().expect("GPU");
    let mut w = world(&gpu, Profile::Threshold);
    step(&gpu, &mut w, 3);
    let before = height(&gpu, &w, &slab());
    assert!((before - (0.5 + 3.5 * CELL)).abs() < 1e-4, "the table stands: slab at {before}");
    let tops: Vec<u32> = (0..4).map(top).collect();
    let r = w.remove_chunks(&tops).expect("removed");
    let m = chunk_mass(&w, tops[0]);
    assert_eq!(r.chunks, tops);
    assert!((r.mass - 4.0 * m).abs() <= 1e-6 * r.mass, "removed mass {} against 4 x {m}", r.mass);
    // The step after the frame that removes them is the first that sees it.
    step(&gpu, &mut w, 1);
    let start = height(&gpu, &w, &slab());
    let frames = 12;
    step(&gpu, &mut w, frames);
    let fell = start - height(&gpu, &w, &slab());
    let (euler, exact) = drops(frames, w.frame_dt, 9.81);
    println!("slab fell {fell:.5} m in {frames} frames (semi-implicit Euler at g: {euler:.5}, free fall {exact:.5})");
    assert!((fell - euler).abs() <= 0.02 * euler, "the slab falls at g: {fell} against {euler}");
    let c = w.fracture.counters(&gpu);
    assert_eq!(c.error, 0, "fracture errors {:#x}", c.error);
    assert_eq!(w.fracture.host_counts(&gpu), (4, 0, 8), "four bodies parked, eight bonds cut, no error");
    // The slab is one body of the slab's mass alone; the removed chunks' bodies static and parked.
    let bodies = w.fracture.chunk_bodies(&gpu);
    let states: Vec<engine_schema::BodyState> = gpu.read_range(w.engine.sim.body_buffer(), 0, w.tables.body_count() as usize);
    let s = &states[bodies[0] as usize];
    assert!(slab().iter().all(|&k| bodies[k as usize] == bodies[0]), "the slab holds together");
    let slab_mass: f64 = slab().iter().map(|&k| chunk_mass(&w, k)).sum();
    assert!((1.0 / s.inv_mass as f64 - slab_mass).abs() <= 1e-4 * slab_mass, "slab body mass {} against {slab_mass}", 1.0 / s.inv_mass);
    for &k in &tops {
        let b = &states[bodies[k as usize] as usize];
        assert!(b.inv_mass == 0.0 && b.position[1] < -1e4, "removed chunk {k} parked static: {:?}", b.position);
    }
}

#[test]
fn turning_the_supports_off_drops_the_table_at_g() {
    let gpu = Gpu::new().expect("GPU");
    let mut w = world(&gpu, Profile::Threshold);
    step(&gpu, &mut w, 3);
    let feet: Vec<(u32, bool)> = (0..4).map(|c| (foot(c), false)).collect();
    w.set_supports(&gpu, &feet).expect("supports");
    step(&gpu, &mut w, 1);
    let all: Vec<u32> = (0..(SLAB + 12) as u32).collect();
    let start = height(&gpu, &w, &all);
    let frames = 12;
    step(&gpu, &mut w, frames);
    let fell = start - height(&gpu, &w, &all);
    let (euler, _) = drops(frames, w.frame_dt, 9.81);
    println!("table fell {fell:.5} m in {frames} frames (at g: {euler:.5})");
    assert!((fell - euler).abs() <= 0.02 * euler, "the table falls at g: {fell} against {euler}");
    let c = w.fracture.counters(&gpu);
    assert_eq!((c.error, c.broken, c.pieces), (0, 0, 0), "nothing broke, no new body");
}

#[test]
fn a_load_of_the_slab_s_weight_drops_it_at_twice_g() {
    let gpu = Gpu::new().expect("GPU");
    let mut w = world(&gpu, Profile::Threshold);
    step(&gpu, &mut w, 3);
    let tops: Vec<u32> = (0..4).map(top).collect();
    w.remove_chunks(&tops).expect("removed");
    // Each slab chunk pushed down by its own weight.
    let loads: Vec<ChunkLoad> = slab().iter().map(|&k| ChunkLoad { chunk: k, force: [0.0, 0.0, -(9.81 * chunk_mass(&w, k)) as f32], moment: [0.0; 3] }).collect();
    w.set_chunk_loads(&gpu, &loads).expect("loads");
    step(&gpu, &mut w, 1);
    let start = height(&gpu, &w, &slab());
    // Eight frames: at 2 g the slab meets the column stubs 0.25 m below in the tenth.
    let frames = 8;
    step(&gpu, &mut w, frames);
    let fell = start - height(&gpu, &w, &slab());
    let (euler, _) = drops(frames, w.frame_dt, 2.0 * 9.81);
    println!("loaded slab fell {fell:.5} m in {frames} frames (at 2 g: {euler:.5})");
    // The load's first impulse lands in the frame before `start` (applied after its split).
    let (lead, _) = drops(frames + 1, w.frame_dt, 2.0 * 9.81);
    assert!(fell > 0.97 * euler && fell < 1.03 * lead, "the loaded slab falls at 2 g: {fell} in [{euler}, {lead}]");
    assert_eq!(w.fracture.host_counts(&gpu).1, 0);
}

/// The four feet's bonds' vertical load on the feet (N, positive down), from the load path's
/// displacements and the bonds' stiffness (the host's twin of its forces).
fn feet_loads(gpu: &Gpu, w: &ThresholdWorld) -> [f64; 4] {
    let net = w.load_path_network();
    let alive = w.fracture.bonds_intact(gpu);
    let x: Vec<[f64; 6]> = w.fracture.lp_displacements(gpu).iter().map(|d| [d[0][0] as f64, d[0][1] as f64, d[0][2] as f64, d[1][0] as f64, d[1][1] as f64, d[1][2] as f64]).collect();
    let mut out = [0.0; 4];
    for (col, o) in out.iter_mut().enumerate() {
        let f = foot(col) as usize;
        for (i, b) in net.bonds.iter().enumerate() {
            if alive[i] && (b.a == f || b.b == f) {
                *o -= net.chunk_load(i, f, &net.force(i, &x))[2];
            }
        }
    }
    out
}

#[test]
fn the_load_path_sheds_a_removed_column_s_share_to_the_others() {
    let gpu = Gpu::new().expect("GPU");
    let mut w = world(&gpu, Profile::LoadPath);
    step(&gpu, &mut w, 2);
    let g = 9.81;
    let above_feet: f64 = (0..(SLAB + 12) as u32).filter(|&k| !(0..4).any(|c| foot(c) == k)).map(|k| chunk_mass(&w, k)).sum::<f64>() * g;
    let f0 = feet_loads(&gpu, &w);
    println!("feet before: {f0:?} (weight above them {above_feet:.1} N)");
    assert!((f0.iter().sum::<f64>() - above_feet).abs() <= 0.01 * above_feet, "the feet carry the table: {f0:?}");
    let removed = top(0);
    w.remove_chunks(&[removed]).expect("removed");
    // Relaxation frame by frame: the load path's 16 sweeps a frame from the last frame's state.
    let stub = 1.0 * chunk_mass(&w, foot(0) + 1) * g;
    let expect_total = above_feet - chunk_mass(&w, removed) * g;
    let mut settled = None;
    for frame in 1..=600 {
        step(&gpu, &mut w, 1);
        let f = feet_loads(&gpu, &w);
        let total: f64 = f.iter().sum();
        if settled.is_none() && (total - expect_total).abs() <= 0.02 * expect_total && (f[0] - stub).abs() <= 0.05 * expect_total {
            settled = Some(frame);
            println!("frame {frame}: feet {f:?} (total {total:.1} N against {expect_total:.1}, column 0's stub {stub:.1})");
        }
        if frame % 60 == 0 {
            println!("frame {frame}: feet {f:?}");
        }
    }
    let f = feet_loads(&gpu, &w);
    assert!(settled.is_some(), "the load path shed the column's share within 600 frames: {f:?}");
    assert!((f[0] - stub).abs() <= 0.01 * expect_total, "column 0 carries its stub: {f:?}");
    assert!((f.iter().sum::<f64>() - expect_total).abs() <= 0.01 * expect_total, "the others carry the rest: {f:?}");
    // The diagonal column takes less than the two beside the lost one (the slab bends about
    // the line between them).
    assert!(f[1] > f[3] && f[2] > f[3], "{f:?}");
    // A load on the slab's middle adds itself to the feet.
    let p = 2000.0f32;
    let loads: Vec<ChunkLoad> = [5u32, 6, 9, 10].iter().map(|&k| ChunkLoad { chunk: k, force: [0.0, 0.0, -p / 4.0], moment: [0.0; 3] }).collect();
    w.set_chunk_loads(&gpu, &loads).expect("loads");
    step(&gpu, &mut w, 600);
    let fl = feet_loads(&gpu, &w);
    println!("feet with {p} N on the middle: {fl:?}");
    assert!((fl.iter().sum::<f64>() - (expect_total + p as f64)).abs() <= 0.01 * (expect_total + p as f64), "{fl:?}");
    assert_eq!(w.fracture.counters(&gpu).error, 0);
}
