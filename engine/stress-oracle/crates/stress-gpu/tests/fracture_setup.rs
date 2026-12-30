//! The fracture's buffers as `GpuFracture::with_capacity` makes them and as its host writes
//! change them, read back: every buffer's size, usage and contents (a hash), for three
//! representative fractures (the threshold rule with room to spare and event lists;
//! crushing with the support-loss flow; the load path with the analytic strike, the
//! in-step contact fracture and a strike's response). No dispatch runs: the encoders the
//! frames record into are dropped, so only the host's writes reach the buffers.
//!
//! Each buffer as made is also what the set-up says (`stress_layout::fracture_setup`): its
//! size, its usage and (where it can be read back) its contents, byte for byte.
//!
//! `FRACTURE_SETUP_DIGEST=path` writes the digest there (a refactor's before and after).

use stress_gpu::fracture::{Base, Capacity, CrushTables, Events, FractureTables, GpuFracture, Shot, INFO_SUPPORT};
use stress_gpu::gpu::Gpu;
use stress_gpu::ingest::{ColliderInfo, EngineBuffers, EngineIngest, KIND_BODY};
use stress_layout::fracture_setup::{self as setup, Kind};
use stress_ref::capability::{ImpactResponse, LoadModel, StrikeModel};

/// `dims` unit cubes bonded face to face on one body at slot 0, the bottom layer
/// supporting, with strike geometry.
fn grid(dims: [u32; 3]) -> FractureTables {
    let [nx, ny, nz] = dims;
    let n = (nx * ny * nz) as usize;
    let idx = |x: u32, y: u32, z: u32| x + nx * (y + ny * z);
    let mut t = FractureTables { max_bodies: n as u32 + 8, pool_cap: 64, impact_peak: true, band: 0.1, dt: 1.0 / 60.0, strike_speed: 1.5, gravity: [0.0, 0.0, -9.81], ..Default::default() };
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let c = [x as f32 - 1.0, y as f32 - 0.5, z as f32 - 0.25];
                let k = t.chunks.len() as u32;
                let i = 1.0 / 6.0 + k as f32 * 0.01;
                t.chunks.push([[c[0], c[1], c[2], 1.0 + k as f32 * 0.1], [i, i, i, 0.0], [0.0, 0.0, f32::from_bits(k), f32::from_bits(1)], [3e10, 0.2, 1.0, 0.5]]);
                t.info.push(if z == 0 { INFO_SUPPORT } else { 0 });
                t.parts.push([[c[0], c[1], c[2], f32::from_bits(k)], [0.0, 0.0, 0.0, 1.0]]);
                t.chunk_body.push(0);
                t.geometry.push([[c[0], c[1], c[2], 0.87], [0.5, 0.5, 0.5, 2e10], [0.0, 0.0, 0.0, 1.0]]);
                for (dx, dy, dz) in [(1, 0, 0), (0, 1, 0), (0, 0, 1)] {
                    if x + dx < nx && y + dy < ny && z + dz < nz {
                        t.bonds.push([k, idx(x + dx, y + dy, z + dz), (1.0 + k as f32).to_bits(), 0.25f32.to_bits()]);
                    }
                }
            }
        }
    }
    let b = n + 4;
    t.frames = (0..b).map(|s| [[s as f32 * 0.5, 0.0, 0.0, f32::from_bits(0)], [0.0, 0.0, 0.0, 1.0]]).collect();
    t.free = vec![1; b];
    t.free[0] = 0;
    t.max_contacts = 32;
    t
}

fn crushing(mut t: FractureTables) -> FractureTables {
    let (n, e) = (t.chunks.len(), t.bonds.len());
    t.crush = Some(CrushTables {
        chunks: (0..n).map(|k| [[1e6, 2e5, 0.4, 1e3], [1e2, 1.0, (k % 2) as f32, 1.0]]).map(|mut r| {
            r[1][2] = f32::from_bits((r[1][2] as u32) & 1);
            r
        }).collect(),
        bonds: (0..e).map(|i| [i as f32 * 0.1, 0.5, 0.0, 1.0]).collect(),
        normals: (0..e).map(|i| [(i % 3 == 0) as u32 as f32, (i % 3 == 1) as u32 as f32, (i % 3 == 2) as u32 as f32, 0.0]).collect(),
        flow: true,
        conserve: true,
        fragments: 4,
        particles: false,
        particle_ccd: false,
        pool: (0..6).map(|i| [100 + i, 200 + i]).collect(),
        max_events: 3,
        park_y: -50.0,
        park_step: 2.0,
    });
    t
}

fn load_path(mut t: FractureTables) -> FractureTables {
    let (n, e) = (t.chunks.len(), t.bonds.len());
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (i, b) in t.bonds.iter().enumerate() {
        adj[b[0] as usize].push(i as u32);
        adj[b[1] as usize].push(i as u32);
    }
    let mut first = 0u32;
    for (k, a) in adj.iter().enumerate() {
        t.ext.chunks.push([[f32::from_bits(first), f32::from_bits(a.len() as u32), 0.0, 0.0], [2400.0, 3e6, 3e7, 4e6], [1e-5, 0.1, 10.0, 0.3], [3.0, 0.2, 3e10 + k as f32, 0.0]]);
        first += a.len() as u32;
        t.ext.adjacency.extend_from_slice(a);
    }
    // The ext tables cover the room (`load_path_room`: 7 bonds to spare, no chunks).
    t.ext.bonds = (0..e + 7).map(|i| std::array::from_fn(|r| [i as f32 + r as f32 * 0.25, 1.0 - r as f32 * 0.1, 0.5, r as f32])).collect();
    t.ext.materials = vec![[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0], [17.0, 18.0, 19.0, 20.0]]];
    t.lp_init = (0..n).map(|k| [[k as f32 * 1e-4, 0.0, 0.0, 0.0], [0.0, k as f32 * 1e-5, 0.0, 0.0]]).collect();
    t.load_model = LoadModel::LoadPath { sweeps: 4 };
    t.strike_model = StrikeModel::Analytic { fracture_work: true };
    t.impact_response = Some(ImpactResponse::default());
    t.contact_sweeps = 2;
    t
}

struct Engine {
    bodies: wgpu::Buffer,
    colliders: wgpu::Buffer,
    contacts: wgpu::Buffer,
    counters: wgpu::Buffer,
    scratch: wgpu::Buffer,
}

impl Engine {
    fn new(gpu: &Gpu, t: &FractureTables) -> Engine {
        let n = t.chunks.len().max(64);
        Engine {
            bodies: gpu.storage("bodies", &vec![[0f32; 4]; 14 * t.max_bodies as usize]),
            colliders: gpu.storage("colliders", &vec![[0f32; 4]; 4 * n]),
            contacts: gpu.storage("contacts", &[0u32; 64]),
            counters: gpu.storage("counters", &[0u32; 64]),
            scratch: gpu.storage("scratch", &[0u32; 64]),
        }
    }
    fn buffers(&self) -> EngineBuffers<'_> {
        EngineBuffers { bodies: &self.bodies, colliders: &self.colliders, contacts: &self.contacts, counters: &self.counters, scratch: &self.scratch }
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

/// Each buffer as `setup` describes it: size, usage, and (readable ones) contents.
fn matches_setup(gpu: &Gpu, f: &GpuFracture, s: &setup::Setup, case: &str) {
    assert_eq!(s.buffers.len(), f.owned_buffers().len(), "{case}: one buffer per set-up entry");
    for (id, buf) in f.owned_buffers() {
        let spec = s.buffer(id);
        assert_eq!(buf.size(), spec.size, "{case}: {id:?}'s size");
        let usage = match spec.kind {
            Kind::Uniform => wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            Kind::Storage => wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            Kind::Indirect => wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            Kind::IndirectStorage => wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        };
        assert_eq!(buf.usage(), usage, "{case}: {id:?}'s usage");
        if usage.contains(wgpu::BufferUsages::COPY_SRC) {
            let w: Vec<u32> = gpu.read(buf);
            assert!(bytemuck::cast_slice::<u32, u8>(&w) == &spec.contents()[..], "{case}: {id:?}'s contents");
        }
    }
    let host = f.uniform_bytes();
    assert_eq!(host[0].1, bytemuck::bytes_of(&s.params), "{case}: the params");
    assert_eq!(host[1].1, bytemuck::bytes_of(&s.crush), "{case}: the crush params");
}

fn digest(gpu: &Gpu, f: &GpuFracture, out: &mut String) {
    for (id, buf) in f.owned_buffers() {
        let name = format!("{id:?}");
        let contents = if buf.usage().contains(wgpu::BufferUsages::COPY_SRC) {
            let w: Vec<u32> = gpu.read(buf);
            format!("{:016x}", fnv(bytemuck::cast_slice(&w)))
        } else {
            "-".into()
        };
        out.push_str(&format!("  {name} {} {:?} {contents}\n", buf.size(), buf.usage()));
    }
    for (name, bytes) in f.uniform_bytes() {
        out.push_str(&format!("  host {name} {} {:016x}\n", bytes.len(), fnv(&bytes)));
    }
}

fn ingest_digest(gpu: &Gpu, ingest: &EngineIngest, out: &mut String) {
    for (id, buf) in ingest.owned_buffers() {
        let name = format!("{id:?}");
        // The indirect arguments are copied into and never read back.
        let w: Vec<u32> = if buf.usage().contains(wgpu::BufferUsages::COPY_SRC) { gpu.read(buf) } else { Vec::new() };
        out.push_str(&format!("  {name} {} {:?} {:016x}\n", buf.size(), buf.usage(), fnv(bytemuck::cast_slice(&w))));
    }
}

/// The host's writes of a few frames: shots, contact rows, host breaks, a split, an
/// append and a retire, a frame without the gate and one with it.
fn frames(gpu: &Gpu, f: &mut GpuFracture, t: &FractureTables, engine: &EngineBuffers, ingest: &EngineIngest) {
    let shots = [
        Shot { body: 3, bound: 0.2, face: 0.1, mass: 2.0, modulus: 1e11, launch: 1, at: None, body_part: None },
        Shot { body: 4, bound: 0.3, face: 0.15, mass: 5.0, modulus: 2e11, launch: 2, at: None, body_part: None },
    ];
    f.set_shots(gpu, &shots).expect("shots");
    f.set_contact_rows(gpu, 17);
    f.set_contact_rows(gpu, 17);
    f.break_bonds_sparse(&[3, 1, 3]);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    f.encode_split(gpu, &mut enc, 5);
    let (used_n, used_e) = f.used();
    let mut more = FractureTables::default();
    for k in 0..2u32 {
        more.chunks.push(t.chunks[k as usize]);
        more.info.push(0);
        more.chunk_body.push(1);
        more.parts.push(t.parts[k as usize]);
        more.geometry.push(t.geometry[k as usize]);
    }
    more.bonds.push([used_n, used_n + 1, 7f32.to_bits(), 0]);
    let at = Base { chunk: used_n, bond: used_e, part: t.parts.len() as u32 };
    // Only where there is room for the chunks (the load path's case has none to spare).
    if used_n + 2 <= f.layout.n {
    f.append(gpu, at, &more, &[(1, [[1.0, 2.0, 3.0, 0.0], [0.0, 0.0, 0.0, 1.0]])], &[2, 3, 4, 7], Some([0.5, 0.25, 0.125])).expect("append");
    }
    f.retire(gpu, Base { chunk: 1, bond: 2, part: 0 }, 1, 2, &[5]);
    f.encode_frame(gpu, &mut enc, 6);
    f.encode_frame(gpu, &mut enc, 7);
    f.encode_frame(gpu, &mut enc, 9);
    f.break_bonds_sparse(&[0]);
    f.encode_frame_merged(gpu, &mut enc, 10, ingest, engine, 1, None);
    f.encode_frame_merged(gpu, &mut enc, 11, ingest, engine, 1, None);
    f.encode_contact_fracture(&mut enc);
    if f.crush_flow() {
        let e = f.layout.e as usize;
        f.set_crush_flow(gpu, &(0..e).map(|i| i as f32 * 3.0).collect::<Vec<_>>()).expect("flow");
        let n = f.layout.n as usize;
        f.set_crush_blast(gpu, &(0..n).map(|k| [k as f32, 1.0, 2.0, 3.0]).collect::<Vec<_>>()).expect("blast");
        f.encode_split_crush(gpu, &mut enc, 12, true);
    }
    drop(enc);
}

#[test]
fn the_fracture_buffers_set_up_and_written() {
    let Ok(gpu) = Gpu::new() else {
        eprintln!("no GPU; skipping");
        return;
    };
    let cases: [(&str, FractureTables); 3] = [("threshold", grid([3, 2, 2])), ("crush", crushing(grid([2, 2, 2]))), ("load_path", load_path(grid([3, 2, 2])))];
    let mut out = String::new();
    for (name, t) in cases {
        let e = Engine::new(&gpu, &t);
        let table: Vec<ColliderInfo> = (0..t.chunks.len() as u32).map(|k| ColliderInfo { a: [k, 0, KIND_BODY, 1], b: [1.0, 3e10, 0.5, 0.0] }).collect();
        let ingest = EngineIngest::new(&gpu, 64, 1, t.max_bodies, t.chunk_count(), &table);
        let spare = if name == "load_path" { 0 } else { 5 };
        let room = Capacity { chunks: t.chunk_count() + spare, bonds: t.bond_count() + 7, parts: t.parts.len() as u32 + 3, events: Events { broken: 16, moved: 8, frames: 4 } };
        let before = gpu.upload_bytes();
        let mut f = GpuFracture::with_capacity(&gpu, &t, room, &e.buffers(), &ingest).expect("fracture");
        out.push_str(&format!("{name} set-up ({} bytes sent)\n", gpu.upload_bytes() - before));
        digest(&gpu, &f, &mut out);
        matches_setup(&gpu, &f, &setup::setup(&t, room).expect("set-up"), name);
        let before = gpu.upload_bytes();
        frames(&gpu, &mut f, &t, &e.buffers(), &ingest);
        out.push_str(&format!("{name} after the writes ({} bytes sent)\n", gpu.upload_bytes() - before));
        digest(&gpu, &f, &mut out);
    }
    // The ingest as made, its substeps grown, its collider table replaced with room.
    let table: Vec<ColliderInfo> = (0..5u32).map(|k| ColliderInfo { a: [k, 7, KIND_BODY, k & 1], b: [1.0 + k as f32, 3e10, 0.5, 0.0] }).collect();
    for (rows, substeps, bodies, chunks, colliders) in [(64u32, 1u32, 20u32, 12u32, &table[..]), (100, 3, 7, 2100, &[][..])] {
        let mut ingest = EngineIngest::new(&gpu, rows, substeps, bodies, chunks, colliders);
        out.push_str(&format!("ingest {rows} {substeps} {bodies} {chunks} {}\n", colliders.len()));
        ingest_digest(&gpu, &ingest, &mut out);
        // Each as the ingest's set-up says (storage, and the indirect arguments).
        let specs = stress_layout::ingest_setup::setup(rows, substeps, bodies, chunks, colliders);
        for ((id, buf), spec) in ingest.owned_buffers().into_iter().zip(&specs) {
            assert_eq!((id, buf.size()), (spec.buf, spec.size), "ingest {id:?}'s size");
            if !buf.usage().contains(wgpu::BufferUsages::COPY_SRC) {
                continue;
            }
            let w: Vec<u32> = gpu.read(buf);
            assert!(bytemuck::cast_slice::<u32, u8>(&w) == &spec.contents()[..], "ingest {id:?}'s contents");
        }
        ingest.grow_substeps(&gpu, substeps + 2);
        ingest.set_colliders_with_room(&gpu, &table[..3], 9);
        out.push_str("ingest grown\n");
        ingest_digest(&gpu, &ingest, &mut out);
    }
    print!("{out}");
    if let Ok(path) = std::env::var("FRACTURE_SETUP_DIGEST") {
        std::fs::write(path, &out).expect("digest");
    }
}

/// The stress solver's buffers (vibe-land's GPU stress solver, `blast.rs`) as made and as its
/// host writes change them: the host path and the native solve (with its rigid-mode frames
/// and its wide path) on a small frame and the house.
#[test]
fn the_stress_solver_buffers_set_up_and_written() {
    use stress_gpu::blast::{BlastFrame, ChunkLoad, GpuBlastSolver};
    use stress_ref::blast_bond::{AngLin, BlastAuthoring, BlastBond, BlastGraph, BlastMaterial, BlastNode, BlastSettings};
    use stress_ref::math::Vec3;
    let Ok(gpu) = Gpu::new() else {
        eprintln!("no GPU; skipping");
        return;
    };
    let portal = |settings: BlastSettings| {
        let node = |x: f64, y: f64, mass: f64| BlastNode { position: Vec3::new(x, y, 0.0), mass, inertia: 0.0, volume: 0.5 };
        let nodes = vec![node(0.0, 0.0, 0.0), node(4.0, 0.0, 0.0), node(0.0, 1.0, 8.0), node(4.0, 1.0, 12.0), node(0.0, 2.0, 8.0), node(2.0, 2.0, 6.0), node(4.0, 2.0, 9.0)];
        let pairs = [(0, 2), (2, 4), (1, 3), (3, 6), (4, 5), (5, 6), (2, 5)];
        let bonds = pairs.iter().enumerate().map(|(k, &(a, b))| {
            let (pa, pb): (Vec3, Vec3) = (nodes[a].position, nodes[b].position);
            BlastBond { nodes: [a, b], centroid: (pa + pb) * 0.5, normal: (pb - pa).normalized(), area: 0.2 + 0.1 * k as f64, modulus: 10e9 + 5e9 * k as f64, material: 0 }
        }).collect();
        (BlastGraph::new(nodes, bonds, settings).unwrap(), vec![BlastMaterial::CONCRETE])
    };
    let house = |settings: BlastSettings| {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packs/house-1story.json");
        let options = stress_ref::scene_pack::ImportOptions { authored_strengths: true, authored_fatal: true, pack_masses: true, pack_modulus: true, blast_authoring: true };
        let scene = stress_ref::scene_pack::import_with(&path, "house", "house", options).expect("house-1story");
        BlastAuthoring::graph(&scene, settings).unwrap()
    };
    let cases = [("portal host", portal(BlastSettings::default()), 4096), ("portal native", portal(BlastSettings::native()), 4096), ("portal wide", portal(BlastSettings::native()), 0), ("house native", house(BlastSettings::native()), 4096)];
    let mut out = String::new();
    let read = |buf: &wgpu::Buffer| if buf.usage().contains(wgpu::BufferUsages::COPY_SRC) {
        let w: Vec<u32> = gpu.read(buf);
        format!("{:016x}", fnv(bytemuck::cast_slice(&w)))
    } else {
        "-".into()
    };
    for (name, (graph, materials), min) in cases {
        let (n, m) = (graph.node_count(), graph.bond_count());
        let before = gpu.upload_bytes();
        let mut s = GpuBlastSolver::with_wide_min(&gpu, graph.clone(), materials.clone(), min);
        out.push_str(&format!("{name} solver set-up ({} bytes sent)\n", gpu.upload_bytes() - before));
        for (b, buf) in s.owned_buffers() {
            out.push_str(&format!("  {b:?} {} {:?} {}\n", buf.size(), buf.usage(), read(buf)));
        }
        // Each as the solver's set-up says (`stress_layout::blast_setup`).
        let mut specs = stress_layout::blast_setup::solver(&graph, &materials);
        if graph.settings.solver == stress_ref::blast_bond::SolverKind::Native {
            specs.push(stress_layout::blast_setup::motion(&graph));
            specs.extend(stress_layout::blast_setup::wide(&graph, min).buffers);
        }
        assert_eq!(specs.len(), s.owned_buffers().len(), "{name}: one buffer per set-up entry");
        for ((id, buf), spec) in s.owned_buffers().into_iter().zip(&specs) {
            assert_eq!((id, buf.size()), (spec.buf, spec.size), "{name}: {id:?}'s size");
            if buf.usage().contains(wgpu::BufferUsages::COPY_SRC) {
                let w: Vec<u32> = gpu.read(buf);
                assert!(bytemuck::cast_slice::<u32, u8>(&w) == &spec.contents()[..], "{name}: {id:?}'s contents");
            }
        }
        for p in [s.params(false, false, 0.0, false), s.params(true, true, 0.02, true)] {
            out.push_str(&format!("  host params {:016x}\n", fnv(bytemuck::bytes_of(&p))));
        }
        let before = gpu.upload_bytes();
        s.set_solution(&(0..m).map(|j| AngLin { ang: Vec3::new(j as f64, 0.5, 0.0), lin: Vec3::new(0.0, 0.25, j as f64) }).collect::<Vec<_>>());
        s.set_health(1, 0.0);
        s.set_health(2, 0.5);
        s.write_params(&s.params(true, false, 0.1, true));
        s.write_params(&s.params(true, false, 0.1, true));
        out.push_str(&format!("{name} solver writes ({} bytes sent)\n", gpu.upload_bytes() - before));
        for (b, buf) in s.owned_buffers() {
            out.push_str(&format!("  {b:?} {} {:?} {}\n", buf.size(), buf.usage(), read(buf)));
        }
        let before = gpu.upload_bytes();
        let mut f = BlastFrame::new(&gpu, graph, materials, Vec3::new(0.0, 0.0, -9.81));
        out.push_str(&format!("{name} frame set-up ({} bytes sent)\n", gpu.upload_bytes() - before));
        for (b, buf) in f.owned_buffers().into_iter().chain(f.solver.owned_buffers()) {
            out.push_str(&format!("  {b:?} {} {:?} {}\n", buf.size(), buf.usage(), read(buf)));
        }
        let before = gpu.upload_bytes();
        let load = |chunk: u32| ChunkLoad { chunk, force: Vec3::new(1.0, 2.0, 3.0), impulse: Vec3::new(0.5, 0.0, 0.0), torque: Vec3::new(0.0, 0.0, chunk as f64), angular_impulse: Vec3::ZERO };
        f.set_chunk_loads(&gpu, &[load(1), load(n as u32 - 1)]).expect("loads");
        f.set_chunk_loads(&gpu, &[load(2)]).expect("loads");
        assert!(f.set_chunk_loads(&gpu, &[load(n as u32)]).is_err());
        out.push_str(&format!("{name} frame writes ({} bytes sent)\n", gpu.upload_bytes() - before));
        for (b, buf) in f.owned_buffers() {
            out.push_str(&format!("  {b:?} {} {:?} {}\n", buf.size(), buf.usage(), read(buf)));
        }
    }
    print!("{out}");
    if let Ok(path) = std::env::var("BLAST_SETUP_DIGEST") {
        std::fs::write(path, &out).expect("digest");
    }
}
