//! The fracture's set-up and frame writes as data (`fracture_setup`, `fracture_writes`),
//! on the CPU: the binding table, every buffer once and sized by the layout, and the
//! host's writes (the frame state written only off its sequence, the quiet gate, the
//! host's breaks once each, placed and retired tables). stress-gpu's
//! `tests/fracture_setup.rs` checks the wgpu host makes and writes exactly these.

use stress_layout::fracture::{Base, Capacity, CrushTables, Events, FractureTables, Layout, Shot, MAX_SHOTS};
use stress_layout::fracture_setup::{self as setup, Access, Bind, Buffer, Init, Kind, BINDINGS};
use stress_layout::fracture_writes::{self as writes, FrameState};
use stress_layout::plan::arg;

/// A row of `n` unit chunks bonded in a line on body 0, with strike geometry.
fn row(n: u32) -> FractureTables {
    let mut t = FractureTables { max_bodies: n + 8, pool_cap: 16, dt: 1.0 / 60.0, band: 0.1, ..Default::default() };
    for k in 0..n {
        t.chunks.push([[k as f32, 0.0, 0.0, 1.0], [0.2; 4], [0.0, 0.0, f32::from_bits(k), f32::from_bits(1)], [3e10, 0.2, 1.0, 0.5]]);
        t.info.push(0);
        t.parts.push([[k as f32, 0.0, 0.0, f32::from_bits(k)], [0.0, 0.0, 0.0, 1.0]]);
        t.chunk_body.push(0);
        t.geometry.push([[k as f32, 0.0, 0.0, 0.87], [0.5, 0.5, 0.5, 2e10], [0.0, 0.0, 0.0, 1.0]]);
        if k + 1 < n {
            t.bonds.push([k, k + 1, 1f32.to_bits(), 0]);
        }
    }
    let b = n + 2;
    t.frames = vec![[[0.0; 4], [0.0, 0.0, 0.0, 1.0]]; b as usize];
    t.free = (0..b).map(|s| (s != 0) as u32).collect();
    t
}

fn room(t: &FractureTables) -> Capacity {
    Capacity { chunks: t.chunk_count() + 3, bonds: t.bond_count() + 2, parts: t.parts.len() as u32 + 1, events: Events { broken: 8, moved: 4, frames: 2 } }
}

#[test]
fn the_binding_table_names_each_slot_once() {
    for (i, b) in BINDINGS.iter().enumerate() {
        assert!(!BINDINGS[..i].contains(b), "{b:?} bound twice");
    }
    // The fracture module's slots as `fracture.slang` declares them: U uniform, R
    // read-only storage, W read-write storage.
    let access: String = BINDINGS.iter().map(|b| match b.access() {
        Access::Uniform => 'U',
        Access::Read => 'R',
        Access::ReadWrite => 'W',
    }).collect();
    assert_eq!(access, "URRRWWWWWWRRWWURURWWRRRRWWRWUWR");
    // Every slot but the engine's and the ingest's is the fracture's own, of the slot's kind.
    let s = setup::setup(&row(4), room(&row(4))).expect("set-up");
    for b in BINDINGS {
        let external = matches!(b, Bind::EngineBodies | Bind::EngineColliders | Bind::EngineContacts | Bind::IngestColliderInfo | Bind::IngestManifolds | Bind::IngestSort | Bind::EngineScratch);
        match b.own() {
            None => assert!(external, "{b:?}"),
            Some(own) => {
                assert!(!external, "{b:?}");
                let kind = s.buffer(own).kind;
                assert_eq!(kind == Kind::Uniform, b.access() == Access::Uniform, "{b:?} is {own:?}, {kind:?}");
            }
        }
    }
}

#[test]
fn every_buffer_is_set_up_once_and_sized_by_the_layout() {
    for crush in [false, true] {
        let mut t = row(5);
        if crush {
            let (n, e) = (t.chunks.len(), t.bonds.len());
            t.crush = Some(CrushTables { chunks: vec![[[1e6, 1e5, 0.4, 1e3], [1.0, 1.0, f32::from_bits(1), 1.0]]; n], bonds: vec![[0.0, 0.0, 0.0, 1.0]; e], conserve: true, fragments: 2, pool: vec![[9, 10]; 3], max_events: 2, ..Default::default() });
        }
        let room = if crush { Capacity { chunks: t.chunk_count(), ..room(&t) } } else { room(&t) };
        let s = setup::setup(&t, room).expect("set-up");
        let ids: Vec<Buffer> = s.buffers.iter().map(|b| b.buf).collect();
        assert_eq!(ids, Buffer::ALL.to_vec(), "every buffer once, in order");
        let l: Layout = s.layout;
        assert_eq!((l.n, l.e, l.b), (room.chunks, room.bonds, t.body_count()));
        for spec in &s.buffers {
            assert!(spec.size >= 16, "{:?}", spec.buf);
            if let Init::Bytes(b) = &spec.init {
                assert!(b.len() as u64 <= spec.size, "{:?}", spec.buf);
            }
            if spec.kind == Kind::Uniform {
                assert_eq!(spec.size % 16, 0, "{:?}", spec.buf);
            }
        }
        let size = |b: Buffer| s.buffer(b).size;
        assert_eq!(size(Buffer::Work), 4 * l.work_words() as u64);
        let cover = if crush { l.cover_words() } else { 0 };
        assert_eq!(size(Buffer::Atom), (4 * (l.atom_words() + cover) as u64).next_multiple_of(16));
        assert_eq!(size(Buffer::Chunks), 64 * l.n as u64);
        assert_eq!(size(Buffer::Bonds), 16 * l.e as u64);
        assert_eq!(size(Buffer::Info), 4 * l.n as u64);
        assert_eq!(size(Buffer::Frames), 16 * (2 * l.b + 9 * l.n + 3 * l.b + 3 * room.events.frames) as u64);
        assert_eq!(size(Buffer::Args), 12 * arg::COUNT);
        assert_eq!(size(Buffer::Geometry), 48 * l.n as u64);
        assert_eq!(size(Buffer::Shots), 16 * stress_layout::fracture::SHOT_WORDS as u64 * MAX_SHOTS as u64);
        assert_eq!(s.buffer(Buffer::Args).kind, Kind::Indirect);
        assert_eq!(s.crush_on, crush);
        assert_eq!(s.crush.enabled, crush as u32);
        // work: the chunks' bodies (NONE past those in use), the bonds in use intact.
        let work = s.buffer(Buffer::Work).contents();
        let word = |i: u32| u32::from_le_bytes(work[4 * i as usize..4 * i as usize + 4].try_into().unwrap());
        assert_eq!(word(0), 0);
        assert_eq!(word(l.n - 1), if crush { 0 } else { setup::NONE });
        assert_eq!(word(l.w_alive()), 1);
        assert_eq!(word(l.w_alive() + l.e - 1), 0, "a bond past those in use is broken");
        assert_eq!(word(l.w_free()), 0);
        assert_eq!(word(l.w_free() + 1), 1);
        // The params as set up.
        assert_eq!((s.params.chunk_count, s.params.chunk_used, s.params.bond_count, s.params.bond_used), (l.n, t.chunk_count(), l.e, t.bond_count()));
    }
}

#[test]
fn set_up_errors_are_the_hosts() {
    let t = row(3);
    let tight = Capacity { chunks: 2, ..room(&t) };
    assert!(setup::setup(&t, tight).unwrap_err().contains("room for"));
    let mut odd = row(3);
    odd.contact_sweeps = 3;
    assert!(setup::setup(&odd, room(&odd)).unwrap_err().contains("even count"));
}

#[test]
fn the_frame_state_is_written_only_off_its_sequence() {
    let t = row(4);
    let l = setup::setup(&t, room(&t)).expect("set-up").layout;
    let mut st = FrameState::default();
    // The first frame writes the words before its advance.
    let w = st.sync_frame(&l, 10, None, true).expect("first frame");
    assert_eq!((w.buf, w.offset), (Buffer::Work, 4 * l.w_frame() as u64));
    assert_eq!(w.bytes, bytemuck::cast_slice::<u32, u8>(&[0, 9, 9]).to_vec());
    // In sequence: nothing.
    assert!(st.sync_frame(&l, 11, None, true).is_none());
    assert!(st.sync_frame(&l, 12, None, true).is_none());
    // A split at the same step without an advance: nothing; a skipped step writes.
    assert!(st.sync_frame(&l, 12, None, false).is_none());
    let w = st.sync_frame(&l, 15, None, true).expect("off the sequence");
    // Parity after 3 advances is 1; the words before this one's advance.
    assert_eq!(w.bytes, bytemuck::cast_slice::<u32, u8>(&[1, 14, 14]).to_vec());
    // A log stamp of the host's own.
    let w = st.sync_frame(&l, 16, Some(100), true).expect("a new stamp");
    assert_eq!(w.bytes, bytemuck::cast_slice::<u32, u8>(&[0, 15, 99]).to_vec());
}

#[test]
fn the_quiet_gate_resets_once() {
    let st = FrameState::default();
    let w = st.quiet(true).expect("the first gated frame zeroes the streak");
    assert_eq!((w.buf, w.offset, w.bytes.len()), (Buffer::Sizes, 12 * arg::Q_STATE + 4, 4));
    assert!(st.quiet(true).is_none());
    // A frame without the gate resets it for the next gated one.
    assert!(st.quiet(false).is_none());
    assert!(st.quiet(true).is_some());
    st.reset_quiet();
    assert!(st.quiet(true).is_some());
    assert!(st.quiet(true).is_none());
}

#[test]
fn host_breaks_are_written_once_each() {
    let t = row(6);
    let l = setup::setup(&t, room(&t)).expect("set-up").layout;
    let mut st = FrameState::default();
    assert_eq!(st.host_breaks(&l), (None, 0));
    st.break_bonds_sparse(&l, &[4, 1, 4, 2]);
    let (w, n) = st.host_breaks(&l);
    let w = w.expect("breaks");
    assert_eq!(n, 3);
    assert_eq!((w.buf, w.offset), (Buffer::Work, 4 * l.w_host_breaks() as u64));
    assert_eq!(w.bytes, bytemuck::cast_slice::<u32, u8>(&[3, 1, 2, 4]).to_vec());
    assert_eq!(st.host_breaks(&l), (None, 0), "written once");
}

#[test]
fn appends_retires_and_shots_write_their_words() {
    let t = row(4);
    let s = setup::setup(&t, room(&t)).expect("set-up");
    let (l, mut p) = (s.layout, s.params);
    let geometry = s.buffer(Buffer::Geometry).size;
    let mut more = row(2);
    more.bonds = vec![[4, 5, 2f32.to_bits(), 0]];
    let at = Base { chunk: 4, bond: 3, part: 4 };
    let (ws, r) = writes::append(&l, &mut p, 8, geometry, at, &more, &[(1, [[1.0; 4], [0.0, 0.0, 0.0, 1.0]])], &[3, 2, 5], None);
    r.expect("placed");
    let bufs: Vec<Buffer> = ws.iter().map(|w| w.buf).collect();
    // chunks, info, bodies, geometry, bonds, alive, parts, a frame, the free slots (a write
    // per run: 2..=3, then 5), the params, the scan.
    assert_eq!(bufs, [Buffer::Chunks, Buffer::Info, Buffer::Work, Buffer::Geometry, Buffer::Bonds, Buffer::Work, Buffer::Parts, Buffer::Frames, Buffer::Work, Buffer::Work, Buffer::Params, Buffer::ScanNew]);
    assert_eq!((ws[8].offset, ws[8].bytes.len()), (4 * (l.w_free() + 2) as u64, 8));
    assert_eq!((ws[9].offset, ws[9].bytes.len()), (4 * (l.w_free() + 5) as u64, 4));
    assert_eq!((p.chunk_used, p.bond_used), (6, 4));
    // Past the room: an error and nothing written.
    let (ws, r) = writes::append(&l, &mut p, 6, geometry, Base { chunk: 6, bond: 0, part: 0 }, &more, &[], &[], None);
    assert!(r.is_err() && ws.is_empty());
    let ws = writes::retire(&l, Base { chunk: 1, bond: 0, part: 0 }, 2, 1, &[4]);
    assert_eq!(ws.len(), 3);
    assert_eq!(ws[0].bytes, bytemuck::cast_slice::<u32, u8>(&[setup::NONE; 2]).to_vec());
    let shot = Shot { body: 2, bound: 0.1, face: 0.05, mass: 1.0, modulus: 1e11, launch: 1, at: None, body_part: None };
    let ws = writes::shots(&l, &mut p, geometry, &[shot]).expect("shots");
    assert_eq!((ws.len(), ws[0].buf, ws[0].bytes.len(), p.shot_count), (2, Buffer::Shots, 16 * stress_layout::fracture::SHOT_WORDS, 1));
    assert!(writes::shots(&l, &mut p, 16, &[shot]).is_err(), "shots need the strike geometry");
    assert!(writes::contact_rows(&mut p, 0).is_none());
    assert!(writes::contact_rows(&mut p, 9).is_some());
    assert!(writes::contact_rows(&mut p, 9).is_none());
}

#[test]
fn the_ingest_is_set_up_by_its_table() {
    use stress_layout::ingest_setup::{self as ingest, ColliderInfo, Record, BODY_BYTES};
    for (i, b) in ingest::BINDINGS.iter().enumerate() {
        assert!(!ingest::BINDINGS[..i].contains(b), "{b:?} bound twice");
    }
    let access: String = ingest::BINDINGS.iter().map(|b| match b.access() {
        Access::Uniform => 'U',
        Access::Read => 'R',
        Access::ReadWrite => 'W',
    }).collect();
    // (The last: the vehicle pool, `ingest_wheels`.)
    assert_eq!(access, "URRRWRRWWWWWWWRRRR");
    let colliders = [ColliderInfo::default(); 3];
    let specs = ingest::setup(64, 2, 10, 2049, &colliders);
    assert_eq!(specs.iter().map(|s| s.buf).collect::<Vec<_>>(), ingest::Buffer::ALL.to_vec());
    let size = |b: ingest::Buffer| specs.iter().find(|s| s.buf == b).unwrap().size;
    let records = 2 * 64 * 2;
    assert_eq!(size(ingest::Buffer::Records), std::mem::size_of::<Record>() as u64 * records);
    assert_eq!(size(ingest::Buffer::Sort), 4 * (2 * 2049 + 1 + records));
    assert_eq!(size(ingest::Buffer::StartBodies), BODY_BYTES * 10);
    assert_eq!(size(ingest::Buffer::ScanBlocks), 16, "3 blocks of 1024 chunks, at least 16 bytes");
    assert_eq!(size(ingest::Buffer::ColliderInfo), 32 * 3);
    // No colliders: one skipped entry.
    let empty = ingest::setup(1, 1, 1, 1, &[]);
    assert_eq!(empty[2].size, 32);
    assert_eq!(&empty[2].contents()[..4], &u32::MAX.to_le_bytes());
    for s in &specs {
        // The prep kernels' counts are copied into the one indirect buffer.
        assert_eq!(s.kind, if s.buf == ingest::Buffer::Indirect { Kind::Indirect } else { Kind::Storage });
        assert!(s.size >= 16);
    }
    assert_eq!(ingest::table_bytes(3, 9), 32 * 9);
    assert_eq!(ingest::table_bytes(0, 0), 32);
}

#[test]
fn the_stress_solvers_tables_and_writes() {
    use stress_layout::blast_setup::{self as blast, Slot};
    use stress_layout::blast_writes as bw;
    use stress_ref::blast_bond::{AngLin, BlastBond, BlastGraph, BlastMaterial, BlastNode, BlastSettings};
    use stress_ref::math::Vec3;
    let kinds = |t: &[(Slot, Access)]| -> String {
        t.iter().map(|(_, a)| match a {
            Access::Uniform => 'U',
            Access::Read => 'R',
            Access::ReadWrite => 'W',
        }).collect()
    };
    // Each module's slots as its shader declares them.
    assert_eq!(kinds(&blast::CGLS), "URRRWRWWWR");
    assert_eq!(kinds(&blast::NATIVE), "UWRRWRWWWRR");
    assert_eq!(kinds(&blast::MATERIAL), "UWWRRWWRR");
    assert_eq!(kinds(&blast::TOPOLOGY), "URRWWWWW");
    assert_eq!(kinds(&blast::MOTION), "UWWRRRW");
    assert_eq!(kinds(&blast::FRACTURE), "UWWRRRRWWWW");
    assert_eq!(kinds(&blast::VIRIAL), "URRRRRRRW");
    assert_eq!(kinds(&blast::VIEW), "URRRRW");
    assert_eq!(kinds(&blast::WIDE), "UWRRWRWWWRRWWR");
    assert_eq!(kinds(&blast::WIDE_GATE), "URRW");
    for t in [&blast::CGLS[..], &blast::NATIVE, &blast::MATERIAL, &blast::TOPOLOGY, &blast::MOTION, &blast::FRACTURE, &blast::VIRIAL, &blast::VIEW, &blast::WIDE, &blast::WIDE_GATE] {
        assert_eq!(t[0].0, Slot::Own(blast::Buffer::Params), "the params first");
        for (i, s) in t.iter().enumerate() {
            assert!(!t[..i].iter().any(|x| x.0 == s.0), "{:?} bound twice", s.0);
        }
    }
    // A bar of three nodes.
    let node = |x: f64| BlastNode { position: Vec3::new(x, 0.0, 0.0), mass: 1.0, inertia: 0.0, volume: 1.0 };
    let nodes = vec![node(0.0), node(1.0), node(2.0)];
    let bond = |a: usize, b: usize| BlastBond { nodes: [a, b], centroid: Vec3::new(a as f64 + 0.5, 0.0, 0.0), normal: Vec3::X, area: 0.5, modulus: 0.0, material: 0 };
    let graph = BlastGraph::new(nodes, vec![bond(0, 1), bond(1, 2)], BlastSettings::native()).unwrap();
    let specs = blast::solver(&graph, &[BlastMaterial::CONCRETE]);
    assert_eq!(specs.iter().map(|s| s.buf).collect::<Vec<_>>(), blast::Buffer::SOLVER.to_vec());
    let size = |b: blast::Buffer| specs.iter().find(|s| s.buf == b).unwrap().size;
    assert_eq!(size(blast::Buffer::Bonds), 48 * 2);
    assert_eq!(size(blast::Buffer::X), 32 * 2);
    assert_eq!(size(blast::Buffer::Topo), 4 * (blast::topo_total(3) + 5) as u64);
    // The topology's pending rebuild is set.
    let topo = specs.iter().find(|s| s.buf == blast::Buffer::Topo).unwrap().contents();
    let at = 4 * (blast::topo_total(3) + 4);
    assert_eq!(&topo[at..at + 4], &1u32.to_le_bytes());
    let w = blast::wide(&graph, 0);
    assert_eq!((w.rows, w.blocks), (4, 2));
    assert_eq!(w.buffers[2].kind, Kind::IndirectStorage);
    // Parameters written only when they change.
    let p = bw::params(&graph, false, Some((w.min, w.rows, w.blocks)), true, false, 0.0, false);
    assert_eq!((p.warm, p.wide_rows, p.node_count), (0, 4, 3), "no warm start before a solve");
    let mut written = None;
    assert!(bw::params_if_changed(&mut written, &p).is_some());
    assert!(bw::params_if_changed(&mut written, &p).is_none());
    // A broken bond's health, its impulse cleared, the rebuild pending.
    let ws = bw::health(&graph, 1, 0.0);
    assert_eq!(ws.iter().map(|w| (w.buf, w.offset)).collect::<Vec<_>>(), [(blast::Buffer::Bonds, 48 + 12), (blast::Buffer::X, 32), (blast::Buffer::Topo, at as u64)]);
    assert_eq!(bw::health(&graph, 0, 0.5).len(), 2);
    assert!(bw::accel(&[]).is_none());
    assert_eq!(bw::solution(&[AngLin::ZERO; 2]).unwrap().bytes.len(), 64);
    // Chunk loads: the last ones cleared, then the new ones.
    let load = bw::ChunkLoad { chunk: 2, force: Vec3::X, ..Default::default() };
    let ws = bw::chunk_loads(3, &[0], &[load]).expect("loads");
    assert_eq!(ws.iter().map(|w| (w.offset, w.bytes.len())).collect::<Vec<_>>(), [(32, 64), (16 * (6 * 2 + 2), 64)]);
    assert!(bw::chunk_loads(3, &[], &[bw::ChunkLoad { chunk: 3, ..Default::default() }]).is_err());
}
