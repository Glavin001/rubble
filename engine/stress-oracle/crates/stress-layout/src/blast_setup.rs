//! The stress solver's buffers as data (vibe-land's GPU stress solver, stress-gpu
//! `blast.rs`; engine/docs/world-on-cuda.md C6): its records, every buffer it owns by a
//! stable id with its size and first contents, and each of its modules' binding slots in
//! order. A host makes what [`solver`] (and [`motion`], [`wide`] for the native solve, and
//! [`frame`] in the fracture's frame) lists and binds each module's slots from its table;
//! [`crate::blast_writes`] holds what it writes between frames.

use crate::fracture_setup::{Access, BufferSpec, Init, Kind};
use stress_ref::blast_bond::{BlastGraph, BlastMaterial};
use stress_ref::math::Vec3;

pub const REF_SECOND: u32 = 0x8000_0000;
pub const NODE_VECTORS: usize = 10;
/// `blast_native.slang` `NV`: its scratch float4s per node.
pub const NATIVE_NODE_VECTORS: usize = 24;
/// With the shear stiffness: the node's whole 6x6 block and its inverse (`N_FULL_INV` + 6).
pub const NATIVE_NODE_VECTORS_SHEAR: usize = 30;
/// `blast_native_ops.slangh` `STIFFNESS_WORDS`: per bond A, W, Al, Wl.
pub const STIFFNESS_WORDS: usize = 6;
pub const SCAN_BLOCK: usize = 1024;
/// `blast_common.slang` `FRAME_WORDS` / 4: each island's rigid-mode frame, in `islands` after
/// the island records; `blast_motion.slang` `MOTION_WORDS`: its per-node float4s.
pub const FRAME_ROWS: usize = 10;
pub const MOTION_WORDS: usize = 7;
/// The topology's indirect sizes (`blast_topology.slang` `A_*`), bytes.
pub const ARGS_BYTES: u64 = 80;
/// `blast_native_wide.slang` `ROW_WORDS`, `PARTIAL`, `M_ROWS`, and its group size.
pub const WIDE_ROW_WORDS: u32 = 16;
pub const WIDE_PARTIAL: u32 = 6;
pub const WIDE_META_ROWS: u32 = 16;
pub const WIDE_THREADS: usize = 1024;
/// The wide path's indirect sizes: the iterations' (bytes 0..48), the set-up's and the end's.
pub const WIDE_DISPATCH_BYTES: u64 = 96;
/// `blast_fracture.slang` `NODE_FRAME`: float4s per node.
pub const NODE_FRAME: usize = 6;

/// `blast_common.slang` `BlastParams`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Params {
    pub island_count: u32,
    pub max_iterations: u32,
    pub warm: u32,
    pub skip_settled: u32,
    pub tolerance: f32,
    pub recip_length: f32,
    pub node_count: u32,
    pub bond_count: u32,
    pub linear_scale: f32,
    pub angular_scale: f32,
    pub bend_gain_max: f32,
    pub fibres: u32,
    pub dt: f32,
    pub damage_rate: f32,
    pub apply_damage: u32,
    pub force_tolerance: f32,
    pub gravity: [f32; 4],
    pub w_alive: u32,
    pub a_dirty: u32,
    pub a_counters: u32,
    pub wide_min: u32,
    pub wide_rows: u32,
    pub wide_blocks: u32,
    /// 0 (`blast_common.slang` `opaque_zero`).
    pub opaque_zero: u32,
    pub first_polynomial: u32,
    /// 0 none, 1 rotational stiffness, 2 also shear stiffness (`BlastGraph::rotation`, `shear`).
    pub rotation: u32,
    pub node_vectors: u32,
    /// Krylov carry on this (warm) solve (`BlastSettings::carry_krylov`).
    pub carry: u32,
    pub section_bending: u32,
    pub chunk_loads: u32,
    pub r_virial: u32,
    /// The fracture's broken-bond event list in `atom`, and its room (0: none).
    pub a_events: u32,
    pub ev_broken_cap: u32,
}

/// A node (`blast_common.slang`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct NodeGpu {
    pub w_ang: f32,
    pub w_lin: f32,
    pub ref_begin: u32,
    pub ref_end: u32,
    /// Over the length scale (the native solve's rigid modes).
    pub position: [f32; 4],
}

/// A bond (`blast_common.slang`): its health is at byte [`BOND_HEALTH`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BondGpu {
    pub n0: u32,
    pub n1: u32,
    pub s: f32,
    pub health: f32,
    pub o0: [f32; 4],
    pub o1: [f32; 4],
}

/// The byte of a bond's health in its record.
pub const BOND_HEALTH: usize = 12;

pub fn f4(v: Vec3) -> [f32; 4] {
    [v.x as f32, v.y as f32, v.z as f32, 0.0]
}

/// `blast_common.slang` `rotation`.
pub fn rotation_mode(g: &BlastGraph) -> u32 {
    if !g.shear.is_empty() {
        2
    } else if !g.rotation.is_empty() {
        1
    } else {
        0
    }
}

pub fn native_node_vectors(g: &BlastGraph) -> usize {
    if g.shear.is_empty() {
        NATIVE_NODE_VECTORS
    } else {
        NATIVE_NODE_VECTORS_SHEAR
    }
}

/// Each bond's section and the lever from the chunks' midpoint to its centroid, where the
/// section's moment is taken (zero against a support, or with the rotational stiffness, whose
/// springs already sit at the centroid), as `blast_material.slang` reads them.
pub fn section_rows(g: &BlastGraph) -> Vec<[f32; 4]> {
    let m = g.bond_count();
    let mut rows = vec![[0.0f32; 4]; 3 * m.max(1)];
    for j in 0..m {
        let s = g.sections.get(j).copied().unwrap_or_default();
        let b = &g.bonds[j];
        let [n0, n1] = b.nodes;
        let lever = if g.rotation.is_empty() && !g.weight[n0].is_static() && !g.weight[n1].is_static() {
            b.centroid - (g.nodes[n0].position + g.nodes[n1].position) * 0.5
        } else {
            Vec3::ZERO
        };
        rows[3 * j] = [s.axis.x as f32, s.axis.y as f32, s.axis.z as f32, s.bend_modulus0 as f32];
        rows[3 * j + 1] = [s.bend_modulus1 as f32, s.twist_modulus as f32, s.bearing_depth0 as f32, s.bearing_depth1 as f32];
        rows[3 * j + 2] = f4(lever);
    }
    rows
}

/// The per-bond stiffness tensors as `blast_native_ops.slangh` reads them (zeros when unset).
pub fn stiffness_rows(g: &BlastGraph) -> Vec<[f32; 4]> {
    let m = g.bond_count();
    let mut rows = vec![[0.0f32; 4]; STIFFNESS_WORDS * m.max(1)];
    for j in 0..m {
        let mut w = [0.0f32; 24];
        for (k, which) in [g.rotation.get(j).map(|r| r[0]), g.rotation.get(j).map(|r| r[1]), g.shear.get(j).map(|r| r[0]), g.shear.get(j).map(|r| r[1])].into_iter().enumerate() {
            if let Some(t) = which {
                for i in 0..6 {
                    w[6 * k + i] = t[i] as f32;
                }
            }
        }
        for q in 0..STIFFNESS_WORDS {
            rows[STIFFNESS_WORDS * j + q] = [w[4 * q], w[4 * q + 1], w[4 * q + 2], w[4 * q + 3]];
        }
    }
    rows
}

/// Where `blast_topology.slang`'s `topo` keeps its totals (`blast_common.slang` `topo_total`):
/// islands, nodes, bonds, a union that did not settle, a pending rebuild.
pub fn topo_total(nodes: usize) -> usize {
    10 * nodes + 3 * nodes.div_ceil(SCAN_BLOCK)
}

/// A buffer the stress solver owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Buffer {
    Params,
    /// The island records, then each island's rigid-mode frame.
    Islands,
    Nodes,
    Refs,
    Bonds,
    /// Per node 2 float4 (angular, linear acceleration, structure frame): the frame's input.
    Accel,
    /// Per bond 2 float4: the solver variable (scaled units).
    X,
    Scratch,
    Report,
    Lists,
    Topo,
    /// Indirect sizes the topology writes, and their copy the dispatches read.
    Args,
    Dispatch,
    Geometry,
    Materials,
    /// Per bond 4 float4: impulse, stresses, damage.
    Out,
    Stiffness,
    Sections,
    /// The native solve's rigid-mode frames' per-node words (`blast_motion.slang`).
    Motion,
    /// The wide solve's state and partial sums, its row table, its indirect sizes.
    Wide,
    WideMeta,
    WideDispatch,
    /// In the fracture's frame: per node its frame and loads, the bonds' centroids, the
    /// stress view.
    NodeFrame,
    Centroids,
    View,
}

impl Buffer {
    /// Every buffer: the solver's own, the native solve's, the fracture frame's.
    pub const ALL: [Buffer; 25] = [Buffer::Params, Buffer::Islands, Buffer::Nodes, Buffer::Refs, Buffer::Bonds, Buffer::Accel, Buffer::X, Buffer::Scratch, Buffer::Report, Buffer::Lists, Buffer::Topo, Buffer::Args, Buffer::Dispatch, Buffer::Geometry, Buffer::Materials, Buffer::Out, Buffer::Stiffness, Buffer::Sections, Buffer::Motion, Buffer::Wide, Buffer::WideMeta, Buffer::WideDispatch, Buffer::NodeFrame, Buffer::Centroids, Buffer::View];

    /// The solver's own (every solver has them, in [`solver`] order).
    pub const SOLVER: [Buffer; 18] = [Buffer::Params, Buffer::Islands, Buffer::Nodes, Buffer::Refs, Buffer::Bonds, Buffer::Accel, Buffer::X, Buffer::Scratch, Buffer::Report, Buffer::Lists, Buffer::Topo, Buffer::Args, Buffer::Dispatch, Buffer::Geometry, Buffer::Materials, Buffer::Out, Buffer::Stiffness, Buffer::Sections];
}

/// What a slot of the stress solver's kernels binds: its own buffer, or the fracture's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Slot {
    Own(Buffer),
    /// The fracture's `work`, `atom`, `frames`, the engine's bodies, the fracture's `loads`
    /// and its crush state (`stress_layout::fracture_setup::Buffer`).
    FractureWork,
    FractureAtom,
    FractureFrames,
    EngineBodies,
    FractureLoads,
    CrushRw,
}

use Access::{Read as R, ReadWrite as W, Uniform as U};
use Buffer as B;
use Slot::Own as O;

/// `blast_cgls.slang` (the host path's solve).
pub const CGLS: [(Slot, Access); 10] = [(O(B::Params), U), (O(B::Islands), R), (O(B::Nodes), R), (O(B::Refs), R), (O(B::Bonds), W), (O(B::Accel), R), (O(B::X), W), (O(B::Scratch), W), (O(B::Report), W), (O(B::Lists), R)];
/// `blast_native.slang` (an island a group).
pub const NATIVE: [(Slot, Access); 11] = [(O(B::Params), U), (O(B::Islands), W), (O(B::Nodes), R), (O(B::Refs), R), (O(B::Bonds), W), (O(B::Accel), R), (O(B::X), W), (O(B::Scratch), W), (O(B::Report), W), (O(B::Lists), R), (O(B::Stiffness), R)];
/// `blast_material.slang` (stresses and damage).
pub const MATERIAL: [(Slot, Access); 9] = [(O(B::Params), U), (O(B::Bonds), W), (O(B::X), W), (O(B::Geometry), R), (O(B::Materials), R), (O(B::Out), W), (O(B::Topo), W), (O(B::Stiffness), R), (O(B::Sections), R)];
/// `blast_topology.slang` (the islands).
pub const TOPOLOGY: [(Slot, Access); 8] = [(O(B::Params), U), (O(B::Nodes), R), (O(B::Bonds), R), (O(B::Topo), W), (O(B::Islands), W), (O(B::Lists), W), (O(B::Report), W), (O(B::Args), W)];
/// `blast_motion.slang` (the rigid-mode frames).
pub const MOTION: [(Slot, Access); 7] = [(O(B::Params), U), (O(B::Islands), W), (O(B::Nodes), W), (O(B::Refs), R), (O(B::Bonds), R), (O(B::Lists), R), (O(B::Motion), W)];
/// `blast_fracture.slang` (the fracture's breaks in, its loads, its breaks out).
pub const FRACTURE: [(Slot, Access); 11] = [(O(B::Params), U), (Slot::FractureWork, W), (Slot::FractureAtom, W), (Slot::FractureFrames, R), (Slot::EngineBodies, R), (Slot::FractureLoads, R), (O(B::NodeFrame), R), (O(B::Accel), W), (O(B::Bonds), W), (O(B::Topo), W), (O(B::X), W)];
/// `blast_virial.slang` (the bonds' virial for crushing).
pub const VIRIAL: [(Slot, Access); 9] = [(O(B::Params), U), (O(B::Nodes), R), (O(B::Refs), R), (O(B::Bonds), R), (O(B::X), R), (O(B::Stiffness), R), (O(B::Centroids), R), (O(B::NodeFrame), R), (Slot::CrushRw, W)];
/// `blast_view.slang` (the stress view).
pub const VIEW: [(Slot, Access); 6] = [(O(B::Params), U), (O(B::Bonds), R), (O(B::Out), R), (O(B::Geometry), R), (O(B::Materials), R), (O(B::View), W)];
/// `blast_native_wide.slang` (the large islands' solve).
pub const WIDE: [(Slot, Access); 14] = [(O(B::Params), U), (O(B::Islands), W), (O(B::Nodes), R), (O(B::Refs), R), (O(B::Bonds), W), (O(B::Accel), R), (O(B::X), W), (O(B::Scratch), W), (O(B::Report), W), (O(B::Lists), R), (O(B::Stiffness), R), (O(B::Wide), W), (O(B::WideMeta), W), (O(B::Args), R)];
/// `blast_wide_gate.slang`.
pub const WIDE_GATE: [(Slot, Access); 4] = [(O(B::Params), U), (O(B::Wide), R), (O(B::WideMeta), R), (O(B::WideDispatch), W)];

/// A storage buffer made from `v` (stress-gpu `Gpu::storage`: at least 16 bytes).
fn storage<T: bytemuck::Pod>(buf: Buffer, label: &'static str, v: &[T]) -> BufferSpec<Buffer> {
    let mut bytes: Vec<u8> = bytemuck::cast_slice(v).to_vec();
    if bytes.len() < 16 {
        bytes.resize(16, 0);
    }
    BufferSpec { buf, label, size: bytes.len() as u64, kind: Kind::Storage, init: Init::Bytes(bytes) }
}

/// The solver's own buffers for `graph` (in [`Buffer::SOLVER`] order).
pub fn solver(graph: &BlastGraph, materials: &[BlastMaterial]) -> Vec<BufferSpec<Buffer>> {
    let (n, m) = (graph.node_count(), graph.bond_count());
    let mut nodes = vec![NodeGpu::default(); n.max(1)];
    let mut refs = Vec::new();
    for i in 0..n {
        let begin = refs.len() as u32;
        for &(j, second) in &graph.node_refs[graph.node_begin[i]..graph.node_begin[i + 1]] {
            refs.push(j as u32 | if second { REF_SECOND } else { 0 });
        }
        nodes[i] = NodeGpu { w_ang: graph.weight[i].ang as f32, w_lin: graph.weight[i].lin as f32, ref_begin: begin, ref_end: refs.len() as u32, position: f4(graph.nodes[i].position * (1.0 / graph.length_scale)) };
    }
    let mut bonds = vec![BondGpu::default(); m.max(1)];
    let mut geometry = vec![[0.0f32; 4]; 2 * m.max(1)];
    for (j, b) in graph.bonds.iter().enumerate() {
        bonds[j] = BondGpu { n0: b.nodes[0] as u32, n1: b.nodes[1] as u32, s: graph.col_scale[j] as f32, health: b.area.max(0.0) as f32, o0: f4(graph.offset0[j]), o1: f4(graph.offset1[j]) };
        let nrm = graph.normal[j];
        geometry[2 * j] = [nrm.x as f32, nrm.y as f32, nrm.z as f32, graph.node_distance[j] as f32];
        geometry[2 * j + 1] = [b.area as f32, f32::from_bits(b.material as u32), 0.0, 0.0];
    }
    let mut material_rows: Vec<[f32; 4]> = materials
        .iter()
        .flat_map(|m| {
            [
                [m.compression_elastic as f32, m.compression_fatal as f32, m.tension_elastic as f32, m.tension_fatal as f32],
                [m.shear_elastic as f32, m.shear_fatal as f32, m.residual_area_fraction as f32, 0.0],
                [m.shear_friction as f32, m.shear_capacity_limit as f32, 0.0, 0.0],
            ]
        })
        .collect();
    if material_rows.is_empty() {
        material_rows = vec![[0.0; 4]; 3];
    }
    // The islands are built before the first solve (a pending rebuild).
    let mut topo = vec![0u32; topo_total(n.max(1)) + 5];
    topo[topo_total(n.max(1)) + 4] = 1;
    let params = bytemuck::bytes_of(&Params::default()).to_vec();
    let params_len = params.len().next_multiple_of(16);
    let mut params = params;
    params.resize(params_len, 0);
    vec![
        BufferSpec { buf: Buffer::Params, label: "blast params", size: params.len() as u64, kind: Kind::Uniform, init: Init::Bytes(params) },
        storage(Buffer::Islands, "blast islands", &vec![[0u32; 4]; n.max(1) * (1 + FRAME_ROWS)]),
        storage(Buffer::Nodes, "blast nodes", &nodes),
        storage(Buffer::Refs, "blast refs", &if refs.is_empty() { vec![0u32] } else { refs }),
        storage(Buffer::Bonds, "blast bonds", &bonds),
        storage(Buffer::Accel, "blast accel", &vec![[0.0f32; 4]; 2 * n.max(1)]),
        storage(Buffer::X, "blast x", &vec![[0.0f32; 4]; 2 * m.max(1)]),
        storage(Buffer::Scratch, "blast scratch", &vec![[0.0f32; 4]; NODE_VECTORS.max(native_node_vectors(graph)) * n.max(1) + 2 * m.max(1)]),
        storage(Buffer::Report, "blast report", &vec![[0u32; 4]; n.max(1)]),
        storage(Buffer::Lists, "blast lists", &vec![0u32; (n + m).max(1)]),
        storage(Buffer::Topo, "blast topology", &topo),
        storage(Buffer::Args, "blast args", &[0u32; ARGS_BYTES as usize / 4]),
        BufferSpec { buf: Buffer::Dispatch, label: "blast dispatch", size: ARGS_BYTES, kind: Kind::Indirect, init: Init::Zeroed },
        storage(Buffer::Geometry, "blast geometry", &geometry),
        storage(Buffer::Materials, "blast materials", &material_rows),
        storage(Buffer::Out, "blast out", &vec![[0.0f32; 4]; 4 * m.max(1)]),
        storage(Buffer::Stiffness, "blast stiffness", &stiffness_rows(graph)),
        storage(Buffer::Sections, "blast sections", &section_rows(graph)),
    ]
}

/// The native solve's rigid-mode frames' words.
pub fn motion(graph: &BlastGraph) -> BufferSpec<Buffer> {
    storage(Buffer::Motion, "blast motion", &vec![[0.0f32; 4]; MOTION_WORDS * graph.node_count().max(1)])
}

/// The wide solve of islands over `min` nodes: its rows and blocks (the params') and its
/// buffers ([`Buffer::Wide`], [`Buffer::WideMeta`], [`Buffer::WideDispatch`]).
#[derive(Clone, Debug)]
pub struct WideSetup {
    pub min: u32,
    pub rows: u32,
    pub blocks: u32,
    pub buffers: [BufferSpec<Buffer>; 3],
}

pub fn wide(graph: &BlastGraph, min: u32) -> WideSetup {
    let (n, m) = (graph.node_count().max(1), graph.bond_count().max(1));
    let rows = (n as u32 / min.max(1)) + 1;
    let blocks = (n.max(m).div_ceil(WIDE_THREADS) + 1) as u32;
    let words = (rows * WIDE_ROW_WORDS + rows * blocks * WIDE_PARTIAL) as usize;
    let buffers = [
        storage(Buffer::Wide, "blast wide", &vec![[0.0f32; 4]; words]),
        storage(Buffer::WideMeta, "blast wide meta", &vec![0u32; (WIDE_META_ROWS + rows) as usize]),
        BufferSpec { buf: Buffer::WideDispatch, label: "blast wide dispatch", size: WIDE_DISPATCH_BYTES, kind: Kind::IndirectStorage, init: Init::Zeroed },
    ];
    WideSetup { min, rows, blocks, buffers }
}

/// The solver's buffers in the fracture's frame: each node's frame (position, mass;
/// effective inertia; then its chunk loads), the bonds' centroids, the stress view.
pub fn frame(graph: &BlastGraph) -> [BufferSpec<Buffer>; 3] {
    let node_frame: Vec<[f32; 4]> = graph
        .nodes
        .iter()
        .flat_map(|n| {
            let mut rows = [[0.0f32; 4]; NODE_FRAME];
            rows[0] = [n.position.x as f32, n.position.y as f32, n.position.z as f32, n.mass as f32];
            rows[1][0] = n.effective_inertia() as f32;
            rows
        })
        .collect();
    let centroids: Vec<[f32; 4]> = graph.bonds.iter().map(|b| f4(b.centroid)).collect();
    [
        storage(Buffer::NodeFrame, "blast node frame", &if node_frame.is_empty() { vec![[0.0f32; 4]] } else { node_frame }),
        storage(Buffer::Centroids, "blast bond centroids", &if centroids.is_empty() { vec![[0.0f32; 4]] } else { centroids }),
        storage(Buffer::View, "blast stress view", &vec![0u32; graph.node_count().max(1)]),
    ]
}

/// A module's slots as the host's binding kinds (a const table's accesses).
pub const fn access<const N: usize>(table: [(Slot, Access); N]) -> [Access; N] {
    let mut out = [Access::Uniform; N];
    let mut i = 0;
    while i < N {
        out[i] = table[i].1;
        i += 1;
    }
    out
}

/// A module's binding table (`plan::Module`): which buffer each slot takes; `None` for a
/// module not the stress solver's.
pub fn table(m: crate::plan::Module) -> Option<&'static [(Slot, Access)]> {
    use crate::plan::Module as M;
    Some(match m {
        M::BlastCgls => &CGLS,
        M::BlastNative => &NATIVE,
        M::BlastMaterial => &MATERIAL,
        M::BlastTopology => &TOPOLOGY,
        M::BlastMotion => &MOTION,
        M::BlastFracture => &FRACTURE,
        M::BlastVirial => &VIRIAL,
        M::BlastView => &VIEW,
        M::BlastNativeWide => &WIDE,
        M::BlastWideGate => &WIDE_GATE,
        M::Fracture | M::FractureLog | M::Coupling => return None,
    })
}
