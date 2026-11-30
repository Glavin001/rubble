//! The stress solver host's writes and parameters as data (vibe-land's GPU stress solver,
//! stress-gpu `blast.rs`): a solve's parameters, those of a frame in the fracture's frame,
//! and what the host writes between solves (the parameters when they changed, the
//! accelerations, a warm start, a bond's health, a frame's chunk loads).

use crate::blast_setup::{f4, native_node_vectors, rotation_mode, topo_total, BondGpu, Buffer, Params, BOND_HEALTH, NODE_FRAME};
use crate::fracture_writes::Write;
use stress_ref::blast_bond::{AngLin, BlastGraph};
use stress_ref::math::Vec3;

/// A host's load on one chunk for one frame, in the fracture's world frame (Z up): the
/// stress solve takes `(force + impulse / dt) / mass` and `-(torque + angular_impulse / dt)
/// / inertia` on the chunk. The rigid bodies are the host's to push.
#[derive(Clone, Copy, Debug, Default)]
pub struct ChunkLoad {
    pub chunk: u32,
    pub force: Vec3,
    pub impulse: Vec3,
    pub torque: Vec3,
    pub angular_impulse: Vec3,
}

/// The parameters of a solve (`blast_common.slang` `BlastParams`); `warm` as the settings
/// allow it, once a solve has run (`has_warm_start`). `wide`: the native solve's wide path
/// (its smallest island, rows and blocks: `blast_setup::WideSetup`).
pub fn params(g: &BlastGraph, has_warm_start: bool, wide: Option<(u32, u32, u32)>, warm: bool, skip_settled: bool, dt: f64, apply_damage: bool) -> Params {
    let s = &g.settings;
    let warm = warm && s.warm_start && has_warm_start;
    Params {
        // The dispatch is sized on the GPU (`args`); this only bounds it.
        island_count: g.node_count() as u32,
        max_iterations: s.max_iterations,
        warm: warm as u32,
        skip_settled: skip_settled as u32,
        tolerance: s.tolerance as f32,
        recip_length: (1.0 / g.length_scale) as f32,
        node_count: g.node_count() as u32,
        bond_count: g.bond_count() as u32,
        linear_scale: (g.length_scale * g.mass_scale) as f32,
        angular_scale: (g.length_scale * g.length_scale * g.mass_scale) as f32,
        bend_gain_max: s.bend_gain_max as f32,
        fibres: s.fibres as u32,
        dt: dt as f32,
        damage_rate: s.damage_rate as f32,
        apply_damage: apply_damage as u32,
        force_tolerance: s.force_tolerance as f32,
        wide_min: wide.map_or(u32::MAX, |w| w.0),
        wide_rows: wide.map_or(0, |w| w.1),
        wide_blocks: wide.map_or(0, |w| w.2),
        rotation: rotation_mode(g),
        node_vectors: native_node_vectors(g) as u32,
        section_bending: (s.section_bending || !g.rotation.is_empty()) as u32,
        carry: (warm && s.carry_krylov.unwrap_or(!g.rotation.is_empty())) as u32,
        first_polynomial: s.first_preconditioner.polynomial_first(warm) as u32,
        ..Default::default()
    }
}

/// Where the solver reads the fracture's words (stress-gpu `FractureBuffers`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FractureWords {
    pub w_alive: u32,
    pub a_dirty: u32,
    pub a_counters: u32,
    pub a_events: u32,
    pub ev_broken_cap: u32,
}

/// A frame's parameters in the fracture's frame: the solve's (`p`) with gravity, the
/// fracture's words, whether chunk loads apply to it, and the crush virial's word (0: none).
pub fn frame_params(p: Params, gravity: Vec3, f: FractureWords, chunk_loads: bool, r_virial: u32) -> Params {
    let mut p = p;
    p.gravity = [gravity.x as f32, gravity.y as f32, gravity.z as f32, 0.0];
    (p.w_alive, p.a_dirty, p.a_counters) = (f.w_alive, f.a_dirty, f.a_counters);
    (p.a_events, p.ev_broken_cap) = (f.a_events, f.ev_broken_cap);
    p.chunk_loads = chunk_loads as u32;
    p.r_virial = r_virial;
    p
}

/// The parameters, written only when they changed since `written` (a steady frame writes
/// none); `written` then holds them.
pub fn params_if_changed(written: &mut Option<Params>, p: &Params) -> Option<Write<Buffer>> {
    if written.as_ref().is_some_and(|w| bytemuck::bytes_of(w) == bytemuck::bytes_of(p)) {
        return None;
    }
    *written = Some(*p);
    Some(Write::of(Buffer::Params, 0, std::slice::from_ref(p)))
}

/// Pairs of (angular, linear) as the solver's float4s.
fn ang_lin(v: &[AngLin]) -> Vec<[f32; 4]> {
    v.iter().flat_map(|v| [f4(v.ang), f4(v.lin)]).collect()
}

/// The nodes' accelerations for a solve (none written for no nodes).
pub fn accel(accel: &[AngLin]) -> Option<Write<Buffer>> {
    let a = ang_lin(accel);
    (!a.is_empty()).then(|| Write::of(Buffer::Accel, 0, &a))
}

/// A warm start: the solver variable by bond (scaled units).
pub fn solution(x: &[AngLin]) -> Option<Write<Buffer>> {
    let w = ang_lin(x);
    (!w.is_empty()).then(|| Write::of(Buffer::X, 0, &w))
}

/// A bond's health (0 breaks it, and clears its impulse), and the pending rebuild of the
/// islands before the next solve.
pub fn health(g: &BlastGraph, bond: usize, health: f64) -> Vec<Write<Buffer>> {
    let h = health.max(0.0) as f32;
    let mut out = vec![Write::of(Buffer::Bonds, (bond * std::mem::size_of::<BondGpu>() + BOND_HEALTH) as u64, &[h])];
    if !(h > 0.0) {
        out.push(Write { buf: Buffer::X, offset: (bond * 32) as u64, bytes: vec![0u8; 32] });
    }
    let dirty = 4 * (topo_total(g.node_count().max(1)) + 4) as u64;
    out.push(Write::of(Buffer::Topo, dirty, &[1u32]));
    out
}

/// Loads on chunks for the coming frame alone (`nodes` of them): the last loads' rows
/// (`loaded`) cleared, then the new ones written.
pub fn chunk_loads(nodes: usize, loaded: &[u32], loads: &[ChunkLoad]) -> Result<Vec<Write<Buffer>>, String> {
    if let Some(l) = loads.iter().find(|l| l.chunk as usize >= nodes) {
        return Err(format!("chunk load on chunk {} of {nodes}", l.chunk));
    }
    let row = |k: u32| (16 * (NODE_FRAME * k as usize + 2)) as u64;
    let mut out: Vec<Write<Buffer>> = loaded.iter().map(|&k| Write::of(Buffer::NodeFrame, row(k), &[[0.0f32; 4]; 4])).collect();
    out.extend(loads.iter().map(|l| Write::of(Buffer::NodeFrame, row(l.chunk), &[f4(l.force), f4(l.impulse), f4(l.torque), f4(l.angular_impulse)])));
    Ok(out)
}
