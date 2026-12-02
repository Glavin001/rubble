//! The rigid coupling's per-vehicle records (`slang/kernels/explicit_beams_rigid.slang`)
//! from a CPU [`ProxySet`], and back: shared by every explicit-beams host built with
//! coupling room ([`super::CouplingLayout`]). The World side (the passes of
//! `vehicle_coupling.slang` around the rigid step and the explicit frame): [`world`].

pub mod census;
pub mod world;

use super::CouplingLayout;
use engine_softbody::explicit_rigid::{ProxyGeom, ProxySet};
use glam::{Quat, Vec3};

fn f4(x: f32, y: f32, z: f32, w: f32) -> [u32; 4] {
    [x.to_bits(), y.to_bits(), z.to_bits(), w.to_bits()]
}

fn q4(q: Quat) -> [u32; 4] {
    f4(q.x, q.y, q.z, q.w)
}

/// The parameter word of the count's records (the kernel's `gP.cplRec`,
/// `explicit_beams_rigid_count.slang` cplRecAt; 0: none): gNext per node
/// [`CPL_REC_WORDS`] words, after every other region. Lossless: the node phase runs the
/// contact for the shapes the count found, in the same order, bit for bit.
pub const W_CPL_REC: usize = 111;
/// Words a node (the kernel's CPL_REC_WORDS: 1 + 4 · CPL_REC_CAP).
pub const CPL_REC_WORDS: usize = 13;

/// The records' region at the end of gNext (`next_len` words so far) for a fleet with
/// coupling room: its first word (0 without coupling).
pub fn records_alloc(coupling: bool, nodes: usize, next_len: &mut usize) -> u32 {
    if !coupling {
        return 0;
    }
    let at = *next_len as u32;
    *next_len += CPL_REC_WORDS * nodes;
    at
}

/// A fixture saved before the records (its word 0, with coupling room): the region added
/// at the end of its gNext, zero (no record: the first count writes them). Returns the
/// layout's records word, for [`records_on`].
pub fn pad_records(layout: &mut super::ExplicitLayout, bindings: &mut [Vec<u8>]) -> u32 {
    if layout.coupling.is_none() || layout.words[W_CPL_REC] != 0 {
        return layout.words[W_CPL_REC];
    }
    let next = &mut bindings[super::BIND_NEXT as usize];
    let mut len = next.len() / 4;
    layout.words[W_CPL_REC] = records_alloc(true, layout.total[0] as usize, &mut len);
    next.resize(4 * len, 0);
    layout.words[W_CPL_REC]
}

/// A fixture's planner words from before the records (word 0): on, as a new upload's.
pub fn records_on(words: &mut [u32], rec: u32) {
    if words[W_CPL_REC] == 0 {
        words[W_CPL_REC] = rec;
    }
}

/// Shape kind codes (the kernel's CPL_*).
pub const CPL_BOX: u32 = 0;
pub const CPL_SPHERE: u32 = 1;
pub const CPL_CAPSULE: u32 = 2;
pub const CPL_HULL: u32 = 3;

/// A vehicle's coupling records for `set` (its window start: call
/// [`ProxySet::begin_window`] first, which sets the moments' reference points).
pub fn proxy_records(layout: &CouplingLayout, set: &ProxySet) -> Result<Vec<[u32; 4]>, String> {
    let cap = layout.cap;
    if set.bodies.len() > cap.bodies as usize || set.shapes.len() > cap.shapes as usize {
        return Err(format!(
            "explicit coupling: {} bodies and {} shapes, room for {} and {}",
            set.bodies.len(),
            set.shapes.len(),
            cap.bodies,
            cap.shapes
        ));
    }
    let mut recs = vec![[0u32; 4]; layout.recs() as usize];
    let mut planes = 0u32;
    for (j, b) in set.bodies.iter().enumerate() {
        let at = 1 + j * CouplingLayout::BODY_RECS as usize;
        recs[at] = f4(b.pos.x, b.pos.y, b.pos.z, b.inv_mass);
        recs[at + 1] = q4(b.rot);
        recs[at + 2] = f4(b.vel.x, b.vel.y, b.vel.z, b.share);
        let w = f4(b.ang_vel.x, b.ang_vel.y, b.ang_vel.z, 0.0);
        recs[at + 3] = [w[0], w[1], w[2], b.body];
        recs[at + 4] = f4(b.inv_inertia.x, b.inv_inertia.y, b.inv_inertia.z, 0.0);
    }
    let shape0 = 1 + (cap.bodies * CouplingLayout::BODY_RECS) as usize;
    let plane0 = shape0 + (cap.shapes * CouplingLayout::SHAPE_RECS) as usize;
    for (k, s) in set.shapes.iter().enumerate() {
        let at = shape0 + k * CouplingLayout::SHAPE_RECS as usize;
        let mut hull_counts = 0u32;
        let (kind, p, radius, span) = match &s.geom {
            ProxyGeom::Box { half } => (CPL_BOX, [half.x, half.y, half.z], half.length(), 0),
            ProxyGeom::Sphere { radius } => (CPL_SPHERE, [*radius, 0.0, 0.0], *radius, 0),
            ProxyGeom::Capsule { radius, half_len } => {
                (CPL_CAPSULE, [*radius, *half_len, 0.0], radius + half_len, 0)
            }
            ProxyGeom::Hull { planes: list, radius } => {
                // With its vertices and edges known (the surface contact's), they follow
                // the planes: vertices, then edges four to a record (a | b << 8).
                let geom = s.hull_geometry_known();
                let extra = geom.map_or(0, |(v, e)| v.len() + e.len().div_ceil(4));
                if planes as usize + list.len() + extra > cap.planes as usize || list.len() > 0xFFFF {
                    return Err(format!("explicit coupling: more than {} hull planes", cap.planes));
                }
                for (i, &(n, d)) in list.iter().enumerate() {
                    recs[plane0 + planes as usize + i] = f4(n.x, n.y, n.z, d);
                }
                let span = planes | (list.len() as u32) << 16;
                let mut at = plane0 + planes as usize + list.len();
                if let Some((verts, edges)) = geom {
                    for v in verts {
                        recs[at] = f4(v.x, v.y, v.z, 0.0);
                        at += 1;
                    }
                    for (k, e) in edges.iter().enumerate() {
                        recs[at + k / 4][k % 4] = e[0] | e[1] << 8;
                    }
                    hull_counts = (verts.len() as u32) | (edges.len() as u32) << 8;
                }
                planes += (list.len() + extra) as u32;
                (CPL_HULL, [0.0; 3], *radius, span)
            }
        };
        recs[at] = [kind, s.body, s.collider, span];
        recs[at + 1] = f4(s.local_pos.x, s.local_pos.y, s.local_pos.z, p[0]);
        recs[at + 2] = q4(s.local_rot);
        recs[at + 3] = f4(p[1], p[2], radius + 0.01, 0.0);
        recs[at + 3][3] = hull_counts;
        recs[at + 4] = f4(0.0, 0.0, 0.0, 0.0);
        recs[at + 5] = f4(0.0, 0.0, 0.0, 0.0);
        recs[at + 6] = f4(s.reference.x, s.reference.y, s.reference.z, 0.0);
        let _ = s.chunk;
    }
    recs[0] = [set.bodies.len() as u32, set.shapes.len() as u32, planes, 0];
    Ok(recs)
}

/// Read vehicle `v`'s proxies back into `set` from its gMisc records (`words`: the
/// `layout.recs()` records from `layout.vehicle(v)`, as u32): the bodies' state, each
/// shape's window impulse, moment and peak.
pub fn decode_proxies(layout: &CouplingLayout, words: &[u32], set: &mut ProxySet) {
    let rec = |i: usize| -> [f32; 4] {
        let w = &words[i * 4..i * 4 + 4];
        [f32::from_bits(w[0]), f32::from_bits(w[1]), f32::from_bits(w[2]), f32::from_bits(w[3])]
    };
    for (j, b) in set.bodies.iter_mut().enumerate() {
        let at = 1 + j * CouplingLayout::BODY_RECS as usize;
        let r0 = rec(at);
        let r1 = rec(at + 1);
        let r2 = rec(at + 2);
        let r3 = rec(at + 3);
        b.pos = Vec3::new(r0[0], r0[1], r0[2]);
        b.rot = Quat::from_xyzw(r1[0], r1[1], r1[2], r1[3]);
        b.vel = Vec3::new(r2[0], r2[1], r2[2]);
        b.ang_vel = Vec3::new(r3[0], r3[1], r3[2]);
    }
    let shape0 = 1 + (layout.cap.bodies * CouplingLayout::BODY_RECS) as usize;
    for (k, s) in set.shapes.iter_mut().enumerate() {
        let at = shape0 + k * CouplingLayout::SHAPE_RECS as usize;
        let i = rec(at + 4);
        let m = rec(at + 5);
        s.impulse = Vec3::new(i[0], i[1], i[2]);
        s.peak = i[3];
        s.moment = Vec3::new(m[0], m[1], m[2]);
    }
}
