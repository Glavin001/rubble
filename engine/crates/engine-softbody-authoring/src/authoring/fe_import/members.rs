//! Members first (rulebook N10, "the body as a shell"): where the body's and frame's nodes go
//! before the farthest-point sample fills the rest.
//!
//! Priority, highest first (the seeds of [`super::nodes::fps`], taken in this order until the
//! group's budget is spent):
//! 1. the hardware and suspension sites (mounts stay where the FE joins are);
//! 2. **members**: at cuts across the car every [`MEMBER_BAY`], each closed cell of the
//!    group's steel of at least [`super::strength_wire::MEMBER_CHORD_MIN`] (rails, sills,
//!    rockers, pillars, cross members, roof rails, a tunnel) gets two nodes on its walls at
//!    diagonally opposite corners of its section (outboard-low and inboard-high), so that a
//!    chord runs along the member between bays and the member has depth (a node off the
//!    plane of its neighbours: B3); strongest cells first;
//! 3. the farthest-point sample over the group's surface (weighted by crease, junction,
//!    steel and the outer surface: [`super::nodes`]).
//!
//! The generator's rule this ports (`engine-softbody-authoring` gen2 `rig.rs`): nodes on the
//! feature lines and the members' edges, panels with real depth. Deterministic: cuts in
//! order along the car, cells sorted by force then position.

use super::classify::{Classification, Kind};
use super::cut::{CutIndex, CutOptions, Plane};
use super::strength::pieces;
use super::strength_wire::{part_shapes, window, MEMBER_CHORD_MIN};
use glam::DVec3;

/// Spacing of the member cuts along the car (m): a node pair per member per bay. N9's body
/// spacing band is 0.16-0.22 m nearest-neighbour; a member's bay is about twice that, the
/// surface sample filling between.
pub const MEMBER_BAY: f64 = 0.40;
/// The members' seeds take at most this share of a group's node count (units: an off-centre
/// node of a symmetric group and its image count two); the rest covers the surface.
pub const MEMBER_SHARE: f64 = 0.5;

/// The first seeds of `m` whose units (a seed off the centre plane counts two, its image)
/// stay within `most`, dropping a seed within [`super::nodes::MIN_SEP`] of one kept.
pub fn within(m: Vec<DVec3>, most: usize) -> Vec<DVec3> {
    let mut kept: Vec<DVec3> = Vec::new();
    let mut units = 0;
    for p in m {
        let q = DVec3::new(p.x.abs(), p.y, p.z);
        if kept.iter().any(|k| k.distance(q) < super::nodes::MIN_SEP) {
            continue;
        }
        let u = if q.x.abs() < super::nodes::SNAP { 1 } else { 2 };
        if units + u > most {
            break;
        }
        units += u;
        kept.push(q);
    }
    kept
}

/// Each group's member seeds (empty but for the body and frame), strongest first.
pub fn seeds(cls: &Classification, index: &CutIndex) -> Vec<Vec<DVec3>> {
    let np = index.mesh.part_steel.len();
    let masks: Vec<Vec<bool>> = cls
        .groups
        .iter()
        .map(|g| {
            let mut m = vec![false; np];
            for &p in &g.parts {
                m[p] = true;
            }
            for &p in &g.joined {
                m[p] = false;
            }
            m
        })
        .collect();
    let mut out = vec![Vec::new(); cls.groups.len()];
    let Some(w) = window(cls, index, &masks) else { return out };
    // members along the car (the window's parts) and across it (cross members: parts whose
    // steel runs along x)
    let across: Vec<bool> = part_shapes(index).into_iter().map(|a| a.through(DVec3::X) && !a.through(DVec3::Z)).collect();
    let along = CutOptions { half: w.half, tol: super::cut::DEFAULT_TOL, connected: false, parts: Some(&w.mask) };
    let span = |lo: f64, hi: f64| -> Vec<f64> {
        let n = ((hi - lo) / MEMBER_BAY).round().max(1.0) as usize;
        (0..=n).map(|k| lo + 0.5 * MEMBER_BAY + (hi - lo - MEMBER_BAY).max(0.0) * k as f64 / n as f64).collect()
    };
    let body = &cls.groups[0];
    let hm = (0.5 * (body.hi.z - body.lo.z) + 0.1).max(w.half[1]);
    let half_x = [hm, hm];
    let cross = CutOptions { half: half_x, tol: super::cut::DEFAULT_TOL, connected: false, parts: Some(&across) };
    for (g, gr) in cls.groups.iter().enumerate() {
        if !matches!(gr.kind, Kind::Body | Kind::Frame) {
            continue;
        }
        let mut cells: Vec<(f64, DVec3, DVec3)> = Vec::new();
        let mut cut = |pl: Plane, o: &CutOptions| {
            for p in pieces(index, &index.cut(&pl, o)) {
                if !(p.cell && masks[g][p.part] && p.force_n >= MEMBER_CHORD_MIN) {
                    continue;
                }
                let cs = [pl.at([p.lo[0], p.lo[1]]), pl.at([p.hi[0], p.lo[1]]), pl.at([p.hi[0], p.hi[1]]), pl.at([p.lo[0], p.hi[1]])];
                let pick = |f: &dyn Fn(DVec3) -> f64| cs.iter().copied().max_by(|a, b| f(*a).total_cmp(&f(*b))).unwrap();
                cells.push((p.force_n, pick(&|q| q.x.abs() - q.y), pick(&|q| q.y - q.x.abs())));
            }
        };
        for z in span(w.z[0], w.z[1]) {
            cut(Plane::new(DVec3::new(w.c[0], w.c[1], z), DVec3::Z), &along);
        }
        // a symmetric body: the cross members' cuts on the left half and the centre plane
        for x in span(0.0, body.hi.x.max(-body.lo.x)) {
            cut(Plane::new(DVec3::new(x - 0.5 * MEMBER_BAY, w.c[1], 0.5 * (body.lo.z + body.hi.z)), DVec3::X), &cross);
        }
        cells.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.z.total_cmp(&b.1.z)).then(a.1.x.total_cmp(&b.1.x)).then(a.1.y.total_cmp(&b.1.y)));
        for (_, a, b) in cells {
            out[g].push(a);
            out[g].push(b);
        }
    }
    out
}
