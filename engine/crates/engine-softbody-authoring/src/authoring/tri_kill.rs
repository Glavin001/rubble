//! Which collision triangles can outlive the structure they stand for (static analysis of
//! a loaded vehicle; `engine/docs/measurements/ghost-triangles.md`).
//!
//! A collision triangle is a surface between its three nodes. It stands for the structure
//! that holds those nodes together, so it must stop existing when that structure lets
//! go: otherwise a torn-off part drags an invisible, unbreakable sheet behind it (the
//! generated sedan's triangles 98-122 stretched to 363 m across the mountain's pile,
//! `measurements/mountain20-spikes.md`).
//!
//! An edge (p, q) of a triangle is **covered** when p and q cannot come apart without the
//! triangle dying: every way of separating them breaks a beam whose break kills the
//! triangle (one of its kill beams, or any beam of a kill beam's break group, which sets
//! the group off), or needs a beam that never breaks to break. In graph terms: p and q
//! are connected through beams that hold in tension and never break, and the triangle's
//! kill set ([`kill_set`]). An edge that is not covered can separate with the triangle
//! alive: a ghost.
//!
//! What holds in tension, and what can break: `engine_softbody::explicit_tri_detach`'s
//! [`holds`] and [`breakable`]. A SUPPORT beam in the kill set still kills the triangle once
//! stretched past its long bound, so it covers its own edge when that bound is finite.
//!
//! This is JBeam's rule alone (spec §18, the kill list): it ignores Rubble's detach
//! conditions (§18.5), which `explicit_tri_detach::audit` checks.

use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitKind};
use std::collections::HashSet;

/// A JBeam SUPPORT kill beam covers its edge when it breaks within this length (m).
pub const SUPPORT_COVER_M: f32 = 10.0;

pub use engine_softbody::explicit_tri_detach::{breakable, holds};

/// Every beam whose break kills triangle `t`: its kill beams and every member of their
/// break groups (a member's break sets the group off, breaking the kill beam).
pub fn kill_set(s: &ExplicitBeams, t: usize) -> HashSet<usize> {
    let kills: Vec<usize> = s
        .tri_breaks
        .get(t)
        .map(|l| {
            l.iter()
                .filter(|&&j| j != u32::MAX)
                .map(|&j| j as usize)
                .collect()
        })
        .unwrap_or_default();
    let groups: HashSet<i32> = kills
        .iter()
        .map(|&j| s.beams[j].group.abs())
        .filter(|&g| g != 0)
        .collect();
    let mut set: HashSet<usize> = kills.into_iter().collect();
    for (j, b) in s.beams.iter().enumerate() {
        if b.group != 0 && groups.contains(&b.group.abs()) {
            set.insert(j);
        }
    }
    set
}

fn find(p: &mut [u32], mut x: u32) -> u32 {
    while p[x as usize] != x {
        p[x as usize] = p[p[x as usize] as usize];
        x = p[x as usize];
    }
    x
}

/// One triangle's audit.
#[derive(Clone, Debug)]
pub struct TriAudit {
    pub tri: usize,
    pub nodes: [u32; 3],
    /// Its kill beams (the loader's list, [`ExplicitBeams::tri_breaks`]).
    pub kills: Vec<u32>,
    /// Edges that can separate with the triangle alive.
    pub open: Vec<(u32, u32)>,
}

/// Every collision triangle with an edge that is not covered (see the module).
pub fn ghosts(s: &ExplicitBeams) -> Vec<TriAudit> {
    let n = s.nodes.len();
    // Beams that hold and never break: the same union for every triangle.
    let mut base: Vec<u32> = (0..n as u32).collect();
    for j in 0..s.beams.len() {
        if holds(s, j) && !breakable(s, j) {
            let (a, b) = (s.beams[j].a, s.beams[j].b);
            let (ra, rb) = (find(&mut base, a), find(&mut base, b));
            base[ra as usize] = rb;
        }
    }
    let mut out = Vec::new();
    for t in 0..s.triangles.len() {
        let set = kill_set(s, t);
        let mut p = base.clone();
        let mut direct: HashSet<(u32, u32)> = HashSet::new();
        for &j in &set {
            let b = &s.beams[j];
            if holds(s, j) {
                let (ra, rb) = (find(&mut p, b.a), find(&mut p, b.b));
                p[ra as usize] = rb;
            } else if matches!(b.kind, ExplicitKind::Support | ExplicitKind::JbeamSupport)
                && b.long_bound < SUPPORT_COVER_M
            {
                direct.insert((b.a.min(b.b), b.a.max(b.b)));
            }
        }
        let nodes = s.triangles[t].nodes;
        let mut open = Vec::new();
        for (a, b) in [
            (nodes[0], nodes[1]),
            (nodes[1], nodes[2]),
            (nodes[2], nodes[0]),
        ] {
            if direct.contains(&(a.min(b), a.max(b))) {
                continue;
            }
            if find(&mut p, a) != find(&mut p, b) {
                open.push((a, b));
            }
        }
        if !open.is_empty() {
            out.push(TriAudit {
                tri: t,
                nodes,
                kills: s
                    .tri_breaks
                    .get(t)
                    .map(|l| l.iter().copied().filter(|&j| j != u32::MAX).collect())
                    .unwrap_or_default(),
                open,
            });
        }
    }
    out
}
