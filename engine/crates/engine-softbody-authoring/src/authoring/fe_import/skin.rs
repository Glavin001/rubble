//! The collision skin: one patch per physics part (body, frame, each closure, each bumper)
//! on the car's real outer surface.
//!
//! 1. The outer surface from the FE triangles ([`super::skin_surface`]): what is seen from
//!    outside the whole car from the side or above, per part, glass with the part that
//!    carries it (glass stands in as skin, as on the generated cars).
//! 2. A part's skin nodes: its colliding nodes (not rigidifiers) within [`ON_SURFACE`] of
//!    its own outer surface and no farther from it than from another part's (a body node
//!    under a door's edge is the door's place). Lumps, hubs and wheels get no skin.
//! 3. Each part's patch ([`super::skin_mesh`]): the restricted Delaunay triangulation of its
//!    skin nodes on its own outer surface, wound outward, small holes filled. The parts'
//!    patches share no node: a door's outline is an opening of the body's patch and the door
//!    has its own, the shut gap between them as the nodes stand.
//! 4. The lint's own skin rules run on the draft ([`super::skin_checks`]); while a hard one
//!    fails, the skin node it names that is the worst placed (a body or frame node before a
//!    closure's, then the farthest from its surface) is left out and the patches made
//!    again, at most [`REPAIRS`] times. If the rules still fail, the whole skin falls back to
//!    the convex hull ([`super::skin_hull`], v1), reported.
//!
//! The v1 hull is built first and measured the same way, so the report says what the
//! surface skin changed (`hull_*`). `FE_SKIN=hull` keeps the hull.

use super::draft::{DTri, Draft};
use super::hardware::Site;
use super::skin_checks::{self, PartSkin};
use super::skin_mesh;
use super::skin_surface::{self, Sample};
use super::summary::{Grid, Summary};
use glam::DVec3;
use serde::Serialize;
use std::collections::BTreeSet;

/// A skin node lies within this of its part's outer surface (m; rulebook C10, 3 cm).
pub const ON_SURFACE: f64 = 0.03;
/// Nodes left out to satisfy the rules, at most.
pub const REPAIRS: usize = 80;

#[derive(Clone, Debug, Default, Serialize)]
pub struct SkinReport {
    /// "surface", or "hull" with the reason.
    pub method: String,
    pub parts: Vec<PartSkin>,
    /// Skin nodes left out by the repairs, with the rule that named them.
    pub left_out: Vec<(String, String)>,
    /// The hull's nodes left out for clearance (v1).
    pub hull_dropped: usize,
    /// Whole car: FE outer surface to any skin triangle (m), mean, p99, max; the same for
    /// the v1 hull; collision triangles of each.
    pub fe_to_skin: [f64; 3],
    pub hull_fe_to_skin: [f64; 3],
    pub triangles: usize,
    pub hull_triangles: usize,
    /// The whole skin's edge length p50 (m).
    pub edge_p50_m: f64,
    /// The hard skin rules still failing (empty: all pass).
    pub failing: Vec<String>,
    /// Glass and trim parts and the part whose skin they stand in for.
    pub glass: Vec<(String, String)>,
}

/// Each skinned group's candidate skin nodes (see the module docs), by group.
fn skin_nodes(d: &Draft, samples: &[Vec<Sample>]) -> (Vec<Vec<usize>>, Vec<f64>) {
    let grids: Vec<Option<Grid>> = samples.iter().map(|s| (!s.is_empty()).then(|| Grid::new(s.iter().map(|x| x.p).collect(), 0.05))).collect();
    let mut own = vec![f64::MAX; d.nodes.len()];
    let mut by = vec![Vec::new(); d.groups.len()];
    for (i, n) in d.nodes.iter().enumerate() {
        let g = n.group;
        if !n.contact || d.rigid.contains(&i) || !skin_surface::skinned(d.groups[g].kind) {
            continue;
        }
        let Some(gg) = &grids[g] else { continue };
        let mine = gg.dist(n.pos, 0.2);
        let other = grids.iter().enumerate().filter(|(h, _)| *h != g).filter_map(|(_, x)| x.as_ref()).map(|x| x.dist(n.pos, 0.2)).fold(f64::MAX, f64::min);
        own[i] = mine;
        if mine < ON_SURFACE && mine <= other + 0.005 {
            by[g].push(i);
        }
    }
    (by, own)
}

/// Every part's patch into `d.tris` (the skin replaced).
fn patches(d: &mut Draft, samples: &[Vec<Sample>], nodes: &[Vec<usize>], out: &BTreeSet<usize>) {
    d.tris.clear();
    for (g, ns) in nodes.iter().enumerate() {
        let ids: Vec<usize> = ns.iter().copied().filter(|i| !out.contains(i)).collect();
        if ids.len() < 3 {
            continue;
        }
        let pos: Vec<DVec3> = ids.iter().map(|&i| d.p(i)).collect();
        let p = skin_mesh::patch(&pos, &samples[g]);
        for t in p.tris {
            d.tris.push(DTri { n: t.map(|k| ids[k]), group: g, break_group: None });
        }
    }
}

/// The node to leave out of those a failing rule names.
fn worst(d: &Draft, named: &[usize], own: &[f64], out: &BTreeSet<usize>) -> Option<usize> {
    let body = |i: usize| matches!(d.groups[d.nodes[i].group].kind, super::classify::Kind::Body | super::classify::Kind::Frame);
    named
        .iter()
        .copied()
        .filter(|i| !out.contains(i) && own[*i] < f64::MAX)
        .max_by(|&a, &b| (body(a), own[a]).partial_cmp(&(body(b), own[b])).unwrap().then(a.cmp(&b)))
}

fn whole(samples: &[Vec<Sample>], d: &Draft) -> [f64; 3] {
    let all: Vec<Sample> = samples.iter().flatten().copied().collect();
    let world: Vec<[DVec3; 3]> = d.tris.iter().map(|t| t.n.map(|i| d.p(i))).collect();
    let dist = skin_checks::distances(&all, &world);
    let (a, b, c) = skin_checks::weighted(&all, &dist);
    [a, b, c]
}

/// The skin into `d.tris` (see the module docs).
/// `surface`: the outer surface per group and the stand-in parts (`skin_surface::outer_samples`).
pub fn build(d: &mut Draft, sites: &[Site], s: &Summary, surface: (Vec<Vec<Sample>>, std::collections::BTreeMap<usize, usize>)) -> SkinReport {
    let (samples, glass) = surface;
    let mut rep = SkinReport::default();
    rep.glass = glass.iter().map(|(&p, &g)| (format!("{} {}", s.model.parts[p].id, s.model.parts[p].name), d.groups[g].name.clone())).collect();
    // the v1 hull, measured
    rep.hull_dropped = super::skin_hull::build(d, sites);
    rep.hull_fe_to_skin = whole(&samples, d);
    rep.hull_triangles = d.tris.len();
    let hull_tris = std::mem::take(&mut d.tris);
    let (nodes, own) = skin_nodes(d, &samples);
    let mut out: BTreeSet<usize> = BTreeSet::new();
    let keep_hull = std::env::var("FE_SKIN").is_ok_and(|v| v == "hull");
    let mut fails = Vec::new();
    if !keep_hull {
        for _ in 0..=REPAIRS {
            patches(d, &samples, &nodes, &out);
            fails = skin_checks::failures(d);
            let Some((f, who)) = fails.first() else { break };
            let Some(i) = worst(d, who, &own, &out) else { break };
            if std::env::var("FE_SKIN_DEBUG").is_ok() {
                eprintln!("skin repair: {} {} {:?} -> leave out {}", f.rule, f.value, f.offenders, d.nodes[i].name);
            }
            out.insert(i);
            rep.left_out.push((d.nodes[i].name.clone(), f.rule.to_string()));
        }
    }
    rep.failing = fails.iter().map(|(f, _)| format!("{}: {}", f.rule, f.value)).collect();
    if keep_hull || !fails.is_empty() {
        rep.method = if keep_hull { "hull (FE_SKIN=hull)".into() } else { format!("hull: the surface skin still fails {:?}", rep.failing) };
        d.tris = hull_tris;
        rep.failing = skin_checks::failures(d).iter().map(|(f, _)| format!("{}: {}", f.rule, f.value)).collect();
    } else {
        rep.method = "surface".into();
    }
    for (g, ns) in nodes.iter().enumerate() {
        if skin_surface::skinned(d.groups[g].kind) {
            let left = ns.iter().filter(|i| out.contains(i)).count();
            let m = if rep.method == "surface" { "surface" } else { "hull" };
            rep.parts.push(skin_checks::measure(d, g, &samples[g], m, ns.len() - left, left));
        }
    }
    rep.fe_to_skin = whole(&samples, d);
    rep.triangles = d.tris.len();
    let mut e: Vec<(usize, usize)> = d.tris.iter().flat_map(|t| [(t.n[0], t.n[1]), (t.n[1], t.n[2]), (t.n[2], t.n[0])]).map(|(a, b)| (a.min(b), a.max(b))).collect();
    e.sort_unstable();
    e.dedup();
    let mut el: Vec<f64> = e.iter().map(|&(a, b)| d.len(a, b)).collect();
    el.sort_by(|a, b| a.total_cmp(b));
    rep.edge_p50_m = el.get(el.len() / 2).copied().unwrap_or(0.0);
    rep
}
