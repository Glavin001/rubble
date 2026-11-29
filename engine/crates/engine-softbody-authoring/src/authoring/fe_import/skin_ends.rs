//! The car's ends first: where a part's paint faces forward ahead of the front axle (or
//! rearward behind the rear axle) and leads every node of the part near it, a surface node
//! there, farthest-ahead paint first ([`super::skin_surface::surface_nodes`] spends a part's
//! allowance here before it fills gaps elsewhere; the front end only, unless
//! `FE_SKIN_ENDS=both`: at the rear the room went to the rear bumper's end and left its side
//! flat, B3).
//!
//! A wall, a pole or another car meets the paint at the car's ends first; the paint is bound
//! to its part's nodes and keeps its offset from them, so paint that leads its nodes by `l`
//! goes `l` into what it hits (S11: the Camry's bumper cover 5-9 cm ahead of the nodes on its
//! beam, the Yaris's lower front 10 cm). A sample's **lead** is how far it lies ahead of the
//! most forward node of its part within [`LEAD_REACH`] across the car (in x and y); a node is
//! placed at the sample of greatest lead until every end sample's lead is at most
//! [`LEAD_TOL`] or no sample left can take one (a node within the least beam length, under
//! the ground clearance).

use glam::DVec3;

/// An end sample faces along the car this much (its outward normal's |z|, 60°).
pub const END_COS: f64 = 0.5;
/// The nodes that lead a sample lie within this across the car (m): a bumper's face 0.4 m
/// tall needs a row of nodes along each edge.
pub const LEAD_REACH: f64 = 0.2;
/// The lead left (m): the skin's own on-surface tolerance (rulebook C10, 3 cm).
pub const LEAD_TOL: f64 = 0.03;

/// The car's ends: ahead of `zf` facing forward (+1) or behind `zr` facing back (-1).
pub fn end_of(p: DVec3, n: DVec3, zf: f64, zr: f64) -> f64 {
    if p.z > zf && n.z >= END_COS {
        1.0
    } else if p.z < zr && n.z <= -END_COS {
        -1.0
    } else {
        0.0
    }
}

/// The lead of a sample at `p` facing end `e` over `nodes` (f64::MAX with none in reach).
pub fn lead(p: DVec3, e: f64, nodes: &[DVec3]) -> f64 {
    nodes
        .iter()
        .filter(|q| (q.x - p.x).hypot(q.y - p.y) <= LEAD_REACH)
        .map(|q| e * (p.z - q.z))
        .fold(f64::MAX, f64::min)
}

/// The end samples' places for new nodes, in order (see the module docs). `cand`: the
/// candidate samples (position, outward normal); `own`: which are the part's own steel or
/// cover (the only end places); `have`: the part's nodes; `ok(q)`: whether
/// a node may go at `q`; `both(q)`: the node's places (with its mirror image on a symmetric
/// part). Returns the samples' indices.
#[allow(clippy::too_many_arguments)]
pub fn place(cand: &[(DVec3, DVec3)], own: &[bool], have: &[DVec3], zf: f64, zr: f64, ok: &dyn Fn(DVec3, &[DVec3]) -> bool, both: &dyn Fn(DVec3) -> Vec<DVec3>, most: usize) -> Vec<usize> {
    let ends: Vec<(usize, f64)> = cand.iter().enumerate().filter(|(i, _)| own[*i]).map(|(i, (p, n))| (i, end_of(*p, *n, zf, zr))).filter(|x| x.1 != 0.0).collect();
    let mut nodes: Vec<DVec3> = have.to_vec();
    let mut tried = vec![false; cand.len()];
    let mut out = Vec::new();
    while out.len() < most {
        // the greatest lead, farthest along the car first on ties, then the lower index
        let best = ends
            .iter()
            .filter(|(i, _)| !tried[*i])
            .map(|&(i, e)| (i, lead(cand[i].0, e, &nodes), e * cand[i].0.z))
            .filter(|x| x.1 > LEAD_TOL)
            .max_by(|a, b| a.1.total_cmp(&b.1).then(a.2.total_cmp(&b.2)).then(b.0.cmp(&a.0)));
        let Some((i, _, _)) = best else { break };
        tried[i] = true;
        let q = cand[i].0;
        if !ok(q, &nodes) {
            continue;
        }
        nodes.extend(both(q));
        out.push(i);
    }
    out
}
