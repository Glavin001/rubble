//! Beams inside each group.
//!
//! **Sheet groups**: (1) a beam between two of the group's nodes (each node's 12 nearest, `FE_SHEET_NEAR` to measure another count,
//! within 1 m) wherever the group's own FE steel runs between them: seven points along it
//! each within max(0.035, min(0.08, 0.22 L)) of the group's surface. Openings (door
//! apertures, glass, the cabin) have no steel, so no beam crosses them. (2) A closure's
//! rigidifiers to all its nodes. (3) Bracing until each
//! node holds in three directions (the least eigenvalue of Σ u uᵀ over its beams at least
//! [`SPREAD_MIN`] of the trace) and is a corner of a beamed tetrahedron whose volume is over
//! 0.2 % of its longest edge cubed: braces to the group's nodes within 1 m (1.6 m when none
//! within 1 m lies off the node's plane) that are not
//! through another group's surface or glass (a sample within 4 cm of it and not of the
//! group's own), the one most along the weak direction per unit length first. (4) One
//! piece: each loose piece tied to the rest by up to 8 braces from its nodes nearest it. A symmetric group's
//! beams are mirrored (each beam's image added), a mirrored door's are its twin's.
//!
//! **Lumps and hubs**: every pair of their nodes.
//!
//! Yield: [`yield_for`], a placeholder by group and zone until the strength module sets
//! each member's from its section.

use super::classify::{Classification, Kind};
use super::coarse::BeamRole;
use super::draft::{dir_tensor, spread, Draft, MIN_BEAM};
use super::nodes::Cands;
use super::summary::Grid;
use engine_vehiclegen::crash::Zone;
use glam::DVec3;
use serde::Serialize;
use std::collections::HashMap;

/// A node's least direction spread (B3's bound is 0.02; this leaves a margin).
pub const SPREAD_MIN: f64 = 0.03;
/// A beamed tetrahedron's least volume over its longest edge cubed (B2).
pub const TETRA_MIN: f64 = 0.002;
/// Longest brace (m).
pub const BRACE_REACH: f64 = 1.0;
/// Braces that tie a loose piece of a group (a pickup's bed on its frame) to the rest.
pub const PIECE_TIES: usize = 8;
/// When nothing within [`BRACE_REACH`] lies off a node's plane (a flat sheet with no depth
/// near it), braces reach this far (m).
pub const BRACE_REACH_FLAT: f64 = 1.6;

/// A beam's yield force (N): the placeholder the strength module replaces (one place).
pub fn yield_for(kind: Kind, role: BeamRole, zone: Zone) -> Option<f64> {
    let brace = matches!(role, BeamRole::Brace);
    let base = match kind {
        Kind::Body | Kind::Frame => {
            let z = match zone {
                Zone::FrontLower => 80e3,
                Zone::FrontUpper => 50e3,
                Zone::Rear => 100e3,
                _ => 150e3,
            };
            if kind == Kind::Frame {
                2.0 * z
            } else {
                z
            }
        }
        Kind::Door | Kind::Hood | Kind::Trunk => 15e3,
        Kind::Bumper => 30e3,
        _ => return None,
    };
    Some(if brace { 0.5 * base } else { base })
}

/// A body node's crash zone by position: ahead of the front axle less 0.45 m the front
/// (below 0.6 m the lower load path), behind the rear axle plus 0.2 m the rear, else the
/// cabin.
pub fn zone_at(cls: &Classification, p: DVec3) -> Zone {
    if p.z > cls.zf - 0.45 {
        if p.y < 0.6 {
            Zone::FrontLower
        } else {
            Zone::FrontUpper
        }
    } else if p.z < cls.zr + 0.2 {
        Zone::Rear
    } else {
        Zone::Cabin
    }
}

/// A group's topology after the beams, for the report.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Topo {
    pub group: String,
    pub nodes: usize,
    pub steel: usize,
    pub braces: usize,
    pub rigidifier: usize,
    pub pieces_joined: usize,
    /// Nodes left under the spread, or in no non-flat tetrahedron.
    pub flat_nodes: Vec<String>,
    pub no_tetra: Vec<String>,
}

struct G<'a> {
    own: &'a Grid,
    foreign: Option<&'a Grid>,
    nodes: Vec<usize>,
    adj: HashMap<usize, Vec<usize>>,
}

fn samples(p: DVec3, q: DVec3) -> impl Iterator<Item = DVec3> {
    (1..8).map(move |k| p + (q - p) * (k as f64 / 8.0))
}

impl G<'_> {
    fn steel(&self, p: DVec3, q: DVec3) -> bool {
        let tol = (0.22 * p.distance(q)).clamp(0.035, 0.08);
        samples(p, q).all(|x| self.own.dist(x, tol) < tol)
    }
    fn crosses(&self, p: DVec3, q: DVec3) -> bool {
        self.foreign.is_some_and(|f| samples(p, q).any(|x| f.dist(x, 0.04) < 0.04 && self.own.dist(x, 0.04) >= 0.04))
    }
    fn add(&mut self, d: &mut Draft, a: usize, b: usize, g: usize, role: BeamRole, y: Option<f64>) -> bool {
        if d.plain(a, b, g, role, y) {
            self.adj.entry(a).or_default().push(b);
            self.adj.entry(b).or_default().push(a);
            true
        } else {
            false
        }
    }
    fn nb(&self, n: usize) -> Vec<usize> {
        self.adj.get(&n).cloned().unwrap_or_default()
    }
    fn has_tetra(&self, d: &Draft, n: usize) -> bool {
        let nb = self.nb(n);
        for (i, &a) in nb.iter().enumerate() {
            for (j, &b) in nb.iter().enumerate().skip(i + 1) {
                if !d.has(a, b) {
                    continue;
                }
                for &c in nb.iter().skip(j + 1) {
                    if c == a || !d.has(a, c) || !d.has(b, c) {
                        continue;
                    }
                    let (pn, pa, pb, pc) = (d.p(n), d.p(a), d.p(b), d.p(c));
                    let v = (pa - pn).dot((pb - pn).cross(pc - pn)).abs() / 6.0;
                    let l = [pa - pn, pb - pn, pc - pn, pb - pa, pc - pa, pc - pb].iter().map(|e| e.length()).fold(0.0, f64::max);
                    if v > TETRA_MIN * l.powi(3) {
                        return true;
                    }
                }
            }
        }
        false
    }
    fn node_spread(&self, d: &Draft, n: usize) -> (f64, DVec3) {
        spread(dir_tensor(self.nb(n).iter().map(|&m| d.p(m) - d.p(n))))
    }
    /// Brace candidates from n: group nodes within reach, not beamed, not through an opening.
    fn cands(&self, d: &Draft, n: usize, reach: f64) -> Vec<(usize, f64)> {
        self.nodes
            .iter()
            .filter(|&&m| m != n && !d.has(n, m))
            .map(|&m| (m, d.len(n, m)))
            .filter(|&(m, l)| (MIN_BEAM..=reach).contains(&l) && !self.crosses(d.p(n), d.p(m)))
            .collect()
    }
}

/// A sheet group's beams (see the module docs).
pub fn sheet(d: &mut Draft, cls: &Classification, g: usize, own: &Cands, foreign: Option<&Grid>) -> Topo {
    let kind = d.groups[g].kind;
    let start = d.beams.len();
    let nodes = d.of(g);
    let mut t = Topo { group: d.groups[g].name.clone(), nodes: nodes.len(), ..Default::default() };
    let mut gg = G { own: &own.grid, foreign, nodes: nodes.clone(), adj: HashMap::new() };
    let role = if matches!(kind, Kind::Body | Kind::Frame) { BeamRole::Structure } else { BeamRole::Panel };
    let yf = |d: &Draft, a: usize, b: usize, r: BeamRole| yield_for(kind, r, zone_at(cls, 0.5 * (d.p(a) + d.p(b))));
    if kind == Kind::Bumper && nodes.iter().any(|i| d.rigid.contains(i) && d.nodes[*i].contact) {
        // The rear wall and front face form a staggered truss. Include the
        // diagonals across the section. An end-to-end chord would cut
        // through the curved beam and bypass the local bending stations.
        for (k, &a) in nodes.iter().enumerate() {
            for &b in &nodes[k + 1..] {
                if !(MIN_BEAM..=super::bumper::web::REACH).contains(&d.len(a, b)) {
                    continue;
                }
                let web = d.rigid.contains(&a) || d.rigid.contains(&b);
                let role = if web { BeamRole::Brace } else { BeamRole::Panel };
                let y = yf(d, a, b, role);
                if gg.add(d, a, b, g, role, y) {
                    if web { t.rigidifier += 1 } else { t.steel += 1 }
                }
            }
        }
        return checked_topology(d, &gg, t);
    }
    let solid: Vec<usize> = nodes.iter().copied().filter(|i| !d.rigid.contains(i)).collect();
    for &a in &solid {
        let mut near: Vec<(f64, usize)> = solid.iter().filter(|&&b| b != a).map(|&b| (d.len(a, b), b)).filter(|x| x.0 <= 1.0).collect();
        near.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
        for &(_, b) in near.iter().take(std::env::var("FE_SHEET_NEAR").ok().and_then(|v| v.parse().ok()).unwrap_or(12)) {
            if !d.has(a, b) && gg.steel(d.p(a), d.p(b)) {
                let y = yf(d, a, b, role);
                t.steel += gg.add(d, a, b, g, role, y) as usize;
            }
        }
    }
    let rigs: Vec<usize> = nodes.iter().copied().filter(|i| d.rigid.contains(i)).collect();
    // the rigidifiers beamed to each other: with the two each panel node is beamed to and one
    // panel neighbour, every panel node is a corner of a tetrahedron (B2; the Yaris's rear
    // window-frame nodes, beamed along the frame alone, were in none and parked 4 mm off)
    for (k, &a) in rigs.iter().enumerate() {
        for &b in rigs.iter().skip(k + 1) {
            if !d.has(a, b) && d.len(a, b) >= MIN_BEAM {
                let y = yf(d, a, b, BeamRole::Brace).map(|y| 0.5 * y);
                t.rigidifier += gg.add(d, a, b, g, BeamRole::Brace, y) as usize;
            }
        }
    }
    for r in rigs {
        let mut near: Vec<(f64, usize)> = solid.iter().map(|&b| (d.len(r, b), b)).collect();
        near.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
        for &(_, b) in near.iter() {
            {
                let y = yf(d, r, b, BeamRole::Brace).map(|y| 0.5 * y);
                t.rigidifier += gg.add(d, r, b, g, BeamRole::Brace, y) as usize;
            }
        }
    }
    origin_debug(d, "sheet");
    shell_rule(d, cls, g, &mut gg, &mut t);
    origin_debug(d, "shell rule");
    brace(d, cls, g, &mut gg, &mut t);
    origin_debug(d, "brace");
    t.pieces_joined = pieces(d, g, &mut gg, kind, cls);
    origin_debug(d, "pieces");
    if matches!(kind, Kind::Body | Kind::Frame | Kind::Hood | Kind::Trunk | Kind::Bumper) || cls.groups.iter().any(|o| o.mirror == Some(g)) {
        d.mirror_beams(start);
    }
    checked_topology(d, &gg, t)
}

fn checked_topology(d: &Draft, gg: &G<'_>, mut t: Topo) -> Topo {
    for &n in &gg.nodes {
        if gg.node_spread(d, n).0 < SPREAD_MIN {
            t.flat_nodes.push(d.nodes[n].name.clone());
        }
        if !gg.has_tetra(d, n) {
            t.no_tetra.push(d.nodes[n].name.clone());
        }
    }
    t
}

/// Measuring only (`FE_BEAM_ORIGIN=A-B,...`, off): after each step of [`sheet`], whether the named
/// beams exist yet, so the step that made one is known. Reads the draft, changes nothing.
fn origin_debug(d: &Draft, step: &str) {
    let Ok(v) = std::env::var("FE_BEAM_ORIGIN") else { return };
    let id = |n: &str| d.nodes.iter().position(|x| x.name == n);
    for pair in v.split(',') {
        if let Some((a, b)) = pair.split_once('-') {
            if let (Some(i), Some(j)) = (id(a), id(b)) {
                eprintln!("beam origin {a}-{b} after {step}: {}", d.has(i, j));
            }
        }
    }
}

/// The cabin's height over the study's 1.07 m (at least 1): the long-brace lengths scale with
/// it (rulebook B6; `gen2::shell` scales them the same way for the 4x4). The cabin's height
/// is taken as the car's less 0.3 m (the floor's height above the ground).
pub fn cabin_scale(cls: &Classification) -> f64 {
    ((cls.height - 0.3) / 1.07).max(1.0)
}

/// The generated shell's bracing rule (`gen2::shell_brace`, the study's §3.1, §3.5, rule 7)
/// on the group's nodes: nearest neighbours to its DEGREE within its reach, then each flat
/// node a fourth corner along its weak axis with at most six long braces, no brace through
/// another group's surface or glass (B7). Its beams are braces with the group's yield.
fn shell_rule(d: &mut Draft, cls: &Classification, g: usize, gg: &mut G, t: &mut Topo) {
    use crate::authoring::gen2::shell::Class;
    use crate::authoring::gen2::shell_brace::{brace as sbrace, BraceInput, Edges};
    let kind = d.groups[g].kind;
    let nodes = gg.nodes.clone();
    let local: HashMap<usize, usize> = nodes.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let pos: Vec<DVec3> = nodes.iter().map(|&i| d.p(i)).collect();
    // a node's twin by position, else by name (an image moved onto its own side's steel,
    // `nodes::MIRROR_ON`, is still its left node's twin); none: itself
    let by_name: HashMap<&str, usize> = nodes.iter().enumerate().map(|(k, &i)| (d.nodes[i].name.as_str(), k)).collect();
    let twin_name = |s: &str| -> Option<String> {
        let (stem, last) = s.split_at(s.len().saturating_sub(1));
        match last {
            "l" => Some(format!("{stem}r")),
            "r" => Some(format!("{stem}l")),
            _ => None,
        }
    };
    let mirror: Vec<usize> = nodes
        .iter()
        .enumerate()
        .map(|(k, &i)| d.mirror(i).and_then(|m| local.get(&m).copied()).or_else(|| twin_name(&d.nodes[i].name).and_then(|t| by_name.get(t.as_str()).copied())).unwrap_or(k))
        .collect();
    let mut edges: Edges = HashMap::new();
    for (&i, nb) in &gg.adj {
        for &j in nb {
            if let (Some(&a), Some(&b)) = (local.get(&i), local.get(&j)) {
                edges.insert((a.min(b), a.max(b)), (Class::Edge, false));
            }
        }
    }
    let tall = if matches!(kind, Kind::Body | Kind::Frame) { cabin_scale(cls) } else { 1.0 };
    let own = gg.own;
    let foreign = gg.foreign;
    let blocked = |a: usize, b: usize| {
        let (p, q) = (pos[a], pos[b]);
        p.distance(q) < MIN_BEAM || foreign.is_some_and(|f| samples(p, q).any(|x| f.dist(x, 0.04) < 0.04 && own.dist(x, 0.04) >= 0.04))
    };
    let before: std::collections::HashSet<(usize, usize)> = edges.keys().copied().collect();
    sbrace(&BraceInput { pos: &pos, mirror: &mirror, tall, blocked: Some(&blocked) }, &mut edges);
    let mut new: Vec<(usize, usize)> = edges.keys().copied().filter(|k| !before.contains(k)).collect();
    new.sort_unstable();
    for (a, b) in new {
        let (a, b) = (nodes[a], nodes[b]);
        let y = yield_for(kind, BeamRole::Brace, zone_at(cls, 0.5 * (d.p(a) + d.p(b))));
        t.braces += gg.add(d, a, b, g, BeamRole::Brace, y) as usize;
    }
}

fn brace(d: &mut Draft, cls: &Classification, g: usize, gg: &mut G, t: &mut Topo) {
    let kind = d.groups[g].kind;
    let yf = |d: &Draft, a: usize, b: usize| yield_for(kind, BeamRole::Brace, zone_at(cls, 0.5 * (d.p(a) + d.p(b))));
    for n in gg.nodes.clone() {
        for _ in 0..5 {
            let (sp, weak) = gg.node_spread(d, n);
            let tet = gg.has_tetra(d, n);
            if sp >= SPREAD_MIN && tet {
                break;
            }
            let mut cands = gg.cands(d, n, BRACE_REACH);
            let dir = if sp < SPREAD_MIN {
                weak
            } else {
                // out of the plane of n and its two nearest neighbours
                let mut nb = gg.nb(n);
                nb.sort_by(|&a, &b| d.len(n, a).total_cmp(&d.len(n, b)).then(a.cmp(&b)));
                if nb.len() >= 2 {
                    if !d.has(nb[0], nb[1]) {
                        let y = yf(d, nb[0], nb[1]);
                        t.braces += gg.add(d, nb[0], nb[1], g, BeamRole::Brace, y) as usize;
                    }
                    (d.p(nb[0]) - d.p(n)).cross(d.p(nb[1]) - d.p(n)).normalize_or_zero()
                } else {
                    weak
                }
            };
            let pn = d.p(n);
            let along = |c: &(usize, f64)| ((d.p(c.0) - pn) / c.1).dot(dir).abs();
            if cands.iter().all(|c| along(c) < 0.3) {
                cands = gg.cands(d, n, BRACE_REACH_FLAT);
            }
            // the shell rule spent the cabin's long braces (B6): none more over its length there
            if matches!(kind, Kind::Body | Kind::Frame) {
                let long = 0.9 * cabin_scale(cls);
                cands.retain(|c| c.1 <= long || zone_at(cls, 0.5 * (pn + d.p(c.0))) != Zone::Cabin);
            }
            // (a brace that does not reach out of the node's plane holds nothing new)
            cands.retain(|c| along(c) >= 0.3);
            if cands.is_empty() {
                break;
            }
            let best = cands
                .iter()
                .max_by(|a, b| {
                    let s = |c: &(usize, f64)| ((d.p(c.0) - pn) / c.1).dot(dir).abs() / (0.3 + c.1);
                    s(a).total_cmp(&s(b)).then(b.0.cmp(&a.0))
                })
                .map(|c| c.0)
                .unwrap();
            let y = yf(d, n, best);
            t.braces += gg.add(d, n, best, g, BeamRole::Brace, y) as usize;
            if sp >= SPREAD_MIN {
                // close the tetrahedron on n's two nearest neighbours
                let mut nb = gg.nb(n);
                nb.retain(|&m| m != best);
                nb.sort_by(|&a, &b| d.len(n, a).total_cmp(&d.len(n, b)).then(a.cmp(&b)));
                for &m in nb.iter().take(2) {
                    if !d.has(m, best) && !gg.crosses(d.p(m), d.p(best)) {
                        let y = yf(d, m, best);
                        t.braces += gg.add(d, m, best, g, BeamRole::Brace, y) as usize;
                    }
                }
            }
        }
    }
}

/// Brace the group's pieces into one: the nearest pair across two pieces each time.
fn pieces(d: &mut Draft, g: usize, gg: &mut G, kind: Kind, cls: &Classification) -> usize {
    let mut joined = 0;
    loop {
        let nodes = gg.nodes.clone();
        let mut comp: HashMap<usize, usize> = HashMap::new();
        let mut k = 0;
        for &s in &nodes {
            if comp.contains_key(&s) {
                continue;
            }
            let mut st = vec![s];
            comp.insert(s, k);
            while let Some(x) = st.pop() {
                for y in gg.nb(x) {
                    if let std::collections::hash_map::Entry::Vacant(e) = comp.entry(y) {
                        e.insert(k);
                        st.push(y);
                    }
                }
            }
            k += 1;
        }
        if k <= 1 {
            return joined;
        }
        // the piece nearest the first (node 0's), held by up to PIECE_TIES braces from its
        // nodes nearest the rest, each to its nearest node there
        let mut best: Option<(f64, usize)> = None;
        for &a in nodes.iter().filter(|&&a| comp[&a] == 0) {
            for &b in nodes.iter().filter(|&&b| comp[&b] != 0) {
                let l = d.len(a, b);
                if best.is_none_or(|x| l < x.0) {
                    best = Some((l, comp[&b]));
                }
            }
        }
        let Some((_, piece)) = best else { return joined };
        let mut ties: Vec<(f64, usize, usize)> = Vec::new();
        for &b in nodes.iter().filter(|&&b| comp[&b] == piece) {
            let near = nodes
                .iter()
                .filter(|&&a| comp[&a] != piece && d.len(a, b) >= MIN_BEAM && !gg.crosses(d.p(a), d.p(b)))
                .min_by(|&&x, &&y| d.len(x, b).total_cmp(&d.len(y, b)).then(x.cmp(&y)));
            if let Some(&a) = near {
                ties.push((d.len(a, b), a, b));
            }
        }
        ties.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        let mut added = 0;
        for &(_, a, b) in ties.iter().take(PIECE_TIES) {
            let y = yield_for(kind, BeamRole::Brace, zone_at(cls, 0.5 * (d.p(a) + d.p(b))));
            added += gg.add(d, a, b, g, BeamRole::Brace, y) as usize;
        }
        if added == 0 {
            return joined;
        }
        joined += 1;
    }
}

/// A side-frame point's node: the group's node within this of it (m: a node within the least
/// beam of a truss point stands for it, since the placement keeps nodes that far apart; the
/// placement puts a
/// seed on the nearest candidate of a 3 cm voxel grid).
pub const SIDE_NODE_REACH: f64 = 0.14;
/// Truss and gusset beams are at most this long (m): rulebook B6's long cabin braces stay the
/// shell rule's.
pub const SIDE_BEAM_MAX: f64 = 0.9;

/// The side frame's trusses and gussets (rulebook §1 "The side frame"), on group `g`'s placed
/// nodes, left half and mirrored: along each member its nodes in order, each beamed to the next
/// two (a Warren truss on its own section: the chords along each row, the diagonals between the
/// rows); at each joint the two nodes of each member nearest it beamed to each other and to the
/// first node along each member (a triangulated gusset). Structure beams: their yields come
/// from the sections (`strength_wire`). Returns (each member's nodes a side, joints gusseted, beams added).
pub fn side_frame(d: &mut Draft, cls: &Classification, g: usize, sf: &super::members::SideFrame, foreign: Option<&Grid>, own: &Cands) -> (Vec<usize>, usize, usize) {
    let kind = d.groups[g].kind;
    let start = d.beams.len();
    let nodes: Vec<usize> = d.of(g).into_iter().filter(|&i| !d.rigid.contains(&i) && d.p(i).x >= 0.0).collect();
    let near = |d: &Draft, p: DVec3| nodes.iter().copied().map(|i| (i, d.p(i).distance(DVec3::new(p.x.abs(), p.y, p.z)))).filter(|x| x.1 <= SIDE_NODE_REACH).min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0))).map(|x| x.0);
    let gg = G { own: &own.grid, foreign, nodes: nodes.clone(), adj: HashMap::new() };
    let mut beam = |d: &mut Draft, a: usize, b: usize| -> usize {
        let l = d.len(a, b);
        if a == b || d.has(a, b) || !(MIN_BEAM..=SIDE_BEAM_MAX).contains(&l) || gg.crosses(d.p(a), d.p(b)) {
            return 0;
        }
        let y = yield_for(kind, BeamRole::Structure, zone_at(cls, 0.5 * (d.p(a) + d.p(b))));
        d.plain(a, b, g, BeamRole::Structure, y) as usize
    };
    let mut added = 0;
    // each member's nodes in order along it
    let mut along: Vec<Vec<usize>> = Vec::new();
    for m in &sf.members {
        let mut v: Vec<usize> = Vec::new();
        for &(_, p, _) in &m.points {
            if let Some(i) = near(d, p) {
                if !v.contains(&i) {
                    v.push(i);
                }
            }
        }
        for k in 0..v.len() {
            for j in (k + 1)..(k + 3).min(v.len()) {
                added += beam(d, v[k], v[j]);
            }
        }
        if std::env::var("FE_SIDE_DEBUG").is_ok() {
            let miss: Vec<String> = m.points.iter().filter(|p| near(d, p.1).is_none()).map(|p| {
                let q = DVec3::new(p.1.x.abs(), p.1.y, p.1.z);
                let n = nodes.iter().copied().min_by(|&a, &b| d.p(a).distance(q).total_cmp(&d.p(b).distance(q))).map(|i| d.p(i).distance(q)).unwrap_or(0.0);
                format!("{:.2?} (nearest {n:.3})", p.1)
            }).collect();
            eprintln!("side frame: {:?} nodes {:?}; missing {miss:?}", m.kind, v.iter().map(|&i| d.nodes[i].name.clone()).collect::<Vec<_>>());
        }
        along.push(v);
    }
    let counts: Vec<usize> = along.iter().map(|v| v.len()).collect();
    let mut joints = 0;
    for j in &sf.joints {
        // each member's nodes nearest the joint: two at it, the third the first along it
        let pick = |d: &Draft, v: &[usize]| {
            let mut w = v.to_vec();
            w.sort_by(|&x, &y| d.p(x).distance(j.at).total_cmp(&d.p(y).distance(j.at)).then(x.cmp(&y)));
            w.truncate(3);
            w
        };
        let (a, b) = (pick(d, &along[j.a]), pick(d, &along[j.b]));
        if a.len() < 2 || b.len() < 2 {
            continue;
        }
        joints += 1;
        let at: Vec<usize> = a.iter().take(2).chain(b.iter().take(2)).copied().collect();
        let first: Vec<usize> = a.iter().skip(2).chain(b.iter().skip(2)).copied().collect();
        for (k, &x) in at.iter().enumerate() {
            for &y in at.iter().skip(k + 1).chain(first.iter()) {
                added += beam(d, x, y);
            }
        }
    }
    added += d.mirror_beams(start);
    (counts, joints, added)
}

/// Every pair of a lump's or a hub's nodes.
pub fn complete(d: &mut Draft, g: usize) {
    let nodes = d.of(g);
    for (i, &a) in nodes.iter().enumerate() {
        for &b in &nodes[i + 1..] {
            d.plain(a, b, g, BeamRole::Structure, None);
        }
    }
}

/// Rulebook B4's band for the shell's beams per node, and what [`fill_degree`] builds to.
pub const BEAMS_PER_NODE: [f64; 2] = [5.0, 5.8];
pub const BEAMS_PER_NODE_TARGET: f64 = 5.3;

/// The body's beams per node by construction (rulebook B4), once its skin's nodes and their
/// holds are made: while under [`BEAMS_PER_NODE_TARGET`], the shortest pair of body nodes not
/// yet beamed (within the shell rule's reach, at least the solver's least length, not
/// through another part's surface or glass, a pair and its mirror image together) is braced.
/// Returns the beams added.
pub fn fill_degree(d: &mut Draft, cls: &Classification, g: usize, own: &Cands, foreign: Option<&Grid>) -> usize {
    use crate::authoring::gen2::shell_brace::REACH;
    let kind = d.groups[g].kind;
    let nodes: Vec<usize> = d.of(g);
    let in_g = |d: &Draft| d.beams.iter().filter(|b| d.nodes[b.a].group == g && d.nodes[b.b].group == g).count();
    let gg = G { own: &own.grid, foreign, nodes: nodes.clone(), adj: HashMap::new() };
    let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
    for (k, &a) in nodes.iter().enumerate() {
        for &b in &nodes[k + 1..] {
            let l = d.len(a, b);
            if (MIN_BEAM..=REACH).contains(&l) && !d.has(a, b) {
                pairs.push((l, a, b));
            }
        }
    }
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
    let mut added = 0;
    for (_, a, b) in pairs {
        if in_g(d) as f64 >= BEAMS_PER_NODE_TARGET * nodes.len() as f64 {
            break;
        }
        if d.has(a, b) || gg.crosses(d.p(a), d.p(b)) {
            continue;
        }
        let y = yield_for(kind, BeamRole::Brace, zone_at(cls, 0.5 * (d.p(a) + d.p(b))));
        if d.plain(a, b, g, BeamRole::Brace, y) {
            added += 1;
            if let (Some(ma), Some(mb)) = (d.mirror(a), d.mirror(b)) {
                if d.nodes[ma].group == g && d.nodes[mb].group == g && !gg.crosses(d.p(ma), d.p(mb)) {
                    added += d.plain(ma, mb, g, BeamRole::Brace, y) as usize;
                }
            }
        }
    }
    added
}

/// What [`trim_degree`] brings the body's beams per node down to (B4's band tops at 5.8).
pub const BEAMS_PER_NODE_CAP: f64 = 5.7;
/// B4's least neighbours a node keeps.
pub const NEIGHBOURS_MIN: usize = 5;

/// Rulebook B4's cap by construction, on the finished body (every beam made, the members'
/// chords in): while its beams per node are over [`BEAMS_PER_NODE_CAP`], its longest brace
/// (and its mirror image with it) is taken out, unless either end would keep under
/// [`NEIGHBOURS_MIN`] beams of its part, or spread under [`SPREAD_MIN`] (B3), or be in no
/// beamed tetrahedron (B2). Steel chords, rigidifiers' beams and hardware are never taken.
/// The Camry's body was 5.84 a node after the shell rule's ten neighbours and B3's braces.
/// Returns the beams taken out.
pub fn trim_degree(d: &mut Draft, g: usize) -> usize {
    use std::collections::HashSet;
    let n = d.of(g).len();
    let own: Vec<usize> = (0..d.beams.len()).filter(|&k| d.nodes[d.beams[k].a].group == g && d.nodes[d.beams[k].b].group == g).collect();
    let cap = (BEAMS_PER_NODE_CAP * n as f64).floor() as usize;
    if own.len() <= cap {
        return 0;
    }
    let mut adj: HashMap<usize, HashSet<usize>> = HashMap::new();
    let mut idx: HashMap<(usize, usize), usize> = HashMap::new();
    for &k in &own {
        let (a, b) = (d.beams[k].a, d.beams[k].b);
        adj.entry(a).or_default().insert(b);
        adj.entry(b).or_default().insert(a);
        idx.insert((a.min(b), a.max(b)), k);
    }
    let tetra = |adj: &HashMap<usize, HashSet<usize>>, v: usize| {
        let nb: Vec<usize> = adj.get(&v).map(|s| { let mut x: Vec<usize> = s.iter().copied().collect(); x.sort_unstable(); x }).unwrap_or_default();
        let has = |a: usize, b: usize| adj.get(&a).is_some_and(|s| s.contains(&b));
        for (i, &a) in nb.iter().enumerate() {
            for (j, &b) in nb.iter().enumerate().skip(i + 1) {
                if !has(a, b) {
                    continue;
                }
                for &c in nb.iter().skip(j + 1) {
                    if !has(a, c) || !has(b, c) {
                        continue;
                    }
                    let (pn, pa, pb, pc) = (d.p(v), d.p(a), d.p(b), d.p(c));
                    let vol = (pa - pn).dot((pb - pn).cross(pc - pn)).abs() / 6.0;
                    let l = [pa - pn, pb - pn, pc - pn, pb - pa, pc - pa, pc - pb].iter().map(|e| e.length()).fold(0.0, f64::max);
                    if vol > TETRA_MIN * l.powi(3) {
                        return true;
                    }
                }
            }
        }
        false
    };
    let holds = |adj: &HashMap<usize, HashSet<usize>>, v: usize| {
        let nb = adj.get(&v).map(|s| s.len()).unwrap_or(0);
        nb >= NEIGHBOURS_MIN && spread(dir_tensor(adj[&v].iter().map(|&m| d.p(m) - d.p(v)))).0 >= SPREAD_MIN && tetra(adj, v)
    };
    let mut cands: Vec<usize> = own
        .iter()
        .copied()
        .filter(|&k| {
            let b = &d.beams[k];
            b.role == BeamRole::Brace && b.kind == super::coarse::BeamKind::Normal && b.break_group.is_none() && !d.rigid.contains(&b.a) && !d.rigid.contains(&b.b)
        })
        .collect();
    cands.sort_by(|&x, &y| d.len(d.beams[y].a, d.beams[y].b).total_cmp(&d.len(d.beams[x].a, d.beams[x].b)).then(x.cmp(&y)));
    let cand_set: HashSet<usize> = cands.iter().copied().collect();
    let mut drop: HashSet<usize> = HashSet::new();
    let mut count = own.len();
    for k in cands {
        if count <= cap {
            break;
        }
        if drop.contains(&k) {
            continue;
        }
        let (a, b) = (d.beams[k].a, d.beams[k].b);
        let mut set = vec![(a, b, k)];
        if let (Some(ma), Some(mb)) = (d.mirror(a), d.mirror(b)) {
            match idx.get(&(ma.min(mb), ma.max(mb))) {
                Some(&m) if m != k && cand_set.contains(&m) && !drop.contains(&m) => set.push((ma, mb, m)),
                Some(&m) if m != k => continue,
                _ => {}
            }
        }
        // a beam is also an edge of its two ends' common neighbours' tetrahedra: each of them
        // that is in one now keeps one (B2; the Camry's centre-plane skin node `bs9c` lost its
        // only tetrahedron when the brace between two of its neighbours was trimmed)
        let common: Vec<usize> = {
            let mut c: Vec<usize> = set.iter().flat_map(|&(x, y, _)| adj[&x].intersection(&adj[&y]).copied().collect::<Vec<_>>()).collect();
            c.sort_unstable();
            c.dedup();
            c.retain(|&w| tetra(&adj, w));
            c
        };
        for &(x, y, _) in &set {
            adj.get_mut(&x).unwrap().remove(&y);
            adj.get_mut(&y).unwrap().remove(&x);
        }
        if set.iter().all(|&(x, y, _)| holds(&adj, x) && holds(&adj, y)) && common.iter().all(|&w| tetra(&adj, w)) {
            for &(_, _, j) in &set {
                drop.insert(j);
            }
            count -= set.len();
        } else {
            for &(x, y, _) in &set {
                adj.get_mut(&x).unwrap().insert(y);
                adj.get_mut(&y).unwrap().insert(x);
            }
        }
    }
    d.remove_beams(&drop);
    drop.len()
}

/// Rulebook B3 by construction on the finished part (its skin's nodes and holds in): every
/// node of sheet group `g` whose own beams spread under [`SPREAD_MIN`] takes a brace to the
/// group's node most along its weakest direction per unit length (|cos| at least 0.3, within
/// [`BRACE_REACH_FLAT`], not through another part's surface or glass, no long brace in the
/// cabin past the shell rule's six), up to four times. Returns the beams added.
pub fn hold_all(d: &mut Draft, cls: &Classification, g: usize, own: &Cands, foreign: Option<&Grid>) -> usize {
    let kind = d.groups[g].kind;
    let nodes = d.of(g);
    let gg = G { own: &own.grid, foreign, nodes: nodes.clone(), adj: HashMap::new() };
    let long = 0.9 * cabin_scale(cls);
    let mut added = 0;
    for &n in &nodes {
        for _ in 0..4 {
            let dirs: Vec<DVec3> = d.beams.iter().filter(|b| (b.a == n || b.b == n) && d.nodes[b.a].group == g && d.nodes[b.b].group == g).map(|b| d.p(if b.a == n { b.b } else { b.a }) - d.p(n)).collect();
            let (sp, weak) = spread(dir_tensor(dirs.into_iter()));
            if sp >= SPREAD_MIN {
                break;
            }
            let pn = d.p(n);
            let best = nodes
                .iter()
                .copied()
                .filter(|&m| m != n && !d.has(n, m))
                .map(|m| (m, d.len(n, m)))
                .filter(|&(m, l)| (MIN_BEAM..=BRACE_REACH_FLAT).contains(&l) && ((d.p(m) - pn) / l).dot(weak).abs() >= 0.3)
                .filter(|&(m, l)| !(matches!(kind, Kind::Body | Kind::Frame) && l > long && zone_at(cls, 0.5 * (pn + d.p(m))) == Zone::Cabin))
                .filter(|&(m, _)| !gg.crosses(pn, d.p(m)))
                .max_by(|a, b| {
                    let s = |c: &(usize, f64)| ((d.p(c.0) - pn) / c.1).dot(weak).abs() / (0.3 + c.1);
                    s(a).total_cmp(&s(b)).then(b.0.cmp(&a.0))
                })
                .map(|c| c.0);
            let Some(m) = best else { break };
            let y = yield_for(kind, BeamRole::Brace, zone_at(cls, 0.5 * (pn + d.p(m))));
            added += d.plain(n, m, g, BeamRole::Brace, y) as usize;
        }
        // B2 on the finished part: a node in no beamed tetrahedron takes the brace that
        // closes one over a beamed pair of its neighbours (to a node beamed to both), the
        // fullest tetrahedron per unit length
        for _ in 0..2 {
            if super::report::in_tetra(d, n) {
                break;
            }
            added += close_tetra(d, cls, g, &nodes, &gg, n);
        }
    }
    added
}

/// [`hold_all`]'s B2 step for node `n`: the brace closing a tetrahedron over a beamed pair of
/// its neighbours; with no beamed pair, the shortest unbeamed pair of its neighbours is beamed
/// first (a brace of its group). Returns the beams added.
fn close_tetra(d: &mut Draft, cls: &Classification, g: usize, nodes: &[usize], gg: &G, n: usize) -> usize {
    let kind = d.groups[g].kind;
    let mut added = 0;
    // no long brace in the cabin past the shell rule's six (B6), as B3's
    let long = 0.9 * cabin_scale(cls);
    let long_in_cabin = |p: DVec3, q: DVec3| matches!(kind, Kind::Body | Kind::Frame) && p.distance(q) > long && zone_at(cls, 0.5 * (p + q)) == Zone::Cabin;
    {
        {
            let pn = d.p(n);
            let nb: Vec<usize> = nodes.iter().copied().filter(|&m| m != n && d.has(n, m)).collect();
            let mut best: Option<(f64, usize)> = None;
            for (i, &a) in nb.iter().enumerate() {
                for &b in nb.iter().skip(i + 1).filter(|&&b| d.has(a, b)) {
                    for &m in nodes.iter().filter(|&&m| m != n && !d.has(n, m) && d.has(a, m) && d.has(b, m)) {
                        let l = d.len(n, m);
                        if !(MIN_BEAM..=BRACE_REACH_FLAT).contains(&l) || gg.crosses(pn, d.p(m)) || long_in_cabin(pn, d.p(m)) {
                            continue;
                        }
                        let (pa, pb, pm) = (d.p(a), d.p(b), d.p(m));
                        let v = (pa - pn).dot((pb - pn).cross(pm - pn)).abs() / 6.0;
                        let e = [pa - pn, pb - pn, pm - pn, pb - pa, pm - pa, pm - pb].iter().map(|x| x.length()).fold(0.0, f64::max);
                        let s = v / e.powi(3) / (0.3 + l);
                        if v > TETRA_MIN * e.powi(3) && best.is_none_or(|x| s > x.0) {
                            best = Some((s, m));
                        }
                    }
                }
            }
            if let Some((_, m)) = best {
                let y = yield_for(kind, BeamRole::Brace, zone_at(cls, 0.5 * (pn + d.p(m))));
                added += d.plain(n, m, g, BeamRole::Brace, y) as usize;
            } else {
                let mut pair: Option<(f64, usize, usize)> = None;
                for (i, &a) in nb.iter().enumerate() {
                    for &b in nb.iter().skip(i + 1).filter(|&&b| !d.has(a, b)) {
                        let l = d.len(a, b);
                        if (MIN_BEAM..=BRACE_REACH_FLAT).contains(&l) && !gg.crosses(d.p(a), d.p(b)) && !long_in_cabin(d.p(a), d.p(b)) && pair.is_none_or(|x| l < x.0) {
                            pair = Some((l, a, b));
                        }
                    }
                }
                if let Some((_, a, b)) = pair {
                    let y = yield_for(kind, BeamRole::Brace, zone_at(cls, 0.5 * (d.p(a) + d.p(b))));
                    added += d.plain(a, b, g, BeamRole::Brace, y) as usize;
                }
            }
        }
    }
    added
}
