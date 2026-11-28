//! Coarse node placement.
//!
//! **Sheet groups** (body, frame, doors, hood, trunk, bumpers): the group's FE surface as
//! candidates (its nodes averaged per voxel, 3 cm for the body and frame, 2 cm for the
//! rest), each weighted by how much a node belongs there: a crease (the spread of the FE
//! normals in the voxel), a junction of sheets (two or more FE parts in it), strong steel
//! (thickness × flow stress against 1.2 mm of 400 MPa). The nodes are a weighted farthest-
//! point sample with the hardware and suspension sites as fixed seeds: each next node the
//! candidate whose distance to the chosen ones, times its weight, is largest, never within
//! [`MIN_SEP`] of one, nor under [`GROUND_CLEAR`]. A symmetric group is sampled on the left (x >= 0, the centre plane
//! within [`SNAP`] put on it) and mirrored exactly. Deterministic: no random seed; ties go
//! to the lower candidate (voxels sorted by position).
//!
//! **Lumps** (engine, subframes, tank ...): 8 nodes at the centroid ± the mass-weighted
//! standard deviation of its FE nodes per axis (at least [`LUMP_HALF`]), so the 8 equal
//! masses have the lump's own second moments.

use super::classify::{Classification, Kind};
use super::draft::{Draft, MIN_BEAM};
use super::skin_surface::{self, Sample};
use super::summary::{Grid, Summary};
use glam::DVec3;
use std::collections::HashMap;

/// Least distance between two nodes of a group (m): a beam is at least this long.
pub const MIN_SEP: f64 = MIN_BEAM;
/// Candidates nearer the centre plane than this (m) are placed on it.
pub const SNAP: f64 = 0.06;
/// No sheet node lower than this above the ground (m): a node there stands on the ground
/// at rest (the Camry's front cover reaches y = 0).
pub const GROUND_CLEAR: f64 = 0.05;
/// A lump's least half size (m): its corners are at least 0.14 m apart.
pub const LUMP_HALF: f64 = 0.07;

/// A sheet group's surface, sampled.
pub struct Cands {
    pub grid: Grid,
    pub w: Vec<f64>,
}

/// The FE surface of `parts` as voxel candidates (see the module docs).
pub fn candidates(s: &Summary, parts: &[usize], voxel: f64) -> Cands {
    struct Acc {
        sum: DVec3,
        n: u32,
        parts: Vec<u32>,
        cov: [[f64; 3]; 3],
        ts: f64,
    }
    let key = |p: DVec3| [(p.x / voxel).floor() as i32, (p.y / voxel).floor() as i32, (p.z / voxel).floor() as i32];
    let mut m: HashMap<[i32; 3], Acc> = HashMap::new();
    for &pi in parts {
        let fp = &s.model.parts[pi];
        let ts = fp.thickness_m.unwrap_or(0.0) * fp.mat().flow_pa.or(fp.mat().yield_pa).unwrap_or(0.0);
        for i in s.part_nodes(pi) {
            let p = s.pos(i);
            let a = m.entry(key(p)).or_insert(Acc { sum: DVec3::ZERO, n: 0, parts: Vec::new(), cov: [[0.0; 3]; 3], ts: 0.0 });
            a.sum += p;
            a.n += 1;
            if !a.parts.contains(&(pi as u32)) {
                a.parts.push(pi as u32);
            }
            a.ts = a.ts.max(ts);
        }
        for t in s.part_tris(pi) {
            let [a, b, c] = s.tris[t].map(|i| s.pos(i as usize));
            let n = (b - a).cross(c - a);
            let area = 0.5 * n.length();
            if area <= 0.0 {
                continue;
            }
            let u = n.normalize().to_array();
            if let Some(acc) = m.get_mut(&key((a + b + c) / 3.0)) {
                for i in 0..3 {
                    for j in 0..3 {
                        acc.cov[i][j] += area * u[i] * u[j];
                    }
                }
            }
        }
    }
    let mut keys: Vec<[i32; 3]> = m.keys().copied().collect();
    keys.sort_unstable();
    let mut pts = Vec::with_capacity(keys.len());
    let mut w = Vec::with_capacity(keys.len());
    for k in keys {
        let a = &m[&k];
        pts.push(a.sum / a.n as f64);
        let (e, _) = super::draft::eig3(a.cov);
        let tr = e.iter().sum::<f64>();
        let crease = if tr > 0.0 { (2.0 * e[1] / tr).clamp(0.0, 1.0) } else { 0.0 };
        let junction = if a.parts.len() >= 2 { 1.0 } else { 0.0 };
        let strong = (a.ts / 4.8e5).sqrt().clamp(0.7, 1.6);
        w.push((1.0 + 0.6 * crease + 0.4 * junction) * strong);
    }
    Cands { grid: Grid::new(pts, 0.05), w }
}

/// Weighted farthest-point sample: `budget` nodes counting each off-plane node twice when
/// `mirror` (its image is placed too). Returns positions (x >= 0 when mirrored).
pub fn fps(c: &Cands, seeds: &[DVec3], budget: usize, mirror: bool) -> Vec<DVec3> {
    let pts = &c.grid.pts;
    let ok: Vec<bool> = pts.iter().map(|p| (!mirror || p.x > -SNAP) && p.y >= GROUND_CLEAR).collect();
    let snap = |p: DVec3| if mirror && p.x.abs() < SNAP { DVec3::new(0.0, p.y, p.z) } else { p };
    let mut dist: Vec<f64> = vec![f64::MAX; pts.len()];
    let mut out: Vec<DVec3> = Vec::new();
    let mut count = 0usize;
    let take = |q: DVec3, dist: &mut Vec<f64>, out: &mut Vec<DVec3>, count: &mut usize| {
        out.push(q);
        *count += if mirror && q.x != 0.0 { 2 } else { 1 };
        let m = DVec3::new(-q.x, q.y, q.z);
        for (i, p) in pts.iter().enumerate() {
            let d = p.distance(q).min(if mirror { p.distance(m) } else { f64::MAX });
            if d < dist[i] {
                dist[i] = d;
            }
        }
    };
    for &sd in seeds {
        let sd = if mirror { DVec3::new(sd.x.abs(), sd.y, sd.z) } else { sd };
        let Some((i, _)) = c.grid.nearest(sd, 0.5) else { continue };
        if !ok[i as usize] || dist[i as usize] < MIN_SEP || count >= budget {
            continue;
        }
        take(snap(pts[i as usize]), &mut dist, &mut out, &mut count);
    }
    if out.is_empty() && !pts.is_empty() {
        // the candidate farthest from the centroid
        let cg = pts.iter().copied().sum::<DVec3>() / pts.len() as f64;
        let i = (0..pts.len()).filter(|&i| ok[i]).max_by(|&a, &b| pts[a].distance(cg).total_cmp(&pts[b].distance(cg)).then(b.cmp(&a)));
        if let Some(i) = i {
            take(snap(pts[i]), &mut dist, &mut out, &mut count);
        }
    }
    while count < budget {
        let mut best: Option<(usize, f64)> = None;
        for i in 0..pts.len() {
            if !ok[i] || dist[i] < MIN_SEP {
                continue;
            }
            let sc = dist[i] * c.w[i];
            if best.is_none_or(|(_, b)| sc > b) {
                best = Some((i, sc));
            }
        }
        let Some((i, _)) = best else { break };
        take(snap(pts[i]), &mut dist, &mut out, &mut count);
    }
    out
}

/// Nodes for `kg` at `per` kg a node, within `lo`..`hi`.
fn by(kg: f64, per: f64, lo: f64, hi: f64) -> usize {
    (kg / per).round().clamp(lo, hi.max(lo)) as usize
}

/// How many nodes each group gets (`n`: the whole car's target): its mass at the
/// rulebook's node mass (N5: body 3.5 kg, door 1.6, hood 1.0, lid 1.1, bumper 0.6; a frame
/// 6), within the node bands (N2, N3; the body at most 0.36 n). Stiffness at 2 kHz is bought
/// with node mass (rulebook §3), so a group never gets more, lighter nodes than this.
pub fn budget(cls: &Classification, g: usize, n: usize) -> usize {
    let gr = &cls.groups[g];
    let nf = n as f64;
    match gr.kind {
        Kind::Body => by(gr.mass_kg, 3.5, 40.0, 0.36 * nf),
        Kind::Frame => by(gr.mass_kg, 6.0, 30.0, 0.15 * nf),
        Kind::Door => by(gr.mass_kg, 1.6, 9.0, 17.0),
        Kind::Hood => by(gr.mass_kg, 1.0, 12.0, 30.0),
        Kind::Trunk => by(gr.mass_kg, 1.1, 10.0, 17.0),
        Kind::Bumper => by(gr.mass_kg, 0.6, 12.0, 28.0),
        Kind::Subframe | Kind::Lump => 8,
        Kind::Hub(_) => 4,
    }
}

/// A group's node name prefix.
pub fn prefix(name: &str, kind: Kind) -> String {
    match kind {
        Kind::Body => "b".into(),
        Kind::Frame => "f".into(),
        Kind::Door => format!("d{}", name.trim_start_matches("door_").to_ascii_lowercase()),
        Kind::Hood => "hd".into(),
        Kind::Trunk => "tk".into(),
        Kind::Bumper => format!("bp{}", name.trim_start_matches("bumper_").to_ascii_lowercase()),
        Kind::Subframe => format!("sf{}", name.trim_start_matches("subframe_").to_ascii_lowercase()),
        Kind::Lump => {
            if name == "engine" {
                "eng".into()
            } else {
                format!("l{}", name.trim_start_matches("lump_"))
            }
        }
        Kind::Hub(_) => name.into(),
    }
}

/// Place every group's nodes into `d` (whose groups match `cls.groups` by index), except
/// the hubs (`wheels::hub_nodes`). `seeds[g]`: the group's fixed sites. Returns each sheet
/// group's candidates (for the beams and the report). `surface`: each group's outer surface
/// (`skin_surface::outer_samples`): a sheet group also gets the surface nodes its collision
/// skin asks for (`skin_surface::surface_nodes`, after its own sample).
pub fn place(s: &Summary, cls: &Classification, seeds: &[Vec<DVec3>], n: usize, d: &mut Draft, surface: &[Vec<Sample>]) -> Vec<Option<Cands>> {
    let mut cands: Vec<Option<Cands>> = Vec::new();
    for (g, gr) in cls.groups.iter().enumerate() {
        let pre = d.groups[g].prefix.clone();
        if gr.kind.sheet() {
            let voxel = if matches!(gr.kind, Kind::Body | Kind::Frame) { 0.03 } else { 0.02 };
            let parts: Vec<usize> = gr.parts.iter().copied().filter(|&p| s.model.parts[p].kind == "shell").collect();
            let c = candidates(s, &parts, voxel);
            if let Some(src) = gr.mirror {
                for (k, i) in d.of(src).into_iter().enumerate() {
                    let p = d.p(i);
                    d.node(g, format!("{pre}{k}"), DVec3::new(-p.x, p.y, p.z), true);
                }
            } else {
                let sym = !matches!(gr.kind, Kind::Door);
                let mut pts = fps(&c, &seeds[g], budget(cls, g, n), sym);
                pts.extend(skin_surface::surface_nodes(&surface[g], &pts, &seeds[g], sym, MIN_SEP, GROUND_CLEAR, SNAP));
                for (k, p) in pts.iter().enumerate() {
                    if !sym {
                        d.node(g, format!("{pre}{k}"), *p, true);
                    } else if p.x == 0.0 {
                        d.node(g, format!("{pre}{k}c"), *p, true);
                    } else {
                        d.node(g, format!("{pre}{k}l"), *p, true);
                        d.node(g, format!("{pre}{k}r"), DVec3::new(-p.x, p.y, p.z), true);
                    }
                }
            }
            cands.push(Some(c));
        } else {
            if matches!(gr.kind, Kind::Lump | Kind::Subframe) {
                for (k, p) in lump_corners(s, &gr.parts).iter().enumerate() {
                    d.node(g, format!("{pre}{}", k + 1), *p, true);
                }
            }
            cands.push(None);
        }
    }
    cands
}

/// A lump's 8 nodes (see the module docs).
pub fn lump_corners(s: &Summary, parts: &[usize]) -> Vec<DVec3> {
    let (mut m, mut c, mut c2) = (0.0, DVec3::ZERO, DVec3::ZERO);
    for &pi in parts {
        for i in s.part_nodes(pi) {
            let (p, w) = (s.pos(i), s.mass(i).max(1e-9));
            m += w;
            c += w * p;
            c2 += w * p * p;
        }
    }
    let cg = c / m.max(1e-12);
    let sd = (c2 / m.max(1e-12) - cg * cg).max(DVec3::ZERO);
    let h = DVec3::new(sd.x.sqrt(), sd.y.sqrt(), sd.z.sqrt()).max(DVec3::splat(LUMP_HALF));
    let mut out = Vec::new();
    for sx in [1.0, -1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [1.0, -1.0] {
                out.push(cg + DVec3::new(sx * h.x, sy * h.y, sz * h.z));
            }
        }
    }
    out
}
