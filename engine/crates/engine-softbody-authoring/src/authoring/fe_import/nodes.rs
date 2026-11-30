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
use super::budget::Budget;
use super::draft::{Draft, MIN_BEAM};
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
/// `mirror` (its image is placed too). Returns positions (x >= 0 when mirrored); the last pair
/// may pass `budget` by one (the skin's room then is one less: the body's and a frame's split,
/// the other agent's members' placement, is left as it was measured).
pub fn fps(c: &Cands, seeds: &[DVec3], budget: usize, mirror: bool) -> Vec<DVec3> {
    fps_in(c, seeds, budget, mirror, None, 0.0, false)
}

/// [`fps`] inside `allowed` (the seeds are taken wherever they fall: a hinge, latch or bolt
/// site stays at its FE join), stopping once the farthest allowed candidate lies within `stop`
/// (m) of a node. `exact`: the count is honoured exactly (rulebook N3): with one unit left on a
/// symmetric part only a centre-plane place is taken (the Taurus's rear cover took 7 where it
/// was given 6, and its skin's last unit then had no centre-plane place: 11 nodes against 12).
#[allow(clippy::too_many_arguments)]
pub fn fps_in(c: &Cands, seeds: &[DVec3], budget: usize, mirror: bool, allowed: Option<&[bool]>, stop: f64, exact: bool) -> Vec<DVec3> {
    let pts = &c.grid.pts;
    let ok: Vec<bool> = pts.iter().map(|p| (!mirror || p.x > -SNAP) && p.y >= GROUND_CLEAR).collect();
    let snap = |p: DVec3| if mirror && p.x.abs() < SNAP { DVec3::new(0.0, p.y, p.z) } else { p };
    let units = |p: DVec3| if exact && mirror && p.x.abs() >= SNAP { 2 } else { 1 };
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
        if !ok[i as usize] || dist[i as usize] < MIN_SEP || count + units(pts[i as usize]) > budget {
            continue;
        }
        take(snap(pts[i as usize]), &mut dist, &mut out, &mut count);
    }
    let inside = |i: usize| ok[i] && allowed.is_none_or(|a| a[i]);
    if out.is_empty() && !pts.is_empty() {
        // the candidate farthest from the centroid
        let cg = pts.iter().copied().sum::<DVec3>() / pts.len() as f64;
        let i = (0..pts.len()).filter(|&i| inside(i) && units(pts[i]) <= budget).max_by(|&a, &b| pts[a].distance(cg).total_cmp(&pts[b].distance(cg)).then(b.cmp(&a)));
        if let Some(i) = i {
            take(snap(pts[i]), &mut dist, &mut out, &mut count);
        }
    }
    while count < budget {
        let mut best: Option<(usize, f64)> = None;
        for i in 0..pts.len() {
            if !inside(i) || dist[i] < MIN_SEP.max(stop) || count + units(pts[i]) > budget {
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

/// Which of `seeds` [`fps_in`] takes for a structure of `budget` units (`mirror` as there):
/// per seed the units it took (0: skipped, within [`MIN_SEP`] of a node taken or past the
/// budget). The same loop as [`fps_in`]'s seeds (the node-use table, `reduce::node_use`).
pub fn seed_takes(c: &Cands, seeds: &[DVec3], budget: usize, mirror: bool) -> Vec<usize> {
    let pts = &c.grid.pts;
    let mut dist: Vec<f64> = vec![f64::MAX; pts.len()];
    let mut count = 0usize;
    let mut out = vec![0usize; seeds.len()];
    for (k, &sd) in seeds.iter().enumerate() {
        let sd = if mirror { DVec3::new(sd.x.abs(), sd.y, sd.z) } else { sd };
        let Some((i, _)) = c.grid.nearest(sd, 0.5) else { continue };
        let i = i as usize;
        if (mirror && pts[i].x <= -SNAP) || pts[i].y < GROUND_CLEAR || dist[i] < MIN_SEP || count + 1 > budget {
            continue;
        }
        let q = if mirror && pts[i].x.abs() < SNAP { DVec3::new(0.0, pts[i].y, pts[i].z) } else { pts[i] };
        let u = if mirror && q.x != 0.0 { 2 } else { 1 };
        count += u;
        out[k] = u;
        let m = DVec3::new(-q.x, q.y, q.z);
        for (j, p) in pts.iter().enumerate() {
            let d = p.distance(q).min(if mirror { p.distance(m) } else { f64::MAX });
            if d < dist[j] {
                dist[j] = d;
            }
        }
    }
    out
}

/// Whether a group is a skinned panel whose nodes stand on its visible face first: a closure
/// (door, hood, boot lid or tailgate) or a bumper cover (rulebook N6, "Placement").
pub fn is_panel(kind: Kind, name: &str) -> bool {
    matches!(kind, Kind::Door | Kind::Hood | Kind::Trunk) || super::bumper::is_cover(kind, name)
}

/// A panel's outline is covered when its farthest outline candidate lies within this of a
/// node (m): the skin's own gap ([`super::skin_surface::SURFACE_GAP`]; a cover's strip
/// [`super::skin_surface::SURFACE_GAP_BUMPER`]).
pub fn outline_gap(kind: Kind) -> f64 {
    if kind == Kind::Bumper {
        super::skin_surface::SURFACE_GAP_BUMPER
    } else {
        super::skin_surface::SURFACE_GAP
    }
}

/// A panel's node is on its outer face within this of an outer sample (m): rulebook N6's 2 cm.
pub const PANEL_ON: f64 = 0.02;

/// Which of a panel's candidates lie on its outer surface (within [`PANEL_ON`] of an outer
/// sample, glass left out) and which of those on the face's outline
/// ([`super::skin_surface::outline`]: both edges of each strip, the leading and trailing
/// edges, the corners, a window's frame). None when the part has no outer face.
pub fn panel_masks(c: &Cands, outer: &[super::skin_surface::Sample]) -> Option<(Vec<bool>, Vec<bool>)> {
    let own: Vec<super::skin_surface::Sample> = outer.iter().filter(|s| s.kind != super::skin_surface::GLASS).copied().collect();
    if own.is_empty() {
        return None;
    }
    let og = Grid::new(own.iter().map(|s| s.p).collect(), 0.05);
    let near: Vec<Option<usize>> = c.grid.pts.iter().map(|&p| og.nearest(p, PANEL_ON).map(|(k, _)| k as usize)).collect();
    let on: Vec<bool> = near.iter().map(|k| k.is_some()).collect();
    if on.iter().filter(|&&x| x).count() < 3 {
        return None;
    }
    let cand: Vec<(DVec3, DVec3)> = c.grid.pts.iter().zip(&near).map(|(&p, k)| (p, k.map_or(DVec3::ZERO, |k| own[k].n))).collect();
    let line = super::skin_surface::outline(&own, &cand);
    let line: Vec<bool> = line.iter().zip(&on).map(|(&l, &o)| l && o).collect();
    Some((on, line))
}

/// A panel's structure nodes on its visible face, in order (rulebook N6, "Placement"): its
/// sites first (hinges, latch, bolts at their FE joins), then the outer face's outline until
/// every outline candidate is within [`outline_gap`] of a node, then the crests and the fill on
/// the outer face (the candidates' crease weight); the inner panel and brackets only through
/// the seeds ([`depth_seeds`]) and the rigidifiers behind (rulebook B15).
pub fn panel_fps(c: &Cands, seeds: &[DVec3], budget: usize, mirror: bool, masks: &(Vec<bool>, Vec<bool>), gap: f64) -> Vec<DVec3> {
    let (on, line) = masks;
    let edge = fps_in(c, seeds, budget, mirror, Some(line), gap, true);
    fps_in(c, &edge, budget, mirror, Some(on), 0.0, true)
}

/// Which parts' fill stands on their outer surface (`FE_FILL_OUTER`: `body`, `covers`,
/// `both` or `none`; the default is [`FILL_OUTER_DEFAULT`]). Measured (2026-11-29, rulebook
/// §12.s): `body` left the Camry, Yaris, Taurus and Rogue unchanged node for node (their fill
/// already stands on the outer surface, which weighs it twice: [`OUTER_W`]) and moved only the
/// Silverado (C1 body p99 0.203 -> 0.168 m, but C9 edge 0.383 -> 0.358 and B3 one node more);
/// `covers` took the Taurus's front cover's triangles from 34 to 0. Neither is the default.
pub const FILL_OUTER_DEFAULT: &str = "none";

/// The candidates a part's fill takes first (rulebook N6, C1, C9): the body's within
/// [`OUTER_NEAR`] of its outer surface (fenders, rear quarters, rocker faces, the roof, the
/// pillars and the door surrounds: the places the skin needs a node), a cover's on its outer
/// face ([`panel_masks`]). The sites, the mounts and the members (at most
/// `members::MEMBER_SHARE` of the body's count) are seeds, placed wherever their joins and
/// sections are; only what they leave is the fill. None: the part's fill is unrestricted.
pub fn fill_mask(c: &Cands, kind: Kind, name: &str, outer: Option<&[DVec3]>, faces: Option<&[super::skin_surface::Sample]>) -> Option<Vec<bool>> {
    let which = std::env::var("FE_FILL_OUTER").unwrap_or_else(|_| FILL_OUTER_DEFAULT.into());
    let cover = super::bumper::is_cover(kind, name);
    let body = kind == Kind::Body;
    let on = match which.as_str() {
        "body" => body,
        "covers" => cover,
        "both" => body || cover,
        _ => false,
    };
    if !on {
        return None;
    }
    if cover {
        return panel_masks(c, faces?).map(|m| m.0);
    }
    let o = outer.filter(|o| !o.is_empty())?;
    let og = Grid::new(o.to_vec(), 0.05);
    let m: Vec<bool> = c.grid.pts.iter().map(|p| og.dist(*p, OUTER_NEAR) < OUTER_NEAR).collect();
    (m.iter().filter(|&&x| x).count() >= 3).then_some(m)
}

/// [`fps_in`] with the fill inside `allowed` first, then (when that leaves the count short:
/// every allowed candidate within `MIN_SEP` of a node) anywhere: the count is kept.
pub fn fps_fill(c: &Cands, seeds: &[DVec3], budget: usize, mirror: bool, allowed: &[bool], exact: bool) -> Vec<DVec3> {
    let a = fps_in(c, seeds, budget, mirror, Some(allowed), 0.0, exact);
    let units: usize = a.iter().map(|p| if mirror && p.x != 0.0 { 2 } else { 1 }).sum();
    if units + 1 >= budget {
        return a;
    }
    fps_in(c, &a, budget, mirror, None, 0.0, exact)
}

/// How far (m) a cover's bolt seed looks for the cover's own outer face: rulebook N12's
/// hardware reach (`hardware::HARDWARE_REACH`, 0.15 m), so the site's beams still find it.
pub const BOLT_FACE_REACH: f64 = 0.15;

/// A cover's bolt node where its FE join meets the cover's face (rulebook N6, N12): the cover's
/// candidate on its outer face (`on`, [`panel_masks`]) nearest the join, within
/// [`BOLT_FACE_REACH`]; with none there the join itself. A cover's clips sit on its flanges, at
/// or near the face's outline, so its bolt nodes are face nodes too: on the Yaris's 9- and
/// 6-node covers, 6 of each were bolt nodes on hidden brackets 10-20 cm behind the face and the
/// face had 3 and 0 nodes of its own, no triangle on either.
pub fn bolt_on_face(c: &Cands, on: &[bool], p: DVec3) -> DVec3 {
    let mut best: Option<(f64, usize)> = None;
    c.grid.within(p, BOLT_FACE_REACH, |i, d| {
        let i = i as usize;
        if on[i] && best.is_none_or(|(b, k)| d < b || (d == b && i < k)) {
            best = Some((d, i));
        }
    });
    best.map_or(p, |(_, i)| c.grid.pts[i])
}

/// A group's node name prefix.
pub fn prefix(name: &str, kind: Kind) -> String {
    match kind {
        Kind::Body => "b".into(),
        Kind::Frame if name == super::classify::BED => "bd".into(),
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

/// A candidate on the part's outer surface (within this of an outer sample, m) weighs this
/// much more: the body's nodes are its skin's nodes where they can be (one tier, as the
/// generated cars), so the skin needs fewer nodes of its own.
pub const OUTER_NEAR: f64 = 0.03;
pub const OUTER_W: f64 = 1.0;

/// The skin's need on a placed structure: the units `surface_nodes` would add (an off-plane
/// node of a symmetric part counts twice, its image).
pub type SkinNeed<'a> = &'a dyn Fn(usize, &[DVec3]) -> usize;

/// A mirrored node this far (m) from its own side's FE surface stays the mirror image (N6's
/// "within 2 cm").
pub const MIRROR_ON: f64 = 0.02;
/// How far (m) an image off its surface looks for the steel it stands for.
pub const MIRROR_REACH: f64 = 0.2;

/// Positions of a sampled symmetric group with their images.
fn expand(pts: &[DVec3], sym: bool) -> Vec<DVec3> {
    let mut v = Vec::new();
    for &p in pts {
        v.push(p);
        if sym && p.x != 0.0 {
            v.push(DVec3::new(-p.x, p.y, p.z));
        }
    }
    v
}

/// The structure of a sheet group under its budget: `n - s` nodes, `s` the skin's need on
/// them (at most `skin_most`), iterated from the most structure the skin allows until `s`
/// stops falling (module docs of [`super::budget`]). Returns (positions, structure units,
/// skin units).
fn settle(c: &Cands, seeds: &[DVec3], n: usize, skin_most: usize, sym: bool, need: &dyn Fn(&[DVec3]) -> usize, fps: &dyn Fn(&Cands, &[DVec3], usize, bool) -> Vec<DVec3>) -> (Vec<DVec3>, usize, usize) {
    let units = |pts: &[DVec3]| expand(pts, sym).len();
    let mut s = need(&expand(&fps(c, seeds, n - skin_most, sym), sym)).min(skin_most);
    let mut pts = fps(c, seeds, n - s, sym);
    for _ in 0..6 {
        let s2 = need(&expand(&pts, sym)).min(skin_most);
        if s2 >= s {
            break;
        }
        s = s2;
        pts = fps(c, seeds, n - s, sym);
    }
    let st = units(&pts);
    if std::env::var("FE_BUDGET_DEBUG").is_ok() {
        eprintln!("settle n {n} skin_most {skin_most}: structure {st}, skin {s}, need now {}", need(&expand(&pts, sym)));
    }
    (pts, st, s)
}

/// Rounds of [`depth_seeds`] a group's placement takes at most.
pub const DEPTH_ROUNDS: usize = 3;
/// How far (m) a depth node lies from the flat node it holds, and how steeply off its plane.
pub const DEPTH_REACH: f64 = 0.6;
pub const DEPTH_COS: f64 = 0.5;

/// Rulebook B3 by construction at placement (panels with real depth). A node whose nearest
/// neighbours (as its beams will be) lie in one plane, with no node of its part within
/// `connect::BRACE_REACH_FLAT` off that plane (|cos| to its weak axis at least 0.3, what
/// `connect::hold_all` braces to), cannot be held out of its plane by its own part's beams:
/// the part's own steel off that plane (its candidate within [`DEPTH_REACH`] most along the
/// weak axis, |cos| at least [`DEPTH_COS`], at least `MIN_SEP` from every node) becomes a seed,
/// so one of the part's counted nodes stands there (a bumper beam's other wall, a cover's
/// lower edge, a rail's other flange). The count is unchanged; with no such steel the part
/// has no depth there and the node is left to the report.
pub fn depth_seeds(c: &Cands, placed: &[DVec3], sym: bool) -> Vec<DVec3> {
    use super::connect::BRACE_REACH_FLAT;
    use super::draft::{dir_tensor, spread};
    let mut all: Vec<DVec3> = placed.to_vec();
    let mut out = Vec::new();
    for &p in placed {
        if sym && p.x < 0.0 {
            continue;
        }
        // every node its beams and braces could ever reach: their least direction is the one
        // no beam of its part can hold it in
        let reach: Vec<DVec3> = all.iter().copied().filter(|&q| (MIN_SEP - 1e-9..=BRACE_REACH_FLAT).contains(&p.distance(q))).collect();
        if reach.is_empty() {
            continue;
        }
        let (_, weak) = spread(dir_tensor(reach.iter().map(|&q| q - p)));
        let off = |q: DVec3| {
            let l = p.distance(q);
            (MIN_SEP - 1e-9..=BRACE_REACH_FLAT).contains(&l) && ((q - p) / l).dot(weak).abs() >= 0.3
        };
        if all.iter().any(|&q| off(q)) {
            continue;
        }
        let best = c
            .grid
            .pts
            .iter()
            .filter(|q| (!sym || q.x > -SNAP) && q.y >= GROUND_CLEAR)
            .map(|&q| (q, p.distance(q)))
            .filter(|&(q, l)| (MIN_SEP..=DEPTH_REACH).contains(&l) && ((q - p) / l).dot(weak).abs() >= DEPTH_COS)
            .filter(|&(q, _)| all.iter().all(|&o| o.distance(q) >= MIN_SEP && (!sym || o.distance(DVec3::new(-q.x, q.y, q.z)) >= MIN_SEP || q.x.abs() < SNAP)))
            .max_by(|a, b| {
                let s = |x: &(DVec3, f64)| ((x.0 - p) / x.1).dot(weak).abs() / (0.3 + x.1);
                s(a).total_cmp(&s(b)).then_with(|| b.0.to_array().partial_cmp(&a.0.to_array()).unwrap_or(std::cmp::Ordering::Equal))
            });
        if let Some((q, _)) = best {
            let q = if sym && q.x.abs() < SNAP { DVec3::new(0.0, q.y, q.z) } else { q };
            all.push(q);
            if sym && q.x != 0.0 {
                all.push(DVec3::new(-q.x, q.y, q.z));
            }
            out.push(q);
        }
    }
    out
}

/// Place every group's nodes into `d` (whose groups match `cls.groups` by index), except
/// the hubs (`wheels::hub_nodes`): each sheet group's structure under its budget (the skin's
/// share left for `skin_nodes::add`), `seeds[g]` its fixed sites, `outer[g]` its outer
/// surface's points. Returns each sheet group's candidates (for the beams and the report).
#[allow(clippy::too_many_arguments)]
pub fn place(s: &Summary, cls: &Classification, seeds: &[Vec<DVec3>], budget: &mut Budget, outer: &[Vec<DVec3>], faces: &[Vec<super::skin_surface::Sample>], need: SkinNeed, d: &mut Draft) -> Vec<Option<Cands>> {
    let mut cands: Vec<Option<Cands>> = Vec::new();
    for (g, gr) in cls.groups.iter().enumerate() {
        let pre = d.groups[g].prefix.clone();
        if gr.kind.sheet() {
            let voxel = if matches!(gr.kind, Kind::Body | Kind::Frame) { 0.03 } else { 0.02 };
            let parts: Vec<usize> = gr.parts.iter().copied().filter(|&p| s.model.parts[p].kind == "shell").collect();
            let mut c = candidates(s, &parts, voxel);
            if let Some(o) = outer.get(g).filter(|o| !o.is_empty()) {
                let og = Grid::new(o.clone(), 0.05);
                for (i, p) in c.grid.pts.iter().enumerate() {
                    if og.dist(*p, OUTER_NEAR) < OUTER_NEAR {
                        c.w[i] *= 1.0 + OUTER_W;
                    }
                }
            }
            if let Some(src) = gr.mirror {
                if let (Some(a), Some(b)) = (budget.parts[src].clone(), budget.parts[g].as_mut()) {
                    (b.count, b.structure, b.skin) = (a.count, a.structure, a.skin);
                }
                for (k, i) in d.of(src).into_iter().enumerate() {
                    let p = d.p(i);
                    d.node(g, format!("{pre}{k}"), DVec3::new(-p.x, p.y, p.z), true);
                }
            } else {
                let sym = !matches!(gr.kind, Kind::Door);
                let mut n = budget.count(g).unwrap_or(0);
                let mut sd = seeds[g].clone();
                if super::bumper::is_cover(gr.kind, &gr.name) {
                    if let Some((on, _)) = faces.get(g).and_then(|f| panel_masks(&c, f)) {
                        sd = sd.iter().map(|&p| bolt_on_face(&c, &on, p)).collect();
                    }
                }
                // a closure's or a cover's nodes on its visible face first (`panel_fps`); the
                // body, a frame and a bumper beam by the weighted sample
                // (`FE_PANEL_FACE=closures` on, `=all` covers too, `=covers` covers only: measurements)
                let face = std::env::var("FE_PANEL_FACE").unwrap_or_default();
                let cover = super::bumper::is_cover(gr.kind, &gr.name);
                // a cover keeps the weighted sample (its few structure nodes are mostly its bolt
                // sites, and the outline's farthest points are its wrap's far ends: C1 Yaris 0.231
                // -> 0.367 m, Taurus 0.105 -> 0.205 with covers on the face rule); its face is its
                // skin's (share 0.5, the outline's 0.13 m gap in `skin_surface`), its count exact
                // OFF by default (deciding-tradeoffs rule 1): with the closures on their face the
                // Rogue created 8.3 J in one of two S11 runs and the Yaris 390 J (0 J with it off,
                // everything else the same); `FE_PANEL_FACE=closures` turns it on to measure
                let face_on = match face.as_str() {
                    "closures" => !cover,
                    "all" => true,
                    "covers" => cover,
                    _ => false,
                };
                let masks = if is_panel(gr.kind, &gr.name) && face_on { faces.get(g).and_then(|f| panel_masks(&c, f)) } else { None };
                let gap = outline_gap(gr.kind);
                let masks_r = &masks;
                // the fill (what the sites, mounts and members leave) on the outer surface the
                // skin needs (`fill_mask`)
                let fill = fill_mask(&c, gr.kind, &gr.name, outer.get(g).map(|v| v.as_slice()), faces.get(g).map(|v| v.as_slice()));
                let fill_r = &fill;
                let place_with = |exact: bool| {
                    move |c: &Cands, sd: &[DVec3], b: usize, m: bool| match (masks_r, fill_r) {
                        (Some(mk), _) => panel_fps(c, sd, b, m, mk, gap),
                        (None, Some(f)) => fps_fill(c, sd, b, m, f, exact),
                        (None, None) => fps_in(c, sd, b, m, None, 0.0, exact),
                    }
                };
                // rulebook N3, the count exactly: a symmetric cover's structure leaves its skin an
                // even room (pairs, which a strip always has room for; a centre-plane place it often
                // has not: the Taurus's rear cover's structure took 7 of 12, its skin found two pairs
                // and no centre place, 11 nodes). Its last pair passing the structure's share is
                // kept when the room it leaves is even (the Yaris's front cover: 7 of 9, C1 0.231 m
                // against 0.367 with the structure held to 6), else the structure is held to it
                let most = if matches!(gr.kind, Kind::Body | Kind::Frame) { budget.skin_most_after(g, seed_takes(&c, &sd, n, sym).iter().sum()) } else { budget.skin_most(g) };
                let settle_c = |sd: &[DVec3], n: usize| {
                    let r = settle(&c, sd, n, most, sym, &|h: &[DVec3]| need(g, h), &place_with(false));
                    if cover && sym && (n.saturating_sub(r.1)) % 2 == 1 && !std::env::var("FE_COVER_EXACT").is_ok_and(|v| v == "0") {
                        return settle(&c, sd, n, most, sym, &|h: &[DVec3]| need(g, h), &place_with(true));
                    }
                    r
                };
                let (mut pts, mut st, mut sk) = settle_c(&sd, n);
                // rulebook B3 by construction (panels with depth): a node with no node of its
                // part off its plane takes one of the part's own nodes on its steel there
                // (a frame and a bumper cover; closures and bumper beams are held out of their plane by
                // their rigidifiers, rulebook B15, a unibody's shell by its bracing). A frame has no
                // count band (N2, N3) and its count grows by these nodes: taken from its members'
                // stations they softened the Silverado in S11 (crush 0.60 -> 0.71 m) with no reference
                // to judge by; a cover keeps its count (N3). Rigidifiers on a cover were measured and
                // rejected: its contact nodes lighter by their share, the Rogue created 10.5 J in S11
                let frame = gr.kind == Kind::Frame;
                let rounds = if frame || super::bumper::is_cover(gr.kind, &gr.name) { DEPTH_ROUNDS } else { 0 };
                for _ in 0..rounds {
                    let more = depth_seeds(&c, &expand(&pts, sym), sym);
                    if more.is_empty() {
                        break;
                    }
                    if std::env::var("FE_DEPTH_DEBUG").is_ok() {
                        eprintln!("depth: {} takes {} seeds {:?}", gr.name, more.len(), more);
                    }
                    // first: a hard rule (B3) before the members' and the surface's nodes
                    if frame {
                        let k = expand(&more, sym).len();
                        n += k;
                        if let Some(b) = budget.parts[g].as_mut() {
                            b.count = n;
                            b.yields.push(format!("B3: {k} nodes on the frame's own steel off the plane of nodes with none (nodes::depth_seeds), added to the count"));
                        }
                    }
                    sd.splice(0..0, more);
                    (pts, st, sk) = settle_c(&sd, n);
                }
                if let Some(b) = budget.parts[g].as_mut() {
                    (b.structure, b.skin) = (st, sk);
                }
                for (k, p) in pts.iter().enumerate() {
                    if !sym {
                        d.node(g, format!("{pre}{k}"), *p, true);
                    } else if p.x == 0.0 {
                        d.node(g, format!("{pre}{k}c"), *p, true);
                    } else {
                        d.node(g, format!("{pre}{k}l"), *p, true);
                        // an FE part is not always symmetric (the Camry's right side has no
                        // steel at five of its left nodes' images, 7-20 cm away: rulebook N6):
                        // an image off its own FE surface goes to the nearest steel there; with
                        // none within reach it stands for nothing and is not placed
                        let q = DVec3::new(-p.x, p.y, p.z);
                        let q = match c.grid.nearest(q, MIRROR_REACH) {
                            Some((_, dist)) if dist <= MIRROR_ON => Some(q),
                            Some((i, _)) => Some(c.grid.pts[i as usize]),
                            None => None,
                        };
                        if let Some(q) = q {
                            d.node(g, format!("{pre}{k}r"), q, true);
                        }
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
