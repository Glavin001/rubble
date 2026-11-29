//! The strength module in the reduction: each body, frame and closure beam's yield from the
//! real steel between its nodes ([`super::strength`]), its share of the section it crosses,
//! the braces, the placeholder fallback, and the station-force table for the scorecard.
//!
//! **Sharing (rulebook Y3).** A chord (a structure or panel beam) stands for its share of the
//! member it lies on: at its governing station the member's section force F is shared by every
//! chord of the same group that crosses that plane inside the member's walls' box (grown by
//! [`SHARE_MARGIN`]) running along it (|cos| ≥ [`SHARE_ALONG`]); each gets F / Σ|cos|, so
//! their summed axial force is F. Each chord computes its own share from its own cut: the
//! rule is a function of the geometry alone, so it is deterministic and does not depend on
//! the beams' order.
//!
//! **Braces** (`BraceMode`). `Small` (the default): [`BRACE_SHARE`] (0.10) of the section
//! force of the strongest member at either of its nodes (rulebook Y3, "braces across the bay
//! at most 0.10 of the bay"; section-matching §4 rule 1: nothing else in a member's bay
//! carries axial load it would not carry in the car). `Share`: a brace takes one more
//! chord's share, the largest chord yield at its nodes.
//!
//! **Fallback**: a beam with no steel between its nodes (a station whose nearest wall is past
//! the reduction's steel tolerance) keeps the placeholder, `connect::yield_for`.

use super::classify::{Classification, Kind};
use super::coarse::{BeamKind, BeamRole};
use super::connect::zone_at;
use super::cut::{CutIndex, CutOptions, Plane};
use super::draft::Draft;
use super::report::Rule;
use super::strength::*;
use engine_vehiclegen::crash::Zone;
use glam::DVec3;
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BraceMode {
    #[default]
    Small,
    Share,
}

#[derive(Clone, Debug)]
pub struct StrengthOptions {
    /// Yields from the real sections; false: the placeholder everywhere (for comparison).
    pub enabled: bool,
    pub braces: BraceMode,
    /// Rulebook Y2: × the deck's Cowper-Symonds factor (default off).
    pub crash_rate: bool,
    /// Stations of the scorecard's table, nose to tail.
    pub stations: usize,
}

impl Default for StrengthOptions {
    fn default() -> Self {
        StrengthOptions { enabled: true, braces: BraceMode::Small, crash_rate: false, stations: 16 }
    }
}

/// One station of the scorecard's table: the real sections' force crossing z against the
/// coarse beams' summed yields' axial components (N).
#[derive(Clone, Debug, Serialize)]
pub struct StationRow {
    pub z_m: f64,
    /// The bay's length along the car (m): the crossing chords' median span.
    pub bay_m: f64,
    /// Σ over the real members at the station of each one's least force across the bay.
    pub real_n: f64,
    /// The single cut at the station (all its steel, as before 2026-11-29).
    pub real_cut_n: f64,
    /// The members that end inside the bay (their force at the station).
    pub real_ended_n: f64,
    pub real_cells: usize,
    pub coarse_n: f64,
    /// The braces' part of `coarse_n` (N).
    pub coarse_brace_n: f64,
    pub coarse_beams: usize,
    pub ratio: f64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct StrengthReport {
    pub enabled: bool,
    pub braces: BraceMode,
    pub crash_rate: bool,
    /// Beams by how their yield was set.
    pub counts: BTreeMap<String, usize>,
    /// Fallbacks to the placeholder by group and role.
    pub fallback: BTreeMap<String, usize>,
    /// Yield p50 (kN) by group and role.
    pub yield_p50_kn: BTreeMap<String, f64>,
    /// The rate factor p50 over the mapped chords (reported; applied only with crash_rate).
    pub rate_factor_p50: f64,
    /// The most force at one chord station no chord stood for (N).
    pub partition_lost_max_n: f64,
    pub stations: Vec<StationRow>,
}

/// A part is a member (not a panel) when its steel's largest principal spread is at least
/// this many times its second (the variance ratio; 4: twice the standard deviation).
pub const MEMBER_ELONGATION: f64 = 4.0;
/// A member runs along the car when its axis is within 60° of it (|cos| ≥ 0.5).
pub const ALONG_COS: f64 = 0.5;
/// A panel lies across the car (a dash panel, a bulkhead) when its normal is within 45° of
/// the car's axis (|cos| > 0.707).
pub const ACROSS_NORMAL_COS: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Each part's steel as a member or a panel: the area-weighted principal axes of its
/// triangles. A member (elongated) has its axis; a panel its normal.
#[derive(Clone, Copy, Debug)]
pub enum PartShape {
    Member(DVec3),
    Panel(DVec3),
    Empty,
}

impl PartShape {
    /// Does this part's steel run through a cut of normal `n` (unit)? A member when its axis
    /// is within 60 degrees of the normal; a panel unless its normal is within 45 degrees of
    /// it (the panel lies in the cut's plane). Cross members, roof bows, pillars and bulkheads
    /// carry no load through a cut along the car, whatever the cut's placement.
    pub fn through(self, n: DVec3) -> bool {
        match self {
            PartShape::Member(a) => a.dot(n).abs() >= ALONG_COS,
            PartShape::Panel(m) => m.dot(n).abs() <= ACROSS_NORMAL_COS,
            PartShape::Empty => false,
        }
    }
}

/// Every part's [`PartShape`].
pub fn part_shapes(index: &CutIndex) -> Vec<PartShape> {
    let m = &index.mesh;
    let np = m.part_steel.len();
    let (mut w, mut s1, mut s2) = (vec![0.0f64; np], vec![DVec3::ZERO; np], vec![[[0.0f64; 3]; 3]; np]);
    for (t, tri) in m.triangles.iter().enumerate() {
        let p = m.tri_part[t] as usize;
        let v = tri.map(|i| DVec3::from_array(m.positions[i as usize].map(f64::from)));
        let aw = (v[1] - v[0]).cross(v[2] - v[0]).length() / 6.0;
        for q in v {
            w[p] += aw;
            s1[p] += q * aw;
            for i in 0..3 {
                for j in 0..3 {
                    s2[p][i][j] += aw * q[i] * q[j];
                }
            }
        }
    }
    (0..np)
        .map(|p| {
            if w[p] <= 0.0 {
                return PartShape::Empty;
            }
            let c = s1[p] / w[p];
            let mut cov = [[0.0f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    cov[i][j] = s2[p][i][j] / w[p] - c[i] * c[j];
                }
            }
            let (val, vec) = crate::authoring::node_frames::jacobi3(cov);
            let mut k = [0usize, 1, 2];
            k.sort_by(|&a, &b| val[b].total_cmp(&val[a]));
            let axis = |i: usize| DVec3::from_array(vec[k[i]]).normalize_or_zero();
            if val[k[0]] >= MEMBER_ELONGATION * val[k[1]].max(1e-12) {
                PartShape::Member(axis(0))
            } else {
                PartShape::Panel(axis(2))
            }
        })
        .collect()
}

fn p50(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn kinds_with_strength(k: Kind) -> bool {
    matches!(k, Kind::Body | Kind::Frame | Kind::Door | Kind::Hood | Kind::Trunk)
}

/// The beams the module sets: plain beams inside a body, frame or closure group.
fn eligible(d: &Draft) -> Vec<usize> {
    (0..d.beams.len())
        .filter(|&i| {
            let b = &d.beams[i];
            let g = b.group;
            kinds_with_strength(d.groups[g].kind)
                && d.nodes[b.a].group == g
                && d.nodes[b.b].group == g
                && b.kind == BeamKind::Normal
                && matches!(b.role, BeamRole::Structure | BeamRole::Panel | BeamRole::Brace)
        })
        .collect()
}

/// Each node's nearest other node of its group (m).
fn spacing(d: &Draft) -> Vec<f64> {
    (0..d.nodes.len())
        .map(|i| {
            let g = d.nodes[i].group;
            (0..d.nodes.len()).filter(|&j| j != i && d.nodes[j].group == g).map(|j| d.len(i, j)).fold(f64::INFINITY, f64::min)
        })
        .collect()
}

/// Does the segment p-q cross the plane inside the box [lo, hi] (grown by the margin)?
/// Returns |cos| of the segment to the normal.
fn crossing(pl: &Plane, lo: [f64; 2], hi: [f64; 2], p: DVec3, q: DVec3) -> Option<f64> {
    let (o, n) = (pl.o(), pl.n());
    let (dp, dq) = ((p - o).dot(n), (q - o).dot(n));
    if dp * dq > 0.0 || dp == dq {
        return None;
    }
    let x = p + (q - p) * (dp / (dp - dq)) - o;
    let uv = [x.dot(DVec3::from_array(pl.u)), x.dot(DVec3::from_array(pl.v))];
    let inside = (0..2).all(|k| uv[k] >= lo[k] - SHARE_MARGIN && uv[k] <= hi[k] + SHARE_MARGIN);
    let c = ((q - p).normalize().dot(n)).abs();
    (inside && c >= SHARE_ALONG).then_some(c)
}

/// [`crossing`] at any angle (a brace's |cos| however small).
fn crossing_any(pl: &Plane, lo: [f64; 2], hi: [f64; 2], p: DVec3, q: DVec3) -> Option<f64> {
    let (o, n) = (pl.o(), pl.n());
    let (dp, dq) = ((p - o).dot(n), (q - o).dot(n));
    if dp * dq > 0.0 || dp == dq {
        return None;
    }
    let x = p + (q - p) * (dp / (dp - dq)) - o;
    let uv = [x.dot(DVec3::from_array(pl.u)), x.dot(DVec3::from_array(pl.v))];
    let inside = (0..2).all(|k| uv[k] >= lo[k] - SHARE_MARGIN && uv[k] <= hi[k] + SHARE_MARGIN);
    inside.then(|| ((q - p).normalize().dot(n)).abs())
}

/// The most of a member's force the braces crossing its section take (the rest is its
/// chords'): beyond it the chords keep half.
pub const BRACE_CAP: f64 = 0.5;

/// Set every eligible beam's yield (see the module docs) and make the station table.
pub fn assign(d: &mut Draft, cls: &Classification, index: &CutIndex, o: &StrengthOptions) -> StrengthReport {
    let mut rep = StrengthReport { enabled: o.enabled, braces: o.braces, crash_rate: o.crash_rate, ..Default::default() };
    let np = index.mesh.part_steel.len();
    let masks: Vec<Vec<bool>> = cls
        .groups
        .iter()
        .map(|g| {
            let mut m = vec![false; np];
            for &p in &g.parts {
                m[p] = true;
            }
            m
        })
        .collect();
    let el = eligible(d);
    let w = window(cls, index, &masks);
    if o.enabled {
        set_yields(d, &el, &masks, index, o, &mut rep);
    }
    let mut ys: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for &i in &el {
        let b = &d.beams[i];
        if let Some(y) = b.yield_n {
            ys.entry(format!("{} {:?}", d.groups[b.group].name, b.role).to_lowercase()).or_default().push(y * 1e-3);
        }
    }
    rep.yield_p50_kn = ys.into_iter().map(|(k, v)| (k, p50(v))).collect();
    rep.stations = w.map_or(Vec::new(), |w| stations(d, &el, index, &w, o.stations));
    rep
}

/// Stations along a chord for the partition (shares of its length): the whole span, since a
/// coarse beam stands for its member over all of it and members in series fold at their
/// weakest section (rulebook §12, Y1).
pub const SPAN_STATIONS: [f64; 5] = [0.1, 0.3, 0.5, 0.7, 0.9];
/// The partition's window half size about a chord's station (m): its neighbours' crossings
/// and the steel between them.
pub const PARTITION_HALF: f64 = 0.35;
/// A strip of an open wall is the nearest crossing chord's when within this (m); farther, a
/// panel no chord stands for (reported).
pub const PIECE_REACH: f64 = 0.25;

/// A beam crossing a station's plane: its index, the crossing in (u, v), |cos| to the normal.
fn crossings(pl: &Plane, half: f64, d: &Draft, beams: &[usize], along_min: f64) -> Vec<(usize, [f64; 2], f64)> {
    let (o, n) = (pl.o(), pl.n());
    beams
        .iter()
        .filter_map(|&j| {
            let (p, q) = (d.p(d.beams[j].a), d.p(d.beams[j].b));
            let (dp, dq) = ((p - o).dot(n), (q - o).dot(n));
            if dp * dq > 0.0 || dp == dq {
                return None;
            }
            let x = p + (q - p) * (dp / (dp - dq)) - o;
            let uv = [x.dot(DVec3::from_array(pl.u)), x.dot(DVec3::from_array(pl.v))];
            let c = ((q - p).normalize().dot(n)).abs();
            (uv[0].abs() <= half && uv[1].abs() <= half && c >= along_min).then_some((j, uv, c))
        })
        .collect()
}

fn in_box(uv: [f64; 2], lo: [f64; 2], hi: [f64; 2], m: f64) -> bool {
    (0..2).all(|k| uv[k] >= lo[k] - m && uv[k] <= hi[k] + m)
}

fn box_dist(uv: [f64; 2], lo: [f64; 2], hi: [f64; 2]) -> f64 {
    let dx = (lo[0] - uv[0]).max(uv[0] - hi[0]).max(0.0);
    let dy = (lo[1] - uv[1]).max(uv[1] - hi[1]).max(0.0);
    dx.hypot(dy)
}

/// What a cut's steel gives each crossing chord (its yield's share, N, so that Σ y·|cos| over
/// the chords sharing a piece is the piece's force less the braces' share), and the force of
/// the pieces no chord stands for.
fn partition(pieces: &[Piece], chords: &[(usize, [f64; 2], f64)], braces: &[(usize, [f64; 2], f64)]) -> (BTreeMap<usize, f64>, f64) {
    let mut got: BTreeMap<usize, f64> = BTreeMap::new();
    let mut lost = 0.0;
    for p in pieces {
        let share: Vec<&(usize, [f64; 2], f64)> = if p.cell {
            // a closed member: the chords crossing inside its walls' box
            chords.iter().filter(|c| in_box(c.1, p.lo, p.hi, SHARE_MARGIN)).collect()
        } else {
            // a strip: the nearest chord within reach (the panel is shared once among them)
            chords.iter().map(|c| (box_dist(c.1, p.lo, p.hi), c)).filter(|x| x.0 <= PIECE_REACH).min_by(|a, b| a.0.total_cmp(&b.0).then(a.1 .0.cmp(&b.1 .0))).map(|x| vec![x.1]).unwrap_or_default()
        };
        let sc: f64 = share.iter().map(|c| c.2).sum();
        if share.is_empty() || sc <= 0.0 {
            lost += p.force_n;
            continue;
        }
        let b: f64 = braces.iter().filter(|c| in_box(c.1, p.lo, p.hi, SHARE_MARGIN)).map(|c| c.2).sum::<f64>() * BRACE_SHARE;
        let f = p.force_n * (1.0 - b.min(BRACE_CAP));
        for c in share {
            *got.entry(c.0).or_insert(0.0) += f / sc;
        }
    }
    (got, lost)
}

fn set_yields(d: &mut Draft, el: &[usize], masks: &[Vec<bool>], index: &CutIndex, o: &StrengthOptions, rep: &mut StrengthReport) {
    let chord = |d: &Draft, i: usize| d.beams[i].role != BeamRole::Brace;
    let shapes = part_shapes(index);
    let mut by_group: BTreeMap<usize, (Vec<usize>, Vec<usize>)> = BTreeMap::new();
    for &i in el {
        let e = by_group.entry(d.beams[i].group).or_default();
        if chord(d, i) {
            e.0.push(i);
        } else {
            e.1.push(i);
        }
    }
    // each chord: at stations over its whole span, the steel of its group running along it,
    // cut normal to it, partitioned among the chords crossing that plane; its yield the least
    let mut chord_yield: BTreeMap<usize, f64> = BTreeMap::new();
    let mut force_of: BTreeMap<usize, f64> = BTreeMap::new();
    let mut rates = Vec::new();
    let mut gap = 0usize;
    let mut lost_max: f64 = 0.0;
    for (&g, (chords, braces)) in &by_group {
        for &i in chords {
            let b = &d.beams[i];
            let (pa, pb) = (d.p(b.a), d.p(b.b));
            let along = (pb - pa).normalize_or_zero();
            let mask: Vec<bool> = masks[g].iter().zip(&shapes).map(|(&m, s)| m && s.through(along)).collect();
            let copt = CutOptions { half: [PARTITION_HALF; 2], tol: super::cut::DEFAULT_TOL, connected: false, parts: Some(&mask) };
            let mut least: Option<(f64, f64)> = None;
            let mut any = false;
            for f in SPAN_STATIONS {
                let pl = Plane::new(pa + (pb - pa) * f, pb - pa);
                let sec = index.cut(&pl, &copt);
                let ps = pieces(index, &sec);
                let cs = crossings(&pl, PARTITION_HALF, d, chords, SHARE_ALONG);
                let bs = crossings(&pl, PARTITION_HALF, d, braces, 0.0);
                let (got, lost) = partition(&ps, &cs, &bs);
                lost_max = lost_max.max(lost);
                let y = got.get(&i).copied().unwrap_or(0.0);
                any |= y > 0.0;
                if least.is_none_or(|l| y < l.0) {
                    least = Some((y, if y > 0.0 { section_rate(index, &sec) } else { 1.0 }));
                }
            }
            match least.filter(|&(y, _)| y > 0.0) {
                Some((y, rf)) => {
                    rates.push(rf);
                    let y = if o.crash_rate { y * rf } else { y };
                    chord_yield.insert(i, y);
                    force_of.insert(i, y);
                    *rep.counts.entry("chord from its steel".into()).or_insert(0) += 1;
                }
                None => {
                    // no steel of its own at some station of its span: not a member there (in
                    // series with nothing), so it holds shape as a brace does
                    gap += 1;
                    *rep.counts.entry(if any { "chord with a gap in its steel (brace share)" } else { "chord with no steel (brace share)" }.into()).or_insert(0) += 1;
                }
            }
        }
    }
    let _ = gap;
    rep.rate_factor_p50 = p50(rates);
    rep.partition_lost_max_n = lost_max;
    // braces and chords without steel: BRACE_SHARE of the strongest steel chord at their nodes
    let mut at: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &i in chord_yield.keys() {
        at.entry(d.beams[i].a).or_default().push(i);
        at.entry(d.beams[i].b).or_default().push(i);
    }
    let mut brace_yield: BTreeMap<usize, f64> = BTreeMap::new();
    for &i in el.iter().filter(|i| !chord_yield.contains_key(i)) {
        let b = &d.beams[i];
        let near = [b.a, b.b].iter().flat_map(|n| at.get(n).cloned().unwrap_or_default()).filter(|&j| d.beams[j].group == b.group).map(|j| force_of[&j]).fold(0.0, f64::max);
        if near > 0.0 {
            let y = match o.braces {
                BraceMode::Small => BRACE_SHARE * near,
                BraceMode::Share => near,
            };
            brace_yield.insert(i, y);
            if !chord(d, i) {
                *rep.counts.entry(format!("brace {:?}", o.braces).to_lowercase()).or_insert(0) += 1;
            }
        } else {
            *rep.fallback.entry(format!("{} {:?}, no steel chord at its nodes", d.groups[b.group].name, b.role).to_lowercase()).or_insert(0) += 1;
            *rep.counts.entry("fallback (placeholder)".into()).or_insert(0) += 1;
        }
    }
    for (i, y) in chord_yield.into_iter().chain(brace_yield) {
        d.beams[i].yield_n = Some(y);
    }
}


/// The station cuts' window: the strength groups' parts whose steel runs along the car (a
/// cross member or a panel lying in the cut's plane has its walls cut along their length, the
/// Camry's 3.6-4.5 MN spikes at the dash and seat cross members, and carries no load along
/// the car), the body's extents (z from its front to its back) and the window about them.
struct Window {
    mask: Vec<bool>,
    c: [f64; 2],
    half: [f64; 2],
    z: [f64; 2],
}

fn window(cls: &Classification, index: &CutIndex, masks: &[Vec<bool>]) -> Option<Window> {
    let body = cls.groups.first()?;
    let mut mask = vec![false; index.mesh.part_steel.len()];
    for (g, gr) in cls.groups.iter().enumerate() {
        if kinds_with_strength(gr.kind) {
            for (p, &m) in masks[g].iter().enumerate() {
                mask[p] |= m;
            }
        }
    }
    for (m, a) in mask.iter_mut().zip(part_shapes(index)) {
        *m &= a.through(DVec3::Z);
    }
    let (lo, hi) = (body.lo, body.hi);
    Some(Window { mask, c: [0.5 * (lo.x + hi.x), 0.5 * (lo.y + hi.y)], half: [0.5 * (hi.x - lo.x) + 0.1, 0.5 * (hi.y - lo.y) + 0.1], z: [lo.z, hi.z] })
}

/// The beams of `el` crossing z = `z`, with |cos| of each to the car's axis.
fn crossing_z(d: &Draft, el: &[usize], z: f64) -> Vec<(usize, f64)> {
    el.iter()
        .filter_map(|&i| {
            let b = &d.beams[i];
            let (p, q) = (d.p(b.a), d.p(b.b));
            ((p.z - z) * (q.z - z) < 0.0).then(|| (i, (q.z - p.z).abs() / p.distance(q)))
        })
        .collect()
}

/// Cuts across a station's bay this far apart (m).
pub const BAY_STEP: f64 = 0.04;
/// A real member "ends inside the bay" when its least force there is under this share of
/// its force at the station (reported).
pub const ENDS_SHARE: f64 = 0.25;

/// The real side of a station (rulebook §12, Y1): each real member at the station's cut (a
/// passing cell, or one straight strip of an open wall) followed across the bay the crossing
/// chords span (the steel at each cut inside its walls' box), and its least force there
/// (members in series fold at their weakest section); Σ over the members. Returns (Σ least,
/// the force of the members that end inside the bay, the bay's half length).
fn real_bay(index: &CutIndex, w: &Window, z: f64, h: f64) -> (f64, f64) {
    let copt = CutOptions { half: w.half, tol: super::cut::DEFAULT_TOL, connected: false, parts: Some(&w.mask) };
    let at = |z: f64| {
        let pl = Plane::new(DVec3::new(w.c[0], w.c[1], z), DVec3::Z);
        let sec = index.cut(&pl, &copt);
        pieces(index, &sec)
    };
    let here = at(z);
    // the members: runs (cells are runs of one piece)
    let mut members: BTreeMap<usize, (f64, [f64; 2], [f64; 2])> = BTreeMap::new();
    for p in &here {
        let e = members.entry(p.run).or_insert((0.0, p.lo, p.hi));
        e.0 += p.force_n;
        for k in 0..2 {
            e.1[k] = e.1[k].min(p.lo[k]);
            e.2[k] = e.2[k].max(p.hi[k]);
        }
    }
    let mut least: BTreeMap<usize, f64> = members.iter().map(|(&k, m)| (k, m.0)).collect();
    let steps = (h / BAY_STEP).ceil() as i32;
    for s in (-steps..=steps).filter(|&s| s != 0) {
        let zz = z + (s as f64 * BAY_STEP).clamp(-h, h);
        if zz < w.z[0] || zz > w.z[1] {
            continue;
        }
        let ps = at(zz);
        for (k, m) in &members {
            let f: f64 = ps.iter().filter(|p| in_box(p.mid(), m.1, m.2, SHARE_MARGIN)).map(|p| p.force_n).sum();
            let l = least.get_mut(k).unwrap();
            *l = l.min(f);
        }
    }
    let ended: f64 = members.iter().filter(|(k, m)| least[*k] < ENDS_SHARE * m.0).map(|(_, m)| m.0).sum();
    (least.values().sum(), ended)
}

fn stations(d: &Draft, el: &[usize], index: &CutIndex, w: &Window, n: usize) -> Vec<StationRow> {
    (0..n)
        .map(|k| {
            let z = w.z[1] - (k as f64 + 0.5) * (w.z[1] - w.z[0]) / n as f64;
            let whole = station_real(index, z, w.c, w.half, Some(&w.mask));
            let cross = crossing_z(d, el, z);
            // the bay: the crossing chords' median length along the car, about the station
            let spans: Vec<f64> = cross.iter().filter(|(i, _)| d.beams[*i].role != BeamRole::Brace).map(|(i, _)| (d.p(d.beams[*i].a).z - d.p(d.beams[*i].b).z).abs()).collect();
            let h = 0.5 * p50(spans);
            let (real, ended) = real_bay(index, w, z, h);
            let (mut coarse, mut brace, mut beams) = (0.0, 0.0, 0);
            for (i, c) in cross {
                let b = &d.beams[i];
                let f = b.yield_n.unwrap_or(0.0) * c;
                coarse += f;
                if b.role == BeamRole::Brace {
                    brace += f;
                }
                beams += 1;
            }
            StationRow { z_m: z, bay_m: 2.0 * h, real_n: real, real_cut_n: whole.force_n, real_ended_n: ended, real_cells: whole.cells, coarse_n: coarse, coarse_brace_n: brace, coarse_beams: beams, ratio: if real > 0.0 { coarse / real } else { 0.0 } }
        })
        .collect()
}

/// The scorecard rows the strength module evaluates.
pub fn rules(rep: &StrengthReport, cls: &Classification) -> Vec<Rule> {
    let r = |id: &str, q: &str, value: String, band: &str, pass: Option<bool>| Rule { id: id.into(), quantity: q.into(), value, band: band.into(), pass };
    let c = |k: &str| rep.counts.get(k).copied().unwrap_or(0);
    let mut out = vec![
        r("Y1", "chords from the steel they stand for (each cut's cells and strips partitioned among the chords crossing it, the least over the span); chords with a gap / no steel (brace share)", format!("{}; {} / {}", c("chord from its steel"), c("chord with a gap in its steel (brace share)"), c("chord with no steel (brace share)")), "every crush member's chords", None),
        r("Y1", "beams on the placeholder (no steel chord at their nodes); most force at a chord station no chord stands for", format!("{}; {:.0} kN", c("fallback (placeholder)"), rep.partition_lost_max_n * 1e-3), "reported", None),
        r("Y2", "crash-rate factor p50 (applied: yes / no)", format!("{:.2} ({})", rep.rate_factor_p50, if rep.crash_rate { "yes" } else { "no" }), "deck 1.51-1.54 (Camry)", None),
    ];
    if !rep.stations.is_empty() {
        let ratios: Vec<f64> = rep.stations.iter().filter(|s| s.real_n > 0.0).map(|s| s.ratio).collect();
        let (mn, mx) = ratios.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        out.push(r("Y1", "station force, coarse Σ yield·cos / real sections (min-max)", format!("{mn:.2}-{mx:.2}"), "0.75-1.25", Some(mn >= 0.75 && mx <= 1.25)));
        let zone = |z: f64| zone_at(cls, DVec3::new(0.0, 0.3, z));
        let front: f64 = rep.stations.iter().filter(|s| zone(s.z_m) == Zone::FrontLower).map(|s| s.coarse_n).fold(0.0, f64::max);
        let cabin: f64 = rep.stations.iter().filter(|s| zone(s.z_m) == Zone::Cabin).map(|s| s.coarse_n).fold(f64::MAX, f64::min);
        // Y5's band is the FE model's own ratio from its real sections (rulebook §12: the five
        // FE models' steel gives 0.28-1.21, not the study's >= 2), within Y1's band
        let rfront: f64 = rep.stations.iter().filter(|s| zone(s.z_m) == Zone::FrontLower).map(|s| s.real_n).fold(0.0, f64::max);
        let rcabin: f64 = rep.stations.iter().filter(|s| zone(s.z_m) == Zone::Cabin).map(|s| s.real_n).fold(f64::MAX, f64::min);
        let (ours, real) = (cabin / front.max(1.0), rcabin / rfront.max(1.0));
        let (lo, hi) = (0.75 * real, 1.25 * real);
        out.push(r("Y5", "cabin's least station force / front's peak (the real sections')", format!("{ours:.2} ({:.0} / {:.0} kN); real {real:.2} ({:.0} / {:.0} kN)", cabin * 1e-3, front * 1e-3, rcabin * 1e-3, rfront * 1e-3), &format!("{lo:.2}-{hi:.2}"), Some(ours >= lo && ours <= hi)));
    }
    out
}
