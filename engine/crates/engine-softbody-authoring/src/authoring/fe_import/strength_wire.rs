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
use super::cut::{CutIndex, CutOptions, Plane};
use super::draft::Draft;
use super::report::Rule;
use super::strength::*;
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
        // FE_CRASH_RATE=1: rule Y2's deck rate factor on, for measuring only (the owner's
        // decision; off by default)
        StrengthOptions { enabled: true, braces: BraceMode::Small, crash_rate: std::env::var("FE_CRASH_RATE").is_ok_and(|v| v == "1"), stations: 16 }
    }
}

/// One station of the scorecard's table: the real sections' force crossing z against the
/// coarse beams' summed yields' axial components (N).
#[derive(Clone, Debug, Serialize)]
pub struct StationRow {
    pub z_m: f64,
    /// The crossing chords' weakest real section over their spans against the station's (p50).
    pub weakest_p50: f64,
    /// Σ over the station's real members (the chords' shares of its cut) of each at its weakest
    /// section over its chord's span, and the steel no chord stands for.
    pub real_n: f64,
    /// The same with each member's share read at the station's own cut alone (reported: it
    /// swings ±30 % from cut to cut with the cell finder, a cell in one cut, strips the next).
    pub real_single_n: f64,
    /// The station cut's steel no crossing chord stands for (N).
    pub real_unchorded_n: f64,
    /// The single cut at the station (all its steel, as before 2026-11-29).
    pub real_cut_n: f64,
    pub coarse_n: f64,
    /// The braces' part of `coarse_n` (N).
    pub coarse_brace_n: f64,
    pub coarse_beams: usize,
    pub ratio: f64,
    /// The station's measure (crush ahead of the firewall and behind the rear bulkhead, collapse
    /// between: [`CabinBounds`]).
    pub measure: Measure,
    /// Rule Y5: the station's capacity along the car, the body's and frame's beams crossing it
    /// (Σ yield·cos) plus each closed door through its hinges and latch: the least of the door's
    /// own beams there, its hinges' and its latch's Σ min(yield, break)·cos (N).
    pub capacity_n: f64,
    pub doors_n: f64,
    /// The share of the car's mass behind the station (its nodes at the strength pass).
    pub mass_behind: f64,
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
    /// Chords added along real members that had none, and members with no node pair for one.
    pub member_chords: (usize, usize),
    /// The most force at one chord station no chord stood for (N).
    pub partition_lost_max_n: f64,
    pub stations: Vec<StationRow>,
    /// Where the cabin's holding members begin and end ([`CabinBounds`]).
    pub cabin: CabinBounds,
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
    part_shapes_with(index, MEMBER_ELONGATION)
}

/// [`part_shapes`] with a part a member when its variance ratio is at least `elongation`
/// (infinite: every part a panel with its normal, the axis of least spread).
pub fn part_shapes_with(index: &CutIndex, elongation: f64) -> Vec<PartShape> {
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
            if val[k[0]] >= elongation * val[k[1]].max(1e-12) {
                PartShape::Member(axis(0))
            } else {
                PartShape::Panel(axis(2))
            }
        })
        .collect()
}

/// Where the cabin's holding members begin and end along the car (rulebook Y1, Y4, Y5;
/// §12.ab): the members between the firewall and the rear bulkhead hold ([`Measure::Collapse`]),
/// the others crush ([`Measure::Crush`]). Each boundary is the area-weighted centroid z of the
/// body's largest steel panel lying across the car (its normal within 45° of the car's axis,
/// [`ACROSS_NORMAL_COS`]) at least [`ACROSS_SPAN`] of the car's width across and [`ACROSS_RISE`] tall: the firewall the
/// largest such panel between the front axle and the wheelbase's middle (the dash panel), the
/// rear bulkhead the largest between the middle and [`BULKHEAD_BEHIND`] behind the rear axle
/// (a sedan's seat-back panel, a cab's back wall). With no such panel the boundary is the
/// zones' own (`connect::zone_at`: front axle − 0.45 m, rear axle + 0.2 m), stated in `from`.
#[derive(Clone, Debug, Default, Serialize)]
pub struct CabinBounds {
    pub front_z: f64,
    pub rear_z: f64,
    /// What each boundary was taken from: "panel <part index> (<area> m²)" or "zone fallback".
    pub front_from: String,
    pub rear_from: String,
    /// `FE_CABIN_MEASURE=crush`: every member at the crush measure, as before 2026-11-29 (for
    /// measuring the change only; off by default).
    pub crush_only: bool,
}

impl CabinBounds {
    pub fn measure(&self, z: f64) -> Measure {
        if !self.crush_only && z < self.front_z && z > self.rear_z {
            Measure::Collapse
        } else {
            Measure::Crush
        }
    }
}

/// A boundary panel spans at least this share of the car's width.
pub const ACROSS_SPAN: f64 = 0.4;
/// A boundary panel has at least this much steel area (m²; a reinforcement is not a bulkhead).
pub const ACROSS_AREA: f64 = 0.1;
/// A boundary panel stands at least this tall (m): a dash panel or a seat-back panel, a cab's back
/// wall, not a floor's kick-up under the rear seat (0.1-0.2 m).
pub const ACROSS_RISE: f64 = 0.3;
/// The rear bulkhead may lie up to this far behind the rear axle (m); farther is the tail panel.
pub const BULKHEAD_BEHIND: f64 = 0.3;

/// The cabin's boundaries from the body's own panels (see [`CabinBounds`]).
pub fn cabin_bounds(cls: &Classification, index: &CutIndex, body_mask: &[bool]) -> CabinBounds {
    let m = &index.mesh;
    let np = m.part_steel.len();
    let (mut area, mut cz, mut xlo, mut xhi) = (vec![0.0f64; np], vec![0.0f64; np], vec![f64::MAX; np], vec![f64::MIN; np]);
    let (mut ylo, mut yhi) = (vec![f64::MAX; np], vec![f64::MIN; np]);
    for (t, tri) in m.triangles.iter().enumerate() {
        let p = m.tri_part[t] as usize;
        let v = tri.map(|i| DVec3::from_array(m.positions[i as usize].map(f64::from)));
        let a = 0.5 * (v[1] - v[0]).cross(v[2] - v[0]).length();
        area[p] += a;
        cz[p] += a * (v[0].z + v[1].z + v[2].z) / 3.0;
        for q in v {
            xlo[p] = xlo[p].min(q.x);
            xhi[p] = xhi[p].max(q.x);
            ylo[p] = ylo[p].min(q.y);
            yhi[p] = yhi[p].max(q.y);
        }
    }
    // a wide panel is elongated too (a dash panel 1.4 m by 0.5 m): every part by its normal
    let shapes = part_shapes_with(index, f64::INFINITY);
    let mid = 0.5 * (cls.zf + cls.zr);
    let pick = |lo: f64, hi: f64| -> Option<(usize, f64, f64)> {
        (0..np)
            .filter(|&p| body_mask.get(p).copied().unwrap_or(false) && area[p] >= ACROSS_AREA && xhi[p] - xlo[p] >= ACROSS_SPAN * cls.width && yhi[p] - ylo[p] >= ACROSS_RISE)
            .filter(|&p| matches!(shapes[p], PartShape::Panel(n) if n.z.abs() > ACROSS_NORMAL_COS))
            .map(|p| (p, cz[p] / area[p], area[p]))
            .filter(|&(_, z, _)| z > lo && z <= hi)
            .max_by(|a, b| a.2.total_cmp(&b.2).then(b.0.cmp(&a.0)))
    };
    let (front_z, front_from) = match pick(mid, cls.zf) {
        Some((p, z, a)) => (z, format!("panel {p} ({a:.2} m²)")),
        None => (cls.zf - 0.45, "zone fallback (front axle - 0.45 m)".into()),
    };
    let (rear_z, rear_from) = match pick(cls.zr - BULKHEAD_BEHIND, mid) {
        Some((p, z, a)) => (z, format!("panel {p} ({a:.2} m²)")),
        None => (cls.zr + 0.2, "zone fallback (rear axle + 0.2 m)".into()),
    };
    CabinBounds { front_z, rear_z, front_from, rear_from, crush_only: std::env::var("FE_CABIN_MEASURE").is_ok_and(|v| v == "crush") }
}

/// A cut's pieces at measure `m`: a holding cut's free edges judged against the same plane cut
/// with no part mask (`strength::free_ends`).
fn measured(index: &CutIndex, pl: &Plane, copt: &CutOptions, sec: &super::cut::Section, m: Measure) -> Vec<Piece> {
    if m == Measure::Collapse {
        let all = index.cut(pl, &CutOptions { half: copt.half, tol: copt.tol, connected: copt.connected, parts: None });
        pieces_at(index, sec, m, Some((&all, copt.half)))
    } else {
        pieces_at(index, sec, m, None)
    }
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
            for &p in &g.joined {
                m[p] = false;
            }
            m
        })
        .collect();
    let el = eligible(d);
    let w = window(cls, index, &masks);
    let cab = cabin_bounds(cls, index, masks.first().map_or(&[][..], |m| &m[..]));
    let along = if o.enabled { set_yields(d, &el, &masks, index, o, &mut rep, w.as_ref(), &cab) } else { BTreeMap::new() };
    let mut ys: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for &i in &el {
        let b = &d.beams[i];
        if let Some(y) = b.yield_n {
            ys.entry(format!("{} {:?}", d.groups[b.group].name, b.role).to_lowercase()).or_default().push(y * 1e-3);
        }
    }
    rep.yield_p50_kn = ys.into_iter().map(|(k, v)| (k, p50(v))).collect();
    rep.stations = w.map_or(Vec::new(), |w| stations(d, &el, index, &w, o.stations, &along, &cab));
    rep.cabin = cab;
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
/// A chord lies on a strip when it crosses within this of the strip's steel (m): the
/// reduction's largest steel tolerance (`strength::steel_tol`, 8 cm).
pub const RUN_NEAR: f64 = 0.08;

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

/// Two chords this close (m) to a piece's nearest distance are tied for it and share it
/// equally (a centre-plane strip between a chord and its mirror image: never the lower index's).
pub const TIE: f64 = 1e-3;

/// The chords nearest the box [lo, hi] within `reach`, every one within [`TIE`] of the nearest.
fn nearest_chords<'a>(chords: &'a [(usize, [f64; 2], f64)], lo: [f64; 2], hi: [f64; 2], reach: f64) -> Vec<&'a (usize, [f64; 2], f64)> {
    let ds: Vec<f64> = chords.iter().map(|c| box_dist(c.1, lo, hi)).collect();
    let best = ds.iter().copied().fold(f64::INFINITY, f64::min);
    if best > reach {
        return Vec::new();
    }
    chords.iter().zip(&ds).filter(|x| *x.1 <= best + TIE).map(|x| x.0).collect()
}

/// What a cut's steel gives each crossing chord (its yield's share, N, so that Σ y·|cos| over
/// the chords sharing a piece is the piece's force less the braces' share), and the force of
/// the pieces no chord stands for.
fn partition(pieces: &[Piece], chords: &[(usize, [f64; 2], f64)], braces: &[(usize, [f64; 2], f64)]) -> (BTreeMap<usize, f64>, f64) {
    let mut got: BTreeMap<usize, f64> = BTreeMap::new();
    let mut lost = 0.0;
    // the chords on each strip: crossing within the steel tolerance of one of its segments
    let mut on_run: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for p in pieces.iter().filter(|p| !p.cell) {
        for (k, c) in chords.iter().enumerate() {
            if box_dist(c.1, p.lo, p.hi) <= RUN_NEAR {
                let v = on_run.entry(p.run).or_default();
                if !v.contains(&k) {
                    v.push(k);
                }
            }
        }
    }
    for p in pieces {
        let share: Vec<&(usize, [f64; 2], f64)> = if p.cell {
            // a closed member: the chords crossing inside its walls' box; with none, the nearest
            // within the reduction's steel tolerance of it (the nodes sit on its outer walls)
            let inside: Vec<_> = chords.iter().filter(|c| in_box(c.1, p.lo, p.hi, SHARE_MARGIN)).collect();
            if inside.is_empty() {
                nearest_chords(chords, p.lo, p.hi, RUN_NEAR)
            } else {
                inside
            }
        } else if let Some(v) = on_run.get(&p.run) {
            // a strip with chords on it: shared among them once
            v.iter().map(|&k| &chords[k]).collect()
        } else {
            // a strip: the nearest chord within reach (the panel is shared once among them)
            nearest_chords(chords, p.lo, p.hi, PIECE_REACH)
        };
        let sc: f64 = share.iter().map(|c| c.2).sum();
        if share.is_empty() || sc <= 0.0 {
            lost += p.force_n;
            continue;
        }
        let b: f64 = braces.iter().filter(|c| in_box(c.1, p.lo, p.hi, SHARE_MARGIN)).map(|c| c.2).sum::<f64>() * BRACE_SHARE;
        // a holding cell shared by a truss carries its bending collapse (Measure::Collapse)
        let at: Vec<[f64; 2]> = share.iter().map(|c| c.1).collect();
        let f = p.force_for(&at) * (1.0 - b.min(BRACE_CAP));
        for c in share {
            *got.entry(c.0).or_insert(0.0) += f / sc;
        }
    }
    (got, lost)
}

/// Each chord running along the car (|cos| to it at least [`SHARE_ALONG`], spanning a cut):
/// (its median share over the cuts across its span's stations, the weakest of those cuts'
/// whole steel over their median, the rate factor). The share is the chord's part of its own
/// group's steel at each cut ([`partition`]); the median damps the cell finder's swings from
/// cut to cut (a cell found in one cut and read as strips in the next), the weakest whole
/// cut keeps "members in series fold at their weakest section".
fn along_car(d: &Draft, by_group: &BTreeMap<usize, (Vec<usize>, Vec<usize>)>, masks: &[Vec<bool>], index: &CutIndex, w: &Window, brace_y: &BTreeMap<usize, f64>, cab: &CabinBounds) -> (BTreeMap<usize, (f64, f64, f64, f64)>, Vec<(f64, f64)>) {
    let copt = CutOptions { half: w.half, tol: super::cut::DEFAULT_TOL, connected: false, parts: Some(&w.mask) };
    let m = ((w.z[1] - w.z[0]) / BAY_STEP).ceil().max(1.0) as usize;
    let zs: Vec<f64> = (0..=m).map(|k| w.z[0] + (w.z[1] - w.z[0]) * k as f64 / m as f64).collect();
    let mut shares: BTreeMap<usize, Vec<(usize, f64, f64)>> = BTreeMap::new(); // (cut, braces' keep, share)
    let mut rz = Vec::new();
    let mut rate = Vec::new();
    for (k, &z) in zs.iter().enumerate() {
        let pl = Plane::new(DVec3::new(w.c[0], w.c[1], z), DVec3::Z);
        let sec = index.cut(&pl, &copt);
        let ps = measured(index, &pl, &copt, &sec, cab.measure(z));
        rz.push(ps.iter().map(|p| p.force_n).sum::<f64>());
        rate.push(section_rate(index, &sec));
        for (&g, (chords, braces)) in by_group {
            let mine: Vec<Piece> = ps.iter().copied().filter(|p| masks[g][p.part]).collect();
            let cs = crossings(&pl, w.half[0].max(w.half[1]), d, chords, SHARE_ALONG);
            // the braces crossing the cut take their axial part of the group's steel there, so
            // that chords and braces together carry the cut's steel (rulebook Y3)
            let bs = crossings(&pl, w.half[0].max(w.half[1]), d, braces, 0.0);
            let (got, _) = partition(&mine, &cs, &[]);
            let t: f64 = mine.iter().map(|p| p.force_n).sum();
            let b: f64 = bs.iter().map(|c| brace_y.get(&c.0).copied().unwrap_or(0.0) * c.2).sum();
            let keep = if t > 0.0 { 1.0 - (b / t).min(BRACE_CAP) } else { 1.0 };
            for c in &cs {
                shares.entry(c.0).or_default().push((k, keep, got.get(&c.0).copied().unwrap_or(0.0)));
            }
        }
    }
    let (s0, s1) = (SPAN_STATIONS[0], SPAN_STATIONS[SPAN_STATIONS.len() - 1]);
    let mut out = BTreeMap::new();
    for (i, v) in shares {
        let (p, q) = (d.p(d.beams[i].a).z, d.p(d.beams[i].b).z);
        let (lo, hi) = (p.min(q), p.max(q));
        let (lo, hi) = (lo + s0 * (hi - lo), lo + s1 * (hi - lo));
        let inside: Vec<(usize, f64, f64)> = v.iter().copied().filter(|&(k, _, _)| zs[k] >= lo && zs[k] <= hi).collect();
        let v = if inside.is_empty() { v } else { inside };
        let raw = p50(v.iter().map(|x| x.2).collect());
        let rs: Vec<f64> = v.iter().map(|x| rz[x.0]).filter(|&r| r > 0.0).collect();
        let rmed = p50(rs.clone());
        let weak = if rmed > 0.0 { rs.iter().copied().fold(f64::INFINITY, f64::min) / rmed } else { 0.0 };
        // the braces' part is taken out at the governing (weakest) cut, where chords and
        // braces together must not carry more than the steel
        let gov = v.iter().filter(|x| rz[x.0] > 0.0).min_by(|a, b| rz[a.0].total_cmp(&rz[b.0])).map_or(1.0, |x| x.1);
        let med = raw * gov;
        let rf = p50(v.iter().map(|x| rate[x.0]).collect());
        out.insert(i, (med, weak, rf, raw));
    }
    (out, zs.into_iter().zip(rz).collect())
}

/// The weakest whole cut over the stations of a beam's span against their median (1 when the
/// span holds no cut).
fn span_weak(r: &[(f64, f64)], a: f64, b: f64) -> f64 {
    let (lo, hi) = (a.min(b), a.max(b));
    let (s0, s1) = (SPAN_STATIONS[0], SPAN_STATIONS[SPAN_STATIONS.len() - 1]);
    // a cut with no steel at all is past the car's steel, not a section of the member
    let rs: Vec<f64> = r.iter().filter(|x| x.0 >= lo + s0 * (hi - lo) && x.0 <= lo + s1 * (hi - lo) && x.1 > 0.0).map(|x| x.1).collect();
    let m = if rs.is_empty() { 0.0 } else { p50(rs.clone()) };
    if m > 0.0 { rs.iter().copied().fold(f64::INFINITY, f64::min) / m } else { 1.0 }
}

fn set_yields(d: &mut Draft, el: &[usize], masks: &[Vec<bool>], index: &CutIndex, o: &StrengthOptions, rep: &mut StrengthReport, w: Option<&Window>, cab: &CabinBounds) -> BTreeMap<usize, (f64, f64, f64, f64)> {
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
    // the chords along the car: their shares of the cuts across it (normal to the car, every
    // BAY_STEP), each group's steel among its own chords (`along_car`)
    let (along, rgrid) = w.map_or_else(|| (BTreeMap::new(), Vec::new()), |w| {
        // first without the braces, to size them (BRACE_SHARE of the strongest chord at their
        // nodes), then with their part taken out of the steel
        let first = along_car(d, &by_group, masks, index, w, &BTreeMap::new(), cab).0;
        let mut at: BTreeMap<usize, f64> = BTreeMap::new();
        for (&i, a) in &first {
            for n in [d.beams[i].a, d.beams[i].b] {
                let e = at.entry(n).or_insert(0.0);
                *e = e.max(a.0 * a.1);
            }
        }
        let r1 = along_car(d, &BTreeMap::new(), masks, index, w, &BTreeMap::new(), cab).1;
        let by: BTreeMap<usize, f64> = el.iter().filter(|&&i| !chord(d, i)).map(|&i| (i, span_weak(&r1, d.p(d.beams[i].a).z, d.p(d.beams[i].b).z) * BRACE_SHARE * at.get(&d.beams[i].a).copied().unwrap_or(0.0).max(at.get(&d.beams[i].b).copied().unwrap_or(0.0)))).collect();
        along_car(d, &by_group, masks, index, w, &by, cab)
    });
    for (&g, (chords, braces)) in &by_group {
        for &i in chords {
            if let Some(&(share, weak, rf, _)) = along.get(&i) {
                if share > 0.0 {
                    rates.push(rf);
                    let y = share * weak * if o.crash_rate { rf } else { 1.0 };
                    chord_yield.insert(i, y);
                    force_of.insert(i, y);
                    *rep.counts.entry("chord from its steel".into()).or_insert(0) += 1;
                } else {
                    *rep.counts.entry("chord with no steel (brace share)".into()).or_insert(0) += 1;
                }
                continue;
            }
            let b = &d.beams[i];
            let (pa, pb) = (d.p(b.a), d.p(b.b));
            let along = (pb - pa).normalize_or_zero();
            let mask: Vec<bool> = masks[g].iter().zip(&shapes).map(|(&m, s)| m && s.through(along)).collect();
            let copt = CutOptions { half: [PARTITION_HALF; 2], tol: super::cut::DEFAULT_TOL, connected: false, parts: Some(&mask) };
            // per station: the chord's share and the steel the window's chords share (N)
            let (mut ys, mut ts, mut rf) = (Vec::new(), Vec::new(), 1.0);
            for f in SPAN_STATIONS {
                let pl = Plane::new(pa + (pb - pa) * f, pb - pa);
                let sec = index.cut(&pl, &copt);
                let ps = measured(index, &pl, &copt, &sec, cab.measure(0.5 * (pa.z + pb.z)));
                let cs = crossings(&pl, PARTITION_HALF, d, chords, SHARE_ALONG);
                let bs = crossings(&pl, PARTITION_HALF, d, braces, 0.0);
                let (got, lost) = partition(&ps, &cs, &bs);
                lost_max = lost_max.max(lost);
                ys.push(got.get(&i).copied().unwrap_or(0.0));
                ts.push(cs.iter().map(|c| got.get(&c.0).copied().unwrap_or(0.0) * c.2).sum::<f64>());
                if f == 0.5 {
                    rf = section_rate(index, &sec);
                }
            }
            // the chord's mean portion of the steel about it, of the weakest section along its
            // span: members in series fold at their weakest section, and the portion's swings
            // from station to station are the partition's, not the steel's
            let n = ys.len() as f64;
            let (ym, tm) = (ys.iter().sum::<f64>() / n, ts.iter().sum::<f64>() / n);
            let tmin = ts.iter().copied().fold(f64::INFINITY, f64::min);
            let any = ym > 0.0;
            let least = (any && tm > 0.0).then(|| (ym * tmin / tm, rf));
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
    let mut by_g: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for (&i, &f) in &force_of {
        by_g.entry(d.beams[i].group).or_default().push(f);
    }
    let group_p50: BTreeMap<usize, f64> = by_g.into_iter().map(|(g, v)| (g, p50(v))).collect();
    let mut brace_yield: BTreeMap<usize, f64> = BTreeMap::new();
    for &i in el.iter().filter(|i| !chord_yield.contains_key(i)) {
        let b = &d.beams[i];
        let near = [b.a, b.b].iter().flat_map(|n| at.get(n).cloned().unwrap_or_default()).filter(|&j| d.beams[j].group == b.group).map(|j| force_of[&j]).fold(0.0, f64::max);
        if near > 0.0 {
            // a brace spans its bay's weakest section too (members in series)
            let wk = span_weak(&rgrid, d.p(b.a).z, d.p(b.b).z);
            let y = wk * match o.braces {
                BraceMode::Small => BRACE_SHARE * near,
                BraceMode::Share => near,
            };
            brace_yield.insert(i, y);
            if !chord(d, i) {
                *rep.counts.entry(format!("brace {:?}", o.braces).to_lowercase()).or_insert(0) += 1;
            }
        } else if let Some(&m) = group_p50.get(&b.group) {
            // no steel and no steel chord at its nodes: it stands for no member, so it holds
            // shape as a brace of its group's typical chord (not the placeholder's 50-150 kN)
            brace_yield.insert(i, span_weak(&rgrid, d.p(b.a).z, d.p(b.b).z) * BRACE_SHARE * m);
            *rep.fallback.entry(format!("{} {:?}, no steel chord at its nodes (brace of the group's p50 chord)", d.groups[b.group].name, b.role).to_lowercase()).or_insert(0) += 1;
            *rep.counts.entry("no steel chord at its nodes (brace share)".into()).or_insert(0) += 1;
        } else {
            *rep.fallback.entry(format!("{} {:?}, no steel chord at its nodes", d.groups[b.group].name, b.role).to_lowercase()).or_insert(0) += 1;
            *rep.counts.entry("fallback (placeholder)".into()).or_insert(0) += 1;
        }
    }
    // rulebook Y3: the braces across a bay carry at most BRACE_SHARE of its steel; at each cut
    // across the car where theirs is more, each brace crossing it is scaled down to that
    let mut scale: BTreeMap<usize, f64> = BTreeMap::new();
    for &(z, r) in &rgrid {
        let cross: Vec<(usize, f64)> = brace_yield.keys().filter_map(|&i| {
            let (p, q) = (d.p(d.beams[i].a), d.p(d.beams[i].b));
            ((p.z - z) * (q.z - z) < 0.0).then(|| (i, (q.z - p.z).abs() / p.distance(q)))
        }).collect();
        let b: f64 = cross.iter().map(|&(i, c)| brace_yield[&i] * c).sum();
        if r > 0.0 && b > BRACE_SHARE * r {
            for (i, _) in cross {
                let e = scale.entry(i).or_insert(1.0);
                *e = e.min(BRACE_SHARE * r / b);
            }
        }
    }
    for (i, f) in scale {
        if let Some(y) = brace_yield.get_mut(&i) {
            *y *= f;
        }
    }
    for (i, y) in chord_yield.into_iter().chain(brace_yield) {
        d.beams[i].yield_n = Some(y);
    }
    super::symmetry::yields(d);
    along
}


/// The station cuts' window: the strength groups' parts whose steel runs along the car (a
/// cross member or a panel lying in the cut's plane has its walls cut along their length, the
/// Camry's 3.6-4.5 MN spikes at the dash and seat cross members, and carries no load along
/// the car), the body's extents (z from its front to its back) and the window about them.
pub(super) struct Window {
    pub(super) mask: Vec<bool>,
    pub(super) c: [f64; 2],
    pub(super) half: [f64; 2],
    pub(super) z: [f64; 2],
}

pub(super) fn window(cls: &Classification, index: &CutIndex, masks: &[Vec<bool>]) -> Option<Window> {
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

/// A station's crossing chords span a member's end when their weakest cut is under this
/// share of the median one (reported, not judged).
pub const ENDS_WEAK: f64 = 0.25;
/// Cuts across a station's bay this far apart (m).
pub const BAY_STEP: f64 = 0.04;
/// The real side of a station (rulebook §12, Y1). The station's real cut (normal to the car)
/// is shared among the chords crossing it as their yields are ([`partition`]): each chord's
/// share is the real member (or panel strip) it stands for there. Each share is taken at that
/// member's weakest section over the chord's own span, from the whole real cuts along the car
/// (`R`, every [`BAY_STEP`]): share × min R over the span / R at the station (members in series
/// fold at their weakest section; a coarse beam stands for its member over its whole length).
/// Steel no crossing chord stands for counts in full at the station's median weakening. So
/// the comparison sees the members without chords, but not the partition's own choices.
fn stations(d: &Draft, el: &[usize], index: &CutIndex, w: &Window, n: usize, along: &BTreeMap<usize, (f64, f64, f64, f64)>, cab: &CabinBounds) -> Vec<StationRow> {
    let copt = CutOptions { half: w.half, tol: super::cut::DEFAULT_TOL, connected: false, parts: Some(&w.mask) };
    let cut = |z: f64| {
        let pl = Plane::new(DVec3::new(w.c[0], w.c[1], z), DVec3::Z);
        let sec = index.cut(&pl, &copt);
        (pl, measured(index, &pl, &copt, &sec, cab.measure(z)))
    };
    let m = ((w.z[1] - w.z[0]) / BAY_STEP).ceil().max(1.0) as usize;
    let zs: Vec<f64> = (0..=m).map(|k| w.z[0] + (w.z[1] - w.z[0]) * k as f64 / m as f64).collect();
    let rz: Vec<f64> = zs.iter().map(|&z| cut(z).1.iter().map(|p| p.force_n).sum()).collect();
    let least = |lo: f64, hi: f64, at: f64| -> f64 {
        let r0 = zs.iter().zip(&rz).min_by(|a, b| (a.0 - at).abs().total_cmp(&(b.0 - at).abs())).map_or(0.0, |x| *x.1);
        let mn = zs.iter().zip(&rz).filter(|x| *x.0 >= lo && *x.0 <= hi && *x.1 > 0.0).map(|x| *x.1).fold(r0, f64::min);
        if r0 > 0.0 { mn / r0 } else { 0.0 }
    };
    let chords: Vec<usize> = el.iter().copied().filter(|&i| d.beams[i].role != BeamRole::Brace).collect();
    // each door's hinges and latch (their sites' beams: `hardware`): Σ min(yield, break)·|cos|
    // along the car, [hinges, latch]; a door with neither passes nothing
    let mut door_hw: BTreeMap<usize, [f64; 2]> = (0..d.groups.len()).filter(|&g| d.groups[g].kind == Kind::Door).map(|g| (g, [0.0; 2])).collect();
    for b in &d.beams {
        let (Some(e), Some(bg)) = (door_hw.get_mut(&b.group), b.break_group.as_deref()) else { continue };
        let k = if bg.ends_with("_hinge_u") || bg.ends_with("_hinge_d") { 0 } else if bg.ends_with("_latch") { 1 } else { continue };
        let (p, q) = (d.p(b.a), d.p(b.b));
        let c = (q.z - p.z).abs() / p.distance(q).max(1e-9);
        let cap = match (b.yield_n, b.break_n) {
            (Some(y), Some(br)) => y.min(br),
            (Some(y), None) => y,
            (None, Some(br)) => br,
            (None, None) => f64::INFINITY,
        };
        e[k] += cap * c;
    }
    let mass: f64 = d.nodes.iter().map(|x| x.mass).sum();
    (0..n)
        .map(|k| {
            let z = w.z[1] - (k as f64 + 0.5) * (w.z[1] - w.z[0]) / n as f64;
            let (pl, ps) = cut(z);
            let whole: f64 = ps.iter().map(|p| p.force_n).sum();
            let cs = crossings(&pl, w.half[0].max(w.half[1]), d, &chords, SHARE_ALONG);
            let (got, unchorded) = partition(&ps, &cs, &[]);
            if std::env::var("FE_CHORD_DEBUG").is_ok() && unchorded > 0.15 * whole {
                // the pieces no chord stands for, by part
                let mut by: BTreeMap<usize, (f64, DVec3, bool)> = BTreeMap::new();
                for p in &ps {
                    if partition(std::slice::from_ref(p), &cs, &[]).1 > 0.0 {
                        let e = by.entry(p.part).or_insert((0.0, pl.at(p.mid()), p.cell));
                        e.0 += p.force_n;
                    }
                }
                for (part, (f, at, cell)) in by {
                    eprintln!("station z {z:.2}: unchorded part {part} {} {:.0} kN at {at:.3?}", if cell { "cell" } else { "strips" }, f * 1e-3);
                }
                if std::env::var("FE_CHORD_DEBUG").is_ok_and(|v| v == "2") {
                    for p in &ps {
                        let lost = partition(std::slice::from_ref(p), &cs, &[]).1 > 0.0;
                        eprintln!("  piece part {} run {} {} {:.1} kN {:.3?}-{:.3?}{}", p.part, p.run, if p.cell { "cell" } else { "strip" }, p.force_n * 1e-3, pl.at(p.lo), pl.at(p.hi), if lost { " NO CHORD" } else { "" });
                    }
                    for c in &cs {
                        eprintln!("  chord {} at {:.3?} cos {:.2}", c.0, pl.at(c.1), c.2);
                    }
                }
            }
            let (mut real, mut single) = (0.0, 0.0);
            let mut ms = Vec::new();
            for &(i, _, c) in &cs {
                let (p, q) = (d.p(d.beams[i].a).z, d.p(d.beams[i].b).z);
                // the span the chord's own stations cover (SPAN_STATIONS)
                let (lo, hi) = (p.min(q), p.max(q));
                let (s0, s1) = (SPAN_STATIONS[0], SPAN_STATIONS[SPAN_STATIONS.len() - 1]);
                let mi = least(lo + s0 * (hi - lo), lo + s1 * (hi - lo), z);
                ms.push(mi);
                let here = got.get(&i).copied().unwrap_or(0.0) * mi;
                single += here * c;
                // the member's share over the cuts across the chord's span (as its yield is)
                real += c * along.get(&i).map_or(here, |a| a.3 * a.1);
            }
            let lost = unchorded * if ms.is_empty() { 1.0 } else { p50(ms.clone()) };
            real += lost;
            single += lost;
            let (mut coarse, mut brace, mut beams) = (0.0, 0.0, 0);
            // rule Y5's capacity: the body's and frame's beams, and each door's own (limited
            // below by its hinges and latch)
            let (mut body, mut door_own): (f64, BTreeMap<usize, f64>) = (0.0, BTreeMap::new());
            // only what the real side counts: beams along the car (a cross member's walls are
            // not in the real cut either)
            for (i, c) in crossing_z(d, el, z).into_iter().filter(|x| x.1 >= SHARE_ALONG || d.beams[x.0].role == BeamRole::Brace) {
                let b = &d.beams[i];
                let f = b.yield_n.unwrap_or(0.0) * c;
                coarse += f;
                if b.role == BeamRole::Brace {
                    brace += f;
                }
                beams += 1;
                match d.groups[b.group].kind {
                    Kind::Body | Kind::Frame => body += f,
                    Kind::Door => *door_own.entry(b.group).or_insert(0.0) += f,
                    _ => {}
                }
            }
            let doors: f64 = door_own.iter().map(|(&g, &own)| own.min(door_hw[&g][0]).min(door_hw[&g][1])).sum();
            let behind: f64 = d.nodes.iter().filter(|x| x.pos.z < z).map(|x| x.mass).sum::<f64>() / mass.max(1e-9);
            let weak = if ms.is_empty() { 1.0 } else { p50(ms) };
            StationRow { z_m: z, weakest_p50: weak, real_n: real, real_single_n: single, real_cut_n: whole, real_unchorded_n: unchorded, coarse_n: coarse, coarse_brace_n: brace, coarse_beams: beams, ratio: if real > 0.0 { coarse / real } else { 0.0 }, measure: cab.measure(z), capacity_n: body + doors, doors_n: doors, mass_behind: behind }
        })
        .collect()
}

/// The scorecard rows the strength module evaluates.
pub fn rules(rep: &StrengthReport, _cls: &Classification) -> Vec<Rule> {
    let r = |id: &str, q: &str, value: String, band: &str, pass: Option<bool>| Rule { id: id.into(), quantity: q.into(), value, band: band.into(), pass };
    let c = |k: &str| rep.counts.get(k).copied().unwrap_or(0);
    let mut out = vec![
        r("Y1", "chords from the steel they stand for (each cut's cells and strips partitioned among the chords crossing it, the least over the span); chords with a gap / no steel (brace share)", format!("{}; {} / {}", c("chord from its steel"), c("chord with a gap in its steel (brace share)"), c("chord with no steel (brace share)")), "every crush member's chords", None),
        r("Y1", "beams with no steel chord at their nodes (brace of the group p50) / on the placeholder; most force at a chord station no chord stands for", format!("{} / {}; {:.0} kN", c("no steel chord at its nodes (brace share)"), c("fallback (placeholder)"), rep.partition_lost_max_n * 1e-3), "reported", None),
        r("Y1", "chords added along real members that had none; members with no node pair for one (placement)", format!("{}; {}", rep.member_chords.0, rep.member_chords.1), "reported", None),
        r("Y2", "crash-rate factor p50 (applied: yes / no)", format!("{:.2} ({})", rep.rate_factor_p50, if rep.crash_rate { "yes" } else { "no" }), "deck 1.51-1.54 (Camry)", None),
    ];
    if !rep.stations.is_empty() {
        // a station whose crossing chords span the end of the car's members (their weakest cut
        // under ENDS_WEAK of its median: the chords run on to skin nodes ahead of the rails'
        // ends) is reported, not judged (rulebook §12, Y1)
        let judged = |s: &&StationRow| s.real_n > 0.0 && s.weakest_p50 >= ENDS_WEAK;
        let ratios: Vec<f64> = rep.stations.iter().filter(judged).map(|s| s.ratio).collect();
        let (mn, mx) = ratios.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        let ends: Vec<String> = rep.stations.iter().filter(|s| s.real_n > 0.0 && s.weakest_p50 < ENDS_WEAK).map(|s| format!("z {:.2}: {:.2}", s.z_m, s.ratio)).collect();
        out.push(r("Y1", "station force, coarse Σ yield·cos / real sections (min-max)", format!("{mn:.2}-{mx:.2}"), "0.75-1.25", Some(mn >= 0.75 && mx <= 1.25)));
        out.push(r("Y1", "stations at the members' ends (weakest cut over the crossing chords' spans under 0.25 of its median), reported", if ends.is_empty() { "none".into() } else { ends.join(", ") }, "reported", None));
        out.push(r("Y5", "cabin's holding members from / to (z m; firewall, rear bulkhead)", format!("{:.2} ({}) / {:.2} ({})", rep.cabin.front_z, rep.cabin.front_from, rep.cabin.rear_z, rep.cabin.rear_from), "reported", None));
        out.push(y5(rep));
    }
    out
}

/// Rule Y5's margin: a cabin station's collapse capacity is at least this many times the force
/// that reaches it (rulebook §12.ab; the diagnosis's 1.25, `fe-import-cabin.md`).
pub const Y5_MARGIN: f64 = 1.25;

/// Rule Y5 (rulebook §12.ab): every cabin station (between the firewall and the rear bulkhead,
/// [`CabinBounds`]) holds the force the front passes on to it. The front's peak force F is the
/// most the stations ahead of the firewall carry (Σ yield·cos, crush members at P_m: past it the
/// front folds and passes no more); the cabin station at z must decelerate the mass behind it,
/// F × m_behind / m; its capacity is its collapse capacity with the doors through their hinges
/// and latch ([`StationRow::capacity_n`]). Pass: capacity ≥ [`Y5_MARGIN`] × F × m_behind / m at
/// every cabin station.
pub fn y5(rep: &StrengthReport) -> Rule {
    let front = rep.stations.iter().filter(|s| s.z_m >= rep.cabin.front_z).map(|s| s.coarse_n).fold(0.0, f64::max);
    let cab: Vec<&StationRow> = rep.stations.iter().filter(|s| s.measure == Measure::Collapse && s.coarse_beams > 0).collect();
    let worst = cab.iter().map(|s| (s.capacity_n / (Y5_MARGIN * front * s.mass_behind).max(1.0), *s)).min_by(|a, b| a.0.total_cmp(&b.0));
    let value = match worst {
        Some((x, s)) => format!("{x:.2} at z {:.2} ({:.0} kN, doors {:.0}; real sections {:.0} kN; against 1.25 x {:.0} kN x {:.2} behind)", s.z_m, s.capacity_n * 1e-3, s.doors_n * 1e-3, s.real_n * 1e-3, front * 1e-3, s.mass_behind),
        None => "no cabin station".into(),
    };
    Rule {
        id: "Y5".into(),
        quantity: "least cabin station's collapse capacity (doors through hinges and latch) / (1.25 x front's peak crush force x mass share behind it)".into(),
        value,
        band: ">= 1".into(),
        pass: Some(worst.is_some_and(|w| w.0 >= 1.0)),
    }
}

/// A closed member of at least this force with no chord at a cut takes one (N).
pub const MEMBER_CHORD_MIN: f64 = 30e3;
/// How far from a member's cut its chord's nodes may sit across the car (m), and along it
/// (m; N9's spacing band at most, with margin).
pub const MEMBER_CHORD_SIDE: f64 = 0.15;
pub const MEMBER_CHORD_REACH: [f64; 2] = [0.10, 0.70];

/// Every real member must have chords along it (rulebook §12, Y1): at the cuts across the
/// car, a body or frame cell of [`MEMBER_CHORD_MIN`] that no chord of its group crosses
/// within [`RUN_NEAR`] gets one, between the group's nearest nodes ahead of and behind the
/// cut whose beam crosses the cut near the cell, runs along the car and lies on the group's
/// own steel (the connection's steel test). A member with no such pair of nodes is a
/// placement fault, reported. Returns (chords added, cells with no node pair).
pub fn chord_members(d: &mut Draft, cls: &Classification, index: &CutIndex, cands: &[Option<super::nodes::Cands>]) -> (usize, usize) {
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
    let Some(w) = window(cls, index, &masks) else { return (0, 0) };
    let copt = CutOptions { half: w.half, tol: super::cut::DEFAULT_TOL, connected: false, parts: Some(&w.mask) };
    let n = ((w.z[1] - w.z[0]) / BAY_STEP).ceil().max(1.0) as usize;
    let (mut added, mut missing) = (0, 0);
    for (g, gr) in cls.groups.iter().enumerate() {
        let (Some(c), Kind::Body | Kind::Frame) = (&cands[g], gr.kind) else { continue };
        let start = d.beams.len();
        let nodes = d.of(g);
        for k in 0..=n {
            let z = w.z[0] + (w.z[1] - w.z[0]) * k as f64 / n as f64;
            let pl = Plane::new(DVec3::new(w.c[0], w.c[1], z), DVec3::Z);
            let ps: Vec<Piece> = pieces(index, &index.cut(&pl, &copt)).into_iter().filter(|p| p.cell && masks[g][p.part] && p.force_n >= MEMBER_CHORD_MIN).collect();
            if ps.is_empty() {
                continue;
            }
            let el: Vec<usize> = (0..d.beams.len()).filter(|&i| d.beams[i].group == g && d.beams[i].role != BeamRole::Brace).collect();
            let cs = crossings(&pl, w.half[0].max(w.half[1]), d, &el, SHARE_ALONG);
            for p in ps {
                if cs.iter().any(|x| box_dist(x.1, p.lo, p.hi) <= RUN_NEAR) {
                    continue;
                }
                let at = pl.at(p.mid());
                let side = |i: usize, s: f64| {
                    let q = d.p(i);
                    let dz = (q.z - z) * s;
                    dz >= MEMBER_CHORD_REACH[0] && dz <= MEMBER_CHORD_REACH[1] && (q.x - at.x).hypot(q.y - at.y) <= MEMBER_CHORD_SIDE
                };
                let fw: Vec<usize> = nodes.iter().copied().filter(|&i| side(i, 1.0)).collect();
                let bw: Vec<usize> = nodes.iter().copied().filter(|&i| side(i, -1.0)).collect();
                let reach = RUN_NEAR + 0.5 * (p.hi[0] - p.lo[0]).max(p.hi[1] - p.lo[1]);
                let mut best: Option<(f64, usize, usize)> = None;
                for &a in &fw {
                    for &b in &bw {
                        let (pa, pb) = (d.p(a), d.p(b));
                        if d.has(a, b) || (pa.z - pb.z).abs() < SHARE_ALONG * pa.distance(pb) {
                            continue;
                        }
                        let x = pa + (pb - pa) * ((z - pa.z) / (pb.z - pa.z));
                        let off = (x - at).length();
                        let tol = (0.22 * pa.distance(pb)).clamp(0.035, 0.08);
                        let on = (1..8).all(|s| c.grid.dist(pa + (pb - pa) * (s as f64 / 8.0), tol) < tol);
                        if off <= reach && on && best.is_none_or(|bb| off < bb.0) {
                            best = Some((off, a, b));
                        }
                    }
                }
                match best {
                    Some((_, a, b)) if d.plain(a, b, g, BeamRole::Structure, None) => added += 1,
                    _ => {
                        missing += 1;
                        if std::env::var("FE_CHORD_DEBUG").is_ok() {
                            eprintln!("chord_members: no chord for {} cell of part {} ({:.0} kN) at {:.3?}, {} nodes ahead and {} behind within reach", gr.name, p.part, p.force_n * 1e-3, at, fw.len(), bw.len());
                        }
                    }
                }
            }
        }
        if gr.mirror.is_none() {
            added += d.mirror_beams(start);
        }
    }
    (added, missing)
}
