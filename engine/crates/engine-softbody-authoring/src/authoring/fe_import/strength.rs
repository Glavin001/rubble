//! A member's strength from the real steel between two nodes (`engine/docs/fe-import.md`
//! "Strength from the real section"; rulebook `fe-import-rules.md` §4).
//!
//! [`member_between`] cuts the car normal to a–b at 1/4, 1/2 and 3/4 of its length (the
//! weakest station governs), each cut a square window about the station point keeping only
//! the walls connected to the wall nearest it ([`super::cut`]). What the steel there is:
//!
//! - **closed member** (a closed cell of the cut, [`super::cut_graph`], whose mid-line box is
//!   [`CELL_MIN`]-[`CELL_MAX`] on a side and at most [`ASPECT_MAX`] long for wide, within the
//!   station's steel tolerance of the point): the Abramowicz-Jones mean crush force of the
//!   equivalent square tube (rulebook Y1),
//!   `P_m = 13.06 σ₀ t^(5/3) C^(1/3)`, `C = (b + h)/2`, with `b`, `h` the cell's mid-line
//!   extents along its principal axes, `t = Σ Lᵢtᵢ / Σ Lᵢ` its walls' area-weighted gauge and
//!   `σ₀ = Σ Lᵢtᵢσ₀ᵢ / Σ Lᵢtᵢ` their area-weighted flow stress (each part's mean over plastic
//!   strain 0-0.2, the reader's). `thin_wall::crush::abramowicz_jones`. Quasi-static.
//! - **open channel** (no such cell, the open walls' lesser principal extent at least
//!   [`CHANNEL_DEPTH`] and 10 gauges) and **panel** (flatter): the in-plane sheet yield of
//!   rulebook Y13, `Σ σ_y t b ρ(b)` over the walls' straight strips (split where a wall turns
//!   more than [`STRIP_TURN_DEG`]), `ρ` Winter's effective-width ratio
//!   (`thin_wall::crush::winter_effective_width`, both edges taken as supported).
//! - **nothing**: no steel within the tolerance at some station.
//!
//! Also: the plastic moments σ_y·Z of the governing walls about their principal axes, their
//! squash load Σ σ_y A, and the crash-rate factor (the deck's own Cowper-Symonds at
//! [`CRASH_SPEED`], `thin_wall::crush::dynamic_factor`), reported and applied only with
//! `crash_rate` (rulebook Y2: off by default, as the generator's `crush_from_section`).
//!
//! Engineering estimates, with their expected error: P_m on a rectangle as a square of its
//! mean side and on a multi-part cell by its mean gauge (±20 % against tests of square steel
//! tubes, more for aspect ratios past 2 and for cells with internal walls, which add steel
//! the formula does not see); the strip load is Winter's ultimate load of a plate supported
//! on both edges, an upper value for a strip with a free edge (an outstanding flange's
//! buckling coefficient is 0.43, not 4: up to 3 × high there) and a peak, not a mean.

use super::cut::{CutIndex, CutOptions, PartWall, Plane, Section, Stats};
use super::cut_graph::seg_point;
use engine_vehiclegen::thin_wall::crush;
use glam::DVec3;
use serde::Serialize;

// ---- constants, each with its source ----

/// Stations along a beam, as shares of its length (the task's 1/4, 1/2, 3/4; the weakest
/// governs, as the weakest section of a member sets its crush force).
pub const STATIONS: [f64; 3] = [0.25, 0.5, 0.75];
/// Largest mid-line side of a cell taken as a member's tube (m). The front-load-path members
/// are 0.05-0.19 m (`front-load-path.md` §1.1); a larger cell is two members and the panel
/// between them (estimate).
pub const CELL_MAX: f64 = 0.35;
/// Least side of a cell (m): below it the cell is two flanges pressed together.
pub const CELL_MIN: f64 = 0.015;
/// Most b/h of a cell treated as a tube: Abramowicz-Jones on a rectangle as a square of its
/// mean side is common practice for aspect ratios near 1-2 (`crush.rs`); 4 is the edge we
/// accept (estimate).
pub const ASPECT_MAX: f64 = 4.0;
/// Least depth of an open section to be a channel rather than a panel (m; estimate).
pub const CHANNEL_DEPTH: f64 = 0.015;
/// A wall turning more than this ends a strip (degrees; estimate: a stamped corner).
pub const STRIP_TURN_DEG: f64 = 30.0;
/// The crash speed for the rate factor (m/s): S11's 56.3 km/h, the deck's 15,646 mm/s
/// (`fe-import-spike.md` §4).
pub const CRASH_SPEED: f64 = 15.6;
/// A brace's yield as a share of the section force of the member it braces (rulebook Y3:
/// "braces across the bay at most 0.10 of the bay", estimate; `section-matching.md` §4 rule 1).
pub const BRACE_SHARE: f64 = 0.10;
/// Beams cross a section when they meet its plane within this of its walls' box (m): coarse
/// nodes sit within 2 cm of the FE surface (rulebook N6), with margin.
pub const SHARE_MARGIN: f64 = 0.03;
/// A beam shares a section's force only when it runs along the member: |cos| at least this.
pub const SHARE_ALONG: f64 = 0.5;
/// The window's half size: this many times the beam's nodes' mean nearest-neighbour spacing,
/// within [`WINDOW_MIN`, `WINDOW_MAX`] (m), so it holds the member and not its neighbours'.
pub const WINDOW_NN: f64 = 1.5;
pub const WINDOW_MIN: f64 = 0.10;
pub const WINDOW_MAX: f64 = 0.30;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MemberKind {
    Closed,
    Channel,
    Panel,
    Nothing,
}

#[derive(Clone, Debug)]
pub struct MemberOptions<'a> {
    /// The window's half size (m).
    pub half: f64,
    pub tol: f64,
    pub connected: bool,
    /// The nearest steel must be within this of the station point (m); None: the reduction's
    /// steel test, max(3.5 cm, min(8 cm, 0.22 L)) (`connect.rs`).
    pub seed_within: Option<f64>,
    /// Apply the crash-rate factor (rulebook Y2; default off).
    pub crash_rate: bool,
    pub parts: Option<&'a [bool]>,
}

impl Default for MemberOptions<'_> {
    fn default() -> Self {
        MemberOptions { half: 0.2, tol: super::cut::DEFAULT_TOL, connected: true, seed_within: None, crash_rate: false, parts: None }
    }
}

/// What a section carries.
#[derive(Clone, Debug, Default, Serialize)]
pub struct SectionForce {
    pub kind: Option<MemberKind>,
    /// The governing force (N, quasi-static): P_m for a closed member, the strip sum else.
    pub force_n: f64,
    pub mean_crush_n: Option<f64>,
    pub sheet_n: Option<f64>,
    /// The walls the force is of.
    pub stats: Stats,
    pub cells: usize,
    pub strips: usize,
    pub rate_factor: f64,
    /// The member's cell in the section's graph (closed members).
    #[serde(skip)]
    pub cell: Option<usize>,
}

/// One member between two nodes.
#[derive(Clone, Debug, Serialize)]
pub struct MemberStrength {
    pub kind: MemberKind,
    /// The governing station (share of a-b).
    pub station: f64,
    /// The force a beam set carries (N): the governing force, × the rate factor with
    /// `crash_rate`.
    pub force_n: f64,
    pub static_n: f64,
    pub mean_crush_n: Option<f64>,
    pub sheet_n: Option<f64>,
    pub rate_factor: f64,
    pub rate_applied: bool,
    pub squash_n: f64,
    /// σ_y·Z about the governing walls' principal axes (strong, weak; N·m).
    pub mp_nm: [f64; 2],
    pub plane: Plane,
    pub stats: Stats,
    pub parts: Vec<PartWall>,
    pub cells: usize,
    pub loops: usize,
    /// Every station: (share, kind, force N).
    pub stations: Vec<(f64, MemberKind, f64)>,
}

/// The mean crush force of a cell's stats (N): Abramowicz-Jones on the equivalent square tube.
pub fn mean_crush(st: &Stats) -> f64 {
    crush::abramowicz_jones(st.flow_pa, st.t_m, 0.5 * (st.b_m + st.h_m))
}

fn cell_ok(st: &Stats) -> bool {
    let (big, small) = (st.b_m.max(st.h_m), st.b_m.min(st.h_m));
    st.area_m2 > 0.0 && big <= CELL_MAX && small >= CELL_MIN && big <= ASPECT_MAX * small
}

/// Σ σ_y t b ρ(b) over the straight strips of the segments `keep` accepts; (force, strips).
pub fn sheet_yield(index: &CutIndex, sec: &Section, keep: impl Fn((usize, usize)) -> bool) -> (f64, usize) {
    let m = &index.mesh;
    let cos_turn = STRIP_TURN_DEG.to_radians().cos();
    let (mut f, mut n) = (0.0, 0usize);
    for (w, pl) in sec.walls.iter().enumerate() {
        let p = pl.part as usize;
        let (t, sy, e) = (m.part_thickness_m[p] as f64, m.part_yield_pa[p] as f64, m.part_e_pa[p] as f64);
        let mut close = |b: f64, f: &mut f64, n: &mut usize| {
            if b > 0.0 && t > 0.0 {
                *f += sy * t * b * crush::winter_effective_width(b, t, e.max(1.0), sy.max(1.0));
                *n += 1;
            }
        };
        let (mut run, mut dir0): (f64, Option<[f64; 2]>) = (0.0, None);
        for (k, (a, b)) in pl.segs().enumerate() {
            let l = super::cut::dist(a, b);
            if !keep((w, k)) || l <= 0.0 {
                close(run, &mut f, &mut n);
                run = 0.0;
                dir0 = None;
                continue;
            }
            let d = [(b[0] - a[0]) / l, (b[1] - a[1]) / l];
            if let Some(d0) = dir0 {
                if d0[0] * d[0] + d0[1] * d[1] < cos_turn {
                    close(run, &mut f, &mut n);
                    run = 0.0;
                    dir0 = Some(d);
                }
            } else {
                dir0 = Some(d);
            }
            run += l;
        }
        close(run, &mut f, &mut n);
    }
    (f, n)
}

fn rate(index: &CutIndex, sec: &Section, keep: &dyn Fn((usize, usize)) -> bool, c: f64) -> f64 {
    // the deck's constants of the part with the most steel among the walls
    let mut by: std::collections::BTreeMap<usize, f64> = Default::default();
    for (w, pl) in sec.walls.iter().enumerate() {
        for (k, (a, b)) in pl.segs().enumerate() {
            if keep((w, k)) {
                *by.entry(pl.part as usize).or_insert(0.0) += super::cut::dist(a, b) * index.mesh.part_thickness_m[pl.part as usize] as f64;
            }
        }
    }
    let Some((&p, _)) = by.iter().max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(a.0))) else { return 1.0 };
    let cs = index.mesh.part_cs[p];
    if cs[0] > 0.0 && cs[1] > 0.0 && c > 0.0 {
        crush::dynamic_factor(CRASH_SPEED, c, (cs[0] as f64, cs[1] as f64))
    } else {
        1.0
    }
}

/// The force of a section about its seed: the passing cell nearest the origin (within
/// `seed_within`) is the member; else the open walls (every segment not in a passing cell).
pub fn member_force(index: &CutIndex, sec: &Section, seed_within: f64) -> SectionForce {
    let g = &sec.graph;
    let cell_stats: Vec<Stats> = (0..g.cells).map(|c| index.stats(&sec.walls, &all(sec), |(w, k)| g.seg_cell[w][k] == Some(c))).collect();
    let ok: Vec<bool> = cell_stats.iter().map(cell_ok).collect();
    // the nearest passing cell
    let mut best: Option<(f64, usize)> = None;
    for (w, pl) in sec.walls.iter().enumerate() {
        for (k, (a, b)) in pl.segs().enumerate() {
            if let Some(c) = g.seg_cell[w][k].filter(|&c| ok[c]) {
                let d = seg_point(a, b, [0.0, 0.0]).0;
                if d <= seed_within && best.is_none_or(|x| d < x.0) {
                    best = Some((d, c));
                }
            }
        }
    }
    if let Some((_, c)) = best {
        let st = cell_stats[c].clone();
        let pm = mean_crush(&st);
        let keep = |(w, k): (usize, usize)| g.seg_cell[w][k] == Some(c);
        let rf = rate(index, sec, &keep, 0.5 * (st.b_m + st.h_m));
        return SectionForce { kind: Some(MemberKind::Closed), force_n: pm, mean_crush_n: Some(pm), sheet_n: None, stats: st, cells: 1, strips: 0, rate_factor: rf, cell: Some(c) };
    }
    let keep = |(w, k): (usize, usize)| g.seg_cell[w][k].is_none_or(|c| !ok[c]);
    let st = index.stats(&sec.walls, &all(sec), keep);
    let (f, n) = sheet_yield(index, sec, keep);
    let kind = if st.h_m >= CHANNEL_DEPTH && st.h_m >= 10.0 * st.t_m { MemberKind::Channel } else { MemberKind::Panel };
    let rf = rate(index, sec, &keep, 0.5 * (st.b_m + st.h_m));
    SectionForce { kind: Some(kind), force_n: f, mean_crush_n: None, sheet_n: Some(f), stats: st, cells: 0, strips: n, rate_factor: rf, cell: None }
}

/// The force of a whole cut (a station through the car): Σ P_m over its passing cells plus
/// the strip sum of everything else.
pub fn whole_force(index: &CutIndex, sec: &Section) -> SectionForce {
    let g = &sec.graph;
    let ok: Vec<bool> = (0..g.cells).map(|c| cell_ok(&index.stats(&sec.walls, &all(sec), |(w, k)| g.seg_cell[w][k] == Some(c)))).collect();
    let mut pm = 0.0;
    for c in (0..g.cells).filter(|&c| ok[c]) {
        pm += mean_crush(&index.stats(&sec.walls, &all(sec), |(w, k)| g.seg_cell[w][k] == Some(c)));
    }
    let (f, n) = sheet_yield(index, sec, |(w, k)| g.seg_cell[w][k].is_none_or(|c| !ok[c]));
    let cells = ok.iter().filter(|&&x| x).count();
    SectionForce { kind: None, force_n: pm + f, mean_crush_n: Some(pm), sheet_n: Some(f), stats: sec.all.clone(), cells, strips: n, rate_factor: 1.0, cell: None }
}

fn all(sec: &Section) -> Vec<usize> {
    (0..sec.walls.len()).collect()
}

/// The reduction's steel tolerance for a beam of length `l` (m): `connect.rs`.
pub fn steel_tol(l: f64) -> f64 {
    (0.22 * l).clamp(0.035, 0.08)
}

/// The member between `a` and `b` (see the module docs).
pub fn member_between(index: &CutIndex, a: DVec3, b: DVec3, o: &MemberOptions) -> MemberStrength {
    let l = a.distance(b);
    let within = o.seed_within.unwrap_or_else(|| steel_tol(l));
    let copt = CutOptions { half: [o.half, o.half], tol: o.tol, connected: o.connected, parts: o.parts };
    let mut stations = Vec::new();
    let mut gov: Option<(f64, Section, SectionForce)> = None;
    let mut nothing = false;
    for f in STATIONS {
        let pl = Plane::new(a + (b - a) * f, b - a);
        let sec = index.cut(&pl, &copt);
        if !(sec.seed_m <= within) {
            stations.push((f, MemberKind::Nothing, 0.0));
            nothing = true;
            continue;
        }
        let sf = member_force(index, &sec, within);
        stations.push((f, sf.kind.unwrap(), sf.force_n));
        if gov.as_ref().is_none_or(|g| sf.force_n < g.2.force_n) {
            gov = Some((f, sec, sf));
        }
    }
    let plane = Plane::new(a + (b - a) * 0.5, b - a);
    match gov.filter(|_| !nothing) {
        None => MemberStrength {
            kind: MemberKind::Nothing,
            station: 0.5,
            force_n: 0.0,
            static_n: 0.0,
            mean_crush_n: None,
            sheet_n: None,
            rate_factor: 1.0,
            rate_applied: false,
            squash_n: 0.0,
            mp_nm: [0.0; 2],
            plane,
            stats: Stats::default(),
            parts: Vec::new(),
            cells: 0,
            loops: 0,
            stations,
        },
        Some((f, sec, sf)) => {
            let g = &sec.graph;
            let closed = sf.kind == Some(MemberKind::Closed);
            let c_of = |(w, k): (usize, usize)| g.seg_cell[w][k];
            // the governing walls: the member's cell, or the open walls
            let cell = sf.cell;
            let keep = |x: (usize, usize)| if closed { c_of(x) == cell } else { true };
            let which: Vec<usize> = (0..sec.walls.len()).filter(|&w| (0..sec.walls[w].segs().count()).any(|k| keep((w, k)))).collect();
            let mp = index.properties(&sec.walls, &which, keep).map_or([0.0; 2], |(_, z)| [sf.stats.yield_pa * z[0], sf.stats.yield_pa * z[1]]);
            let parts = index.part_walls(&sec.walls, &which);
            let force = if o.crash_rate { sf.force_n * sf.rate_factor } else { sf.force_n };
            MemberStrength {
                kind: sf.kind.unwrap(),
                station: f,
                force_n: force,
                static_n: sf.force_n,
                mean_crush_n: sf.mean_crush_n,
                sheet_n: sf.sheet_n,
                rate_factor: sf.rate_factor,
                rate_applied: o.crash_rate,
                squash_n: sf.stats.squash_n,
                mp_nm: mp,
                plane: sec.plane,
                stats: sf.stats,
                parts,
                cells: g.cells,
                loops: g.loops,
                stations,
            }
        }
    }
}

/// A beam's values from the member it stands for (rulebook §4).
#[derive(Clone, Copy, Debug, Serialize)]
pub struct BeamValues {
    pub yield_n: Option<f64>,
    /// None means no force cutoff (Y10). Separately, an explicit tensile
    /// rupture law can act on ductile links in a reduced closure.
    pub break_n: Option<f64>,
    /// None: the solver's default (Y9's `deformLimit` 0.73 is the generator's switch
    /// `crash_box_stroke`, off by default).
    pub deform_limit: Option<f64>,
}

/// The yield of a beam of `role` standing for its share of member `m`: a chord's (structure
/// or panel) is the member's force over `share`, the Σ |cos| of the beams that cross its
/// section (rulebook Y3: the parallel beams of a member share its P_m); a brace's is
/// [`BRACE_SHARE`] of the member's force (`m` the member it braces). Nothing: no yield
/// from the steel (the caller falls back).
pub fn beam_values(m: &MemberStrength, share: f64, role: super::coarse::BeamRole) -> BeamValues {
    use super::coarse::BeamRole;
    let y = if m.kind == MemberKind::Nothing || m.force_n <= 0.0 {
        None
    } else {
        match role {
            BeamRole::Structure | BeamRole::Panel => Some(m.force_n / share.max(1.0)),
            BeamRole::Brace => Some(BRACE_SHARE * m.force_n),
            _ => None,
        }
    };
    BeamValues { yield_n: y, break_n: None, deform_limit: None }
}

/// How a section's force is measured (rulebook Y1, Y4, Y5; §12.ab).
///
/// - **Crush**: a crush member, ahead of the firewall or behind the rear bulkhead, whose job is
///   to fold. Its closed cells at the Abramowicz-Jones mean crush force P_m (the plateau of a
///   member already folding), its open walls at Winter's strips with both edges supported (as
///   before 2026-11-29: these values are unchanged).
/// - **Collapse**: a holding member, the cabin's (sills, rockers, pillars, roof rails, cross
///   members, tunnel, floor and toe-pan sections, the firewall's own steel behind its plane),
///   which must not start to fold. Its closed cells at their collapse force: in compression
///   σ_y Σ b ρ(b) t over the cell's flat walls (Winter's effective width, both edges supported:
///   every wall of a closed cell ends at a corner; the corners fully effective as their walls'
///   ends); in bending, where the chords sharing the cell lie apart by a truss depth h of at
///   least [`TRUSS_MIN`], at 2 M_p / h for the couple (M_p = Σ σ_y t |s − s₀| dl about the
///   plastic neutral axis normal to the chords' separation), never below the axial collapse and
///   never above the cell's squash load Σ σ_y t L. Its open walls at Winter's strips, an
///   outstanding flange's coefficient (k_σ 0.43, [`winter_outstanding`]) on a run with a free
///   edge, both edges supported elsewhere.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Measure {
    #[default]
    Crush,
    Collapse,
}

/// Two chords sharing a holding cell form a truss of depth h when they cross its section at
/// least this far apart (m): below it they are one line of nodes within N6's 2 cm of the
/// surface, with margin (estimate), and carry the cell axially.
pub const TRUSS_MIN: f64 = 0.03;
/// Directions of the plastic moments a holding cell keeps (every 22.5° in the cut's plane):
/// the chords' separation picks the nearest; Z varies smoothly with the axis, so the error is
/// small against the section estimate's own (±20 %).
pub const MP_DIRS: usize = 8;

/// The effective-width ratio b_e / b of an outstanding flange (one long edge supported, one
/// free) of width `b`, gauge `t` compressed to its yield: EN 1993-1-5 §4.4 (2), table 4.2,
/// k_σ = 0.43 for uniform compression, σ_cr = k_σ π² E / (12 (1 − ν²)) (t/b)², λ = √(σ_y / σ_cr),
/// ρ = (λ − 0.188)/λ² for λ > 0.748, else 1. Confident (the code's formula).
pub fn winter_outstanding(b: f64, t: f64, e: f64, sigma_y: f64) -> f64 {
    let nu: f64 = 0.3;
    let s_cr = 0.43 * std::f64::consts::PI.powi(2) * e / (12.0 * (1.0 - nu * nu)) * (t / b).powi(2);
    let lam = (sigma_y / s_cr).sqrt();
    if lam <= 0.748 {
        1.0
    } else {
        ((lam - 0.188) / (lam * lam)).min(1.0)
    }
}

/// Each wall's ends (start, end) that are free: an open wall's end that meets no other wall in
/// the section's graph (its vertex has no other edge), is not held by steel the cut's part mask
/// left out (`ctx.0`: the same plane cut with no mask; another part's wall within the cut's
/// tolerance of the end) and is not at the window's edge (`ctx.1`, the half size: a wall that
/// leaves the window goes on). Without `ctx` no end is free.
pub fn free_ends(sec: &Section, ctx: Option<(&Section, [f64; 2])>) -> Vec<[bool; 2]> {
    let Some((all, half)) = ctx else { return vec![[false; 2]; sec.walls.len()] };
    let tol = super::cut::DEFAULT_TOL;
    let held = |p: [f64; 2], part: u32| {
        (0..2).any(|k| p[k].abs() >= half[k] - 2.0 * tol) || all.walls.iter().any(|w| w.part != part && w.segs().any(|(a, b)| seg_point(a, b, p).0 <= tol))
    };
    let g = &sec.graph;
    let mut deg = vec![0usize; g.vertices];
    for e in &g.edges {
        deg[e.a] += 1;
        deg[e.b] += 1;
    }
    sec.walls
        .iter()
        .enumerate()
        .map(|(w, pl)| {
            if pl.closed {
                return [false, false];
            }
            let mine = || g.edges.iter().filter(move |e| e.wall == w);
            let first = mine().min_by(|a, b| a.s0.total_cmp(&b.s0));
            let last = mine().max_by(|a, b| a.s1.total_cmp(&b.s1));
            let (p0, p1) = (pl.pts[0], *pl.pts.last().unwrap_or(&pl.pts[0]));
            [first.is_none_or(|e| deg[e.a] <= 1) && !held(p0, pl.part), last.is_none_or(|e| deg[e.b] <= 1) && !held(p1, pl.part)]
        })
        .collect()
}

/// σ_y·Z of the segments `keep` accepts about the plastic neutral axis normal to each of
/// [`MP_DIRS`] directions θ_k = k π / MP_DIRS in the cut's (u, v) (N·m): Σ σ_y t |s − s₀| dl,
/// s along the direction, s₀ where the walls' squash load splits in half.
pub fn plastic_moments(index: &CutIndex, sec: &Section, keep: impl Fn((usize, usize)) -> bool) -> [f64; MP_DIRS] {
    let m = &index.mesh;
    let mut samples: Vec<([f64; 2], f64)> = Vec::new();
    for (w, pl) in sec.walls.iter().enumerate() {
        let p = pl.part as usize;
        let (t, sy) = (m.part_thickness_m[p] as f64, m.part_yield_pa[p] as f64);
        for (k, (a, b)) in pl.segs().enumerate() {
            if !keep((w, k)) {
                continue;
            }
            let l = super::cut::dist(a, b);
            for j in 0..4 {
                let f = (j as f64 + 0.5) / 4.0;
                samples.push(([a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f], 0.25 * sy * t * l));
            }
        }
    }
    let total: f64 = samples.iter().map(|x| x.1).sum();
    std::array::from_fn(|k| {
        if total <= 0.0 {
            return 0.0;
        }
        let th = k as f64 * std::f64::consts::PI / MP_DIRS as f64;
        let d = [th.cos(), th.sin()];
        let mut s: Vec<(f64, f64)> = samples.iter().map(|(p, wt)| (p[0] * d[0] + p[1] * d[1], *wt)).collect();
        s.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut acc, mut s0) = (0.0, s[0].0);
        for &(x, wt) in &s {
            acc += wt;
            if acc >= 0.5 * total {
                s0 = x;
                break;
            }
        }
        s.iter().map(|&(x, wt)| wt * (x - s0).abs()).sum()
    })
}

/// A closed cell's axial collapse force (N): σ_y t b ρ(b) over its flat walls (runs split
/// where a wall turns more than [`STRIP_TURN_DEG`]; Winter, both edges supported). A closed
/// wall is read from a corner, so that the run its polyline starts in the middle of is one
/// wall, not two.
pub fn cell_collapse(index: &CutIndex, sec: &Section, keep: impl Fn((usize, usize)) -> bool) -> f64 {
    let m = &index.mesh;
    let cos_turn = STRIP_TURN_DEG.to_radians().cos();
    let mut f = 0.0;
    for (w, pl) in sec.walls.iter().enumerate() {
        let p = pl.part as usize;
        let (t, sy, e) = (m.part_thickness_m[p] as f64, m.part_yield_pa[p] as f64, m.part_e_pa[p] as f64);
        let segs: Vec<Option<([f64; 2], f64)>> = pl
            .segs()
            .enumerate()
            .map(|(k, (a, b))| {
                let l = super::cut::dist(a, b);
                (keep((w, k)) && l > 0.0).then(|| ([(b[0] - a[0]) / l, (b[1] - a[1]) / l], l))
            })
            .collect();
        let n = segs.len();
        let turn = |i: usize, j: usize| match (segs[i], segs[j]) {
            (Some((d0, _)), Some((d1, _))) => d0[0] * d1[0] + d0[1] * d1[1] < cos_turn,
            _ => true,
        };
        // a closed wall starts after its first corner (or a dropped segment)
        let start = if pl.closed && n > 1 { (0..n).find(|&k| turn((k + n - 1) % n, k)).unwrap_or(0) } else { 0 };
        let mut run = 0.0;
        let mut close = |run: &mut f64| {
            if *run > 0.0 && t > 0.0 {
                f += sy * t * *run * crush::winter_effective_width(*run, t, e.max(1.0), sy.max(1.0));
            }
            *run = 0.0;
        };
        for s in 0..n {
            let k = (start + s) % n;
            if s > 0 && turn((k + n - 1) % n, k) {
                close(&mut run);
            }
            if let Some((_, l)) = segs[k] {
                run += l;
            }
        }
        close(&mut run);
    }
    f
}

/// One piece of a cut's steel, for sharing a section among the beams that cross it: a
/// passing closed cell (its force, its box) or one segment of an open wall's strip (its share
/// of the strip's sheet yield by length, its midpoint as the box).
#[derive(Clone, Copy, Debug)]
pub struct Piece {
    pub cell: bool,
    /// The strip (or cell) the piece is of: pieces with one id are one wall's straight run.
    pub run: usize,
    /// The part with the most steel in the piece.
    pub part: usize,
    /// Crush: P_m (a cell) or the strip's share; collapse: the axial collapse force.
    pub force_n: f64,
    pub lo: [f64; 2],
    pub hi: [f64; 2],
    /// A holding member's cell ([`Measure::Collapse`]): its squash load (N) and its plastic
    /// moments ([`plastic_moments`]); the sharing ([`crate::authoring::fe_import::strength_wire`])
    /// takes 2 M_p / h for chords a truss depth h apart.
    pub hold: bool,
    pub squash_n: f64,
    pub mp_nm: [f64; MP_DIRS],
}

impl Piece {
    /// The force the chords sharing this piece carry together, their crossings `at` in the
    /// cut's (u, v): a holding cell shared by chords a truss depth apart at its bending
    /// collapse (see [`Measure::Collapse`]), else its force.
    pub fn force_for(&self, at: &[[f64; 2]]) -> f64 {
        if !(self.cell && self.hold) || at.len() < 2 {
            return self.force_n;
        }
        let (mut h, mut dir) = (0.0f64, [1.0, 0.0]);
        for i in 0..at.len() {
            for j in i + 1..at.len() {
                let d = [at[j][0] - at[i][0], at[j][1] - at[i][1]];
                let l = d[0].hypot(d[1]);
                if l > h {
                    h = l;
                    dir = [d[0] / l, d[1] / l];
                }
            }
        }
        if h < TRUSS_MIN {
            return self.force_n;
        }
        let th = dir[1].atan2(dir[0]).rem_euclid(std::f64::consts::PI);
        let k = (th / (std::f64::consts::PI / MP_DIRS as f64)).round() as usize % MP_DIRS;
        (2.0 * self.mp_nm[k] / h).max(self.force_n).min(self.squash_n.max(self.force_n))
    }
}

impl Piece {
    pub fn mid(&self) -> [f64; 2] {
        [0.5 * (self.lo[0] + self.hi[0]), 0.5 * (self.lo[1] + self.hi[1])]
    }
}

/// The deck's crash-rate factor of a cut's steel (the part with the most of it; rulebook Y2).
pub fn section_rate(index: &CutIndex, sec: &Section) -> f64 {
    rate(index, sec, &|_| true, 0.5 * (sec.all.b_m + sec.all.h_m))
}

/// A cut's steel as [`Piece`]s at the crush measure: Σ force over them is [`whole_force`]'s.
pub fn pieces(index: &CutIndex, sec: &Section) -> Vec<Piece> {
    pieces_at(index, sec, Measure::Crush, None)
}

/// A cut's steel as [`Piece`]s at `measure` ([`Measure`]); `ctx` for its open walls' free edges
/// ([`free_ends`]).
pub fn pieces_at(index: &CutIndex, sec: &Section, measure: Measure, ctx: Option<(&Section, [f64; 2])>) -> Vec<Piece> {
    let hold = measure == Measure::Collapse;
    let g = &sec.graph;
    let stats: Vec<Stats> = (0..g.cells).map(|c| index.stats(&sec.walls, &all(sec), |(w, k)| g.seg_cell[w][k] == Some(c))).collect();
    let ok: Vec<bool> = stats.iter().map(cell_ok).collect();
    let main = |c: usize| {
        let mut by: std::collections::BTreeMap<usize, f64> = Default::default();
        for (w, pl) in sec.walls.iter().enumerate() {
            for (k, (a, b)) in pl.segs().enumerate() {
                if g.seg_cell[w][k] == Some(c) {
                    *by.entry(pl.part as usize).or_insert(0.0) += super::cut::dist(a, b) * index.mesh.part_thickness_m[pl.part as usize] as f64;
                }
            }
        }
        by.into_iter().max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0))).map_or(0, |x| x.0)
    };
    let cell_of = |c: usize| move |(w, k): (usize, usize)| g.seg_cell[w][k] == Some(c);
    let mut out: Vec<Piece> = stats
        .iter()
        .enumerate()
        .filter(|(c, _)| ok[*c])
        .map(|(c, st)| {
            if hold {
                // the collapse force: each flat wall of the cell at Winter's effective width
                let f = cell_collapse(index, sec, cell_of(c));
                Piece { cell: true, run: 0, part: main(c), force_n: f, lo: st.lo, hi: st.hi, hold, squash_n: st.squash_n, mp_nm: plastic_moments(index, sec, cell_of(c)) }
            } else {
                Piece { cell: true, run: 0, part: main(c), force_n: mean_crush(st), lo: st.lo, hi: st.hi, hold, squash_n: st.squash_n, mp_nm: [0.0; MP_DIRS] }
            }
        })
        .collect();
    for (k, p) in out.iter_mut().enumerate() {
        p.run = k;
    }
    let m = &index.mesh;
    let cos_turn = STRIP_TURN_DEG.to_radians().cos();
    let free = if hold { free_ends(sec, ctx) } else { Vec::new() };
    let mut runs = out.len();
    for (w, pl) in sec.walls.iter().enumerate() {
        let p = pl.part as usize;
        let (t, sy, e) = (m.part_thickness_m[p] as f64, m.part_yield_pa[p] as f64, m.part_e_pa[p] as f64);
        let nseg = pl.segs().count();
        // runs of kept segments with no turn over STRIP_TURN_DEG: one strip each; (first
        // segment, segments) of the run for its free edges
        let mut run: Vec<([f64; 2], [f64; 2], f64)> = Vec::new();
        let mut k0 = 0usize;
        let mut flush = |run: &mut Vec<([f64; 2], [f64; 2], f64)>, k0: usize, out: &mut Vec<Piece>| {
            let b: f64 = run.iter().map(|x| x.2).sum();
            if b > 0.0 && t > 0.0 {
                let edge_free = hold && ((k0 == 0 && free[w][0]) || (k0 + run.len() == nseg && free[w][1]));
                let rho = if edge_free { winter_outstanding(b, t, e.max(1.0), sy.max(1.0)) } else { crush::winter_effective_width(b, t, e.max(1.0), sy.max(1.0)) };
                let f = sy * t * b * rho;
                runs += 1;
                for &(a, c, l) in run.iter() {
                    out.push(Piece { cell: false, run: runs, part: p, force_n: f * l / b, lo: [a[0].min(c[0]), a[1].min(c[1])], hi: [a[0].max(c[0]), a[1].max(c[1])], hold, squash_n: sy * t * l, mp_nm: [0.0; MP_DIRS] });
                }
            }
            run.clear();
        };
        let mut dir0: Option<[f64; 2]> = None;
        for (k, (a, b)) in pl.segs().enumerate() {
            let l = super::cut::dist(a, b);
            let kept = g.seg_cell[w][k].is_none_or(|c| !ok[c]);
            if !kept || l <= 0.0 {
                flush(&mut run, k0, &mut out);
                dir0 = None;
                continue;
            }
            let d = [(b[0] - a[0]) / l, (b[1] - a[1]) / l];
            if let Some(d0) = dir0 {
                if d0[0] * d[0] + d0[1] * d[1] < cos_turn {
                    flush(&mut run, k0, &mut out);
                }
            }
            dir0 = Some(d);
            if run.is_empty() {
                k0 = k;
            }
            run.push((a, b, l));
        }
        flush(&mut run, k0, &mut out);
    }
    out
}

/// The real sections' force crossing the plane z = `z` (normal +Z), a window `half` about
/// (`cx`, `cy`): every passing cell's P_m and every other wall's strips.
pub fn station_real(index: &CutIndex, z: f64, c: [f64; 2], half: [f64; 2], parts: Option<&[bool]>) -> SectionForce {
    let pl = Plane::new(DVec3::new(c[0], c[1], z), DVec3::Z);
    let sec = index.cut(&pl, &CutOptions { half, tol: super::cut::DEFAULT_TOL, connected: false, parts });
    whole_force(index, &sec)
}
