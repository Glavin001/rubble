//! Members first, with depth (rulebook N8-N10, "the body as a shell"; `fe-import-rules.md`
//! §1 "Placement"): where the body's and frame's nodes go before the farthest-point sample
//! covers the surface.
//!
//! **The members.** Cuts across each axis every [`CUT_STEP`] (along the car normal to z, across
//! it normal to x, upright normal to y) find the group's closed cells of at least
//! [`super::strength_wire::MEMBER_CHORD_MIN`] (30 kN: rails, sills, rockers, pillars, cross
//! members, roof rails, a tunnel, towers). A cell continues the member of the cut before when
//! its centre is within [`LINK`] of that member's (of any part: a rail of two welded halves has
//! its main part change from cut to cut); a member is its chain of cells.
//!
//! **Stations.** A member of length L gets n = max(1, round(L / s), ⌈L / s_hi⌉) bays with
//! stations at both ends of each (so its front and rear extremes are stations):
//!
//! ```text
//! s = clamp(2 m_lo / λ, S_LO, s_hi)    λ = 2 (b + h) t ρ_steel (its section's steel, kg/m)
//! ```
//!
//! `m_lo` the part's N5 node-mass floor (`budget::bands`: body 2.4 kg), about two nodes a bay.
//! `s_hi` is rulebook N9's spacing along members, [`S_N9`] (0.50 m), when the part's count
//! leaves its nodes heavier than N5's floor (every FE model's body: 4.0-4.5 kg a node at N2's
//! count). Only a part as light as its count allows (the count set by N5's floor: the box car's
//! body, 2.4 kg a node) stretches a light member's bays to [`S_HI`] (0.90 m, within the
//! connection's reach) so its nodes carry at least its own steel at the floor (Lessons §3; at
//! 0.5 kg the box car's rail chords were 0.39 MN/m at the per-node stability budget and its
//! nose sagged 13-16 mm; at 0.50 m bays it parked 9.7 mm). N9 and N5 conflict only there.
//! A frame keeps [`S_HI`] ([`bay_most`]).
//! Why N9 holds elsewhere: a member's load runs along the chords between its stations, and a
//! bay longer than N9 leaves the member's crush and its bending to one beam and the truss's
//! diagonals. The Camry's front rail (130 kN, 5.2 kg/m) was one 0.85 m bay from the radiator
//! support to the firewall and its floor rail behind it two 0.78 m bays: the rail's load took
//! the upper diagonal over the apron, the floor rails bent, and S11 crushed 0.77-0.80 m at the
//! model's mass (0.62-0.65 m at N9's bays; rulebook 12.z).
//!
//! **A bay follows its member.** The chord between a bay's two stations must stay inside the
//! member's own section: where the straight line between their lower nodes passes more than
//! [`BAY_OFF`] outside a cell between them, the bay is split at the cell it misses most (both
//! halves at least [`S_LO`]), until every bay's line lies in its member: a bent member gets a
//! station at its bend, a straight one keeps its bays (the Camry's rail at 0.90 m bays: one
//! station at its bend, 0.13 m behind the axle).
//!
//! **Depth: a Warren truss.** Lower nodes at the stations, on the cell's low corner; upper nodes
//! at each bay's middle and at both ends, on the highest steel of the group above the cell
//! within [`DEPTH_REACH`] (another member, an upper rail, an apron, a strut tower) inside the
//! cell's width plus [`DEPTH_SIDE`], else on the cell's own top wall. Half a bay between a lower
//! and an upper node keeps them apart however small the section (an 80 mm cross member's
//! corners are 0.11 m apart, under the 0.12 m least beam: with both at one station the upper
//! was dropped and the member was a straight line of chords, a mechanism across it that sagged
//! the box car's rear floor 14 mm). Of a corner and the same corner on the cell's other wall,
//! the one nearer the part's outer surface (the structure's nodes are the skin's where they can
//! be). An upright member (a pillar, a tower) takes its outboard and inboard walls instead.
//!
//! **Priority**, highest first (the seeds of [`super::nodes::fps`], taken in order until
//! [`MEMBER_SHARE`] of the group's count): the hardware and suspension sites; the members'
//! inner stations, strongest member first; the members' end stations; then the surface sample
//! (crease, junction, steel and outer weights: [`super::nodes`]) fills the count.
//! Deterministic: cuts in order, cells and members sorted by force then position.

use super::budget::bands;
use super::classify::{Classification, Kind};
use super::cut::{CutIndex, CutOptions, Plane};
use super::strength::{pieces, Piece};
use super::strength_wire::{part_shapes, window, PartShape, MEMBER_CHORD_MIN};
use super::summary::Grid;
use glam::DVec3;

/// Cuts this far apart along each axis (m).
pub const CUT_STEP: f64 = 0.05;
/// A cell continues a member when its centre is this near the member's last one (m).
pub const LINK: f64 = 0.12;
/// A member stays open across this many cut steps with no cell (its cell read as strips).
pub const GAP_CUTS: f64 = 2.5;
/// Bay length bounds (m): N9's lower end; the connection's reach less a margin.
pub const S_LO: f64 = 0.25;
pub const S_HI: f64 = 0.90;
/// Rulebook N9's spacing along members, its upper end (m): the bays' most where N5 allows.
pub const S_N9: f64 = 0.50;
/// A bay's straight line may pass this far outside a cell of its member (m): the least of
/// `strength_wire::chord_members`' on-the-steel tolerance.
pub const BAY_OFF: f64 = 0.035;
/// Steel's density (kg/m³) for a member's mass per metre.
pub const STEEL_RHO: f64 = 7850.0;
/// The upper node looks this far above a cell (m) and this far beyond its width (m).
pub const DEPTH_REACH: f64 = 0.5;
pub const DEPTH_SIDE: f64 = 0.10;
/// A frame's node-mass floor (kg; the frame has no N5 band: its budget is 6 kg a node).
pub const FRAME_KG_LO: f64 = 3.0;
/// The members' seeds take at most this share of a group's node count (units: an off-centre
/// node of a symmetric group and its image count two); the rest covers the surface.
pub const MEMBER_SHARE: f64 = 0.6;
/// An open member's section: the steel within this of its strongest piece (m), half of
/// `strength_wire::PIECE_REACH` (a strip is a chord's within 0.25 m), so a node at the
/// section's corner stands within reach of all of it.
pub const OPEN_R: f64 = 0.125;

/// One cell of a member at a cut.
#[derive(Clone, Copy, Debug)]
struct Cell {
    s: f64,
    lo: DVec3,
    hi: DVec3,
    up: DVec3,
}

/// A real member: its cells along one axis.
#[derive(Clone, Debug)]
pub struct Member {
    pub part: usize,
    /// 0 x (across), 1 y (upright), 2 z (along the car).
    pub axis: usize,
    pub force_n: f64,
    pub kg_per_m: f64,
    /// An open member: steel of 30 kN or more that no closed cell of 30 kN accounts for (a
    /// roof rail at a pillar's junction, a floor pan's stiffened strip; module docs).
    pub open: bool,
    cells: Vec<Cell>,
}

impl Member {
    pub fn length(&self) -> f64 {
        self.cells.last().map_or(0.0, |c| c.s) - self.cells.first().map_or(0.0, |c| c.s)
    }
    fn at(&self, s: f64) -> Cell {
        *self.cells.iter().min_by(|a, b| (a.s - s).abs().total_cmp(&(b.s - s).abs())).unwrap()
    }
}

/// Where the bay [s0, s1] of `m` must be split so its chord stays in the member: the cell
/// (both halves at least [`S_LO`]) that the straight line between the bay's lower nodes misses
/// by most, when that is more than [`BAY_OFF`].
fn kink(m: &Member, s0: f64, s1: f64) -> Option<f64> {
    let (p0, p1) = (lower(&m.at(s0), m.axis), lower(&m.at(s1), m.axis));
    let mut worst: Option<(f64, f64)> = None;
    for c in m.cells.iter().filter(|c| c.s >= s0 + S_LO - 1e-9 && c.s <= s1 - S_LO + 1e-9) {
        let x = p0 + (p1 - p0) * ((c.s - s0) / (s1 - s0));
        let off = (c.lo - x).max(x - c.hi).max(DVec3::ZERO).length();
        if off > BAY_OFF && worst.is_none_or(|w| off > w.0 + 1e-12) {
            worst = Some((off, c.s));
        }
    }
    worst.map(|w| w.1)
}

/// The bay length for a member of `kg_per_m` in a part of node-mass floor `m_lo`, at most
/// `s_hi` (module docs).
pub fn bay(m_lo: f64, kg_per_m: f64, s_hi: f64) -> f64 {
    (2.0 * m_lo / kg_per_m.max(1e-6)).clamp(S_LO, s_hi)
}

fn kg_lo(k: Kind) -> f64 {
    bands(k).map_or(FRAME_KG_LO, |b| b.1[0])
}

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
            continue;
        }
        units += u;
        kept.push(q);
    }
    kept
}

/// The group's members (strongest first), on the left half and the centre plane.
pub fn find(cls: &Classification, index: &CutIndex, g: usize) -> Vec<Member> {
    let np = index.mesh.part_steel.len();
    let gr = &cls.groups[g];
    let mut mine = vec![false; np];
    for &p in &gr.parts {
        mine[p] = true;
    }
    for &p in &gr.joined {
        mine[p] = false;
    }
    let masks: Vec<Vec<bool>> = cls.groups.iter().enumerate().map(|(k, _)| if k == g { mine.clone() } else { vec![false; np] }).collect();
    let Some(w) = window(cls, index, &masks) else { return Vec::new() };
    let shapes = part_shapes(index);
    let axes = [DVec3::X, DVec3::Y, DVec3::Z];
    let dominant = |s: PartShape| match s {
        PartShape::Member(a) => Some((0..3).max_by(|&i, &j| a[i].abs().total_cmp(&a[j].abs())).unwrap()),
        _ => None,
    };
    let (lo, hi) = (gr.lo, gr.hi);
    let mut out: Vec<Member> = Vec::new();
    for axis in [2usize, 0, 1] {
        let n = axes[axis];
        let mask: Vec<bool> = (0..np).map(|p| mine[p] && if axis == 2 { w.mask[p] } else { dominant(shapes[p]) == Some(axis) }).collect();
        let half = [0.5 * (hi - lo).max_element() + 0.1; 2];
        // FE_MEMBER_TOL (m): the walls' join tolerance for measuring only (rulebook 12.w)
        let tol = std::env::var("FE_MEMBER_TOL").ok().and_then(|v| v.parse().ok()).unwrap_or(super::cut::DEFAULT_TOL);
        let o = CutOptions { half, tol, connected: false, parts: Some(&mask) };
        // FE_OPEN_MEMBERS=1 measures with the open members (off by default: on the 2001 Taurus
        // they fit the body's count only after the light lumps' mounts, which fails the 2010
        // Yaris's seat frames' P16; rulebook 12.t)
        let open_on = std::env::var("FE_OPEN_MEMBERS").is_ok_and(|v| v == "1");
        let all = CutOptions { half, tol: super::cut::DEFAULT_TOL, connected: false, parts: Some(&mine) };
        let c = 0.5 * (lo + hi);
        let (a, b) = if axis == 0 { (0.0f64.max(lo.x), hi.x) } else { (lo[axis], hi[axis]) };
        let steps = ((b - a) / CUT_STEP).floor() as usize;
        let mut open: Vec<Member> = Vec::new();
        for k in 0..=steps {
            let s = a + CUT_STEP * k as f64;
            let mut o3 = c;
            o3[axis] = s;
            let pl = Plane::new(o3, n);
            let ps = pieces(index, &index.cut(&pl, &o));
            if std::env::var("FE_MEMBERS_DEBUG").is_ok_and(|v| v == "2") {
                for p in ps.iter().filter(|p| p.cell) {
                    eprintln!("  axis {axis} s {s:.2}: cell part {} {:.0} kN {:?}-{:?}", p.part, p.force_n * 1e-3, p.lo, p.hi);
                }
            }
            let steel = if axis == 1 { Vec::new() } else { pieces(index, &index.cut(&pl, &all)) };
            let mut cells: Vec<(Piece, Cell)> = Vec::new();
            let (strong, rest): (Vec<Piece>, Vec<Piece>) = ps.into_iter().partition(|p| p.cell && p.force_n >= MEMBER_CHORD_MIN);
            for p in strong.iter().copied() {
                let (c0, c1) = (pl.at(p.lo), pl.at(p.hi));
                let (clo, chi) = (c0.min(c1), c0.max(c1));
                if axis != 0 && 0.5 * (clo.x + chi.x) < -super::nodes::SNAP {
                    continue;
                }
                let up = upper(&pl, &steel, clo, chi, axis);
                cells.push((p, Cell { s, lo: clo, hi: chi, up }));
            }
            // the open members along the car (module docs)
            let mut open_cells: Vec<(Piece, Cell)> = if axis == 2 && open_on {
                open_sections(&strong, rest)
                    .into_iter()
                    .filter_map(|p| {
                        let (c0, c1) = (pl.at(p.lo), pl.at(p.hi));
                        let (clo, chi) = (c0.min(c1), c0.max(c1));
                        (0.5 * (clo.x + chi.x) >= -super::nodes::SNAP).then(|| (p, Cell { s, lo: clo, hi: chi, up: upper(&pl, &steel, clo, chi, axis) }))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let by_force = |x: &(Piece, Cell), y: &(Piece, Cell)| y.0.force_n.total_cmp(&x.0.force_n).then(x.1.lo.x.total_cmp(&y.1.lo.x)).then(x.1.lo.y.total_cmp(&y.1.lo.y));
            cells.sort_by(by_force);
            open_cells.sort_by(by_force);
            let mut next: Vec<Member> = Vec::new();
            // closed cells continue closed members, open sections open ones (two chains: an
            // open section never stands in for a closed member's cell)
            for (is_open, (p, cell)) in cells.into_iter().map(|c| (false, c)).chain(open_cells.into_iter().map(|c| (true, c))) {
                let mid = 0.5 * (cell.lo + cell.hi);
                let t = index.mesh.part_thickness_m[p.part] as f64;
                let dims = cell.hi - cell.lo;
                let kg = 2.0 * (dims.x + dims.y + dims.z - dims[axis]) * t * STEEL_RHO;
                // any part: a member of two welded halves (an inner and an outer rail) has its main
                // part change from cut to cut; the nearest open member within LINK
                let j = open
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| m.open == is_open)
                    .map(|(j, m)| (j, (0.5 * (m.cells.last().unwrap().lo + m.cells.last().unwrap().hi) - mid).length()))
                    .filter(|x| x.1 <= LINK)
                    .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
                    .map(|x| x.0);
                let mut m = match j {
                    Some(j) => open.remove(j),
                    None => Member { part: p.part, axis, force_n: 0.0, kg_per_m: kg, open: is_open, cells: Vec::new() },
                };
                m.force_n = m.force_n.max(p.force_n);
                m.kg_per_m = m.kg_per_m.min(kg);
                m.cells.push(cell);
                next.push(m);
            }
            // a member missed at one or two cuts (its cell read as strips there) stays open
            for m in open.drain(..) {
                if s - m.cells.last().unwrap().s < GAP_CUTS * CUT_STEP {
                    next.push(m);
                } else {
                    out.push(m);
                }
            }
            open = next;
        }
        out.extend(open);
    }
    out.retain(|m| m.length() >= super::nodes::MIN_SEP);
    out.sort_by(|a, b| b.force_n.total_cmp(&a.force_n).then(a.axis.cmp(&b.axis)).then(a.cells[0].s.total_cmp(&b.cells[0].s)).then(a.cells[0].lo.x.total_cmp(&b.cells[0].lo.x)));
    out
}

fn box_gap(a: &Piece, b: &Piece) -> f64 {
    let dx = (a.lo[0] - b.hi[0]).max(b.lo[0] - a.hi[0]).max(0.0);
    let dy = (a.lo[1] - b.hi[1]).max(b.lo[1] - a.hi[1]).max(0.0);
    dx.hypot(dy)
}

/// A cut's open sections: of the steel farther than `strength_wire::PIECE_REACH` from every
/// closed cell of [`MEMBER_CHORD_MIN`] (`strong`; that steel is the cell's chords' own), the
/// pieces within [`OPEN_R`] of the strongest one not yet taken, strongest first, as one piece
/// (their force summed, their box) when they total [`MEMBER_CHORD_MIN`] or more.
pub fn open_sections(strong: &[Piece], rest: Vec<Piece>) -> Vec<Piece> {
    let mut rest: Vec<Piece> = rest.into_iter().filter(|p| p.force_n > 0.0 && strong.iter().all(|c| box_gap(p, c) > super::strength_wire::PIECE_REACH)).collect();
    rest.sort_by(|a, b| b.force_n.total_cmp(&a.force_n).then(a.lo[0].total_cmp(&b.lo[0])).then(a.lo[1].total_cmp(&b.lo[1])));
    let mut taken = vec![false; rest.len()];
    let mut out = Vec::new();
    for i in 0..rest.len() {
        if taken[i] {
            continue;
        }
        let near: Vec<usize> = (i..rest.len()).filter(|&j| !taken[j] && box_gap(&rest[i], &rest[j]) <= OPEN_R).collect();
        let f: f64 = near.iter().map(|&j| rest[j].force_n).sum();
        if f < MEMBER_CHORD_MIN {
            continue;
        }
        let mut p = rest[i];
        for &j in &near {
            taken[j] = true;
            for k in 0..2 {
                p.lo[k] = p.lo[k].min(rest[j].lo[k]);
                p.hi[k] = p.hi[k].max(rest[j].hi[k]);
            }
        }
        p.force_n = f;
        out.push(p);
    }
    out
}

/// A station's upper node: the highest of the group's steel above the cell within
/// [`DEPTH_REACH`] and its width plus [`DEPTH_SIDE`], else the cell's own top wall.
fn upper(pl: &Plane, steel: &[Piece], lo: DVec3, hi: DVec3, axis: usize) -> DVec3 {
    if axis == 1 {
        // upright: the inboard wall, rearward corner
        return DVec3::new(if lo.x.abs() < hi.x.abs() { lo.x } else { hi.x }, 0.5 * (lo.y + hi.y), lo.z);
    }
    let side = if axis == 2 { 0usize } else { 2 };
    let top = hi.y;
    let mut best: Option<DVec3> = None;
    for q in steel {
        let (a, b) = (pl.at(q.lo), pl.at(q.hi));
        let (qlo, qhi) = (a.min(b), a.max(b));
        if qhi.y <= top + 0.02 || qhi.y > top + DEPTH_REACH {
            continue;
        }
        if qhi[side] < lo[side] - DEPTH_SIDE || qlo[side] > hi[side] + DEPTH_SIDE {
            continue;
        }
        // the piece's point nearest the cell's middle across, at its top
        let mut at = DVec3::new(0.0, qhi.y, 0.0);
        at[side] = (0.5 * (lo[side] + hi[side])).clamp(qlo[side], qhi[side]);
        at[axis] = 0.5 * (lo[axis] + hi[axis]);
        if best.is_none_or(|b| at.y > b.y + 1e-9) {
            best = Some(at);
        }
    }
    best.unwrap_or_else(|| {
        // the own top wall: the corner diagonally opposite the low one (inboard-high along
        // the car, rear-high across it)
        let mut c = hi;
        if axis == 2 {
            c.x = if lo.x.abs() < hi.x.abs() { lo.x } else { hi.x };
        } else {
            c.z = lo.z;
        }
        c
    })
}

/// A station's lower node: the cell's low corner, outboard along the car, front across it;
/// an upright member's outboard wall, forward corner.
fn lower(c: &Cell, axis: usize) -> DVec3 {
    let out_x = if c.lo.x.abs() > c.hi.x.abs() { c.lo.x } else { c.hi.x };
    match axis {
        1 => DVec3::new(out_x, 0.5 * (c.lo.y + c.hi.y), c.hi.z),
        2 => DVec3::new(out_x, c.lo.y, 0.5 * (c.lo.z + c.hi.z)),
        _ => DVec3::new(0.5 * (c.lo.x + c.hi.x), c.lo.y, c.hi.z),
    }
}

/// Each group's member seeds (empty but for the body and frame), in priority order.
/// Of a corner and the same corner on the cell's other wall (across the car for a member along
/// it, along the car for one across it), the one nearer the part's outer surface (the
/// structure's nodes are the skin's where they can be: one tier); ties keep `p`.
fn outer_side(p: DVec3, c: &Cell, axis: usize, og: Option<&Grid>) -> DVec3 {
    let Some(og) = og else { return p };
    let k = if axis == 2 { 0 } else if axis == 0 { 2 } else { return p };
    let mut q = p;
    q[k] = if (p[k] - c.lo[k]).abs() < (p[k] - c.hi[k]).abs() { c.hi[k] } else { c.lo[k] };
    if og.dist(q, 0.3) + 1e-6 < og.dist(p, 0.3) { q } else { p }
}

/// The bays' most for group `g` of `count` nodes: N9's [`S_N9`] on a body, or [`S_HI`] when
/// the count is set by N5's floor (its nodes as light as the part allows; module docs). A frame
/// keeps [`S_HI`]: N9 and N5 are the unibody study's bands, the frame has neither (6 kg a node),
/// and N9's bays on the Silverado's frame were measured, not adopted (rulebook 12.z).
pub fn bay_most(cls: &Classification, g: usize, count: Option<usize>) -> f64 {
    let gr = &cls.groups[g];
    match count {
        Some(n) if gr.kind == Kind::Body && (n as f64) < gr.mass_kg / kg_lo(gr.kind) - 1.0 => S_N9,
        _ => S_HI,
    }
}

pub fn seeds(cls: &Classification, index: &CutIndex, outer: &[Vec<DVec3>], counts: &[Option<usize>]) -> Vec<Vec<DVec3>> {
    let mut out = vec![Vec::new(); cls.groups.len()];
    let debug = std::env::var("FE_MEMBERS_DEBUG").is_ok();
    for (g, gr) in cls.groups.iter().enumerate() {
        if !matches!(gr.kind, Kind::Body | Kind::Frame) || gr.mirror.is_some() {
            continue;
        }
        let ms = find(cls, index, g);
        let og = outer.get(g).filter(|o| !o.is_empty()).map(|o| Grid::new(o.clone(), 0.05));
        let og = og.as_ref();
        // a station's two nodes, each on the cell's wall nearer the outer surface; an upper
        // node on other steel above stays there
        let pair = |c: &Cell, axis: usize| {
            let up = if c.up.y > c.hi.y + 0.01 { c.up } else { outer_side(c.up, c, axis, og) };
            (outer_side(lower(c, axis), c, axis, og), up)
        };
        let (mut inner, mut ends) = (Vec::new(), Vec::new());
        let (mut open_inner, mut open_ends) = (Vec::new(), Vec::new());
        for m in &ms {
            let (inner, ends) = if m.open { (&mut open_inner, &mut open_ends) } else { (&mut inner, &mut ends) };
            let s_hi = bay_most(cls, g, counts.get(g).copied().flatten());
            let s_bay = bay(kg_lo(gr.kind), m.kg_per_m, s_hi);
            let (a, l) = (m.cells[0].s, m.length());
            let n = (((l / s_bay).round() as usize).max((l / s_hi).ceil() as usize)).max(1);
            if debug {
                eprintln!("member {}{} axis {} {:.0} kN {:.1} kg/m, s {:.2}-{:.2} at {:?}: {} bays of {:.2} m", m.part, if m.open { " (open)" } else { "" }, m.axis, m.force_n * 1e-3, m.kg_per_m, a, a + l, (0.5 * (m.cells[0].lo + m.cells[0].hi)).to_array().map(|x| (x * 100.0).round() / 100.0), n, l / n as f64);
            }
            // the stations, each bay split where its line leaves the member (module docs)
            let mut st: Vec<f64> = (0..=n).map(|k| a + l * k as f64 / n as f64).collect();
            let mut i = 0;
            while i + 1 < st.len() {
                match kink(m, st[i], st[i + 1]) {
                    Some(sk) => st.insert(i + 1, sk),
                    None => i += 1,
                }
            }
            if debug && st.len() > n + 1 {
                eprintln!("  member {} split where it bends: stations {:?}", m.part, st.iter().map(|x| (x * 100.0).round() / 100.0).collect::<Vec<_>>());
            }
            // a Warren truss: lower nodes at the stations, upper nodes at the bays' middles (so
            // lower and upper are at least half a bay apart however small the section) and at
            // both ends
            let last = st.len() - 1;
            for k in 0..last {
                if k > 0 {
                    inner.push(pair(&m.at(st[k]), m.axis).0);
                }
                inner.push(pair(&m.at(0.5 * (st[k] + st[k + 1])), m.axis).1);
            }
            for k in [0, last] {
                let (lo, up) = pair(&m.at(st[k]), m.axis);
                ends.push(lo);
                ends.push(up);
            }
        }
        // the closed members' inner stations and ends, then the open members' (measured, off by
        // default: rulebook 12.t)
        out[g] = inner.into_iter().chain(ends).chain(open_inner).chain(open_ends).collect();
    }
    out
}
