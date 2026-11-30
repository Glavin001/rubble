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
pub fn within<T>(m: Vec<(DVec3, T)>, most: usize) -> Vec<(DVec3, T)> {
    let mut kept: Vec<(DVec3, T)> = Vec::new();
    let mut units = 0;
    for (p, t) in m {
        let q = DVec3::new(p.x.abs(), p.y, p.z);
        if kept.iter().any(|k| k.0.distance(q) < super::nodes::MIN_SEP) {
            continue;
        }
        let u = if q.x.abs() < super::nodes::SNAP { 1 } else { 2 };
        if units + u > most {
            continue;
        }
        units += u;
        kept.push((q, t));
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

/// Each group's member seeds in placement order, each with the member it stands for (the FE
/// part's name and the member's axis: the node-use table, `reduce::node_use`).
/// With `outer_wall` (`FE_OUTER_WALL=1`, rulebook 12.ah) a station's node in its own cell
/// stands on the nearest outer sample within the cell, where the cell has one
/// ([`super::outer_wall::place`]).
pub fn seeds(cls: &Classification, index: &CutIndex, outer: &[Vec<DVec3>], counts: &[Option<usize>], outer_wall: bool) -> Vec<Vec<(DVec3, String)>> {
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
        // with `outer_wall`, a node in its own cell on the cell's outer wall, where it has one
        let tally = std::cell::RefCell::new(super::outer_wall::Tally::default());
        let wall = |p: DVec3, c: &Cell| {
            let Some(og) = og.filter(|_| outer_wall) else { return p };
            let q = super::outer_wall::place(p, c.lo, c.hi, og);
            if debug && q.is_some() {
                eprintln!("  outer wall: {:?} -> {:?} in a cell of {:?}", p.to_array().map(|x| (x * 100.0).round() / 100.0), q.unwrap().to_array().map(|x| (x * 100.0).round() / 100.0), (c.hi - c.lo).abs().to_array().map(|x| (x * 100.0).round() / 100.0));
            }
            tally.borrow_mut().add(p, q)
        };
        let pair = |c: &Cell, axis: usize| {
            let up = if c.up.y > c.hi.y + 0.01 { c.up } else { wall(outer_side(c.up, c, axis, og), c) };
            (wall(outer_side(lower(c, axis), c, axis, og), c), up)
        };
        let (mut inner, mut ends) = (Vec::new(), Vec::new());
        let (mut open_inner, mut open_ends) = (Vec::new(), Vec::new());
        for m in &ms {
            let (inner, ends) = if m.open { (&mut open_inner, &mut open_ends) } else { (&mut inner, &mut ends) };
            let tag = format!("member {} {}", cls.decisions.get(m.part).map_or("?", |d| d.name.as_str()), ["x", "y", "z"][m.axis]);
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
                    inner.push((pair(&m.at(st[k]), m.axis).0, tag.clone()));
                }
                inner.push((pair(&m.at(0.5 * (st[k] + st[k + 1])), m.axis).1, tag.clone()));
            }
            for k in [0, last] {
                let (lo, up) = pair(&m.at(st[k]), m.axis);
                ends.push((lo, tag.clone()));
                ends.push((up, tag.clone()));
            }
        }
        // the closed members' inner stations and ends, then the open members' (measured, off by
        // default: rulebook 12.t)
        out[g] = inner.into_iter().chain(ends).chain(open_inner).chain(open_ends).collect();
        if outer_wall {
            let t = tally.borrow();
            eprintln!("outer wall: group {} {} of {} station nodes on their cell's outer wall (moved {:.3} m on average)", gr.name, t.moved, t.stations, t.moved_m / t.moved.max(1) as f64);
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// The side frames as boxed trusses (rulebook §1 "Placement", "The side frame"; 12.ac)
// ---------------------------------------------------------------------------------------------

/// A side-frame member's cell lies within this of the body's outermost closed cell at its cut
/// (m): the sills, pillars and roof rails are the outermost closed sections of the cabin's side.
pub const SIDE_BAND: f64 = 0.25;
/// Cells of one cut this near each other (box gap, m) are one member's chambers (a sill's
/// inner and outer halves with its reinforcement between): the member's section is their box.
pub const SIDE_JOIN: f64 = 0.04;
/// A side-frame member gets two node rows on its own section when its section is at least this
/// deep across (m). Real sills and pillars are closed cells 8-20 cm across (the generated
/// sedan's sill box 0.12 m, its hinge pillar 0.12 x 0.089 m); a cell under 8 cm is a flange's
/// reinforcement, whose depth is not the member's.
pub const SIDE_DEEP: f64 = 0.08;
/// A side member stays open across this many cut steps with no cell.
pub const SIDE_GAP_CUTS: f64 = 3.5;
/// A pillar stays one member across this much height with no closed cell (m): a hinge
/// pillar's cell reads as strips over its hinges' reinforcement (the 2012 Camry's between
/// 0.42 and 0.72 m).
pub const PILLAR_GAP: f64 = 0.36;
/// A side-frame member is at least this long (m).
pub const SIDE_LEN: f64 = 0.30;
/// A pillar's end within this of a sill's or a roof rail's section (m) is a joint.
pub const JOINT_REACH: f64 = 0.25;
/// The side frame's seeds take at most this share of the body's count (an off-centre node and
/// its image count two), before the other members' share ([`MEMBER_SHARE`]): what gives way is
/// the surface fill.
pub const SIDE_SHARE: f64 = 0.42;

/// The side frame's members, in the order their nodes are placed (rulebook §1 "The side
/// frame": the sill and the B-pillar first, then the A-pillar, then the roof rail, then the
/// C-pillar).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
pub enum SideKind {
    Sill,
    BPillar,
    APillar,
    RoofRail,
    CPillar,
}

/// One side-frame member: its section along it and its two rows (a Warren truss on its own
/// section: lower row at the stations, upper row at the bays' middles and at both ends).
#[derive(Clone, Debug, serde::Serialize)]
pub struct SideMember {
    pub kind: SideKind,
    /// 1 upright (a pillar), 2 along the car (a sill, a roof rail).
    pub axis: usize,
    /// The section's depth across (m) and the axis it is taken along.
    pub depth: f64,
    pub depth_axis: usize,
    /// The section's box at each station, for the joints.
    #[serde(skip)]
    pub boxes: Vec<(DVec3, DVec3)>,
    /// The rows' points in order along the member: (station parameter, point, upper row).
    #[serde(skip)]
    pub points: Vec<(f64, DVec3, bool)>,
}

/// A joint between two side-frame members: their indices and the joint's point.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Joint {
    pub a: usize,
    pub b: usize,
    #[serde(skip)]
    pub at: DVec3,
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct SideFrame {
    pub members: Vec<SideMember>,
    pub joints: Vec<Joint>,
    /// Members found but under [`SIDE_DEEP`] (left to the single-row placement).
    pub shallow: Vec<(SideKind, f64)>,
}

fn gap3(a: (DVec3, DVec3), b: (DVec3, DVec3)) -> f64 {
    (a.0 - b.1).max(b.0 - a.1).max(DVec3::ZERO).length()
}

type Box3 = (DVec3, DVec3, f64);

/// The strong closed cells of a cut (3D boxes, left half and centre plane), with their force.
fn strong_cells(index: &CutIndex, mine: &[bool], half: [f64; 2], pl: &Plane) -> Vec<Box3> {
    let o = CutOptions { half, tol: super::cut::DEFAULT_TOL, connected: false, parts: Some(mine) };
    let mut v: Vec<Box3> = pieces(index, &index.cut(pl, &o))
        .into_iter()
        .filter(|p| p.cell && p.force_n >= MEMBER_CHORD_MIN)
        .map(|p| {
            let (a, b) = (pl.at(p.lo), pl.at(p.hi));
            (a.min(b), a.max(b), p.force_n)
        })
        .filter(|c| 0.5 * (c.0.x + c.1.x) >= -super::nodes::SNAP)
        .collect();
    v.sort_by(|a, b| a.0.to_array().partial_cmp(&b.0.to_array()).unwrap_or(std::cmp::Ordering::Equal));
    v
}

/// The union box of `cells[seed]` and every cell joined to it within [`SIDE_JOIN`] (its
/// chambers), and which cells it took.
fn chambers(cells: &[Box3], seed: usize) -> ((DVec3, DVec3), Vec<bool>) {
    let mut inn = vec![false; cells.len()];
    inn[seed] = true;
    let mut bx = (cells[seed].0, cells[seed].1);
    loop {
        let mut grew = false;
        for (k, c) in cells.iter().enumerate() {
            if !inn[k] && gap3(bx, (c.0, c.1)) <= SIDE_JOIN {
                inn[k] = true;
                bx = (bx.0.min(c.0), bx.1.max(c.1));
                grew = true;
            }
        }
        if !grew {
            return (bx, inn);
        }
    }
}

type Sec = (f64, DVec3, DVec3);

/// A member's rows from its sections `secs` (parameter along `axis`, box), its stations at
/// rulebook N9's spacing (bays at most [`S_N9`], at least [`S_LO`]); `Err(depth)` when it is
/// shallower than [`SIDE_DEEP`].
fn rows(kind: SideKind, axis: usize, secs: &[Sec], og: Option<&Grid>) -> Result<SideMember, f64> {
    let others: Vec<usize> = (0..3).filter(|&k| k != axis).collect();
    // the section's depth: the median section's larger dimension across
    let mut dims: Vec<(f64, f64)> = secs.iter().map(|s| ((s.2 - s.1)[others[0]], (s.2 - s.1)[others[1]])).collect();
    dims.sort_by(|a, b| a.0.max(a.1).total_cmp(&b.0.max(b.1)));
    let (d0, d1) = dims[dims.len() / 2];
    let (depth_axis, other, depth) = if d0 >= d1 { (others[0], others[1], d0) } else { (others[1], others[0], d1) };
    if depth < SIDE_DEEP {
        return Err(depth);
    }
    let (a, b) = (secs[0].0, secs[secs.len() - 1].0);
    let l = b - a;
    let n = ((l / S_N9).ceil() as usize).max(1).min(((l / S_LO).floor() as usize).max(1));
    let at = |s: f64| *secs.iter().min_by(|x, y| (x.0 - s).abs().total_cmp(&(y.0 - s).abs())).unwrap();
    // a row's point at s: on the section's low (lower row) or high (upper row) wall along its
    // depth, on the wall nearer the outer surface across it (the structure's nodes are the
    // skin's where they can be), at the station itself
    let point = |s: f64, up: bool| {
        let (_, lo, hi) = at(s);
        let mut p = 0.5 * (lo + hi);
        p[depth_axis] = if up { hi[depth_axis] } else { lo[depth_axis] };
        let (mut q0, mut q1) = (p, p);
        q0[other] = lo[other];
        q1[other] = hi[other];
        // (a tie, as when neither wall is within 0.3 m of the outer surface: the outboard one,
        // where a sill's and a pillar's flanges and outer panel are; a section's bounding box's
        // inboard upper corner is often off its steel, the sill's inner wall being lower)
        let (d0, d1) = og.map_or((0.0, 0.0), |g| (g.dist(q0, 0.3), g.dist(q1, 0.3)));
        p = if d1 + 1e-6 < d0 || ((d1 - d0).abs() <= 1e-6 && q1.x.abs() >= q0.x.abs()) { q1 } else { q0 };
        p[axis] = s;
        p
    };
    let mut points: Vec<(f64, DVec3, bool)> = Vec::new();
    let mut boxes = Vec::new();
    for k in 0..=n {
        let s = a + l * k as f64 / n as f64;
        points.push((s, point(s, false), false));
        let (_, lo, hi) = at(s);
        boxes.push((lo, hi));
        if k == 0 || k == n {
            points.push((s, point(s, true), true));
        }
        if k < n {
            let m = a + l * (k as f64 + 0.5) / n as f64;
            points.push((m, point(m, true), true));
        }
    }
    points.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.2.cmp(&y.2)));
    Ok(SideMember { kind, axis, depth, depth_axis, boxes, points })
}

/// Chains of sections: each cut's boxes continue the chain whose last box's centre is nearest
/// (within `link`); a chain stays open across [`SIDE_GAP_CUTS`] empty cuts; chains under
/// [`SIDE_LEN`] are dropped.
fn chain(cuts: Vec<(f64, Vec<(DVec3, DVec3)>)>, axis: usize, link: f64, gap: f64) -> Vec<Vec<Sec>> {
    // centres compared across the member only (a gap of cuts is no offset)
    let flat = |mut p: DVec3| {
        p[axis] = 0.0;
        p
    };
    let mut open: Vec<Vec<Sec>> = Vec::new();
    let mut done = Vec::new();
    let mid = |c: &Vec<Sec>| 0.5 * (c.last().unwrap().1 + c.last().unwrap().2);
    for (s, boxes) in cuts {
        let mut next = Vec::new();
        for (lo, hi) in boxes {
            let m = 0.5 * (lo + hi);
            let j = open.iter().enumerate().map(|(j, c)| (j, flat(mid(c) - m).length())).filter(|x| x.1 <= link).min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0))).map(|x| x.0);
            let mut c = j.map(|j| open.remove(j)).unwrap_or_default();
            c.push((s, lo, hi));
            next.push(c);
        }
        for c in open.drain(..) {
            if s - c.last().unwrap().0 < gap {
                next.push(c);
            } else {
                done.push(c);
            }
        }
        open = next;
    }
    done.extend(open);
    done.retain(|c| c.last().unwrap().0 - c[0].0 >= SIDE_LEN);
    done
}

/// The body's side frame (left half; the right is its mirror image): the sill and the roof
/// rail along the car, the pillars upright, each the outermost closed section of the cabin's
/// side at its cut with its chambers as one section ([`chambers`]); and their joints. Off by
/// default (`reduce::Options::side_frame`, `FE_SIDE_FRAME=1`; rulebook 12.ac).
pub fn side_frame(cls: &Classification, index: &CutIndex, g: usize, outer: Option<&[DVec3]>) -> SideFrame {
    let gr = &cls.groups[g];
    let mut sf = SideFrame::default();
    if gr.kind != Kind::Body || gr.mirror.is_some() {
        return sf;
    }
    let np = index.mesh.part_steel.len();
    let mut mine = vec![false; np];
    for &p in &gr.parts {
        mine[p] = true;
    }
    for &p in &gr.joined {
        mine[p] = false;
    }
    let cb = super::strength_cabin::cabin_bounds(cls, index, &mine);
    let og = outer.filter(|o| !o.is_empty()).map(|o| Grid::new(o.to_vec(), 0.05));
    let (lo, hi) = (gr.lo, gr.hi);
    let half = [0.5 * (hi - lo).max_element() + 0.1; 2];
    let c = 0.5 * (lo + hi);
    let h = hi.y - lo.y;
    let debug = std::env::var("FE_SIDE_DEBUG").is_ok();
    // along the car: the sill (the outermost low cell) and the roof rail (the outermost high one)
    let (mut sill_cuts, mut rail_cuts) = (Vec::new(), Vec::new());
    let steps = ((cb.front_z - cb.rear_z) / CUT_STEP).floor().max(0.0) as usize;
    let along: Vec<(f64, Vec<Box3>)> = (0..=steps)
        .map(|k| {
            let s = cb.rear_z + CUT_STEP * k as f64;
            let mut o3 = c;
            o3.z = s;
            (s, strong_cells(index, &mine, half, &Plane::new(o3, DVec3::Z)))
        })
        .collect();
    let in_band = |x: &Box3, low: bool| {
        let y = 0.5 * (x.0.y + x.1.y);
        if low { y < lo.y + 0.4 * h } else { y > lo.y + 0.7 * h }
    };
    // the side's outermost cells by height band: the median over the cuts of each cut's widest
    // (a cut whose sill reads as strips has only inboard cells, which are not the side frame)
    let side_x = |low: bool| {
        let mut v: Vec<f64> = along.iter().filter_map(|(_, cells)| cells.iter().filter(|x| in_band(x, low)).map(|x| x.1.x).reduce(f64::max)).collect();
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied()
    };
    let xs = [side_x(true), side_x(false)];
    for (s, cells) in &along {
        let s = *s;
        for (low, cuts) in [(true, &mut sill_cuts), (false, &mut rail_cuts)] {
            let Some(xmax) = xs[(!low) as usize] else { continue };
            let side: Vec<Box3> = cells.iter().copied().filter(|x| in_band(x, low) && 0.5 * (x.0.x + x.1.x) >= xmax - SIDE_BAND).collect();
            // the lowest (a sill) or highest (a roof rail) of them, with its chambers
            let pick = (0..side.len()).min_by(|&a, &b| if low { side[a].0.y.total_cmp(&side[b].0.y) } else { side[b].1.y.total_cmp(&side[a].1.y) }.then(a.cmp(&b)));
            if let Some(i) = pick {
                let bx = chambers(&side, i).0;
                if std::env::var("FE_SIDE_DEBUG").is_ok_and(|v| v == "2") {
                    eprintln!("  side cut z {s:.2} {}: {:.3?}-{:.3?} of {} side cells", if low { "sill" } else { "rail" }, bx.0, bx.1, side.len());
                }
                cuts.push((s, vec![bx]));
            }
        }
    }
    let longest = |v: Vec<Vec<Sec>>| v.into_iter().max_by(|a, b| (a.last().unwrap().0 - a[0].0).total_cmp(&(b.last().unwrap().0 - b[0].0)));
    let sill = longest(chain(sill_cuts, 2, LINK, SIDE_GAP_CUTS * CUT_STEP));
    let rail = longest(chain(rail_cuts, 2, LINK, SIDE_GAP_CUTS * CUT_STEP));
    // upright: the pillars between the sill's top and the roof rail's bottom
    let med = |v: &Option<Vec<Sec>>, top: bool, dflt: f64| {
        v.as_ref().map_or(dflt, |c| {
            let mut ys: Vec<f64> = c.iter().map(|x| if top { x.2.y } else { x.1.y }).collect();
            ys.sort_by(f64::total_cmp);
            ys[ys.len() / 2]
        })
    };
    let (y0, y1) = (med(&sill, true, lo.y + 0.3 * h) + 0.02, med(&rail, false, lo.y + 0.8 * h) - 0.02);
    let mut up_cuts = Vec::new();
    let steps = ((y1 - y0) / CUT_STEP).floor().max(0.0) as usize;
    for k in 0..=steps {
        let s = y0 + CUT_STEP * k as f64;
        let mut o3 = c;
        o3.y = s;
        let cells: Vec<Box3> = strong_cells(index, &mine, half, &Plane::new(o3, DVec3::Y))
            .into_iter()
            .filter(|x| 0.5 * (x.0.z + x.1.z) <= cb.front_z + 0.3 && 0.5 * (x.0.z + x.1.z) >= cb.rear_z - 0.3)
            .collect();
        let Some(xmax) = cells.iter().map(|x| x.1.x).reduce(f64::max) else { continue };
        let side: Vec<Box3> = cells.into_iter().filter(|x| 0.5 * (x.0.x + x.1.x) >= xmax - SIDE_BAND).collect();
        // each cell with its chambers, once
        let mut taken = vec![false; side.len()];
        let mut boxes = Vec::new();
        for i in 0..side.len() {
            if taken[i] {
                continue;
            }
            let (bx, inn) = chambers(&side, i);
            for (t, k) in taken.iter_mut().zip(inn) {
                *t |= k;
            }
            boxes.push(bx);
        }
        if std::env::var("FE_SIDE_DEBUG").is_ok_and(|v| v == "2") {
            eprintln!("  side cut y {s:.2}: {:?}", boxes.iter().map(|b| format!("x {:.2}-{:.2} z {:.2}-{:.2}", b.0.x, b.1.x, b.0.z, b.1.z)).collect::<Vec<_>>());
        }
        up_cuts.push((s, boxes));
    }
    let mut pillars = chain(up_cuts, 1, 0.15, PILLAR_GAP);
    let zmid = |c: &Vec<Sec>| c.iter().map(|x| 0.5 * (x.1.z + x.2.z)).sum::<f64>() / c.len() as f64;
    pillars.sort_by(|a, b| zmid(b).total_cmp(&zmid(a)));
    let mut found: Vec<(SideKind, usize, Vec<Sec>)> = Vec::new();
    if let Some(s) = sill {
        found.push((SideKind::Sill, 2, s));
    }
    // each pillar by where it stands along the cabin (t = 0 the firewall, 1 the rear bound):
    // the A-pillar in the front 0.3, the B-pillar to 0.65, the C-pillar behind; of two of one
    // kind the taller
    let span = |c: &Vec<Sec>| c.last().unwrap().0 - c[0].0;
    let mut by_kind: Vec<(SideKind, Vec<Sec>)> = Vec::new();
    for p in pillars {
        let t = (cb.front_z - zmid(&p)) / (cb.front_z - cb.rear_z).max(1e-6);
        let kind = if t < 0.3 { SideKind::APillar } else if t < 0.65 { SideKind::BPillar } else { SideKind::CPillar };
        match by_kind.iter_mut().find(|x| x.0 == kind) {
            Some(x) if span(&p) > span(&x.1) + 1e-9 => x.1 = p,
            Some(_) => {}
            None => by_kind.push((kind, p)),
        }
    }
    found.extend(by_kind.into_iter().map(|(k, p)| (k, 1, p)));
    if let Some(r) = rail {
        found.push((SideKind::RoofRail, 2, r));
    }
    found.sort_by_key(|x| x.0);
    for (kind, axis, secs) in found {
        if debug {
            eprintln!("side frame: {kind:?} axis {axis} s {:.2}-{:.2}, {} sections, first {:.2?}-{:.2?}", secs[0].0, secs.last().unwrap().0, secs.len(), secs[0].1, secs[0].2);
        }
        match rows(kind, axis, &secs, og.as_ref()) {
            Ok(m) => sf.members.push(m),
            Err(dp) => sf.shallow.push((kind, dp)),
        }
    }
    // joints: a pillar's end within JOINT_REACH of a sill's or a roof rail's section
    for (i, p) in sf.members.iter().enumerate() {
        if p.axis != 1 {
            continue;
        }
        let ends = [p.points.first().unwrap().1, p.points.last().unwrap().1];
        for (j, q) in sf.members.iter().enumerate() {
            if q.axis != 2 {
                continue;
            }
            for e in ends {
                let near = q.boxes.iter().map(|&bx| gap3((e, e), bx)).fold(f64::MAX, f64::min);
                if near <= JOINT_REACH && !sf.joints.iter().any(|x| x.a == i && x.b == j && x.at.distance(e) < 0.3) {
                    sf.joints.push(Joint { a: i, b: j, at: e });
                }
            }
        }
    }
    if debug {
        for m in &sf.members {
            eprintln!("side frame: {:?} depth {:.3} m along axis {}, {} points", m.kind, m.depth, m.depth_axis, m.points.len());
        }
        eprintln!("side frame: shallow {:?}, joints {:?}", sf.shallow, sf.joints.iter().map(|j| (sf.members[j.a].kind, sf.members[j.b].kind)).collect::<Vec<_>>());
    }
    sf
}

/// How near a member seed lies to a side-frame member's section (m) to be that member's: the
/// side frame's rows stand for that steel (its chambers' join, [`SIDE_JOIN`]).
pub const SIDE_OWN: f64 = SIDE_JOIN;

/// Whether `p` (either side: the frame is found on the left half) lies on one of the side
/// frame's member sections, within [`SIDE_OWN`].
pub fn on_side_frame(sf: &SideFrame, p: DVec3) -> bool {
    let q = DVec3::new(p.x.abs(), p.y, p.z);
    sf.members.iter().any(|m| m.boxes.iter().any(|b| (b.0 - q).max(q - b.1).max(DVec3::ZERO).length() <= SIDE_OWN))
}

/// The side frame's seeds in placement order (members in [`SideKind`] order, each member's
/// points along it).
pub fn side_seeds(sf: &SideFrame) -> Vec<(DVec3, String)> {
    sf.members.iter().flat_map(|m| m.points.iter().map(move |p| (p.1, format!("side frame {:?}", m.kind)))).collect()
}
