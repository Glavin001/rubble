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
//! **Stations.** A member of length L gets n = max(1, round(L / s), ⌈L / S_HI⌉) bays with
//! stations at both ends of each (so its front and rear extremes are stations):
//!
//! ```text
//! s = clamp(2 m_lo / λ, S_LO, S_HI)    λ = 2 (b + h) t ρ_steel (its section's steel, kg/m)
//! ```
//!
//! `m_lo` the part's N5 node-mass floor (`budget::bands`: body 2.4 kg), about two nodes a bay:
//! a light member gets fewer, heavier nodes (its nodes carry at least its own steel at N5's
//! floor; panels add to it), never more, lighter ones (Lessons §3; at 0.5 kg the box car's
//! rail chords were 0.39 MN/m at the per-node stability budget and its nose sagged 13-16 mm).
//! `S_HI` keeps a bay within the connection's reach (1 m).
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

/// The bay length for a member of `kg_per_m` in a part of node-mass floor `m_lo`.
pub fn bay(m_lo: f64, kg_per_m: f64) -> f64 {
    (2.0 * m_lo / kg_per_m.max(1e-6)).clamp(S_LO, S_HI)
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
        let o = CutOptions { half, tol: super::cut::DEFAULT_TOL, connected: false, parts: Some(&mask) };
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
            for p in ps.into_iter().filter(|p| p.cell && p.force_n >= MEMBER_CHORD_MIN) {
                let (c0, c1) = (pl.at(p.lo), pl.at(p.hi));
                let (clo, chi) = (c0.min(c1), c0.max(c1));
                if axis != 0 && 0.5 * (clo.x + chi.x) < -super::nodes::SNAP {
                    continue;
                }
                let up = upper(&pl, &steel, clo, chi, axis);
                cells.push((p, Cell { s, lo: clo, hi: chi, up }));
            }
            cells.sort_by(|x, y| y.0.force_n.total_cmp(&x.0.force_n).then(x.1.lo.x.total_cmp(&y.1.lo.x)).then(x.1.lo.y.total_cmp(&y.1.lo.y)));
            let mut next: Vec<Member> = Vec::new();
            for (p, cell) in cells {
                let mid = 0.5 * (cell.lo + cell.hi);
                let t = index.mesh.part_thickness_m[p.part] as f64;
                let dims = cell.hi - cell.lo;
                let kg = 2.0 * (dims.x + dims.y + dims.z - dims[axis]) * t * STEEL_RHO;
                // any part: a member of two welded halves (an inner and an outer rail) has its main
                // part change from cut to cut; the nearest open member within LINK
                let j = open
                    .iter()
                    .enumerate()
                    .map(|(j, m)| (j, (0.5 * (m.cells.last().unwrap().lo + m.cells.last().unwrap().hi) - mid).length()))
                    .filter(|x| x.1 <= LINK)
                    .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
                    .map(|x| x.0);
                let mut m = match j {
                    Some(j) => open.remove(j),
                    None => Member { part: p.part, axis, force_n: 0.0, kg_per_m: kg, cells: Vec::new() },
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

pub fn seeds(cls: &Classification, index: &CutIndex, outer: &[Vec<DVec3>]) -> Vec<Vec<DVec3>> {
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
        for m in &ms {
            let s_bay = bay(kg_lo(gr.kind), m.kg_per_m);
            let (a, l) = (m.cells[0].s, m.length());
            let n = (((l / s_bay).round() as usize).max((l / S_HI).ceil() as usize)).max(1);
            if debug {
                eprintln!("member {} axis {} {:.0} kN {:.1} kg/m, s {:.2}-{:.2} at {:?}: {} bays of {:.2} m", m.part, m.axis, m.force_n * 1e-3, m.kg_per_m, a, a + l, (0.5 * (m.cells[0].lo + m.cells[0].hi)).to_array().map(|x| (x * 100.0).round() / 100.0), n, l / n as f64);
            }
            // a Warren truss: lower nodes at the stations, upper nodes at the bays' middles (so
            // lower and upper are at least half a bay apart however small the section) and at
            // both ends
            let at = |f: f64| m.at(a + l * f / n as f64);
            for k in 0..n {
                if k > 0 {
                    inner.push(pair(&at(k as f64), m.axis).0);
                }
                inner.push(pair(&at(k as f64 + 0.5), m.axis).1);
            }
            for k in [0, n] {
                let (lo, up) = pair(&at(k as f64), m.axis);
                ends.push(lo);
                ends.push(up);
            }
        }
        out[g] = inner.into_iter().chain(ends).collect();
    }
    out
}
