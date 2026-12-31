//! The car's outer surface per part, from the FE triangles: what can be seen from outside
//! the whole car, from the side or from above (outer air: [`super::skin_voxels`]).
//!
//! A point of a skinned group's FE triangles (or of glass that group carries; points half a
//! cell apart over each triangle) is on the outer surface when a cell next to its own (6
//! neighbours) is outer air and its normal's side toward it is too (the cell at 0.7 or 1.4
//! cells along the normal, either way); that side is its outward normal. The points are
//! pooled per group into [`VOXEL`] samples: the mean position, the area-weighted outward
//! normal, the area.

use super::classify::{Classification, Host, Kind};
use super::skin_voxels::{grid, under_grid, OUTER, VOXEL};
use super::summary::Summary;
use glam::DVec3;
use std::collections::BTreeMap;

/// One pooled piece of a group's outer surface.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub p: DVec3,
    /// Outward, unit.
    pub n: DVec3,
    /// m².
    pub area: f64,
    /// [`OWN`] (the group's own steel), [`TRIM`] or [`GLASS`] (stand-ins for its skin).
    pub kind: u8,
}

/// A surface facing the ground more than this (its outward normal's -y; 17° below the horizontal) is left
/// out: the skin is open underneath (the floor pan, a sill's or a bumper's underside).
pub const FACING_DOWN: f64 = 0.3;

pub const OWN: u8 = 0;
pub const TRIM: u8 = 1;
pub const GLASS: u8 = 2;
/// A pit's floor ([`pits`]): the part's own steel, a place for nodes, not judged by C1.
pub const PIT: u8 = 3;

/// Whether a group gets a surface skin.
pub fn skinned(k: Kind) -> bool {
    k.sheet()
}

/// Each FE part's skinned group: a skinned group's own shells; glass and the other trim
/// shells (door glass, lamps, covers, a bolted fender) by the group that carries their mass,
/// else (glass and unjoined trim) the group whose box is nearest the part's centroid: they
/// stand in as that group's skin. Second: the stand-ins alone.
fn owners(s: &Summary, cls: &Classification, parts: &[usize]) -> (BTreeMap<usize, usize>, BTreeMap<usize, usize>) {
    let mut owner: BTreeMap<usize, usize> = BTreeMap::new();
    let mut glass: BTreeMap<usize, usize> = BTreeMap::new();
    for (g, gr) in cls.groups.iter().enumerate() {
        if skinned(gr.kind) {
            for &p in &gr.parts {
                if s.model.parts[p].kind == "shell" && s.model.parts[p].excluded.is_none() {
                    owner.insert(p, g);
                }
            }
        }
    }
    for &p in parts {
        let fp = &s.model.parts[p];
        if fp.kind != "shell" || owner.contains_key(&p) {
            continue;
        }
        let g = match cls.host[p] {
            Host::Group(g) if skinned(cls.groups[g].kind) => Some(g),
            Host::Nearest => nearest_group(cls, fp.centroid()),
            _ if fp.is_glass() => nearest_group(cls, fp.centroid()),
            _ => None,
        };
        if let Some(g) = g {
            owner.insert(p, g);
            glass.insert(p, g);
        }
    }
    (owner, glass)
}

/// The car's outer surface per group (index = group; empty for groups not skinned):
/// `.0` seen from the side or above (the placement, the budget and C1 read it), `.1` the
/// glass parts each group took (part index to group), `.2` the underside (seen from below
/// only, or facing down: the floor pan, the sills' lower and inner faces, the tunnel, a
/// frame's rails), which only the skin's patches read: it takes no node (rulebook C11);
/// `.3` the body's bottom ([`bottom_samples`]: its own steel from straight below with the
/// other parts taken away), which the skin's node choice and patches read.
pub struct Outer(pub Vec<Vec<Sample>>, pub BTreeMap<usize, usize>, pub Vec<Vec<Sample>>, pub Vec<Vec<Sample>>);

/// What `skin_nodes::add` reads: the surface seen from the side or above, and the underside
/// when the caller has it ([`Outer`]; the side alone, a `Vec<Vec<Sample>>`, has none).
pub trait Faces {
    fn side(&self) -> &[Vec<Sample>];
    fn under(&self) -> Option<&[Vec<Sample>]>;
    /// The body's bottom ([`bottom_samples`]), when the caller has it.
    fn bottom(&self) -> Option<&[Vec<Sample>]> {
        None
    }
}

impl Faces for Vec<Vec<Sample>> {
    fn side(&self) -> &[Vec<Sample>] {
        self
    }
    fn under(&self) -> Option<&[Vec<Sample>]> {
        None
    }
}

impl Faces for Outer {
    fn side(&self) -> &[Vec<Sample>] {
        &self.0
    }
    fn under(&self) -> Option<&[Vec<Sample>]> {
        Some(&self.2)
    }
    fn bottom(&self) -> Option<&[Vec<Sample>]> {
        Some(&self.3)
    }
}

fn omit_stand_ins(
    owner: &mut BTreeMap<usize, usize>,
    trim: &mut BTreeMap<usize, usize>,
    independent: impl Fn(usize) -> bool,
) {
    trim.retain(|&p, _| {
        if independent(p) {
            owner.remove(&p);
            return false;
        }
        true
    });
}

#[test]
fn detached_trim_supplies_no_frame_samples_but_keeps_its_own() {
    let mut owner = BTreeMap::from([(1, 0), (2, 0), (3, 0), (4, 1)]);
    // 1 is frame, 2 glass, 3 a lamp still hosted by the frame,
    // 4 a lamp now assigned to its own group.
    let mut trim = BTreeMap::from([(2, 0), (3, 0)]);
    omit_stand_ins(&mut owner, &mut trim, |p| p == 3 || p == 4);
    assert_eq!(owner, BTreeMap::from([(1, 0), (2, 0), (4, 1)]));
    assert_eq!(trim, BTreeMap::from([(2, 0)]));
}

/// The outer surface's samples ([`Outer`]).
pub fn outer_samples(s: &Summary, cls: &Classification) -> Outer {
    carrier_samples(s, cls, &[])
}

/// A trim shell with independent hardware is still an occluder, but it
/// cannot supply a surface node for the permanent frame. Keep the original
/// frame steel and the other trim samples in the first placement pass.
/// panels::build then samples the entire assembly with its final owners.
pub(super) fn carrier_samples(s: &Summary, cls: &Classification, independent: &[String]) -> Outer {
    let parts: Vec<usize> = (0..s.model.parts.len()).filter(|&p| s.model.parts[p].excluded.is_none()).collect();
    let v = grid(s, &parts);
    let under = if std::env::var("FE_SKIN_UNDER").is_ok_and(|x| x == "0") { None } else { Some(under_grid(&v)) };
    let (mut owner, mut glass) = owners(s, cls, &parts);
    omit_stand_ins(&mut owner, &mut glass, |p| independent.contains(&s.model.parts[p].name));
    type Pool = BTreeMap<([i64; 3], u8), (DVec3, DVec3, f64, u32)>;
    let mut pools: Vec<Pool> = vec![BTreeMap::new(); cls.groups.len()];
    let mut under_pools: Vec<Pool> = vec![BTreeMap::new(); cls.groups.len()];
    const SIX: [[i64; 3]; 6] = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
    for (&p, &g) in &owner {
        let kind = if !glass.contains_key(&p) {
            OWN
        } else if s.model.parts[p].is_glass() {
            GLASS
        } else {
            TRIM
        };
        for t in s.part_tris(p) {
            let [a, b, c] = s.tris[t].map(|i| s.pos(i as usize));
            let cr = (b - a).cross(c - a);
            let area = 0.5 * cr.length();
            if area <= 0.0 {
                continue;
            }
            let u = cr.normalize();
            // points over the triangle at most half a cell apart, each its share of the area
            let l = (a - b).length().max((b - c).length()).max((c - a).length());
            let m = ((l / (0.5 * VOXEL)).ceil() as usize).max(1);
            let share = area / ((m + 1) * (m + 2) / 2) as f64;
            for i in 0..=m {
                for j in 0..=(m - i) {
                    let pos = a + (b - a) * (i as f64 / m as f64) + (c - a) * (j as f64 / m as f64);
                    let cl = v.cell(pos);
                    // the outward normal where a cell beside the point is `w`'s outer air
                    let seen = |w: &super::skin_voxels::Vox| -> Option<DVec3> {
                        if !SIX.iter().any(|o| w.has([cl[0] + o[0], cl[1] + o[1], cl[2] + o[2]], OUTER)) {
                            return None;
                        }
                        let side = |sg: f64| [0.7, 1.4].iter().filter(|&&k| w.has(w.cell(pos + sg * k * VOXEL * u), OUTER)).count();
                        let (up, dn) = (side(1.0), side(-1.0));
                        (up > 0 || dn > 0).then_some(if up >= dn { u } else { -u })
                    };
                    let (on, pool) = match seen(&v) {
                        Some(on) if on.y >= -FACING_DOWN => (on, &mut pools[g]),
                        // glass is not seen from below; the rest of what faces down or is seen
                        // only from below is the underside
                        _ if kind == GLASS => continue,
                        _ => match under.as_ref().and_then(seen) {
                            Some(on) => (on, &mut under_pools[g]),
                            None => continue,
                        },
                    };
                    let e = pool.entry((cl, kind)).or_insert((DVec3::ZERO, DVec3::ZERO, 0.0, 0));
                    e.0 += pos;
                    e.1 += on * share;
                    e.2 += share;
                    e.3 += 1;
                }
            }
        }
    }
    let done = |pools: Vec<Pool>| -> Vec<Vec<Sample>> {
        pools
            .into_iter()
            .map(|m| {
                m.into_iter()
                    .filter(|x| x.1 .1.length() > 0.0)
                    .map(|((_, kind), (sum, nn, area, k))| Sample { p: sum / k as f64, n: nn.normalize(), area, kind })
                    .collect()
            })
            .collect()
    };
    let bottom: Vec<Vec<Sample>> = (0..cls.groups.len())
        .map(|g| if cls.groups[g].kind == Kind::Body && !std::env::var("FE_SKIN_BOTTOM").is_ok_and(|x| x == "0") { bottom_samples(s, cls, &owner, &glass, g) } else { Vec::new() })
        .collect();
    let mut side = done(pools);
    let pit = pits(&mut side);
    if std::env::var("FE_SKIN_DEBUG").is_ok() {
        eprintln!("pit floors (not judged by C1): {pit:.3} m2");
    }
    Outer(side, glass, done(under_pools), bottom)
}

/// A pit's floor faces up: its samples' mean outward normal's y at least this (an exposed
/// part of its own, a step bumper facing back, a mirror cap, is no floor).
pub const PIT_UP: f64 = 0.7;
/// A free glass edge takes a node only within this of the part's own steel (`fe`: its FE
/// points, hidden ones too; rulebook N6's 5 cm): the flange the glass sits in.
pub const GLASS_STEEL: f64 = 0.05;
/// A glass edge with no outer steel of its part within this (m) is a free edge.
pub const GLASS_FREE: f64 = 0.10;

/// The free glass edge rule (rulebook 12.aq; `FE_GLASS_EDGE=0` off): see `surface_nodes_inner`.
pub fn free_glass_edge() -> bool {
    !std::env::var("FE_GLASS_EDGE").is_ok_and(|v| v == "0")
}

/// A pit's floor has no other outer surface within this of it (m).
pub const PIT_APART: f64 = 0.15;
/// A pit's floor is under this area (m2): a square [`super::skin_mesh::FILL_MAX`] round.
pub const PIT_M2: f64 = 0.39;

/// The pit rule (rulebook 12.aq; `FE_PIT=0` off). The envelope's ball (1.0 m across) enters an
/// opening wider than itself (a pickup's bed, 1.6 m) and touches the middle of its floor only:
/// an island of outer surface that touches no other outer surface of the car. Under
/// [`PIT_M2`] it cannot carry skin, by the lint's own hole rule (a piece under 2.5 m round is a
/// hole, `skin_mesh::drop_islands`), and nothing wider than the ball reaches it without
/// meeting the rim first. Such an island is a pit's floor: its samples are marked [`PIT`].
/// They stay places for nodes and patches as before; coverage (C1) does not judge them, and
/// their area is reported. Returns the area marked (m2).
pub fn pits(side: &mut [Vec<Sample>]) -> f64 {
    if std::env::var("FE_PIT").is_ok_and(|v| v == "0") {
        return 0.0;
    }
    let all: Vec<(usize, usize)> = side.iter().enumerate().flat_map(|(g, v)| (0..v.len()).map(move |k| (g, k))).collect();
    let grid = super::summary::Grid::new(all.iter().map(|&(g, k)| side[g][k].p).collect(), 0.05);
    let mut comp = vec![usize::MAX; all.len()];
    let (mut area, mut up, mut n) = (Vec::new(), Vec::new(), 0usize);
    for s in 0..all.len() {
        if comp[s] != usize::MAX {
            continue;
        }
        comp[s] = n;
        let (mut stack, mut a, mut ny) = (vec![s], 0.0, 0.0);
        while let Some(i) = stack.pop() {
            let x = &side[all[i].0][all[i].1];
            a += x.area;
            ny += x.area * x.n.y;
            grid.within(grid.pts[i], super::skin_mesh::TOUCH, |j, _| {
                if comp[j as usize] == usize::MAX {
                    comp[j as usize] = n;
                    stack.push(j as usize);
                }
            });
        }
        area.push(a);
        up.push(ny / a.max(1e-12));
        n += 1;
    }
    // (the largest piece is the car; a pit's floor is a piece of its own)
    let most = area.iter().copied().fold(0.0, f64::max);
    let mut pit: Vec<bool> = area.iter().zip(&up).map(|(&a, &u)| a < PIT_M2 && a < most && u >= PIT_UP).collect();
    // and it stands apart: no other outer surface within [`PIT_APART`] of it (a cowl panel, a
    // step pad or a lamp a seam away from its neighbours is the car's surface)
    for i in 0..all.len() {
        if pit[comp[i]] {
            let mut near = false;
            grid.within(grid.pts[i], PIT_APART, |j, _| near |= comp[j as usize] != comp[i]);
            if near {
                pit[comp[i]] = false;
            }
        }
    }
    let mut marked = 0.0;
    for (i, &(g, k)) in all.iter().enumerate() {
        if pit[comp[i]] {
            marked += side[g][k].area;
            side[g][k].kind = PIT;
        }
    }
    marked
}

/// The column the body's bottom is pooled on (m): the samples' own cell, so two neighbouring columns touch ([`super::skin_mesh::TOUCH`]).
pub const BOTTOM_CELL: f64 = VOXEL;
/// The bottom reaches this far above its own floor (its columns' 10th percentile height, m):
/// the floor pan, the sills, the rails and the cross members under it, the engine bay's
/// rails; not the strut towers, the cowl or the roof seen through an opening.
pub const BOTTOM_RISE: f64 = 0.30;
/// A wheel's well, left open: within its tyre's radius and half width and this (m).
pub const WELL_MARGIN: f64 = 0.10;

/// The body's bottom (rulebook C11, §12 "the underside on the member nodes"): its own steel
/// seen from straight below with every other part taken away (the subframes, the tank, the
/// exhaust and the engine hide the rails and the floor from the voxel underside, `.2`, but a
/// floor or rail is the body's bottom whatever hangs under it, as the census skins close the
/// shell's floor on its own nodes). Per [`BOTTOM_CELL`] column the lowest point of the
/// group's own shells (not glass or trim), its outward normal the triangle's turned down (a
/// wall's turned away from the centre plane); columns over [`BOTTOM_RISE`] above the floor and
/// over a wheel's well ([`WELL_MARGIN`]) left out. Read by the skin's node choice and patches
/// only: it moves no node (`skin_snap` reads `.2`) and is not part of C1.
fn bottom_samples(s: &Summary, cls: &Classification, owner: &BTreeMap<usize, usize>, glass: &BTreeMap<usize, usize>, g: usize) -> Vec<Sample> {
    let mut col: BTreeMap<(i64, i64), (DVec3, DVec3)> = BTreeMap::new();
    for (&p, &h) in owner {
        if h != g || glass.contains_key(&p) {
            continue;
        }
        for t in s.part_tris(p) {
            let [a, b, c] = s.tris[t].map(|i| s.pos(i as usize));
            let cr = (b - a).cross(c - a);
            if cr.length() <= 0.0 {
                continue;
            }
            let mut u = cr.normalize();
            if u.y > 0.0 || (u.y.abs() < 1e-6 && u.x * (a.x + b.x + c.x) < 0.0) {
                u = -u;
            }
            let l = (a - b).length().max((b - c).length()).max((c - a).length());
            let m = ((l / (0.5 * BOTTOM_CELL)).ceil() as usize).max(1);
            for i in 0..=m {
                for j in 0..=(m - i) {
                    let q = a + (b - a) * (i as f64 / m as f64) + (c - a) * (j as f64 / m as f64);
                    let k = ((q.x / BOTTOM_CELL).floor() as i64, (q.z / BOTTOM_CELL).floor() as i64);
                    let e = col.entry(k).or_insert((q, u));
                    if q.y < e.0.y {
                        *e = (q, u);
                    }
                }
            }
        }
    }
    if col.is_empty() {
        return Vec::new();
    }
    let mut ys: Vec<f64> = col.values().map(|v| v.0.y).collect();
    ys.sort_by(|a, b| a.total_cmp(b));
    let cap = ys[ys.len() / 10] + BOTTOM_RISE;
    let in_well = |p: DVec3| cls.wheels.iter().any(|w| (p.z - w.centre.z).abs() < w.radius + WELL_MARGIN && (p.x - w.centre.x).abs() < 0.5 * w.width + WELL_MARGIN);
    col.values()
        .filter(|(p, _)| p.y <= cap && !in_well(*p))
        .map(|&(p, n)| Sample { p, n, area: BOTTOM_CELL * BOTTOM_CELL, kind: OWN })
        .collect()
}

fn nearest_group(cls: &Classification, p: DVec3) -> Option<usize> {
    // the skinned group whose box is nearest (inside: 0), ties to the lower index
    let mut best: Option<(f64, usize)> = None;
    for (g, gr) in cls.groups.iter().enumerate() {
        if !skinned(gr.kind) {
            continue;
        }
        let d = (gr.lo - p).max(p - gr.hi).max(DVec3::ZERO).length();
        if best.is_none_or(|(b, _)| d < b) {
            best = Some((d, g));
        }
    }
    best.map(|x| x.1)
}

/// The farthest a point of a sheet group's own outer surface may lie from its nearest skin
/// node before [`surface_nodes`] asks for one there (m).
pub const SURFACE_GAP: f64 = 0.2;
/// A node covers a point of the surface only where the surface faces its way there: their
/// outward normals within 60°. A node on a wheelhouse's lip does not carry the bed floor
/// beside it, nor one on the floor the sill's face (the Silverado's bed floor got no node
/// past ±0.25 m, a 2.2 m round island the hole rule drops).
pub const COVER_COS: f64 = 0.5;
/// A glass sample this near the part's own steel or trim is on its border, a place for a
/// node (m).
pub const GLASS_BORDER: f64 = 0.04;
/// The same on a bumper (m): its visible face is often a strip 15-25 cm tall, which needs
/// nodes on both its edges to carry triangles.
pub const SURFACE_GAP_BUMPER: f64 = 0.13;
/// The most nodes a group may have with surface nodes added: its mass over the lower end
/// of the rulebook's node mass band (N5: body 2.4 kg, door 1.2, hood 0.55, lid 0.6, bumper
/// 0.3; a frame as the body), less a tenth for its rigidifiers' share and the mass
/// top-ups. Stiffness at 2 kHz is bought with node mass (rulebook §3): no lighter nodes.
/// A bumper's cap is its mass at 0.3 kg a node with no tenth off (a cover has no rigidifiers):
/// with the tenth off it was under the cover's own count (`bumper::COVER_NODE_KG`), so the
/// skin's need on a placed structure read 0 once the structure neared it and the structure
/// took the whole count (the Taurus's rear cover: 19 nodes, 8 on its hidden brackets, 0
/// triangles).
pub fn node_cap(kind: Kind, mass_kg: f64) -> usize {
    if kind == Kind::Bumper {
        return (mass_kg / super::bumper::COVER_NODE_KG).floor().max(super::bumper::COVER_LEAST) as usize;
    }
    let low = match kind {
        Kind::Body | Kind::Frame => 2.4,
        Kind::Door => 1.2,
        Kind::Hood => 0.55,
        Kind::Trunk => 0.6,
        Kind::Bumper => 0.3,
        _ => return 0,
    };
    (0.9 * mass_kg / low).floor() as usize
}


/// Where group `g` needs surface nodes ([`super::skin_nodes::add`] adds them): where its
/// outer surface (its steel and the trim it carries, a bolted fender, a cover; not glass)
/// lies farther than
/// [`SURFACE_GAP`] ([`SURFACE_GAP_BUMPER`]) from every node of the group on it (within 3 cm), a node there, farthest
/// first, at least `min_sep` from every node of the group (its beams' least length), not
/// under `ground`, and up to the group's [`node_cap`]. `have`: the group's nodes; `mirror`:
/// a symmetric group, sampled on the left (x > -`snap`; within `snap` of the centre plane
/// put on it) and mirrored as the placement does. Deterministic: ties to the lower sample.
#[allow(clippy::too_many_arguments)]
pub fn surface_nodes(samples: &[Sample], have: &[DVec3], cls: &Classification, g: usize, mirror: bool, min_sep: f64, ground: f64, snap: f64) -> Vec<DVec3> {
    surface_nodes_within(samples, have, cls, g, mirror, min_sep, ground, snap, usize::MAX, None, None)
}

/// The reach a sample's outline test looks round it (m).
pub const OUTLINE_REACH: f64 = 0.06;

/// Which candidates lie on the part's outline: the part's samples within [`OUTLINE_REACH`]
/// lean to one side of it (their mean offset in its plane over 0.3 of the reach; a half disc's
/// is 0.42, a full one's 0).
pub fn outline(samples: &[Sample], cand: &[(DVec3, DVec3)]) -> Vec<bool> {
    let all = super::summary::Grid::new(samples.iter().map(|s| s.p).collect(), 0.05);
    cand.iter()
        .map(|&(p, n)| {
            let (mut sum, mut k) = (DVec3::ZERO, 0usize);
            all.within(p, OUTLINE_REACH, |j, _| {
                sum += samples[j as usize].p - p;
                k += 1;
            });
            let off = sum / k.max(1) as f64;
            (off - n * off.dot(n)).length() > 0.3 * OUTLINE_REACH
        })
        .collect()
}

/// [`surface_nodes`] within `room` more nodes (the part's budget, `budget::Budget::room`): a
/// place that needs more than is left (a pair on a symmetric part with one left) is passed
/// over for the next, so a centre-plane place can take the last one. `others`: the other
/// parts' outer surface, whose edge against this part's glass is its glass's border too (a
/// backlight's lower edge meets the trunk lid, its own deck flange under the glass hidden).
#[allow(clippy::too_many_arguments)]
pub fn surface_nodes_within(samples: &[Sample], have: &[DVec3], cls: &Classification, g: usize, mirror: bool, min_sep: f64, ground: f64, snap: f64, room: usize, others: Option<&super::summary::Grid>, fe: Option<&super::summary::Grid>) -> Vec<DVec3> {
    // the part's count exactly (rulebook N3): a symmetric part whose room ends one unit short
    // with no centre-plane place left took a centre-plane place earlier that a pair could have
    // taken; that place is passed over and the room filled again (the 2012 Camry's front cover
    // ended 18 against its 19)
    let mut forbid: Vec<DVec3> = Vec::new();
    loop {
        let out = surface_nodes_inner(samples, have, cls, g, mirror, min_sep, ground, snap, room, others, fe, &forbid);
        let units: usize = out.iter().map(|q| if mirror && q.x != 0.0 { 2 } else { 1 }).sum();
        let short = mirror && room != usize::MAX && room >= units && room - units == 1;
        let last_c = out.iter().rev().find(|q| q.x == 0.0).copied();
        match (short, last_c) {
            (true, Some(c)) if forbid.len() < 4 => forbid.push(c),
            _ => return out,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn surface_nodes_inner(samples: &[Sample], have: &[DVec3], cls: &Classification, g: usize, mirror: bool, min_sep: f64, ground: f64, snap: f64, room: usize, others: Option<&super::summary::Grid>, fe: Option<&super::summary::Grid>, forbid: &[DVec3]) -> Vec<DVec3> {
    let (kind, mass_kg) = (cls.groups[g].kind, cls.groups[g].mass_kg);
    let units = |q: &DVec3| if mirror && q.x != 0.0 { 2 } else { 1 };
    let mut count = have.len();
    // within a budget's room (`budget::Budget::room`) the budget decides, whatever share of
    // the part it gives the skin (its count is already inside N5's node mass); with none,
    // the part's mass at N5's lower node mass ([`node_cap`])
    let cap = if room == usize::MAX { node_cap(kind, mass_kg) } else { have.len().saturating_add(room) };
    let all = super::summary::Grid::new(samples.iter().map(|s| s.p).collect(), 0.05);
    // glass is no place for a node but along its border, where the steel it sits in is (a
    // rear window's lower edge on the deck: with no node there no triangle spans the Taurus's
    // backlight, 0.5 m from the skin)
    let steel = super::summary::Grid::new(samples.iter().filter(|s| s.kind != GLASS).map(|s| s.p).collect(), 0.05);
    // and a glass's free edge: where the glass ends with no outer steel of its part within
    // [`GLASS_FREE`] but its hidden steel within [`GLASS_STEEL`] (a backlight's edge over a
    // parcel shelf or a deck hidden by the lid: the Taurus's C1 0.176 -> 0.142 m). Where the
    // visible glass ends far from any steel (a pickup's rear window cut off by the bed, 13 cm
    // above the cab's back wall) a node would stand on glass alone (N6): none is placed
    let free: Vec<bool> = if free_glass_edge() && fe.is_some() {
        let pairs: Vec<(DVec3, DVec3)> = samples.iter().map(|s| (s.p, s.n)).collect();
        outline(samples, &pairs)
    } else {
        Vec::new()
    };
    let edge = |k: usize, s: &Sample| s.kind == GLASS && free.get(k).copied().unwrap_or(false) && steel.dist(s.p, GLASS_FREE) >= GLASS_FREE && fe.is_some_and(|f| f.dist(s.p, 0.1) <= GLASS_STEEL);
    let border = |s: &Sample| s.kind != GLASS || steel.dist(s.p, 0.1) < GLASS_BORDER || others.is_some_and(|o| o.dist(s.p, 0.1) < GLASS_BORDER);
    let banned = |p: DVec3| mirror && p.x.abs() < snap && forbid.iter().any(|f| f.distance(DVec3::new(0.0, p.y, p.z)) < min_sep);
    let keep: Vec<&Sample> = samples.iter().enumerate().filter(|(k, s)| border(s) || edge(*k, s)).map(|x| x.1).filter(|s| s.p.y >= ground && (!mirror || s.p.x > -snap) && !banned(s.p)).collect();
    let cand: Vec<(DVec3, DVec3)> = keep.iter().map(|s| (s.p, s.n)).collect();
    // the ends pass places nodes on the part's own steel or cover only: a trim the part carries
    // (a plate, a grille insert ahead of the bumper on the Taurus's body) has no structure of
    // the part behind it, and a node there held by beams 0.3-0.6 m long led its paint 91 mm
    // into the wall in S11 (34 mm without)
    // and on the panels that make the car's ends (bumpers, hood, boot lid or tailgate): a
    // body's or a frame's front lies behind them, and ends nodes on the Silverado's frame led
    // its front's paint 86 mm into the wall (56 mm without)
    let end_part = matches!(kind, Kind::Bumper | Kind::Hood | Kind::Trunk);
    let own: Vec<bool> = keep.iter().map(|s| end_part && s.kind == OWN).collect();
    let flip = |v: DVec3| DVec3::new(-v.x, v.y, v.z);
    let both = |q: DVec3, n: DVec3| if mirror { vec![(q, n), (flip(q), flip(n))] } else { vec![(q, n)] };
    let mut near = vec![f64::MAX; cand.len()];
    let mut skin = vec![f64::MAX; cand.len()];
    // a node on the surface (`on`: its outward normal there) covers the samples facing its way
    let add = |q: DVec3, on: Option<DVec3>, near: &mut Vec<f64>, skin: &mut Vec<f64>| {
        for (m, mn) in both(q, on.unwrap_or(DVec3::ZERO)) {
            for (i, (c, cn)) in cand.iter().enumerate() {
                let e = c.distance(m);
                near[i] = near[i].min(e);
                if on.is_some() && cn.dot(mn) >= COVER_COS {
                    skin[i] = skin[i].min(e);
                }
            }
        }
    };
    for &h in have {
        add(h, all.nearest(h, 0.03).map(|(k, _)| samples[k as usize].n), &mut near, &mut skin);
    }
    let mut out = Vec::new();
    // the car's ends first: the paint that leads its part's nodes (`skin_ends`)
    let centre = |p: DVec3| if mirror && p.x.abs() < snap { DVec3::new(0.0, p.y, p.z) } else { p };
    let used = std::cell::Cell::new(count);
    let ok = |p: DVec3, nodes: &[DVec3]| {
        let q = centre(p);
        let fits = used.get() + units(&q) <= cap;
        let ok = fits && q.y >= ground && (q.x == 0.0 || !mirror || 2.0 * q.x.abs() >= min_sep) && nodes.iter().all(|h| h.distance(q) >= min_sep);
        if ok {
            used.set(used.get() + units(&q));
        }
        ok
    };
    let places = |p: DVec3| both(centre(p), DVec3::ZERO).into_iter().map(|x| x.0).collect::<Vec<_>>();
    let off = std::env::var("FE_SKIN_ENDS").is_ok_and(|v| v == "0");
    // the front end only (`FE_SKIN_ENDS=both` adds the rear): behind the rear axle the farthest
    // gaps come first, as elsewhere. On the 2012 Camry the rear end's two nodes took the rear
    // bumper's room from a low one that braced its side (`bpr3l`, B3 3 -> 5), and C1 went from
    // 0.081 to 0.091 m; the front is where S11's wall meets the paint
    let zr = if std::env::var("FE_SKIN_ENDS").is_ok_and(|v| v == "both") { cls.zr } else { f64::NEG_INFINITY };
    for i in if off { Vec::new() } else { super::skin_ends::place(&cand, &own, have, cls.zf, zr, &ok, &places, usize::MAX) } {
        let (p, pn) = cand[i];
        let q = centre(p);
        count += units(&q);
        out.push(q);
        add(q, Some(pn), &mut near, &mut skin);
    }
    let mut passed = vec![false; cand.len()];
    // the gap each sample may have: a bumper's outline (the edges of its face's strip) needs
    // nodes on it to carry triangles, its inside less so
    let line = outline(samples, &cand);
    let cover = super::bumper::is_cover(kind, &cls.groups[g].name);
    let gap: Vec<f64> = (0..cand.len()).map(|i| if kind != Kind::Bumper { SURFACE_GAP } else if line[i] { SURFACE_GAP_BUMPER } else { SURFACE_GAP }).collect();
    loop {
        // with one node left only a centre-plane place fits
        let one = count + 1 == cap;
        let best = (0..cand.len()).filter(|&i| near[i] >= min_sep && !passed[i] && (!one || units(&centre(cand[i].0)) == 1)).max_by(|&a, &b| (skin[a] / gap[a]).total_cmp(&(skin[b] / gap[b])).then(b.cmp(&a)));
        let Some(i) = best else { break };
        // a cover is its skin: it fills its room (its count is its N3 band's least, by mass)
        if skin[i] < gap[i] && !(cover && room != usize::MAX) {
            break;
        }
        let (p, pn) = cand[i];
        let q = if mirror && p.x.abs() < snap { DVec3::new(0.0, p.y, p.z) } else { p };
        if count + units(&q) > cap {
            if count >= cap {
                if std::env::var("FE_SKIN_DEBUG").is_ok() {
                    eprintln!("surface nodes {}: cap {cap} reached ({} added), gap left {:.2} m at {:.2}", cls.groups[g].name, out.len(), skin[i], p);
                }
                break;
            }
            passed[i] = true;
            continue;
        }
        count += units(&q);
        out.push(q);
        add(q, Some(pn), &mut near, &mut skin);
    }
    out
}
