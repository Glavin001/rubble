//! Bumpers as two parts (rulebook P1, N3): the steel **beam** (the bumper's welded
//! components, `bumper_beam_F` / `_R`, about 10 nodes, the rigidifiers) and the plastic
//! **cover** (`bumper_F` / `_R`, 19-28 nodes), each with the strength of its own section.
//!
//! **The beam (Y4, a bending member).** Each beam along its span (|cos| to the car's width at
//! least 0.5) is cut by the plane across the beam at its middle (the beam's own steel only).
//! The real section's fully plastic moment about the vertical axis (the barrier's load bends
//! the beam in the horizontal plane) is `M_p = Σ σ_y t |u - u_0| ds` over its walls, `u` along
//! the car and `u_0` the plastic neutral axis (where Σ σ_y t ds splits in half). The chords
//! crossing that plane, at `u_i`, are a truss: fully plastic at one force F each its moment is
//! `F Σ |u_i - u_m|` (`u_m` their median), so `F = M_p / Σ |u_i - u_m|`, at most the section's
//! squash load over the chords (`Σ σ_y t ds / n`). A section with no lever along the car (all
//! chords in one vertical line) is taken about the horizontal axis the same way. A crush can in
//! the beam's part (a chord along the car, 0.15 m or longer): its member's section force
//! (`strength::member_between`) over the chords along the car crossing its middle. Braces and
//! webs: 0.10 of the strongest chord at their nodes (Y3), else of the group's p50 chord.
//!
//! **The cover (Y13, a panel).** Every cover beam stands for a strip of its sheet: `F = σ_y t
//! b ρ(b)` with the cover's own gauge, yield and modulus (area-weighted over its parts), `b`
//! the strip width (the cover's area over its beams' summed length) and `ρ` Winter's effective
//! width (`thin_wall::crush::winter_effective_width`).
//!
//! **Mounts** (`hardware::spec`): the cover's clips at rulebook P3's 6-12 kN, the beam's bolts
//! at three M10 10.9 bolts' proof load (144 kN, rulebook §4 "Hardware strengths") along the
//! car per site, breaking at their ultimate (1.25 × proof).

use super::budget::Budget;
use super::classify::{Classification, Kind};
use super::coarse::{BeamKind, BeamRole};
use super::cut::{CutIndex, CutOptions, Plane, DEFAULT_TOL};
use super::draft::Draft;
use super::strength::{member_between, MemberOptions, BRACE_SHARE};
use super::summary::Summary;
use engine_vehiclegen::thin_wall::crush;
use glam::DVec3;
use serde::Serialize;

/// Rulebook N3: a bumper beam's nodes (and the band the report judges it by).
pub const BEAM_NODES: usize = 10;
pub const BEAM_BAND: [f64; 2] = [8.0, 12.0];
/// Three M10 10.9 bolts' proof load (N; rulebook §4) and ultimate over proof (1,040 / 830 MPa).
pub const BOLT_PROOF_N: f64 = 144e3;
pub const BOLT_ULTIMATE: f64 = 1.25;
/// A cover clip's beam (N, yield and break: rulebook P3's 6-12 kN).
pub const COVER_CLIP: [f64; 2] = [6e3, 12e3];
/// A chord along the car at least this long (m) in the beam's part is a crush can.
pub const CAN_MIN: f64 = 0.15;
/// The least lever (m) a truss of chords across a section has.
pub const LEVER_MIN: f64 = 0.01;

pub fn beam_name(end: &str) -> String {
    format!("bumper_beam_{end}")
}
pub fn is_beam(name: &str) -> bool {
    name.starts_with("bumper_beam_")
}
/// A bumper group that is its cover.
pub fn is_cover(kind: Kind, name: &str) -> bool {
    kind == Kind::Bumper && !is_beam(name)
}

/// The cover of a beam's end (`bumper_beam_F` -> `bumper_F`).
pub fn cover_name(beam: &str) -> Option<String> {
    beam.strip_prefix("bumper_beam_").map(|end| format!("bumper_{end}"))
}

/// The lateral strip (m) a trim node is compared in against the beam's own steel: the beam's FE
/// nodes binned this wide across the car, a node against its own bin and its two neighbours.
pub const WALL_STRIP: f64 = 0.05;

/// The beam's outer wall per lateral bin: the front-most (`front`: the largest z) or rear-most
/// z of its own FE nodes in each [`WALL_STRIP`] bin.
pub struct Wall {
    bins: std::collections::BTreeMap<i64, f64>,
    front: bool,
}

impl Wall {
    pub fn new(s: &Summary, beam_parts: &[usize], front: bool) -> Self {
        let mut bins = std::collections::BTreeMap::new();
        for i in beam_parts.iter().flat_map(|&b| s.part_nodes(b)) {
            let p = s.pos(i);
            let z = if front { p.z } else { -p.z };
            let e = bins.entry((p.x / WALL_STRIP).floor() as i64).or_insert(f64::MIN);
            *e = f64::max(*e, z);
        }
        Wall { bins, front }
    }
    /// A point's lead past the wall (m; positive: ahead of the front wall, behind the rear
    /// one); None past the beam's span.
    pub fn lead(&self, q: DVec3) -> Option<f64> {
        let b = (q.x / WALL_STRIP).floor() as i64;
        let w = (b - 1..=b + 1).filter_map(|k| self.bins.get(&k)).copied().reduce(f64::max)?;
        Some(if self.front { q.z } else { -q.z } - w)
    }
}

/// How far a trim part lies out from its bumper beam's outer wall (m, rulebook §12.ag): the
/// mass-weighted mean over the part's FE nodes inside the beam's span of their [`Wall::lead`]
/// (where its mass is; the plain mean when those nodes carry none); None when no node of the
/// part lies inside the beam's span. Positive: the part lies ahead of the beam's front wall (the
/// foam absorber, a grille surround, a lower valance, a licence-plate bracket between beam and
/// cover), the car's face there, which the cover is. The median was measured and not taken: the
/// 2012 Camry's foam's null contact shell, which wraps the foam, read +0.7 mm (its mean +10).
pub fn lead_past_beam(s: &Summary, wall: &Wall, p: usize) -> Option<f64> {
    let (mut wl, mut w, mut l, mut n) = (0.0, 0.0, 0.0, 0usize);
    for i in s.part_nodes(p) {
        if let Some(x) = wall.lead(s.pos(i)) {
            let m = s.mass(i);
            (wl, w, l, n) = (wl + m * x, w + m, l + x, n + 1);
        }
    }
    if n == 0 {
        return None;
    }
    Some(if w > 0.0 { wl / w } else { l / n as f64 })
}

/// A beam's section has depth in a lateral bin when its own steel there spans at least this
/// along the car (m): rulebook N6's 2 cm, a node's reach off its surface.
pub const FRONT_DEPTH: f64 = 0.02;
/// The deepest a bumper beam's own section is (m; the 2012 Camry's and the 2020 Rogue's are
/// 5-9 cm). A beam group whose median depth is past it also holds the radiator support (the
/// 2010 Yaris's and the 2007 Silverado's, 26-29 cm): front-wall seeds there took the support's
/// nodes onto the beam's front, gave their paint nothing (Yaris 33 -> 36 mm, Silverado 40 -> 42)
/// and left the Yaris's support node `b8l` to be thrown 70 mm by the contact position step in
/// S11 (370-419 J created in a step in four runs of four, 0-15 J without; rulebook 12.al).
/// `FE_BEAM_FRONT=deep` seeds them all the same (a measurement).
pub const BEAM_DEPTH_MOST: f64 = 0.15;
/// The bumper beam's nodes on its outer wall (rulebook §12.ag, N3): the beam is the first
/// structure to meet a barrier, so where its section has depth ([`FRONT_DEPTH`]) its nodes stand
/// on its front wall (the rear wall of a rear beam), not on its centreline or rear wall. Seeds
/// for the beam's group, after its bolt sites (`taken`, which stay at their FE joins, rulebook
/// N6) and inside its count (N3's 10: `nodes::fps_in` takes seeds while the count lasts): the
/// beam's front-most own FE node in each lateral bin ([`WALL_STRIP`]) where the section has
/// depth, in farthest-point order from the sites (the span's end first, then the centre, then
/// each next the wall point farthest from those chosen, never within `nodes::MIN_SEP` of one), so
/// the count the sites leave lands on the front wall, spread across it as the placement's own
/// sample spreads. Mirrored by the placement (x >= 0 given). Front beams only by default: the
/// rear beam on its rear wall (`FE_BEAM_FRONT=all`, measured 2026-11-30, rulebook §12.ag) cost
/// the 2007 Silverado's skin 5 triangles (C9 250 -> 245, band 247-433) and no frontal test reads
/// it; `FE_BEAM_FRONT=0` gives none (a measurement).
pub fn front_seeds(s: &Summary, cls: &Classification, g: usize, taken: &[DVec3]) -> Vec<DVec3> {
    let gr = &cls.groups[g];
    let front = gr.name.ends_with('F');
    let which = std::env::var("FE_BEAM_FRONT").unwrap_or_default();
    if !is_beam(&gr.name) || which == "0" || (which != "all" && !front) {
        return Vec::new();
    }
    let out_z = |p: DVec3| if front { p.z } else { -p.z };
    // per lateral bin on the half x >= 0 (|x| folded): the outermost node and the inmost z
    let mut bins: std::collections::BTreeMap<i64, (DVec3, f64)> = Default::default();
    for i in gr.parts.iter().flat_map(|&p| s.part_nodes(p)) {
        let p = s.pos(i);
        let q = DVec3::new(p.x.abs(), p.y, p.z);
        let e = bins.entry((q.x / WALL_STRIP).floor() as i64).or_insert((q, out_z(q)));
        if out_z(q) > out_z(e.0) {
            e.0 = q;
        }
        e.1 = e.1.min(out_z(q));
    }
    // a group deeper than a beam (its bins' median depth past BEAM_DEPTH_MOST) holds more than
    // the beam (a radiator support): its count is not moved onto the front wall
    let mut depths: Vec<f64> = bins.values().map(|(q, inner)| out_z(*q) - inner).collect();
    depths.sort_by(f64::total_cmp);
    if std::env::var("FE_BEAM_FRONT_DEBUG").is_ok() {
        eprintln!("front wall {}: {} bins, depth median {:.3} m, max {:.3} m", gr.name, depths.len(), depths.get(depths.len() / 2).copied().unwrap_or(0.0), depths.last().copied().unwrap_or(0.0));
    }
    if which != "deep" && depths.get(depths.len() / 2).is_some_and(|&m| m > BEAM_DEPTH_MOST) {
        return Vec::new();
    }
    let rows: Vec<DVec3> = bins.values().filter(|(q, inner)| out_z(*q) - inner >= FRONT_DEPTH).map(|(q, _)| *q).collect();
    let (Some(&end), Some(&mid)) = (rows.last(), rows.first()) else { return Vec::new() };
    // the front wall: the beam's own FE nodes within FRONT_DEPTH of the front-most in their bin
    // (where the section has depth), one per 2 cm cell (the placement's candidate voxel)
    let mut cells: std::collections::BTreeMap<[i64; 3], DVec3> = Default::default();
    for i in gr.parts.iter().flat_map(|&p| s.part_nodes(p)) {
        let p = s.pos(i);
        let q = DVec3::new(p.x.abs(), p.y, p.z);
        let Some(&(top, inner)) = bins.get(&((q.x / WALL_STRIP).floor() as i64)) else { continue };
        if out_z(top) - inner >= FRONT_DEPTH && out_z(top) - out_z(q) <= FRONT_DEPTH {
            cells.entry([(q.x / 0.02).floor() as i64, (q.y / 0.02).floor() as i64, (q.z / 0.02).floor() as i64]).or_insert(q);
        }
    }
    let wall: Vec<DVec3> = cells.into_values().collect();
    // distance on the folded half: to a point or its mirror image
    let d = |a: DVec3, b: DVec3| a.distance(b).min(a.distance(DVec3::new(-b.x, b.y, b.z)));
    let mut have: Vec<DVec3> = taken.to_vec();
    let mut out: Vec<DVec3> = Vec::new();
    let free = |q: DVec3, have: &[DVec3]| have.iter().all(|&h| d(q, h) >= super::nodes::MIN_SEP);
    for q in [end, mid] {
        if free(q, &have) {
            have.push(q);
            out.push(q);
        }
    }
    loop {
        let next = wall.iter().copied().filter(|&q| free(q, &have)).max_by(|&a, &b| {
            let da = have.iter().map(|&h| d(a, h)).fold(f64::MAX, f64::min);
            let db = have.iter().map(|&h| d(b, h)).fold(f64::MAX, f64::min);
            da.total_cmp(&db)
        });
        let Some(q) = next else { break };
        have.push(q);
        out.push(q);
    }
    out
}

/// How far (m) behind its end's face a plastic part in a bumper's place may end and still be
/// a cover (a grille insert, a valance). Past it the part is not the car's face: the 2001
/// Taurus's composite `tie bar module` (the radiator support, 6.3 kg, its front 0.21 m behind
/// the fascia's) rode the front cover's group, 37 light skin nodes holding a structure, which
/// the wall crash threw (rulebook 12.am); its `trunk trim` 0.18 m inside the rear cover likewise.
pub const COVER_FACE: f64 = 0.10;

/// Keeps in `slots` (slot name, part, reason) only the bumper covers that reach their end's
/// face: the outermost z of every candidate of the slot, less [`COVER_FACE`]. `z`: a part's
/// least and greatest z. A part dropped here is classified by the rules that follow, as any
/// plastic part behind the skin is. OFF by default (`FE_COVER_FACE=1`): the Rogue then creates
/// up to 711 J in a step in S11 and its paint goes 102 mm into the wall (rulebook 12.am).
pub fn face_only(slots: &mut Vec<(String, usize, String)>, z: impl Fn(usize) -> (f64, f64)) {
    if !std::env::var("FE_COVER_FACE").is_ok_and(|v| v == "1") {
        return;
    }
    for slot in ["bumper_F", "bumper_R"] {
        let out = |p: usize| if slot.ends_with('F') { z(p).1 } else { -z(p).0 };
        let Some(face) = slots.iter().filter(|x| x.0 == slot).map(|x| out(x.1)).reduce(f64::max) else { continue };
        slots.retain(|x| x.0 != slot || face - out(x.1) <= COVER_FACE);
    }
}

/// The classification's least cover: a cover lighter than [`COVER_LEAST`] nodes of this (kg)
/// stays its beam's (`classify_parts`; not the count's floor, which is [`COVER_NODE_KG`]).
pub const COVER_KG_LO: f64 = 0.5;
pub const COVER_LEAST: f64 = 6.0;
/// A cover's node mass floor (kg): N5's least for a bumper (its band 0.3-0.9), so a light cover
/// gets the count its N3 band and its face need (owner's decision 2026-11-29, by the rulebook's
/// own band; it was 0.5, which left the Yaris's covers 9 and 6 nodes, 6 of each its bolts', and
/// no triangle on either). A cover lighter than N3's 19 at it keeps the floor and its count
/// yields, recorded. `mass::MIN_NODE_KG` (0.2) still floors every single node.
pub const COVER_NODE_KG: f64 = 0.3;

fn cover_most(mass_kg: f64) -> f64 {
    (mass_kg / COVER_NODE_KG).floor().max(COVER_LEAST)
}

/// The count and node-mass bands a group is judged by: the beam's N3 row; a cover too light
/// for N3's 19 at N5's least node mass, its count by mass; else `budget::bands`.
pub fn bands(kind: Kind, name: &str, mass_kg: f64) -> Option<([f64; 2], [f64; 2])> {
    let b = super::budget::bands(kind)?;
    Some(if is_beam(name) {
        (BEAM_BAND, b.1)
    } else if kind == Kind::Bumper && cover_most(mass_kg) < b.0[0] {
        ([cover_most(mass_kg), b.0[1]], b.1)
    } else if matches!(kind, Kind::Door | Kind::Hood | Kind::Trunk) && (mass_kg / b.1[0]).floor().max(super::budget::least(kind)) < b.0[0] {
        // a closure too light for N3's count at N5's least node mass: N5 holds and the count
        // yields, as `budget::part` decides it (the 2010 Yaris's 7.5 kg hood: 13 nodes of
        // 0.55 kg against the census bonnets' 11-37 kg on 14-30)
        ([(mass_kg / b.1[0]).floor().max(super::budget::least(kind)), b.0[1]], b.1)
    } else {
        b
    })
}

/// The beam's count (N3: 10) in place of the bumper band's; N5 yields when it is heavier.
pub fn budget(cls: &Classification, budget: &mut Budget) {
    for (g, gr) in cls.groups.iter().enumerate() {
        if is_cover(gr.kind, &gr.name) {
            let most = cover_most(gr.mass_kg) as usize;
            if let Some(pb) = budget.parts.get_mut(g).and_then(|p| p.as_mut()) {
                if pb.count > most {
                    pb.yields.push(format!("N3: the cover's {:.1} kg at N5's least {COVER_NODE_KG} kg a node is {most} nodes, under {}: N5 holds", gr.mass_kg, pb.count));
                    pb.count = most;
                }
            }
            continue;
        }
        if !is_beam(&gr.name) {
            continue;
        }
        if let Some(pb) = budget.parts.get_mut(g).and_then(|p| p.as_mut()) {
            pb.band = BEAM_BAND;
            pb.count = BEAM_NODES;
            pb.yields.retain(|y| !y.starts_with("N3") && !y.starts_with("N5"));
            if gr.mass_kg / BEAM_NODES as f64 > 0.9 {
                pb.yields.push(format!("N5: {:.1} kg on N3's {BEAM_NODES} bumper beam nodes is {:.2} kg a node, over N5's 0.9: the count holds (a heavier node costs no stability)", gr.mass_kg, gr.mass_kg / BEAM_NODES as f64));
            }
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct BumperReport {
    pub group: String,
    pub part: String,
    pub beams: usize,
    /// The beam: M_p p50 (N·m), chord, can and brace yields p50 (N); fallbacks to the p50.
    pub mp_nm_p50: f64,
    pub chord_n_p50: f64,
    pub can_n_p50: f64,
    pub brace_n_p50: f64,
    /// The cover: gauge (m), yield (Pa), modulus (Pa), strip width and effective share, force.
    pub t_m: f64,
    pub yield_pa: f64,
    pub e_pa: f64,
    pub strip_m: f64,
    pub rho: f64,
    pub strip_n: f64,
    pub fallback: usize,
}

fn p50(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// The group's own beams the strength sets (plain beams with both nodes in it).
fn own(d: &Draft, g: usize) -> Vec<usize> {
    (0..d.beams.len())
        .filter(|&j| {
            let b = &d.beams[j];
            b.group == g && b.kind == BeamKind::Normal && d.nodes[b.a].group == g && d.nodes[b.b].group == g && matches!(b.role, BeamRole::Structure | BeamRole::Panel | BeamRole::Brace)
        })
        .collect()
}

/// M_p (N·m) and squash (N) of the section's walls about the axis across `axis` (0: u, 1: v).
fn plastic_moment(index: &CutIndex, pl: &Plane, mask: &[bool], axis: usize) -> (f64, f64) {
    let sec = index.cut(pl, &CutOptions { half: [0.4, 0.4], tol: DEFAULT_TOL, connected: false, parts: Some(mask) });
    let m = &index.mesh;
    let mut f: Vec<(f64, f64)> = Vec::new();
    for w in &sec.walls {
        let p = w.part as usize;
        let ty = m.part_thickness_m[p] as f64 * m.part_yield_pa[p] as f64;
        for (a, b) in w.segs() {
            let l = super::cut::dist(a, b);
            if l > 0.0 {
                f.push((0.5 * (a[axis] + b[axis]), ty * l));
            }
        }
    }
    let total: f64 = f.iter().map(|x| x.1).sum();
    if total <= 0.0 {
        return (0.0, 0.0);
    }
    f.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut acc, mut u0) = (0.0, f[0].0);
    for &(u, w) in &f {
        acc += w;
        if acc >= 0.5 * total {
            u0 = u;
            break;
        }
    }
    (f.iter().map(|(u, w)| w * (u - u0).abs()).sum(), total)
}

fn crossing(d: &Draft, j: usize, pl: &Plane) -> Option<DVec3> {
    let (p, q) = (d.p(d.beams[j].a), d.p(d.beams[j].b));
    let (dp, dq) = ((p - pl.o()).dot(pl.n()), (q - pl.o()).dot(pl.n()));
    if dp * dq > 0.0 || dp == dq {
        return None;
    }
    Some(p + (q - p) * (dp / (dp - dq)))
}

fn beam_strength(d: &mut Draft, cls: &Classification, index: &CutIndex, g: usize, rep: &mut BumperReport) {
    let mut mask = vec![false; index.mesh.part_steel.len()];
    for &p in &cls.groups[g].parts {
        mask[p] = true;
    }
    let js = own(d, g);
    let dir = |d: &Draft, j: usize| (d.p(d.beams[j].b) - d.p(d.beams[j].a)).normalize();
    let span: Vec<usize> = js.iter().copied().filter(|&j| dir(d, j).x.abs() >= 0.5).collect();
    let along: Vec<usize> = js.iter().copied().filter(|&j| dir(d, j).z.abs() >= 0.5 && d.len(d.beams[j].a, d.beams[j].b) >= CAN_MIN).collect();
    let mut set: Vec<(usize, f64)> = Vec::new();
    let (mut mps, mut chords, mut cans) = (Vec::new(), Vec::new(), Vec::new());
    for &j in &span {
        let mid = 0.5 * (d.p(d.beams[j].a) + d.p(d.beams[j].b));
        let pl = Plane::new(mid, DVec3::X);
        let xs: Vec<[f64; 2]> = span
            .iter()
            .filter_map(|&k| crossing(d, k, &pl))
            .map(|x| {
                let r = x - pl.o();
                [r.dot(DVec3::from_array(pl.u)), r.dot(DVec3::from_array(pl.v))]
            })
            .collect();
        let n = xs.len().max(1) as f64;
        let lever = |axis: usize| {
            let mut v: Vec<f64> = xs.iter().map(|x| x[axis]).collect();
            let m = p50(v.clone());
            v.iter_mut().for_each(|x| *x = (*x - m).abs());
            v.iter().sum::<f64>()
        };
        let axis = if lever(0) >= LEVER_MIN { 0 } else { 1 };
        let (mp, squash) = plastic_moment(index, &pl, &mask, axis);
        let lv = lever(axis);
        if mp > 0.0 && lv >= LEVER_MIN {
            let f = (mp / lv).min(squash / n);
            mps.push(mp);
            chords.push(f);
            set.push((j, f));
        }
    }
    for &j in &along {
        let (a, b) = (d.p(d.beams[j].a), d.p(d.beams[j].b));
        let m = member_between(index, a, b, &MemberOptions { parts: Some(&mask), ..Default::default() });
        let pl = Plane::new(0.5 * (a + b), DVec3::Z);
        let c0 = crossing(d, j, &pl).unwrap_or(0.5 * (a + b));
        let n = along.iter().filter_map(|&k| crossing(d, k, &pl)).filter(|x| (x - c0).truncate().length() <= 0.15).count().max(1);
        if m.force_n > 0.0 {
            let f = m.force_n / n as f64;
            cans.push(f);
            set.push((j, f));
        }
    }
    for &(j, f) in &set {
        d.beams[j].yield_n = Some(f);
    }
    let chord_p50 = p50(set.iter().map(|x| x.1).collect());
    let mut braces = Vec::new();
    for &j in &js {
        if set.iter().any(|x| x.0 == j) {
            continue;
        }
        let (a, b) = (d.beams[j].a, d.beams[j].b);
        let at = set.iter().filter(|x| [d.beams[x.0].a, d.beams[x.0].b].iter().any(|n| *n == a || *n == b)).map(|x| x.1).fold(0.0, f64::max);
        if at <= 0.0 {
            rep.fallback += 1;
            if chord_p50 <= 0.0 {
                continue;
            }
        }
        let f = BRACE_SHARE * if at > 0.0 { at } else { chord_p50 };
        d.beams[j].yield_n = Some(f);
        braces.push(f);
    }
    rep.part = "beam".into();
    rep.beams = js.len();
    rep.mp_nm_p50 = p50(mps);
    rep.chord_n_p50 = p50(chords);
    rep.can_n_p50 = p50(cans);
    rep.brace_n_p50 = p50(braces);
}

fn cover_strength(d: &mut Draft, s: &Summary, cls: &Classification, g: usize, rep: &mut BumperReport) {
    let (mut a, mut ta, mut ya, mut ea) = (0.0, 0.0, 0.0, 0.0);
    for &p in &cls.groups[g].parts {
        let fp = &s.model.parts[p];
        let m = fp.mat();
        let (Some(t), Some(area)) = (fp.thickness_m, fp.area_m2) else { continue };
        let Some(y) = m.yield_pa.or(m.flow_pa) else { continue };
        let e = m.e_pa.unwrap_or(0.0);
        if fp.kind != "shell" || t <= 0.0 || area <= 0.0 || e <= 0.0 {
            continue;
        }
        a += area;
        ta += area * t;
        ya += area * y;
        ea += area * e;
    }
    let js = own(d, g);
    let lsum: f64 = js.iter().map(|&j| d.len(d.beams[j].a, d.beams[j].b)).sum();
    rep.part = "cover".into();
    rep.beams = js.len();
    if a <= 0.0 || lsum <= 0.0 {
        rep.fallback = js.len();
        return;
    }
    let (t, y, e) = (ta / a, ya / a, ea / a);
    let b = a / lsum;
    let rho = crush::winter_effective_width(b, t, e, y);
    let f = y * t * b * rho;
    for &j in &js {
        d.beams[j].yield_n = Some(f);
    }
    (rep.t_m, rep.yield_pa, rep.e_pa, rep.strip_m, rep.rho, rep.strip_n) = (t, y, e, b, rho, f);
}

/// Every bumper group's beam yields from its own section or sheet (module docs).
pub fn assign(d: &mut Draft, s: &Summary, cls: &Classification, index: &CutIndex) -> Vec<BumperReport> {
    let mut out = Vec::new();
    for g in 0..cls.groups.len() {
        if cls.groups[g].kind != Kind::Bumper {
            continue;
        }
        let mut rep = BumperReport { group: cls.groups[g].name.clone(), ..Default::default() };
        if is_beam(&cls.groups[g].name) {
            beam_strength(d, cls, index, g, &mut rep);
        } else {
            cover_strength(d, s, cls, g, &mut rep);
        }
        out.push(rep);
    }
    out
}
