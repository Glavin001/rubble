//! The reduction: a neutral summary (about a million shells) to a coarse car (about 550
//! nodes) for the emitter. Steps, each its own module: [`super::classify`] (every part into
//! a class), [`super::hardware::sites`] (where closures, bumpers and lumps are held),
//! [`super::nodes`] (placement), rigidifiers, hubs ([`super::wheels`]), [`super::mass`],
//! [`super::connect`] (beams), [`super::hardware::build`], [`super::wheels::build`],
//! [`super::skin`] (the collision skin on the FE outer surface); then reference nodes, gauges and the report ([`super::report`]).
//! Deterministic: the same summary and options give the same bytes.
use super::classify::{self, Classification, Hints, Kind};
use super::coarse::{CoarseCar, CoarseGauge, Refs};
use super::draft::{DGroup, Draft};
use super::hardware::{self, Site, SiteKind};
use super::nodes::{self, Cands};
use super::summary::{self, Grid, Summary};
use super::cut::CutIndex;
use super::strength_wire::{self, StrengthOptions};
use super::budget::Budget;
use super::{connect, draft, mass, report, skin, skin_nodes, skin_surface, wheels};
use engine_vehiclegen::crash::Zone;
use glam::DVec3;

mod hood;
mod rail_bend;

/// What to make.
#[derive(Clone, Debug)]
pub struct Options {
    /// The whole car's node target.
    pub nodes: usize,
    /// Optional finished hood for corner placement before fitting the assembly.
    pub hood_corner: Option<std::sync::Arc<crate::glb::Mesh>>,
    pub hints: Hints,
    /// The car's name (else `fe_` and the summary's name).
    pub name: Option<String>,
    /// Yields from the real sections ([`super::strength_wire`]).
    pub strength: StrengthOptions,
    /// The side frame as trusses on its own sections (rulebook §1 "The side frame", 12.ac):
    /// built, measured, off by default; `FE_SIDE_FRAME=1` turns it on.
    pub side_frame: bool,
    /// A bumper bolt's body node is a member's node within its reach ([`share_bolts`], §12.af):
    /// `FE_BOLT_SHARE=1` on, `=0` off.
    pub bolt_share: bool,
    /// The body's skin from its structure first ([`super::budget::Budget::skin_most`], §12.af):
    /// the separate surface nodes only after every member's seed; `FE_SHELL_SKIN=1` on, `=0` off.
    pub shell_skin: bool,
    /// The body's skin fitted to C1 and C9 ([`super::skin_fit`], 12.ai; `FE_SKIN_FIT=0` off), and a count by hand.
    pub skin_fit: bool,
    pub body_skin_extra: usize,
    /// Skin nodes past its count for a part by name ([`super::skin_fit`]; `FE_SKIN_EXTRA=bed:8,hood:2` by hand).
    pub part_skin_extra: Vec<(String, usize)>,
}

/// An `FE_*` switch: "1" on, "0" off, else the default.
fn switch(name: &str, default: bool) -> bool {
    std::env::var(name).map_or(default, |v| if v == "1" { true } else if v == "0" { false } else { default })
}

impl Default for Options {
    fn default() -> Self {
        Options { nodes: 550, hood_corner: None, hints: Hints::default(), name: None, strength: StrengthOptions::default(), side_frame: switch("FE_SIDE_FRAME", false), bolt_share: switch("FE_BOLT_SHARE", false), shell_skin: switch("FE_SHELL_SKIN", false), skin_fit: switch("FE_SKIN_FIT", false), body_skin_extra: std::env::var("FE_BODY_SKIN_EXTRA").ok().and_then(|x| x.parse().ok()).unwrap_or(0), part_skin_extra: std::env::var("FE_SKIN_EXTRA").map_or(Vec::new(), |v| v.split(',').filter_map(|x| x.split_once(':').and_then(|(a, b)| Some((a.to_string(), b.parse().ok()?)))).collect()) }
    }
}

pub struct Reduced {
    pub car: CoarseCar,
    pub report: report::Report,
    /// Section coordinates before aligning the hood web. Fracture paths
    /// follow the sheet that supplied the tie forces.
    pub(super) hood_material: Vec<(String, [f64; 3])>,
}

/// The car's name from a free one: lowercase letters, digits and `_`, a letter first.
pub fn car_name(s: &str) -> String {
    let mut n: String = s.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect();
    while n.contains("__") {
        n = n.replace("__", "_");
    }
    let n = n.trim_matches('_').replace("gen2", "gen_2");
    if n.starts_with(|c: char| c.is_ascii_alphabetic()) {
        n
    } else {
        format!("fe_{n}")
    }
}

fn zone_of(k: Kind, name: &str) -> Zone {
    match k {
        Kind::Body | Kind::Frame => Zone::Cabin,
        Kind::Door => Zone::Door,
        Kind::Hood | Kind::Panel => Zone::FrontUpper,
        Kind::Trunk => Zone::Rear,
        Kind::Bumper | Kind::Subframe => {
            if name.ends_with('F') {
                Zone::FrontLower
            } else {
                Zone::Rear
            }
        }
        Kind::Lump => Zone::Other,
        Kind::Hub(_) => Zone::Wheel,
    }
}

/// A rigidifier's depth behind its skin (m, rulebook B15) and its lean: depth over the in-plane
/// reach to its half's farthest node (tan 30 degrees: at 25 the Camry hood's hinge corner `hd0l`, beamed to 8 hood nodes in its plane, spread 0.019, under B3's 0.02).
pub const RIGID_DEPTH: [f64; 2] = [0.22, 0.40];
pub const RIGID_LEAN: f64 = 0.58;

/// Each closure's and bumper's rigidifiers (rulebook B15): 0.22-0.40 m behind its skin, toward
/// the car, at the centroids of its nodes' two halves (front and rear for a door, left and
/// right for the rest); a mirrored door's are its twin's mirrored. Where the car leaves one no room
/// there, the hints' `depth_shift` moves it along the panel.
fn rigidifiers(s: &Summary, cls: &Classification, d: &mut Draft) -> Result<(), String> {
    let web = switch("FE_BUMPER_WEB", false);
    if switch("FE_STEEL_FACE", false) { super::bumper::steel::fit(s, cls, d, web)?; }
    if web && !cls.groups.iter().any(|gr| gr.kind == Kind::Bumper && gr.name == "bumper_beam_F") {
        return Err("FE_BUMPER_WEB requires a separate front bumper reinforcement".into());
    }
    for (g, gr) in cls.groups.iter().enumerate() {
        if !matches!(gr.kind, Kind::Door | Kind::Hood | Kind::Trunk | Kind::Bumper) || super::bumper::is_cover(gr.kind, &gr.name) {
            continue;
        }
        if web && gr.name == "bumper_beam_F" {
            super::bumper::web::place(s, cls, g, d)?;
            continue;
        }
        let pre = d.groups[g].prefix.clone();
        if let Some(src) = gr.mirror {
            let theirs: Vec<usize> = d.of(src).into_iter().filter(|i| d.rigid.contains(i)).collect();
            for (k, r) in theirs.into_iter().enumerate() {
                let p = d.p(r);
                let i = d.node(g, format!("{pre}rg{}", k + 1), DVec3::new(-p.x, p.y, p.z), false);
                d.rigid.insert(i);
            }
            continue;
        }
        let ns = d.of(g);
        let pts: Vec<DVec3> = ns.iter().map(|&i| d.p(i)).collect();
        let c = pts.iter().copied().sum::<DVec3>() / pts.len().max(1) as f64;
        let ext = gr.hi - gr.lo;
        let inward = match gr.kind {
            Kind::Door => DVec3::new(-c.x.signum(), 0.0, 0.0),
            Kind::Trunk if ext.y > ext.z => DVec3::new(0.0, 0.0, if c.z > 0.5 * (cls.zf + cls.zr) { -1.0 } else { 1.0 }),
            Kind::Bumper => DVec3::new(0.0, 0.0, if c.z > 0.5 * (cls.zf + cls.zr) { -1.0 } else { 1.0 }),
            _ => DVec3::NEG_Y,
        };
        let halves: Vec<Vec<DVec3>> = if gr.kind == Kind::Door {
            let (a, b): (Vec<DVec3>, Vec<DVec3>) = pts.iter().copied().partition(|p| p.z >= c.z);
            vec![a, b]
        } else {
            vec![pts.iter().copied().filter(|p| p.x >= 0.0).collect()]
        };
        let mut k = 0;
        for h in halves {
            if h.is_empty() {
                continue;
            }
            // deep enough that its beams to the half's farthest node lean 30 degrees out of the
            // panel (each node then holds out of its plane: rulebook B3), within B15's 0.2-0.4 m
            let hc0 = h.iter().copied().sum::<DVec3>() / h.len() as f64;
            let r_max = h.iter().map(|p| { let v = *p - hc0; (v - inward * v.dot(inward)).length() }).fold(0.0, f64::max);
            let depth = (RIGID_LEAN * r_max).clamp(RIGID_DEPTH[0], RIGID_DEPTH[1]);
            let shift = cls.depth_shift.get(&gr.name).map_or(DVec3::ZERO, |s| DVec3::from_array(*s));
            let hc = hc0 + depth * inward + shift;
            k += 1;
            if gr.kind == Kind::Bumper {
                // a bumper beam is one long horizontal box: its nodes and rigidifiers at its own
                // height lie in one plane (rulebook B3: the Camry's front beam, spread 0.014). Its
                // rigidifiers stand above and below its centreline, leaning 30 degrees from its
                // middle, so every node is held out of that plane (a cover has none: `nodes::depth_seeds`)
                for (j, s) in [(1, 1.0), (2, -1.0)] {
                    let q = hc + DVec3::Y * (s * RIGID_LEAN * depth);
                    let i = d.node(g, format!("{pre}rg{j}l"), q, false);
                    d.rigid.insert(i);
                    let i = d.node(g, format!("{pre}rg{j}r"), DVec3::new(-q.x, q.y, q.z), false);
                    d.rigid.insert(i);
                }
                continue;
            }
            if gr.kind == Kind::Door || hc.x.abs() < 0.05 {
                let i = d.node(g, format!("{pre}rg{k}"), hc, false);
                d.rigid.insert(i);
            } else {
                let i = d.node(g, format!("{pre}rg{k}l"), hc, false);
                d.rigid.insert(i);
                let j = d.node(g, format!("{pre}rg{k}r"), DVec3::new(-hc.x, hc.y, hc.z), false);
                d.rigid.insert(j);
            }
        }
    }
    Ok(())
}

/// Glass and the closures' surfaces: what a body beam must not pass through.
fn foreign(s: &Summary, cls: &Classification, cands: &[Option<Cands>], body: bool) -> Grid {
    let mut pts: Vec<DVec3> = Vec::new();
    if body {
        for (g, c) in cands.iter().enumerate() {
            if let (Some(c), Kind::Door | Kind::Hood | Kind::Trunk) = (c, cls.groups[g].kind) {
                pts.extend(c.grid.pts.iter().copied());
            }
        }
    }
    let glass: Vec<usize> = (0..s.model.parts.len()).filter(|&p| s.model.parts[p].is_glass() && s.model.parts[p].excluded.is_none()).collect();
    pts.extend(nodes::candidates(s, &glass, 0.03).grid.pts);
    Grid::new(pts, 0.05)
}

fn nearest_of(d: &Draft, set: &[usize], p: DVec3, not: &[usize]) -> Option<usize> {
    set.iter().copied().filter(|i| !not.contains(i)).min_by(|&a, &b| d.p(a).distance(p).total_cmp(&d.p(b).distance(p)).then(a.cmp(&b)))
}

fn refs_and_gauges(cls: &Classification, d: &Draft, sites: &[Site]) -> Result<(Refs, Vec<CoarseGauge>), String> {
    let body: Vec<usize> = d.of(0).into_iter().filter(|i| !d.rigid.contains(i)).collect();
    let lo = body.iter().map(|&i| d.p(i).y).fold(f64::MAX, f64::min);
    let mid = 0.5 * (cls.zf + cls.zr);
    // The reference nodes are the car's own frame (the page's and the drivetrain's forward,
    // left and up): the origin on the centre plane where a body node is there, and each of
    // the other three the node whose direction from it is nearest the axis (the least
    // off-axis distance per metre along it, at least 0.4 m away), not the nearest point:
    // the nearest node to a point 0.6 m behind can lie 27 degrees off straight behind.
    let centre: Vec<usize> = body.iter().copied().filter(|&i| d.p(i).x.abs() < 1e-3).collect();
    let target = DVec3::new(0.0, lo + 0.2, mid);
    // Off-axis distance per metre along the axis from `o` (at least 0.4 m along it).
    let score = |o: usize, i: usize, axis: DVec3| {
        let v = d.p(i) - d.p(o);
        let a = v.dot(axis);
        if a < 0.4 { f64::MAX } else { (v - axis * a).length() / a }
    };
    let along = |o: usize, axis: DVec3, not: &[usize]| -> usize {
        body.iter().copied().filter(|i| !not.contains(i)).min_by(|&x, &y| score(o, x, axis).total_cmp(&score(o, y, axis)).then(x.cmp(&y))).unwrap()
    };
    let (zb, xl, yu) = (DVec3::new(0.0, 0.0, -1.0), DVec3::new(1.0, 0.0, 0.0), DVec3::new(0.0, 1.0, 0.0));
    let frame = |o: usize| {
        // Straight behind first by the sideways offset alone (the heading), then the height.
        let back = body
            .iter()
            .copied()
            .filter(|&i| i != o)
            .min_by(|&x, &y| {
                let s = |i: usize| {
                    let v = d.p(i) - d.p(o);
                    if -v.z < 0.4 { f64::MAX } else { (4.0 * v.x.abs() + v.y.abs()) / -v.z }
                };
                s(x).total_cmp(&s(y)).then(x.cmp(&y))
            })
            .unwrap();
        let left = along(o, xl, &[o, back]);
        let up = along(o, yu, &[o, back, left]);
        // The car's heading is origin minus back: its yaw error (sideways offset per metre)
        // shows as a car that drives crabwise, so it counts three times more than the rest.
        let v = d.p(back) - d.p(o);
        let yaw = v.x.abs() / v.z.abs().max(1e-9);
        (back, left, up, score(o, back, zb).max(score(o, left, xl)).max(score(o, up, yu)) + 3.0 * yaw)
    };
    // The origin: the centre-plane body node (any body node if none) whose three axes are
    // straightest; among those within 2 % of the best, the one nearest the cabin floor's middle.
    // (A centre-plane origin only when one has axes within 5 degrees: tan 5 = 0.087.)
    let straightest = |set: &[usize]| set.iter().map(|&o| frame(o).3).fold(f64::MAX, f64::min);
    let cands: &[usize] = if !centre.is_empty() && straightest(&centre) <= 0.087 { &centre } else { &body };
    let best = straightest(cands);
    let r = cands
        .iter()
        .copied()
        .filter(|&o| frame(o).3 <= best + 0.02)
        .min_by(|&x, &y| d.p(x).distance(target).total_cmp(&d.p(y).distance(target)).then(x.cmp(&y)))
        .ok_or("no body nodes")?;
    let pr = d.p(r);
    let (back, left, up, _) = frame(r);
    let nm = |i: usize| d.nodes[i].name.clone();
    let refs = Refs { origin: nm(r), back: nm(back), left: nm(left), up: nm(up) };
    let mut g: Vec<CoarseGauge> = Vec::new();
    let mut push = |name: &str, a: Option<usize>, b: Option<usize>| {
        if let (Some(a), Some(b)) = (a, b) {
            if a != b {
                g.push(CoarseGauge { name: name.into(), a: nm(a), b: nm(b) });
            }
        }
    };
    let hub = |w: &str| d.wheels.iter().find(|x| x.name == w).and_then(|x| d.nodes.iter().position(|n| n.name == x.hub[0]));
    push("wheelbase_left", hub("FL"), hub("RL"));
    push("wheelbase_right", hub("FR"), hub("RR"));
    let (w, h) = (cls.width, cls.height);
    push("cabin_width", nearest_of(d, &body, DVec3::new(0.45 * w, 0.7 * h, mid), &[]), nearest_of(d, &body, DVec3::new(-0.45 * w, 0.7 * h, mid), &[]));
    push("roof_height", nearest_of(d, &body, DVec3::new(0.0, 0.2 * h, mid), &[]), nearest_of(d, &body, DVec3::new(0.0, h, mid), &[]));
    for (door, gname) in [("door_left", "door_FL"), ("door_right", "door_FR")] {
        let at = |k: SiteKind, tag: &str| sites.iter().find(|s| d.groups[s.g].name == gname && s.kind == k && s.name.ends_with(tag)).map(|s| DVec3::from_array(s.to_at));
        if let (Some(a), Some(b)) = (at(SiteKind::Hinge, "hinge_u"), at(SiteKind::Latch, "latch")) {
            push(door, nearest_of(d, &body, a, &[]), nearest_of(d, &body, b, &[]));
        }
    }
    let nose = body.iter().copied().max_by(|&a, &b| (d.p(a).z - d.p(a).x.abs()).total_cmp(&(d.p(b).z - d.p(b).x.abs())).then(b.cmp(&a)));
    if let Some(n) = nose {
        let pn = d.p(n);
        push("front_overhang", Some(n), nearest_of(d, &body, DVec3::new(pn.x, pn.y, cls.zf), &[n]));
    }
    Ok((refs, g))
}

/// Summary to coarse car (see the module docs).
/// What a carrier's seed at a site stands for: a hinge, latch or bolt of a closure or bumper,
/// or a lump's mount (its name and mass: the node-use table).
fn site_tag(cls: &Classification, st: &Site) -> String {
    let gr = &cls.groups[st.g];
    match (gr.kind, st.kind) {
        (Kind::Lump | Kind::Subframe, _) => format!("mount {} ({:.1} kg)", gr.name, gr.mass_kg),
        (_, SiteKind::Hinge) => "hinges".into(),
        (_, SiteKind::Latch) => "latches".into(),
        (Kind::Bumper, _) => "bumper bolts".into(),
        _ => format!("mount {} ({:?})", gr.name, gr.kind),
    }
}

/// Where each body's and frame's structure nodes went (the node-use table; a node off the
/// centre plane and its image count two): each seed the placement took ([`nodes::seed_takes`])
/// by what it stands for, then the fill and the skin's share.
fn node_use(cls: &Classification, seeds: &[Vec<DVec3>], tags: &[Vec<String>], budget: &Budget, cands: &[Option<Cands>]) -> Vec<report::NodeUse> {
    super::place_dump::flush(cls.groups.iter().map(|g| g.name.clone()).zip(tags.iter().cloned()));
    let mut out = Vec::new();
    for (g, gr) in cls.groups.iter().enumerate() {
        let (Some(c), Some(pb)) = (&cands[g], budget.parts.get(g).and_then(|p| p.as_ref())) else { continue };
        if !matches!(gr.kind, Kind::Body | Kind::Frame) || gr.mirror.is_some() {
            continue;
        }
        let taken = nodes::seed_takes(c, &seeds[g], pb.count.saturating_sub(pb.skin), true);
        let mut by: Vec<(String, usize)> = Vec::new();
        for (k, u) in taken.iter().enumerate() {
            if *u == 0 {
                continue;
            }
            let t = tags[g].get(k).cloned().unwrap_or_default();
            match by.iter_mut().find(|x| x.0 == t) {
                Some(x) => x.1 += u,
                None => by.push((t, *u)),
            }
        }
        let seeded: usize = by.iter().map(|x| x.1).sum();
        out.push(report::NodeUse { group: gr.name.clone(), count: pb.count, structure: pb.structure, skin: pb.skin, fill: pb.structure.saturating_sub(seeded), by });
        if std::env::var("FE_NODE_USE").is_ok() {
            let u = out.last().unwrap();
            eprintln!("node use {}: count {}, structure {}, skin {}, fill {}", u.group, u.count, u.structure, u.skin, u.fill);
            for (t, n) in &u.by {
                eprintln!("  {n:3} {t}");
            }
        }
    }
    out
}

/// The members' and the side frame's seeds after the sites' (rulebook §1 "Placement"), each
/// with what it stands for; returns each group's side frame (empty when `side_frame` is off).
#[allow(clippy::too_many_arguments)]
fn structure_seeds(cls: &Classification, index: &CutIndex, outer: &[Vec<DVec3>], budget: &Budget, side_frame: bool, seeds: &mut [Vec<DVec3>], tags: &mut [Vec<String>]) -> Vec<super::members::SideFrame> {
    // members first, with depth (rulebook N8-N10): after the mounts, the real members' stations
    // (inner, then their ends), within members::MEMBER_SHARE of the group's count
    super::seed_cut::set_member_start(seeds.iter().map(Vec::len).collect());
    let counts: Vec<Option<usize>> = (0..cls.groups.len()).map(|g| budget.count(g)).collect();
    // the side frame's members (sills, pillars, roof rails: rulebook §1 "The side frame") get
    // their two rows below; a member seed on their sections is theirs, not another member's
    let side: Vec<super::members::SideFrame> = (0..cls.groups.len()).map(|g| if side_frame { super::members::side_frame(cls, index, g, outer.get(g).map(|v| v.as_slice())) } else { Default::default() }).collect();
    for (g, m) in super::members::seeds(cls, index, outer, &counts).into_iter().enumerate() {
        let m: Vec<(DVec3, String)> = m.into_iter().filter(|(p, _)| !super::members::on_side_frame(&side[g], *p)).collect();
        let most = (super::members::MEMBER_SHARE * budget.count(g).unwrap_or(0) as f64) as usize;
        let kept = super::members::within(m, most);
        if std::env::var("FE_MEMBERS_DEBUG").is_ok() && !kept.is_empty() {
            let units: usize = kept.iter().map(|p| if p.0.x.abs() < nodes::SNAP { 1 } else { 2 }).sum();
            eprintln!("members: group {} {} member seeds kept ({units} nodes with images) of the count {}", cls.groups[g].name, kept.len(), budget.count(g).unwrap_or(0));
        }
        for (p, t) in kept {
            seeds[g].push(p);
            tags[g].push(t);
        }
    }
    // then the side frame (sills, pillars, roof rails as trusses on their own sections, rulebook
    // §1 "The side frame"), in its own priority order, within members::SIDE_SHARE of the body's
    // count: after the other members (no node of theirs gives way: the front's stations keep
    // theirs), before the surface fill (which does: the sample takes what the seeds leave of the
    // structure's count)
    for (g, sf) in side.iter().enumerate() {
        let most = (super::members::SIDE_SHARE * budget.count(g).unwrap_or(0) as f64) as usize;
        let kept = super::members::within(super::members::side_seeds(sf), most);
        if std::env::var("FE_SIDE_DEBUG").is_ok() && !kept.is_empty() {
            let og = summary::Grid::new(outer[g].clone(), 0.05);
            let at = |r: f64| super::members::side_seeds(sf).iter().filter(|p| og.dist(p.0, 0.2) <= r).count();
            eprintln!("side frame: group {} {} seeds kept of {} (within 2 cm of the outer surface {}, within 10 cm {})", cls.groups[g].name, kept.len(), super::members::side_seeds(sf).len(), at(0.02), at(0.10));
        }
        for (p, t) in kept {
            seeds[g].push(p);
            tags[g].push(t);
        }
    }
    side
}

/// A bumper's bolt site shares a member's node within this of its FE join (m): rulebook N12's
/// hardware reach (`lint::HARDWARE_REACH`), so the bolt's beams still find their join.
pub const BOLT_SHARE: f64 = 0.15;

/// Rulebook N12 with one node fewer (§12.af): each bumper bolt's seed on a body or frame whose
/// FE join lies within [`BOLT_SHARE`] of a member's seed (a rail's front end, the radiator
/// support's cross member) stands at that member's node, so the two are one node (the member's,
/// on its section; the placement then skips the later duplicate). Returns, per bolt seed, the
/// distance to its nearest member seed (the measurement), and how many were shared.
fn share_bolts(cls: &Classification, seeds: &mut [Vec<DVec3>], tags: &[Vec<String>], on: bool) -> (Vec<f64>, usize) {
    let (mut dist, mut shared) = (Vec::new(), 0);
    for (g, gr) in cls.groups.iter().enumerate() {
        if matches!(gr.kind, Kind::Body | Kind::Frame) {
            let (e, n) = share_bolts_in(&mut seeds[g], &tags[g], on);
            dist.extend(e);
            shared += n;
        }
    }
    if std::env::var("FE_NODE_USE").is_ok() {
        eprintln!("bolt sites on the body or frame: {} (to the nearest member seed, m: {:?}); shared {shared}", dist.len(), dist.iter().map(|x| (x * 100.0).round() / 100.0).collect::<Vec<_>>());
    }
    (dist, shared)
}

/// [`share_bolts`] on one group's seeds and their tags (`"bumper bolts"`, `"member ..."`): a
/// bolt seed within [`BOLT_SHARE`] of the nearest member seed (either side: members are seeded
/// on the left half) moves onto it, on the bolt's own side. Returns each bolt seed's distance to
/// its nearest member seed and how many moved.
pub fn share_bolts_in(seeds: &mut [DVec3], tags: &[String], on: bool) -> (Vec<f64>, usize) {
    let (mut dist, mut shared) = (Vec::new(), 0);
    let members: Vec<DVec3> = (0..seeds.len()).filter(|&k| tags[k].starts_with("member")).map(|k| seeds[k]).collect();
    for k in 0..seeds.len() {
        if tags[k] != "bumper bolts" {
            continue;
        }
        let p = seeds[k];
        let q = DVec3::new(p.x.abs(), p.y, p.z);
        let best = members.iter().copied().map(|m| DVec3::new(m.x.abs(), m.y, m.z)).min_by(|a, b| a.distance(q).total_cmp(&b.distance(q)));
        let e = best.map_or(f64::INFINITY, |m| m.distance(q));
        dist.push(e);
        if let (true, Some(m)) = (on && e <= BOLT_SHARE, best) {
            seeds[k] = DVec3::new(if p.x < 0.0 { -m.x } else { m.x }, m.y, m.z);
            shared += 1;
        }
    }
    (dist, shared)
}

pub fn reduce(s: &Summary, o: &Options) -> Result<Reduced, String> {
    if switch("FE_LOCAL_REAR_FLANGES", false) && o.hints.front_panels.is_empty() {
        return Err("FE_LOCAL_REAR_FLANGES requires independent front panels".into());
    }
    super::skin_fit::fit(s, o)
}

fn make_car(s: &Summary, o: &Options, cls: &Classification, d: &mut Draft, sites: &[Site]) -> Result<CoarseCar, String> {
    let (refs, gauges) = refs_and_gauges(cls, d, sites)?;
    let name = o.name.clone().unwrap_or_else(|| car_name(&format!("fe_{}", s.model.name)));
    let source = format!("FE model `{}` reduced by Rubble's fe_import::reduce (nodes {})", s.model.name, o.nodes);
    let car = d.to_coarse(&name, &source, refs, gauges);
    let mut car = hardware::hinge::apply(d, sites, car, switch("FE_HOOD_HINGE_BRACE", false))?;
    if !o.hints.front_panels.is_empty() && o.hints.front_cover_sites && switch("FE_LAMP_TAB", false) {
        super::bumper::release::lamp_tabs(&mut car, d, sites)?;
        car.validate()?;
    }
    let local = switch("FE_LOCAL_BUMPER_GROUPS", o.hints.local_bumper_groups);
    let cover_mode = std::env::var("FE_COVER_SITE").unwrap_or_else(|_| if o.hints.front_cover_sites && local { "front".into() } else { String::new() });
    let covers = super::bumper::clips::cover_sites(d, sites, local, &cover_mode)?;
    let latches = if hardware::latch::enabled() {
        sites.iter().filter(|s| hardware::latch::applies(d, s)).collect()
    } else {
        Vec::new()
    };
    if !covers.is_empty() || !o.hints.front_panels.is_empty() || !latches.is_empty() {
        super::bumper::clips::share(&mut car, d, &covers, &latches)?;
        car.validate()?;
    }
    if switch("FE_HOOD_LATCH_TRAVEL", false) {
        hardware::latch::travel(&mut car, d, &latches)?;
        car.validate()?;
    }
    Ok(car)
}

fn outer_positions(surface: &skin_surface::Outer) -> Vec<Vec<DVec3>> {
    surface.0.iter().map(|v| v.iter().filter(|x| x.kind != skin_surface::GLASS).map(|x| x.p).collect()).collect()
}

fn frame_zones(cls: &Classification, d: &mut Draft) {
    for n in &mut d.nodes {
        if matches!(d.groups[n.group].kind, Kind::Body | Kind::Frame) {
            let z = connect::zone_at(cls, n.pos);
            if z != Zone::Cabin {
                n.zone = Some(z);
            }
        }
    }
}

/// Group seed positions and their matching labels for the node-use table.
/// Preserve priority order for reductions that place declared points first.
fn initial_seeds(s: &Summary, cls: &Classification, sites: &[Site], separate: &[String]) -> (Vec<Vec<DVec3>>, Vec<Vec<String>>) {
    let mut seeds = vec![Vec::new(); cls.groups.len()];
    let mut tags = vec![Vec::new(); cls.groups.len()];
    super::seed_takes::declared_seeds(s, cls, &mut seeds, &mut tags); // (`FE_DECLARED_FIRST=1` only)
    let frame = (!separate.is_empty()).then(|| hardware::frame_sites(s, cls, separate));
    for st in sites {
        seeds[st.g].push(DVec3::from_array(st.at));
        tags[st.g].push(format!("own site {:?}", st.kind));
        // The cover still needs its own fender clip position, but when
        // this is not a join into steel it cannot seed a frame support.
        if st.from_fe && cls.groups[st.to].kind == Kind::Body && cls.groups[st.g].name == "bumper_F"
            && frame.as_ref().is_some_and(|v| !v.iter().any(|q| q.g == st.g && q.to == st.to && q.from_fe)) {
            continue;
        }
        seeds[st.to].push(DVec3::from_array(st.to_at));
        tags[st.to].push(site_tag(cls, st));
    }
    super::seed_takes::hard_point_seeds(s, cls, &mut seeds, &mut tags, false);
    let carrier = cls.groups.iter().position(|g| g.kind == Kind::Frame).unwrap_or(0);
    // each hub's links land on the carrier at its FE joins (strut tops, arm bushings, leaf
    // spring hangers and shackles): seeds there on a sheet carrier; a wheel with no such join
    // keeps the fixed layout's seeds on the body or frame
    let hub_joins = if !std::env::var("FE_HUB_JOINS").is_ok_and(|v| v == "1") { vec![Vec::new(); cls.wheels.len()] } else { wheels::fe_mounts(s, cls) };
    let fixed = wheels::seeds(cls);
    for (w, js) in hub_joins.iter().enumerate() {
        if js.is_empty() {
            seeds[carrier].extend(fixed[3 * w..3 * w + 3].iter().copied());
            tags[carrier].extend(std::iter::repeat_n("hub links".to_string(), 3));
        }
        for &(t, p) in js {
            if cls.groups[t].kind.sheet() {
                seeds[t].push(p);
                tags[t].push("hub links".into());
            }
        }
    }
    if !separate.is_empty() {
        super::panels::carrier::lamp_seeds(s, cls, separate, &mut seeds, &mut tags);
    }
    (seeds, tags)
}

/// Fit the front assembly before assigning mass and connecting its members.
fn refit_front(
    s: &Summary,
    cls: &Classification,
    panels: &[String],
    sites: &[Site],
    surface: &[Vec<DVec3>],
    d: &mut Draft,
) -> Result<Vec<String>, String> {
    super::kit_car::contact_skin::fit::cover(s, d)?;
    let mut notes = if switch("FE_FRAME_SUPPORT", false) {
        super::panels::carrier::refit(s, cls, panels, d)?
    } else {
        Vec::new()
    };
    notes.extend(hardware::latch::refit(s, sites, surface, d)?);
    Ok(notes)
}

fn log_body_degree(d: &Draft, tag: &str) {
    if std::env::var("FE_B4_DEBUG").is_ok() {
        let n = d.of(0).len().max(1) as f64;
        let b = d.beams.iter().filter(|b| d.nodes[b.a].group == 0 && d.nodes[b.b].group == 0).count() as f64;
        eprintln!("B4 {tag}: {:.2} body beams a node ({b} on {n})", b / n);
    }
}

fn use_frame_support(s: &Summary, o: &Options) -> bool {
    super::kit_car::contact_skin::fit::enabled(s) && !o.hints.front_panels.is_empty()
        && switch("FE_FRAME_SUPPORT", false) && !switch("FE_FRAME_COVER_ONLY", false)
}

/// Keep original groups for the final assembly and for the independent
/// support check once the permanent frame samples have been chosen.
fn frame_surface(s: &Summary, o: &Options, cls: &mut Classification) -> (skin_surface::Outer, Option<Vec<classify::Group>>) {
    let fitted = super::kit_car::contact_skin::fit::enabled(s);
    let assembly = use_frame_support(s, o).then(|| {
        let frame = super::panels::carrier::frame_groups(&cls.groups, |pi| {
            o.hints.front_panels.contains(&s.model.parts[pi].name)
        });
        std::mem::replace(&mut cls.groups, frame)
    });
    let surface = if fitted {
        skin_surface::carrier_samples(s, cls, &o.hints.front_panels)
    } else {
        skin_surface::outer_samples(s, cls)
    };
    (surface, assembly)
}

fn frame_draft(cls: &Classification) -> Draft {
    let mut d = Draft::default();
    for gr in &cls.groups {
        d.groups.push(DGroup { name: gr.name.clone(), kind: gr.kind, zone: zone_of(gr.kind, &gr.name), mirror: gr.mirror, prefix: nodes::prefix(&gr.name, gr.kind) });
    }
    d
}

fn report_sag(car: &CoarseCar, rep: &mut report::Report) {
    // P16: each lump's parked sag on its mounts, at the springs the fit will give
    let sags = super::lump_sag::measure(car, &super::fit::fit(car));
    rep.rules.push(super::lump_sag::rule(&sags));
    if std::env::var("FE_SAG_DEBUG").is_ok() {
        for x in &sags {
            eprintln!("sag: {} {:.1} kg: {:.2} mm at {} (rigid {:.2} mm, {} links, Σk cos² {:.3e}); stops' margin {:.1} mm", x.group, x.kg, x.sag_m * 1e3, x.at, x.rigid_m * 1e3, x.links, x.k_vertical, x.stop_margin_m * 1e3);
        }
    }
    rep.lump_sag = sags;
}

/// The parts whose `count` in the budget is not 0, with it.
fn extra(budget: &Option<Budget>, count: impl Fn(&super::budget::PartBudget) -> usize) -> Vec<(String, usize)> {
    budget.iter().flat_map(|b| b.parts.iter().flatten()).filter(|p| count(p) > 0).map(|p| (p.group.clone(), count(p))).collect()
}

pub fn reduce_once(s: &Summary, o: &Options) -> Result<Reduced, String> {
    let mut cls = classify::classify(s, &o.hints)?;
    let sites = hardware::sites(s, &cls);
    let mut d = frame_draft(&cls);
    let panels = if use_frame_support(s, o) { &o.hints.front_panels[..] } else { &[] };
    let (mut seeds, mut tags) = initial_seeds(s, &cls, &sites, panels);
    let index = CutIndex::new(s.cut_mesh());
    let (mut surface, assembly) = frame_surface(s, o, &mut cls);
    // one node budget for the whole car, then the bumper's two counts (`bumper`), before any node is placed
    let mut budget = Budget::plan(&cls, &surface.0);
    super::bumper::budget(&cls, &mut budget);
    hardware::cover_receiver::seed(s, &cls, &o.hints.front_panels, &mut seeds, &mut tags, &mut budget)?;
    budget.body_extra(&cls, o.body_skin_extra);
    o.part_skin_extra.iter().for_each(|(name, n)| budget.part_extra(&cls, name, *n));
    let mut outer = outer_positions(&surface);
    let side = structure_seeds(&cls, &index, &outer, &budget, o.side_frame, &mut seeds, &mut tags);
    super::seed_takes::hard_point_seeds(s, &cls, &mut seeds, &mut tags, true);
    share_bolts(&cls, &mut seeds, &tags, o.bolt_share);
    budget.shell_skin = o.shell_skin;
    // with the shell skin on (§12.af), the need is judged where the snap will put the structure:
    // a body node within its reach of the surface or the bottom (not a mount's or a hub link's)
    let low: Vec<Vec<DVec3>> = (0..cls.groups.len()).map(|g| surface.0[g].iter().chain(&surface.2[g]).chain(&surface.3[g]).filter(|x| x.kind != skin_surface::GLASS).map(|x| x.p).collect()).collect();
    let fixed: Vec<Vec<DVec3>> = (0..cls.groups.len()).map(|g| (0..seeds[g].len()).filter(|&k| tags[g][k].starts_with("mount") || tags[g][k] == "hub links").map(|k| seeds[g][k]).collect()).collect();
    // a bumper beam's nodes on its outer wall after its bolt sites (`bumper::front_seeds`)
    for g in 0..cls.groups.len() {
        let sites = seeds[g].clone();
        for p in super::bumper::front_seeds(s, &cls, g, &sites) {
            seeds[g].push(p);
            tags[g].push("beam front wall".into());
        }
    }
    let locals = super::local_points::of(s, &cls);
    let need = |g: usize, have: &[DVec3]| -> usize {
        let have = &super::local_points::others(&locals, g, have)[..];
        let sym = cls.groups[g].kind != Kind::Door;
        let at = if o.shell_skin && matches!(cls.groups[g].kind, Kind::Body | Kind::Frame) { super::skin_snap::predict(have, &low[g], &fixed[g]) } else { have.to_vec() };
        let pts = skin_surface::surface_nodes(&surface.0[g], &at, &cls, g, sym, draft::MIN_BEAM, nodes::GROUND_CLEAR, nodes::SNAP);
        pts.iter().map(|p| if sym && p.x != 0.0 { 2 } else { 1 }).sum()
    };
    super::local_points::second_pass(s, &cls, &d, &mut seeds, &mut tags, &mut budget, |sd, bd, dd| drop(nodes::place(s, &cls, sd, bd, &outer, &surface.0, &need, dd)));
    let mut cands = nodes::place(s, &cls, &seeds, &mut budget, &outer, &surface.0, &need, &mut d);
    if let Some(groups) = assembly {
        cls.groups = groups;
    }
    let mut sites = if o.hints.front_panels.is_empty() { sites } else { hardware::frame_sites(s, &cls, &o.hints.front_panels) };
    hardware::latch_receiver::resolve(s, &cls, &mut sites)?;
    let mut frame_notes = refit_front(s, &cls, &o.hints.front_panels, &sites, &low, &mut d)?;
    let node_use = node_use(&cls, &seeds, &tags, &budget, &cands);
    rigidifiers(s, &cls, &mut d)?;
    wheels::hub_nodes(&cls, &mut d);
    let mut mrep = mass::assign(s, &cls, &mut d)?;
    let fb = foreign(s, &cls, &cands, true);
    let fc = foreign(s, &cls, &cands, false);
    let mut topo = Vec::new();
    let mut side_rule = Vec::new();
    for (g, gr) in cls.groups.iter().enumerate() {
        match (&cands[g], gr.kind) {
            (Some(c), k) if gr.mirror.is_none() => {
                let f = if matches!(k, Kind::Body | Kind::Frame) { &fb } else { &fc };
                topo.push(connect::sheet(&mut d, &cls, g, c, Some(f)));
                if !side[g].members.is_empty() {
                    let r = connect::side_frame(&mut d, &cls, g, &side[g], Some(f), c);
                    if std::env::var("FE_SIDE_DEBUG").is_ok() {
                        eprintln!("side frame: nodes a side {:?}, {} joints gusseted, {} beams", r.0, r.1, r.2);
                    }
                    side_rule.push(report::side_frame_rule(&side[g], &r.0, r.1));
                }
            }
            (_, Kind::Lump | Kind::Subframe) => connect::complete(&mut d, g),
            _ => {}
        }
    }
    let fitted_cover = hardware::cover_receiver::resolve(s, &cls, &o.hints.front_panels, &mut sites)?;
    // The sizing pass still treats lamp ties as body bolts. Localize
    // only the final assembly with independent front hardware.
    let local_cover = (fitted_cover || o.hints.front_cover_sites) && !o.hints.front_panels.is_empty() && switch("FE_COVER_RELEASE", false);
    super::bumper::release::check_options()?;
    let upper = hardware::upper::resolve(s, &cls, &d, &sites)?;
    hardware::build_with_groups(&mut d, &sites, switch("FE_LOCAL_BUMPER_GROUPS", o.hints.local_bumper_groups), local_cover, &upper);
    let driven = wheels::build(s, &cls, &mut d, &mrep.wheel_kg.clone());
    // the collision skin's surface nodes, once the structure, hardware and links are set
    // (they take the nearest nodes): each held to its part by beams, the FE mass again to
    // the nearest node (the wheels' share does not change)
    log_body_degree(&d, "sheet and hardware");
    // add() also counts existing nodes snapped to the surface. Record the
    // boundary explicitly so only newly allocated nodes get a second pass.
    let first_skin = d.nodes.len();
    let added = skin_nodes::add(&mut d, &cls, &surface, &budget, &cands, &locals);
    let corner = hood::corner::fit(o.hood_corner.as_deref(), &cls, &mut d)?;
    log_body_degree(&d, "skin nodes");
    if added > 0 || corner.is_some() {
        mrep = mass::assign(s, &cls, &mut d)?;
    }
    frame_notes.extend(corner);
    // the shell's beams per node (B4) with the skin's nodes in, then the SUPPORT share (B12)
    for (g, gr) in cls.groups.iter().enumerate() {
        if let (Some(c), Kind::Body | Kind::Frame) = (&cands[g], gr.kind) {
            connect::fill_degree(&mut d, &cls, g, c, Some(&fb));
        }
    }
    log_body_degree(&d, "fill_degree");
    for (g, gr) in cls.groups.iter().enumerate() {
        if let Some(c) = &cands[g] {
            let f = if matches!(gr.kind, Kind::Body | Kind::Frame) { &fb } else { &fc };
            connect::hold_all(&mut d, &cls, g, c, Some(f));
        }
    }
    log_body_degree(&d, "hold_all");
    hardware::support_share(&mut d, &sites, cls.riding.iter().any(|r| !r.on_lump));
    // Add only gapped push stops, after the suspension links and the B12
    // support selection so neither gets reassigned to lighter surface nodes.
    if switch("FE_TYRE_CARRIER_STOPS", false) {
        wheels::carrier_stops(&cls, &mut d, first_skin);
    }
    if switch("FE_TYRE_SKIN_STOPS", false) {
        wheels::tyre_stops(&cls, &mut d, Some(first_skin));
    }
    // rulebook N13: every beam's mirror image where both mirrored nodes exist (the hardware's
    // and the seals' nearest-node picks break ties by index; a centre-plane site would hold
    // one side only)
    d.mirror_beams(0);
    // every part's beams are made: yields from the real sections (the skin's holds too)
    // every real member a chord along it (Y1), then the yields
    log_body_degree(&d, "mirror");
    let member_chords = strength_wire::chord_members(&mut d, &cls, &index, &cands);
    log_body_degree(&d, "chord_members");
    // B4's cap on the finished body (its floor is fill_degree's)
    for (g, gr) in cls.groups.iter().enumerate() {
        if gr.kind == Kind::Body && cands[g].is_some() {
            connect::trim_degree(&mut d, g);
        }
    }
    log_body_degree(&d, "trim_degree");
    let mut srep = strength_wire::assign(&mut d, &cls, &index, &o.strength);
    let front = hardware::after_strength(&mut d, s, &cls, &index);
    // the bumpers' and stops' yields and the stops' gaps are set after the strength module's
    // symmetry pass: their mirror images again (rulebook N13)
    super::symmetry::yields(&mut d);
    super::symmetry::precomp(&mut d);
    // Leave skin_fit's preliminary carrier sizing runs unchanged. Their
    // provisional node layout need not have the final paired pickups.
    if !o.hints.front_panels.is_empty() && switch("FE_LOCAL_REAR_FLANGES", false) {
        frame_notes.push(hardware::upper::rear::apply(&mut d, s, &sites, &upper)?);
    }
    srep.member_chords = member_chords;
    let bend = switch("FE_RAIL_BEND", false).then(|| rail_bend::apply(&mut d, s, &index)).transpose()?;
    drop(index);
    if !o.hints.front_panels.is_empty() {
        surface = super::panels::build(s, &o.hints, &mut cls, &mut d, &mut sites, &mut cands, &mut topo)?;
        outer = outer_positions(&surface);
        mrep = mass::assign(s, &cls, &mut d)?;
    }
    budget.whole(d.nodes.len());
    let skin_rep = skin::build(&mut d, &sites, s, surface);
    super::panels::validate(&cls, &d)?;
    frame_zones(&cls, &mut d);
    let mut hood_material = Vec::new();
    let hood_rule = hood::apply(&mut d, &mut hood_material);
    if !o.hints.front_panels.is_empty() && hardware::hood_inward() {
        frame_notes.push(hardware::hood_seals::refit(&mut d)?);
    }
    let mut car = make_car(s, o, &cls, &mut d, &sites)?;
    if local_cover {
        super::bumper::release::apply(&mut car, &mut d, &front, &sites)?;
        car.validate()?;
    }
    // N6 measures each node against its member's FE surface: the part's own shells and the
    // outer surface it carries (a bolted fender's skin, a cover: its skin's stand-ins)
    let members: Vec<Option<nodes::Cands>> = cands
        .iter()
        .zip(&outer)
        .map(|(c, o)| c.as_ref().map(|c| nodes::Cands { grid: summary::Grid::new(c.grid.pts.iter().chain(o.iter()).copied().collect(), 0.05), w: Vec::new() }))
        .collect();
    let mut rep = report::report(s, &cls, &d, &car, &sites, mrep, topo, skin_rep, driven, &members);
    rep.substitutions.extend(hood_rule);
    rep.substitutions.extend(bend);
    rep.substitutions.extend(frame_notes);
    rep.rules.extend(side_rule);
    rep.rules.extend(report::panel_face_rules(&cls, &d, &outer));
    rep.rules.extend(super::wheels::reach_rules(s, &cls, &d));
    rep.rules.extend(strength_wire::rules(&srep, &cls));
    rep.rules.push(super::mount_check::rule(&cls, &d));
    let judged = engine_vehiclegen::kit::wholes::judged(&s.model.name);
    rep.rules.extend(super::member_gaps::rules(&super::member_gaps::gaps(s, &cls, &d), judged));
    report_sag(&car, &mut rep);
    if srep.enabled {
        rep.substitutions.retain(|x| !x.starts_with("yield:"));
        rep.substitutions.push(format!("yield: from the real sections (strength module; braces {:?}, crash rate {}); beams with no steel between their nodes keep the placeholder (connect::yield_for)", srep.braces, if srep.crash_rate { "applied" } else { "not applied" }));
    }
    rep.strength = Some(srep);
    rep.front = Some(front);
    rep.budget = Some(budget);
    rep.node_use = node_use;
    super::skin_fit::count_rules(&mut rep.rules, &extra(&rep.budget, |p| p.skin_extra));
    super::local_points::count_rules(&mut rep.rules, &extra(&rep.budget, |p| p.local_extra));
    let (failed, waived) = super::rule_gate::judge(&rep.rules, &o.hints.waive)?;
    rep.waived = waived.into_iter().map(|(r, why)| (r.id, r.quantity, r.value, r.band, why)).collect();
    rep.failed = failed.into_iter().map(|r| format!("{} {}: {} (band {})", r.id, r.quantity, r.value, r.band)).collect();
    Ok(Reduced { car, report: rep, hood_material })
}
