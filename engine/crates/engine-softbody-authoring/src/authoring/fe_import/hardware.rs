//! Hardware: closures, bumpers, lumps and a body on its frame, held through named break
//! groups at the FE join locations.
//!
//! **Sites** ([`sites`]): every join between parts carried by two different groups is a
//! point where they are held. A closure's points are split by its hinge edge (a door's
//! front, a hood's rear, a lid's front, a tailgate's top): the hinge edge's points are its
//! two hinges (split at the edge's middle), the others its latch. A closure the FE model
//! does not join (the box car's hood, the Camry's doors) gets the rulebook's layout on its
//! own geometry (hinges at 0.3 and 0.75 of the hinge edge, the latch at the middle of the
//! opposite edge), stated in the report. Bumpers: their join points clustered within 0.2 m
//! (two bolts, left and right, when none). Lumps and
//! subframes: their join points clustered within 0.15 m (four lower corners when none).
//!
//! **Beams** ([`build`]): each site's 2-3 nearest nodes of the held group, each beamed to
//! three carrier nodes picked to span three directions (nearest first, then the most
//! across it, then the most out of their plane; within 0.6 m, at least 0.12 m): the door
//! cannot turn about its hinge line or its length (the box car's lesson). Strengths: the
//! rulebook's (§4 "Hardware strengths"; the FE models give none). The engine's mounts are
//! NORMAL beams asking a rubber mount's 5e5 N/m, not the rulebook's BOUNDED beams: on the
//! box car a bounded mount's limit spring broke the mounts in a 30 km/h wall and created
//! 58 J (0.21 % of the start); plain mounts broke nothing and created none. SUPPORT stops: each
//! closure's 12 nearest pairs to the body within 0.3 m (seals), 5 per engine node (the builder's), 2 per other lump node.
pub(super) mod cover_receiver;
pub(super) mod hinge;
pub(super) mod hood_seals;
pub(super) mod latch;
pub(super) mod latch_receiver;
mod rail;
pub(super) mod upper;
use super::classify::{Classification, Host, Kind};
use super::coarse::{BeamKind, BeamRole};
use super::draft::{DBeam, Draft, MIN_BEAM};
use super::summary::Summary;
use glam::DVec3;
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SiteKind {
    Hinge,
    Latch,
    Bolt,
    /// A tied interface on a kit assembly. The source can represent glue or clips.
    Bond,
    Mount,
}

#[derive(Clone, Debug, Serialize)]
pub struct Site {
    pub kind: SiteKind,
    /// The held group and its carrier (indices into the classification's groups).
    pub g: usize,
    pub to: usize,
    /// Where (on the held group's side and on the carrier's).
    pub at: [f64; 3],
    pub to_at: [f64; 3],
    /// Its break group.
    pub name: String,
    /// From the FE joins (else the rulebook's layout).
    pub from_fe: bool,
}

/// How far (m) a part's centre of mass may lie outside its mounts' span (along the car or
/// across it) before the mounts hold it as a cantilever.
pub const CANTILEVER: f64 = 0.05;

/// Bumper fastening points within this distance form a single joint during reduction.
const BUMPER_CLUSTER_M: f64 = 0.2;

/// Per part: whether its group holds it fast: one of the group's own parts, or trim the group
/// carries that is fastened (welds, shared nodes, bolts: `classify_gear::FASTENINGS`) or pinned
/// (joints: a leaf spring hanger pin) to them, not hung on springs (discrete elements),
/// directly or through other such trim of the same group.
pub fn fastened(s: &Summary, cls: &Classification) -> Vec<bool> {
    let n = s.model.parts.len();
    let host = |p: usize| match cls.host[p] {
        Host::Group(g) => Some(g),
        _ => None,
    };
    let mut fast: Vec<bool> = (0..n).map(|p| host(p).is_some() && cls.decisions[p].class != super::classify::Class::Trim).collect();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for j in &s.model.joins {
        let (Some(&a), Some(&b)) = (s.part_index.get(&j.a), s.part_index.get(&j.b)) else { continue };
        if a != b && host(a).is_some() && host(a) == host(b) && (super::classify_gear::FASTENINGS.contains(&j.kind.as_str()) || j.kind == "joint") {
            adj[a].push(b);
            adj[b].push(a);
        }
    }
    let mut q: std::collections::VecDeque<usize> = (0..n).filter(|&p| fast[p]).collect();
    while let Some(p) = q.pop_front() {
        for &o in &adj[p] {
            if !fast[o] {
                fast[o] = true;
                q.push_back(o);
            }
        }
    }
    fast
}

/// FE join points between two groups' parts: (held, carrier, point).
fn join_points(s: &Summary, cls: &Classification, separate: &[String]) -> Vec<(usize, usize, DVec3)> {
    let mut fast = fastened(s, cls);
    if !cls.lump_bolts {
        fast.iter_mut().for_each(|x| *x = true);
    }
    let mut out = Vec::new();
    for j in &s.model.joins {
        let (Some(&a), Some(&b)) = (s.part_index.get(&j.a), s.part_index.get(&j.b)) else { continue };
        let (Host::Group(ga), Host::Group(gb)) = (cls.host[a], cls.host[b]) else { continue };
        if ga == gb || separate.contains(&s.model.parts[a].name) || separate.contains(&s.model.parts[b].name) {
            continue;
        }
        // a lump hangs on what its carrier holds fast: the carrier's side of the join is one
        // of its own parts or trim fastened to them ([`fastened`]). Trim the carrier holds by
        // springs or joints only (the 2001 Taurus's exhaust on its hangers, bolted to the
        // engine's manifolds) is mass, not a mount
        for p in &j.points_m {
            if !(cls.groups[ga].kind == Kind::Lump && !fast[b]) {
                out.push((ga, gb, DVec3::from_array(*p)));
            }
            if !(cls.groups[gb].kind == Kind::Lump && !fast[a]) {
                out.push((gb, ga, DVec3::from_array(*p)));
            }
        }
    }
    out
}

/// The groups a group may hang on.
fn carriers(cls: &Classification, g: usize) -> Vec<usize> {
    let k = cls.groups[g].kind;
    // a body on a frame (rulebook §12.t): the cab and the bed hang on the ladder frame by
    // their own bolts; closures, bumpers and lumps on whichever they are joined to
    let ladder = |t: usize| cls.groups[t].kind == Kind::Frame && !cls.groups[t].is_bed();
    (0..cls.groups.len())
        .filter(|&t| {
            let tk = cls.groups[t].kind;
            match k {
                Kind::Door | Kind::Hood | Kind::Trunk | Kind::Bumper => matches!(tk, Kind::Body | Kind::Frame),
                Kind::Lump => matches!(tk, Kind::Body | Kind::Frame | Kind::Subframe),
                Kind::Subframe => matches!(tk, Kind::Body | Kind::Frame),
                Kind::Body => ladder(t),
                Kind::Frame if cls.groups[g].is_bed() => ladder(t),
                _ => false,
            }
        })
        .collect()
}

/// The FE node of `parts` nearest `p`.
fn nearest_fe(s: &Summary, parts: &[usize], p: DVec3) -> DVec3 {
    let mut best = (f64::MAX, p);
    for &pi in parts {
        for i in s.part_nodes(pi) {
            let q = s.pos(i);
            let d = q.distance_squared(p);
            if d < best.0 {
                best = (d, q);
            }
        }
    }
    best.1
}

fn mean(v: &[DVec3]) -> DVec3 {
    v.iter().copied().sum::<DVec3>() / v.len().max(1) as f64
}

/// Every group's sites (see the module docs).
pub fn sites(s: &Summary, cls: &Classification) -> Vec<Site> {
    frame_sites(s, cls, &[])
}

/// Skip joins assigned to their own components. Otherwise, a lamp mounted
/// to the crossmember and also retained on the cover would create both its
/// lamp bolt and a fictitious direct cover bolt at the same point.
pub(super) fn frame_sites(s: &Summary, cls: &Classification, separate: &[String]) -> Vec<Site> {
    let jp = join_points(s, cls, separate);
    let mut out = Vec::new();
    for g in 0..cls.groups.len() {
        let cs = carriers(cls, g);
        if cs.is_empty() {
            continue;
        }
        let mine: Vec<(usize, DVec3)> = jp.iter().filter(|x| x.0 == g && cs.contains(&x.1)).map(|x| (x.1, x.2)).collect();
        // the carrier with most points (else the body, else the frame)
        let to = cs
            .iter()
            .copied()
            .max_by_key(|&t| (mine.iter().filter(|x| x.0 == t).count(), std::cmp::Reverse(t)))
            .unwrap();
        let pts: Vec<DVec3> = mine.iter().filter(|x| x.0 == to).map(|x| x.1).collect();
        let gr = &cls.groups[g];
        if std::env::var("FE_SAG_DEBUG").is_ok() && matches!(gr.kind, Kind::Lump | Kind::Subframe) {
            for t in 0..cls.groups.len() {
                let tp: Vec<DVec3> = jp.iter().filter(|x| x.0 == g && x.1 == t).map(|x| x.2).collect();
                if !tp.is_empty() {
                    let cl: Vec<[f64; 3]> = cluster(&tp, 0.15).iter().map(|c| (*c * 1000.0).round().to_array().map(|v| v / 1000.0)).collect();
                    eprintln!("joins: {} cg {:?} to {} ({:?}, {} kg): {} points, clusters {:?}", gr.name, gr.cg, cls.groups[t].name, cls.groups[t].kind, cls.groups[t].mass_kg, tp.len(), cl);
                }
            }
        }
        let name = gr.name.clone();
        let tparts = cls.groups[to].parts.clone();
        let site = |kind: SiteKind, tag: &str, at: DVec3, fe: bool, out: &mut Vec<Site>| {
            let to_at = if fe { at } else { nearest_fe(s, &tparts, at) };
            out.push(Site { kind, g, to, at: at.to_array(), to_at: to_at.to_array(), name: format!("{name}_{tag}"), from_fe: fe });
        };
        let (lo, hi) = (gr.lo, gr.hi);
        let mid = 0.5 * (lo + hi);
        let ext = hi - lo;
        match gr.kind {
            Kind::Door | Kind::Hood | Kind::Trunk => {
                // the hinge edge: (axis, at the high end?) and the axis the two hinges split on
                let (ax, high, split) = match gr.kind {
                    Kind::Door => (2, true, 1),
                    Kind::Hood => (2, false, 0),
                    _ if ext.z >= ext.y => (2, true, 0),
                    _ => (1, true, 0),
                };
                let edge = if high { hi[ax] } else { lo[ax] };
                let opp = if high { lo[ax] } else { hi[ax] };
                let on_hinge = |p: &DVec3| (p[ax] > mid[ax]) == high;
                let hp: Vec<DVec3> = pts.iter().copied().filter(on_hinge).collect();
                let lp: Vec<DVec3> = pts.iter().copied().filter(|p| !on_hinge(p)).collect();
                let at_edge = |f: f64, e: f64| {
                    let mut q = mid;
                    q[ax] = e;
                    q[split] = lo[split] + f * ext[split];
                    if gr.kind == Kind::Door {
                        q.x = gr.cg.x;
                    }
                    nearest_fe(s, &gr.parts, q)
                };
                let cut = mid[split];
                let (a, b): (Vec<DVec3>, Vec<DVec3>) = hp.iter().copied().partition(|p| p[split] >= cut);
                let tags = if gr.kind == Kind::Door { ["hinge_u", "hinge_d"] } else { ["hinge_l", "hinge_r"] };
                let fs = if gr.kind == Kind::Door { [0.75, 0.3] } else { [0.85, 0.15] };
                for (k, set) in [a, b].iter().enumerate() {
                    if set.is_empty() {
                        site(SiteKind::Hinge, tags[k], at_edge(fs[k], edge), false, &mut out);
                    } else {
                        site(SiteKind::Hinge, tags[k], mean(set), true, &mut out);
                    }
                }
                if lp.is_empty() {
                    let f = if gr.kind == Kind::Door { 0.55 } else { 0.5 };
                    site(SiteKind::Latch, "latch", at_edge(f, opp), false, &mut out);
                } else {
                    site(SiteKind::Latch, "latch", mean(&lp), true, &mut out);
                }
            }
            Kind::Bumper => {
                // every cluster of its joins (beam bolts, cover clips), else two bolts
                let cl = cluster(&pts, BUMPER_CLUSTER_M);
                if cl.is_empty() {
                    let near_body = if gr.cg.z > 0.0 { lo.z } else { hi.z };
                    for (tag, sx) in [("bolt_l", 1.0), ("bolt_r", -1.0)] {
                        let q = DVec3::new(sx * 0.35 * ext.x, mid.y, near_body);
                        site(SiteKind::Bolt, tag, nearest_fe(s, &gr.parts, q), false, &mut out);
                    }
                } else {
                    for (k, c) in cl.iter().take(8).enumerate() {
                        site(SiteKind::Bolt, &format!("bolt_{}", k + 1), *c, true, &mut out);
                    }
                }
            }
            Kind::Lump | Kind::Subframe | Kind::Body | Kind::Frame => {
                // (a cab or a bed on its frame: its body mounts, rulebook §12.t)
                let sheet = matches!(gr.kind, Kind::Body | Kind::Frame);
                // `FE_MOUNT_CLUSTER_M=R` (unset by default: 0.15): a lump's join points within R
                // are one mount. An FE bolt is a few join points within a few centimetres, so
                // 0.15 m can merge two bolts (a rack's pair 13 cm apart) into one mount
                let lump_r = std::env::var("FE_MOUNT_CLUSTER_M").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.15);
                let r = if sheet { 0.2 } else { lump_r };
                let cl = cluster(&pts, r);
                if cl.is_empty() {
                    for (k, (sx, sz)) in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)].iter().enumerate() {
                        let q = DVec3::new(mid.x + sx * 0.5 * ext.x, lo.y, mid.z + sz * 0.5 * ext.z);
                        site(SiteKind::Mount, &format!("mount_{}", k + 1), q, false, &mut out);
                    }
                } else {
                    for (k, c) in cl.iter().take(8).enumerate() {
                        site(SiteKind::Mount, &format!("mount_{}", k + 1), *c, true, &mut out);
                    }
                    // Statics: mounts all to one side of the part's centre of mass hold it as
                    // a cantilever (the 2001 Taurus's engine cradle: bolted to the rails at
                    // its front, its rear on the engine's rear mount, parked 10 mm down). Its
                    // FE joins to a heavier lump then hold it too, as the FE model does.
                    let held = cl.iter().take(8);
                    let span = |a: usize| {
                        let (lo, hi) = held.clone().fold((f64::MAX, f64::MIN), |(l, h), c| (l.min(c[a]), h.max(c[a])));
                        gr.cg[a] >= lo - CANTILEVER && gr.cg[a] <= hi + CANTILEVER
                    };
                    // Its FE joins to another lump hold it too (rulebook P16), as the FE model
                    // joins them: a heavier lump when its own mounts do not span its centre
                    // of mass (above), and a lump that stands on its own mounts when it is
                    // lighter (a cradle under an engine, the roll restrictors on it: the 2020
                    // Rogue's engine pitched 2.4 mm on its three body mounts alone) or when
                    // this one does not stand (the 2012 Camry's engine: two joins to the body,
                    // three more to its cradle; a block on two points pivots about the line
                    // between them). Never both ways.
                    let me_stands = !sheet && cl.len() >= 3 && span(0) && span(2);
                    if !sheet {
                        let mut k = cl.len().min(8);
                        for t in 0..cls.groups.len() {
                            let tg = &cls.groups[t];
                            if t == g || cs.contains(&t) || tg.kind != Kind::Lump {
                                continue;
                            }
                            let heavier = tg.mass_kg > gr.mass_kg;
                            let cantilever = !(span(0) && span(2));
                            let on_it = stands(cls, &jp, t) && (!heavier || !me_stands);
                            if !(heavier && cantilever) && !on_it {
                                continue;
                            }
                            let tp: Vec<DVec3> = jp.iter().filter(|x| x.0 == g && x.1 == t).map(|x| x.2).collect();
                            for c in cluster(&tp, r).into_iter().take(4) {
                                k += 1;
                                out.push(Site { kind: SiteKind::Mount, g, to: t, at: c.to_array(), to_at: c.to_array(), name: format!("{name}_mount_{k}"), from_fe: true });
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Whether lump `t` stands on its own mounts: at least three FE mount points to its carrier
/// (the one with most) whose span holds its centre of mass (within [`CANTILEVER`]).
fn stands(cls: &Classification, jp: &[(usize, usize, DVec3)], t: usize) -> bool {
    let cs = carriers(cls, t);
    let Some(to) = cs.iter().copied().max_by_key(|&c| (jp.iter().filter(|x| x.0 == t && x.1 == c).count(), std::cmp::Reverse(c))) else { return false };
    let pts: Vec<DVec3> = jp.iter().filter(|x| x.0 == t && x.1 == to).map(|x| x.2).collect();
    let cl: Vec<DVec3> = cluster(&pts, 0.15).into_iter().take(8).collect();
    let cg = cls.groups[t].cg;
    let span = |a: usize| {
        let (lo, hi) = cl.iter().fold((f64::MAX, f64::MIN), |(l, h), c| (l.min(c[a]), h.max(c[a])));
        cg[a] >= lo - CANTILEVER && cg[a] <= hi + CANTILEVER
    };
    cl.len() >= 3 && span(0) && span(2)
}

/// Points clustered within `r` (greedy, in order; largest clusters first).
pub fn cluster(pts: &[DVec3], r: f64) -> Vec<DVec3> {
    let mut cl: Vec<(Vec<DVec3>, DVec3)> = Vec::new();
    for &p in pts {
        if let Some(c) = cl.iter_mut().find(|c| c.1.distance(p) <= r) {
            c.0.push(p);
            c.1 = mean(&c.0);
        } else {
            cl.push((vec![p], p));
        }
    }
    cl.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    cl.into_iter().map(|c| c.1).collect()
}

/// Up to `n` of `targets` beamed from `f`, spanning three directions (see the module docs).
pub fn spread_pick(d: &Draft, f: usize, targets: &[usize], n: usize, reach: f64, min_len: f64) -> Vec<usize> {
    spread_pick_from(d, f, targets, n, reach, min_len, None)
}

/// [`spread_pick`] whose first pick is the one most along `first` per unit length (when
/// given) rather than the nearest.
pub fn spread_pick_from(d: &Draft, f: usize, targets: &[usize], n: usize, reach: f64, min_len: f64, first: Option<DVec3>) -> Vec<usize> {
    spread_around(d, f, targets, n, reach, min_len, first, None)
}

// Measure the reach of a bracket from its receiver, independently of
// the free length of each connector. Preserve directional support.
fn spread_around(d: &Draft, f: usize, targets: &[usize], n: usize, reach: f64, min_len: f64, first: Option<DVec3>, receiver: Option<DVec3>) -> Vec<usize> {
    let pf = d.p(f);
    let mut reach = reach;
    loop {
        let mut cand: Vec<(f64, usize)> = targets
            .iter()
            .filter(|&&t| t != f && !d.has(f, t))
            .map(|&t| (d.p(t).distance(pf), t))
            .filter(|&(l, _)| l >= min_len && l <= reach)
            .collect();
        cand.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        if cand.len() >= n || reach > 1.3 {
            let mut out: Vec<usize> = Vec::new();
            let dir = |t: usize| (d.p(t) - pf).normalize();
            while out.len() < n && out.len() < cand.len() {
                let score = |t: usize, l: f64| -> f64 {
                    let u = dir(t);
                    let s = match out.len() {
                        0 => first.map_or(1.0, |v| u.dot(v).max(0.0)),
                        1 => u.cross(dir(out[0])).length(),
                        _ => {
                            let nrm = dir(out[0]).cross(dir(out[1])).normalize_or_zero();
                            u.dot(nrm).abs()
                        }
                    };
                    s / (0.2 + l) * receiver.map_or(1., |q| footprint(d.p(t).distance(q)))
                };
                let best = cand
                    .iter()
                    .filter(|c| !out.contains(&c.1))
                    .max_by(|a, b| score(a.1, a.0).total_cmp(&score(b.1, b.0)).then(b.1.cmp(&a.1)))
                    .map(|c| c.1)
                    .unwrap();
                out.push(best);
            }
            return out;
        }
        reach *= 1.5;
    }
}

/// The group's `k` nodes nearest `p` (rigidifiers left out).
fn nearest_nodes(d: &Draft, g: usize, p: DVec3, k: usize) -> Vec<usize> {
    let mut v: Vec<(f64, usize)> = d.of(g).into_iter().filter(|&i| !d.rigid.contains(&i) && !super::mass::is_lump_centre(d, i)).map(|i| (d.p(i).distance(p), i)).collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    v.into_iter().take(k).map(|x| x.1).collect()
}

/// (nodes held, targets each, yield, break, kind) for a site.
fn spec(d: &Draft, site: &Site) -> (usize, usize, f64, f64, BeamKind, BeamRole) {
    let k = d.groups[site.g].kind;
    let normal = BeamKind::Normal;
    match (k, site.kind) {
        (Kind::Door, SiteKind::Hinge) => (3, 3, 16e3, 40e3, normal, BeamRole::Hinge),
        (Kind::Door, _) => (2, 3, 20e3, 50e3, normal, BeamRole::Latch),
        (Kind::Hood, SiteKind::Hinge) => (2, 3, 16e3, 40e3, normal, BeamRole::Hinge),
        (Kind::Hood, _) => (2, 3, 12e3, 30e3, normal, BeamRole::Latch),
        (Kind::Trunk, SiteKind::Hinge) => (2, 3, 10e3, 25e3, normal, BeamRole::Hinge),
        (Kind::Trunk, _) => (2, 3, 18e3, 45e3, normal, BeamRole::Latch),
        // the beam's bolts: their proof load along the car per site, set in `build` once the
        // site's beams are made; the cover's clips (rulebook P3)
        (Kind::Bumper, _) if super::bumper::is_beam(&d.groups[site.g].name) => (3, 3, super::bumper::BOLT_PROOF_N, super::bumper::BOLT_PROOF_N * super::bumper::BOLT_ULTIMATE, normal, BeamRole::Mount),
        (Kind::Bumper, _) => (3, 3, super::bumper::COVER_CLIP[0], super::bumper::COVER_CLIP[1], normal, BeamRole::Mount),
        (Kind::Subframe, _) => (2, 3, 157e3, 400e3, normal, BeamRole::Mount),
        (Kind::Body | Kind::Frame, _) => (3, 3, 100e3, 200e3, normal, BeamRole::Mount),
        (Kind::Lump, _) if d.groups[site.g].name == "engine" => (2, 3, 30e3, 90e3, BeamKind::Normal, BeamRole::Mount),
        // `FE_SUBFRAME_LUMP_MOUNTS=1` (off by default): a lump that is a subframe (named so: a
        // kit's fitted cradle, a converted car's subframe the classifier filed as a lump) is
        // bolted as the subframe slot is, not on a trim lump's 12 kN mounts
        (Kind::Lump, _) if subframe_lump_mounts() && d.groups[site.g].name.contains("subframe") => (2, 3, 157e3, 400e3, normal, BeamRole::Mount),
        _ => (2, 3, 12e3, 45e3, normal, BeamRole::Mount),
    }
}

/// Every site's beams, the seals and the lump stops.
pub fn build(d: &mut Draft, sites: &[Site]) {
    build_with_groups(d, sites, std::env::var("FE_LOCAL_BUMPER_GROUPS").as_deref() == Ok("1"), false, &[]);
}

pub(super) fn build_with_groups(d: &mut Draft, sites: &[Site], local: bool, local_cover: bool, upper: &[upper::Fan]) {
    let start = d.beams.len();
    let local_latch = latch::enabled();
    let local_hinge = std::env::var("FE_HOOD_LOCAL_FOLD").as_deref() == Ok("1");
    for (site, fan) in upper::order(sites, upper) {
        let (nf, nt, y, br, kind, role) = spec(d, site);
        if matches!(d.groups[site.g].kind, Kind::Lump | Kind::Subframe) {
            lump_mount(d, site, nf, nt, y, br, kind, role);
            continue;
        }
        let at = DVec3::from_array(site.at);
        let mut from = nearest_nodes(d, site.g, at, nf);
        // The second support can be a full row behind the striker. Clamping
        // that row to the radiator support prevents the first fold rotating.
        if local_latch && latch::applies(d, site) {
            latch::select(d, site, &mut from);
        }
        if local_hinge && site.from_fe && site.kind == SiteKind::Hinge && d.groups[site.g].kind == Kind::Hood {
            latch::hinge(d, at, &mut from);
        }
        let targets: Vec<usize> = d.of(site.to).into_iter().filter(|i| !d.rigid.contains(i)).collect();
        let near_to = DVec3::from_array(site.to_at);
        // the carrier's nodes near its own side of the site first
        let mut ts = targets.clone();
        ts.sort_by(|&a, &b| d.p(a).distance(near_to).total_cmp(&d.p(b).distance(near_to)).then(a.cmp(&b)));
        ts.truncate(12);
        if site.from_fe && d.groups[site.g].name == "bumper_beam_F"
            && std::env::var("FE_RAIL_CRUSH").as_deref() == Ok("1")
        {
            rail::select(d, near_to, &from, &mut ts, nt);
        }
        if local_cover {
            super::bumper::release::select(d, site, &mut from, &mut ts);
        }
        if let Some(fan) = fan {
            from = vec![fan.source];
            ts = fan.targets.to_vec();
        }
        let first = d.beams.len();
        for f in from {
            let anchors = if local_latch && latch::applies(d, site) && latch::receiver_enabled() {
                latch::anchors(d, site, f, &ts, nt)
            } else {
                spread_pick(d, f, &ts, nt, 0.6, MIN_BEAM)
            };
            for t in anchors {
                let k = (d.groups[site.g].name == "engine").then_some(5e5);
                d.beam(DBeam { a: f, b: t, group: site.g, kind: kind.clone(), role, yield_n: Some(y), break_n: Some(br), k, break_group: Some(site.name.clone()) });
            }
        }
        if super::bumper::is_beam(&d.groups[site.g].name) {
            // the bolts' proof load along the car, shared by the site's beams by their |cos|
            let along: f64 = (first..d.beams.len()).map(|j| (d.p(d.beams[j].b) - d.p(d.beams[j].a)).normalize().z.abs()).sum();
            for j in first..d.beams.len() {
                d.beams[j].yield_n = Some(y / along.max(1.0));
                d.beams[j].break_n = Some(br / along.max(1.0));
            }
        }
    }
    // rulebook N13: a centre-plane site's nearest nodes tie between a node and its image (the
    // lower index won): each hardware beam's image too, before the seals take any pair
    let first_image = d.beams.len();
    d.mirror_beams(start);
    if local {
        local_bumper_groups(&mut d.beams[first_image..], sites);
    }
    stops(d, sites);
}

/// A numbered bolt has no left/right suffix for `mirror_name` to exchange. Copying the
/// name would make one clip's failure release the opposite corner as well. Match the
/// reflected site to the nearest real clip on that assembly using the same clustering
/// rule as `sites`. A central site can match itself. An unmatched image gets a separate
/// release signal. Only the links added by symmetry participate here.
fn local_bumper_groups(images: &mut [DBeam], sites: &[Site]) {
    for b in images {
        let Some(name) = &b.break_group else { continue };
        let Some(site) = sites.iter().find(|s| s.kind == SiteKind::Bolt && s.name == *name && s.g == b.group) else { continue };
        if !site.from_fe {
            // The fallback pair has explicit _l / _r names, already exchanged.
            continue;
        }
        let mut p = DVec3::from_array(site.at);
        p.x = -p.x;
        let dist = |s: &Site| p.distance_squared(DVec3::from_array(s.at));
        let target = sites.iter()
            .filter(|s| s.kind == site.kind && s.g == site.g && s.to == site.to && dist(s) <= BUMPER_CLUSTER_M.powi(2))
            .min_by(|a, b| dist(a).total_cmp(&dist(b)));
        b.break_group = Some(target.map_or_else(|| format!("{name}_mirror"), |s| s.name.clone()));
    }
}

/// A lump's mount (rulebook P16). The bracket as for any part: the lump's `nf` nodes nearest
/// the FE join, each beamed to `nt` carrier nodes spanning three directions (`spread_pick`).
/// Then the lump's centre node (most of its mass: a block's light corners hold it up only
/// through beams their own node budget keeps soft, `mass::lump_frame`) tied to the carrier
/// node near the mount that lies most above or below it (the most vertical beam: a horizontal
/// one holds nothing up).
#[allow(clippy::too_many_arguments)]
fn lump_mount(d: &mut Draft, site: &Site, nf: usize, nt: usize, y: f64, br: f64, kind: BeamKind, role: BeamRole) {
    let (g, first) = (site.g, d.beams.len());
    let k = (d.groups[g].name == "engine").then_some(5e5);
    let from = nearest_nodes(d, g, DVec3::from_array(site.at), nf);
    let near_to = DVec3::from_array(site.to_at);
    let mut ts: Vec<usize> = d.of(site.to).into_iter().filter(|i| !d.rigid.contains(i)).collect();
    ts.sort_by(|&a, &b| d.p(a).distance(near_to).total_cmp(&d.p(b).distance(near_to)).then(a.cmp(&b)));
    ts.truncate(12);
    let rack = super::kit_car::contact_skin::fit::rack(d, site, nf * nt);
    let (from, nt, first_dir) = rack.map_or((from, nt, None), |nodes| (nodes, 1, Some(DVec3::Y)));
    let local = local_receiver(site, &d.groups[g].name, std::env::var("FE_ENGINE_FOOTPRINT").as_deref().unwrap_or(""));
    for f in from {
        for t in spread_around(d, f, &ts, nt, 0.6, MIN_BEAM, first_dir, local.then_some(near_to)) {
            d.beam(DBeam { a: f, b: t, group: g, kind: kind.clone(), role, yield_n: Some(y), break_n: Some(br), k, break_group: Some(site.name.clone()) });
        }
    }
    if let Some(centre) = d.of(g).into_iter().find(|&i| super::mass::is_lump_centre(d, i)) {
        centre_beam(d, site, centre, &ts, (y, br, k), kind, role, local);
    }
    if super::mount_share::on(&d.groups[g].name) {
        super::mount_share::share(d, first);
    }
}

// Opt-in by source join for one-at-a-time checks, or "1" for all
// authored engine sites. Unlocated fallback mounts have no receiver.
fn local_receiver(site: &Site, part: &str, control: &str) -> bool {
    site.from_fe && part == "engine" && !control.is_empty() && (control == "1" || control == site.name)
}

// Use the default spatial scale of the hardware cluster. This is an
// authoring preference only. Never scale a spring, force or break limit.
fn footprint(distance: f64) -> f64 {
    1. / (1. + (distance / 0.15).powi(2))
}

/// [`lump_mount`]'s beam from the lump's centre node to the carrier node near the mount that
/// lies most above or below it.
fn centre_beam(d: &mut Draft, site: &Site, centre: usize, ts: &[usize], (y, br, k): (f64, f64, Option<f64>), kind: BeamKind, role: BeamRole, local: bool) {
    let (g, near_to) = (site.g, DVec3::from_array(site.to_at));
    let pc = d.p(centre);
    let vert = |c: usize| {
        let weight = if local { footprint(d.p(c).distance(near_to)) } else { 1. };
        (pc - d.p(c)).normalize_or_zero().y.abs() * weight
    };
    let best = ts
        .iter()
        .copied()
        .filter(|&c| !d.has(c, centre) && (MIN_BEAM..=1.3).contains(&d.p(c).distance(pc)))
        .max_by(|&a, &b| vert(a).total_cmp(&vert(b)).then(d.p(b).distance(near_to).total_cmp(&d.p(a).distance(near_to))).then(b.cmp(&a)));
    if let Some(c) = best {
        d.beam(DBeam { a: centre, b: c, group: g, kind, role, yield_n: Some(y), break_n: Some(br), k, break_group: Some(site.name.clone()) });
    }
}

/// SUPPORT share of all beams the car is built to (rulebook B12: 7-11 %, the study's target).
pub const SUPPORT_SHARE: f64 = 0.09;
/// A closure's seals (P6: 4-30 a door): at least [`SEALS_MIN`] when made, at most
/// [`SEALS_MAX`] with the share's top-up, two a node, within [`SEAL_REACH`].
pub const SEALS_MAX: usize = 30;
pub const SEALS_MIN: usize = 8;
/// The rulebook's 0.30 m is the sedan's, whose openings carry edge nodes 0.22 m apart; a
/// converted body's nodes are its members' (0.3-0.5 m apart), so a seal reaches the
/// opening's nearest member nodes: the hardware's reach (m).
pub const SEAL_REACH: f64 = 0.6;
/// Engine stops a block node (P8: 40-50 for the block's 8; at least 36).
pub const ENGINE_STOPS: usize = 5;
/// The engine's stops at most when the SUPPORT share tops up with them (P8: 40-50 for the block).
pub const ENGINE_STOPS_MOST: usize = 50;

/// Candidate push-only pairs from `own` to `targets`: up to `per` each, nearest first, within
/// `reach` (with `grow`, grown 1.5 x up to 1.35 m until each node has `per`: an engine block
/// stands farther from what it meets than a seal's lips; a seal never: a long push-only beam
/// across a door pushed the Yaris's rear doors 95 mm out parked), sorted by length.
fn stop_pairs(d: &Draft, own: &[usize], targets: &[usize], per: usize, reach: f64, grow: bool) -> Vec<(f64, usize, usize)> {
    let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
    for &f in own {
        let mut r = reach;
        loop {
            let mut c: Vec<(f64, usize)> = targets.iter().filter(|&&t| !d.has(f, t)).map(|&t| (d.len(f, t), t)).filter(|x| x.0 >= MIN_BEAM && x.0 <= r).collect();
            c.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            if c.len() >= per || r > 1.3 || !grow {
                pairs.extend(c.into_iter().take(per).map(|(l, t)| (l, f, t)));
                break;
            }
            r *= 1.5;
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    pairs
}

/// `FE_SEAL_INWARD=1` (off by default): a closure's seals stand for the closure bearing on its
/// opening's flange, so each is made only along the closure's inward direction (a door: toward
/// the car's centre line; a hood or lid: down), within [`SEAL_INWARD_COS`] of it. Nearest
/// first, a seal often ran up or along the opening (a front door's lower rear corner had three
/// seals at most 0.51 inward, the rest across or outward): a compression-only beam resists only
/// along its line, so once the corner had moved 10 cm in, each seal stretched and went slack,
/// and in a 32 km/h pole that corner went 43 cm further in than the body beside it.
/// `FE_SUBFRAME_LUMP_MOUNTS=1` (off by default): see [`spec`].
pub fn subframe_lump_mounts() -> bool {
    std::env::var("FE_SUBFRAME_LUMP_MOUNTS").is_ok_and(|v| v == "1")
}

pub fn seal_inward() -> bool {
    std::env::var("FE_SEAL_INWARD").is_ok_and(|v| v == "1")
}
/// Isolate hood bearing geometry without changing door or deck-lid seal policy.
pub(super) fn hood_inward() -> bool {
    std::env::var("FE_SEAL_INWARD").as_deref() == Ok("hood")
}
/// Least cosine between a seal and its closure's inward direction under `FE_SEAL_INWARD`.
pub const SEAL_INWARD_COS: f64 = 0.5;

/// A closure's seal candidates: [`stop_pairs`], kept to the inward ones under `FE_SEAL_INWARD`.
fn seal_pairs(d: &Draft, g: usize, own: &[usize], targets: &[usize], per: usize) -> Vec<(f64, usize, usize)> {
    if !seal_inward() {
        return stop_pairs(d, own, targets, per, SEAL_REACH, false);
    }
    let door = d.groups[g].kind == Kind::Door;
    let inward = |f: usize, t: usize| {
        let (p, q) = (d.p(f), d.p(t));
        let n = if door { DVec3::new(-p.x.signum(), 0.0, 0.0) } else { DVec3::new(0.0, -1.0, 0.0) };
        (q - p).normalize_or_zero().dot(n) >= SEAL_INWARD_COS
    };
    let wide = stop_pairs(d, own, targets, targets.len(), SEAL_REACH, false);
    let mut took: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    wide.into_iter()
        .filter(|&(_, f, t)| inward(f, t))
        .filter(|&(_, f, _)| {
            let c = took.entry(f).or_insert(0);
            *c += 1;
            *c <= per
        })
        .collect()
}

fn support(d: &mut Draft, g: usize, f: usize, t: usize, k: Option<f64>) -> bool {
    d.beam(DBeam { a: f, b: t, group: g, kind: BeamKind::Support, role: BeamRole::Stop, yield_n: None, break_n: None, k, break_group: None })
}

/// Seals (closures to their carrier), engine stops (P8) and lump stops: SUPPORT beams, push
/// only, engaging at their rest length (where the parts meet now).
fn stops(d: &mut Draft, sites: &[Site]) {
    let mut done: Vec<usize> = Vec::new();
    for site in sites {
        if done.contains(&site.g) {
            continue;
        }
        done.push(site.g);
        let k = d.groups[site.g].kind;
        let mut targets: Vec<usize> = d.of(site.to).into_iter().filter(|i| !d.rigid.contains(i)).collect();
        let mut own: Vec<usize> = d.of(site.g).into_iter().filter(|i| !d.rigid.contains(i)).collect();
        if matches!(k, Kind::Lump | Kind::Subframe) {
            // a lump's stops from its 8 corners (its real extent; `mass::lump_frame`)
            own.truncate(8);
        }
        let (per, reach, cap, kreq) = match k {
            Kind::Door | Kind::Hood | Kind::Trunk => (2, SEAL_REACH, SEALS_MIN, None),
            Kind::Lump if d.groups[site.g].name == "engine" => {
                // what the block meets: its carrier and the body
                if site.to != 0 {
                    targets.extend(d.of(0).into_iter().filter(|i| !d.rigid.contains(i)));
                }
                (ENGINE_STOPS, 0.6, usize::MAX, Some(1e6))
            }
            Kind::Lump | Kind::Subframe => (2, 0.6, usize::MAX, Some(1e6)),
            _ => continue,
        };
        let mut n = 0;
        let grow = d.groups[site.g].name == "engine";
        let pairs = if matches!(k, Kind::Door | Kind::Hood | Kind::Trunk) { seal_pairs(d, site.g, &own, &targets, per) } else { stop_pairs(d, &own, &targets, per, reach, grow) };
        for (_, f, t) in pairs {
            if n >= cap {
                break;
            }
            n += support(d, site.g, f, t, kreq) as usize;
        }
    }
}

/// The SUPPORT share by construction (rulebook B12), once every other beam is made: more
/// seals on each closure and bumper (up to [`SEALS_MAX`], nearest pairs first, the parts in
/// turn) until SUPPORT is [`SUPPORT_SHARE`] of the beams. Returns the share reached.
pub fn support_share(d: &mut Draft, sites: &[Site], topup: bool) -> f64 {
    let count = |d: &Draft| d.beams.iter().filter(|b| b.kind == BeamKind::Support).count();
    let want = |d: &Draft| (SUPPORT_SHARE * (d.beams.len() - count(d)) as f64 / (1.0 - SUPPORT_SHARE)).ceil() as usize;
    let mut parts: Vec<(usize, usize)> = Vec::new();
    for st in sites {
        if matches!(d.groups[st.g].kind, Kind::Door | Kind::Hood | Kind::Trunk | Kind::Bumper) && !parts.iter().any(|x| x.0 == st.g) {
            parts.push((st.g, st.to));
        }
    }
    let mut queues: Vec<(usize, Vec<(f64, usize, usize)>, usize, usize, Option<f64>)> = parts
        .iter()
        .map(|&(g, to)| {
            let own: Vec<usize> = d.of(g).into_iter().filter(|i| !d.rigid.contains(i)).collect();
            let targets: Vec<usize> = d.of(to).into_iter().filter(|i| !d.rigid.contains(i)).collect();
            let have = d.beams.iter().filter(|b| b.group == g && b.kind == BeamKind::Support).count();
            let pairs = if matches!(d.groups[g].kind, Kind::Door | Kind::Hood | Kind::Trunk) { seal_pairs(d, g, &own, &targets, 2) } else { stop_pairs(d, &own, &targets, 2, SEAL_REACH, false) };
            (g, pairs, have, SEALS_MAX, None)
        })
        .collect();
    // then the engine's stops, up to P8's most (50 for the block's 8 nodes): what the block meets
    // (its carrier and the body), nearest pairs first. A light lump riding as mass (rulebook
    // P17) has no stops of their own, which held the 2007 Silverado's share at 8.1 % before
    // (6.9 % without them, the closures' seals at their most)
    // (only when light lumps ride: alone it created 1.3 J in one of four Camry S11 runs)
    let engine_topup = topup && !std::env::var("FE_ENGINE_STOP_TOPUP").is_ok_and(|v| v == "0");
    if let Some(site) = sites.iter().find(|st| engine_topup && d.groups[st.g].name == "engine") {
        let g = site.g;
        let own: Vec<usize> = d.of(g).into_iter().filter(|i| !d.rigid.contains(i)).take(8).collect();
        let mut targets: Vec<usize> = d.of(site.to).into_iter().filter(|i| !d.rigid.contains(i)).collect();
        if site.to != 0 {
            targets.extend(d.of(0).into_iter().filter(|i| !d.rigid.contains(i)));
        }
        let have = d.beams.iter().filter(|b| b.group == g && b.kind == BeamKind::Support).count();
        queues.push((g, stop_pairs(d, &own, &targets, ENGINE_STOPS_MOST / 8 + 1, 0.6, true), have, ENGINE_STOPS_MOST, Some(1e6)));
    }
    let mut progress = true;
    while count(d) < want(d) && progress {
        progress = false;
        for k in 0..queues.len() {
            if count(d) >= want(d) {
                break;
            }
            if queues[k].2 >= queues[k].3 {
                continue;
            }
            while !queues[k].1.is_empty() {
                let (_, f, t) = queues[k].1.remove(0);
                let twin_full = d.mirror(f).and_then(|mf| queues.iter().position(|q| q.0 == d.nodes[mf].group)).is_some_and(|j| j != k && queues[j].2 >= queues[j].3);
                if !twin_full && support(d, queues[k].0, f, t, queues[k].4) {
                    queues[k].2 += 1;
                    progress = true;
                    // `mirror_beams` gives its twin its image later: counted there now, so
                    // neither passes SEALS_MAX (the Silverado's front doors had 31)
                    if let (Some(mf), Some(mt)) = (d.mirror(f), d.mirror(t)) {
                        if let Some(j) = queues.iter().position(|q| q.0 == d.nodes[mf].group).filter(|&j| j != k) {
                            if !d.has(mf, mt) {
                                queues[j].2 += 1;
                            }
                        }
                    }
                    break;
                }
            }
        }
    }
    count(d) as f64 / d.beams.len().max(1) as f64
}

/// A stop's gap may leave it at least this share of its length (JBeam precompression floor).
pub const PRECOMP_MIN: f64 = 0.1;
/// The triangle grid's cell (m) for the stops' clearances.
const TRI_CELL: f64 = 0.1;

/// What the stops were given after the strengths (rulebook P8, Y11).
#[derive(Clone, Debug, Default, Serialize)]
pub struct StopReport {
    pub group: String,
    pub stops: usize,
    /// Gap p50, least, most (m): the FE clearance along each stop's line.
    pub gap_m: [f64; 3],
    /// Stops whose gap was cut to leave PRECOMP_MIN of the length.
    pub floored: usize,
    /// Yield p50 (N): no harder than the strongest beam at its weaker end (Y11); stops with none.
    pub yield_n_p50: f64,
    pub unyielded: usize,
}

/// After the strengths: the bumpers' yields ([`super::bumper`]), each lump stop's gap and
/// every lump stop's and bumper seal's yield.
#[derive(Clone, Debug, Default, Serialize)]
pub struct FrontReport {
    pub bumpers: Vec<super::bumper::BumperReport>,
    pub stops: Vec<StopReport>,
}

/// Triangles near the lumps, in a grid by centroid.
struct Tris<'a> {
    s: &'a Summary,
    tri_part: Vec<u32>,
    cells: std::collections::HashMap<[i32; 3], Vec<u32>>,
}

fn cell(p: DVec3) -> [i32; 3] {
    let q = (p / TRI_CELL).floor();
    [q.x as i32, q.y as i32, q.z as i32]
}

impl<'a> Tris<'a> {
    fn new(s: &'a Summary, cls: &Classification, boxes: &[(DVec3, DVec3)]) -> Tris<'a> {
        let mut tri_part = vec![u32::MAX; s.tris.len()];
        for pi in 0..s.model.parts.len() {
            let ok = s.model.parts[pi].excluded.is_none() && !matches!(cls.host[pi], Host::None | Host::Wheel(_));
            for t in s.part_tris(pi) {
                if ok {
                    tri_part[t] = pi as u32;
                }
            }
        }
        let mut cells: std::collections::HashMap<[i32; 3], Vec<u32>> = Default::default();
        for (t, tri) in s.tris.iter().enumerate() {
            if tri_part[t] == u32::MAX {
                continue;
            }
            let c = (s.pos(tri[0] as usize) + s.pos(tri[1] as usize) + s.pos(tri[2] as usize)) / 3.0;
            if boxes.iter().any(|(lo, hi)| c.cmpge(*lo).all() && c.cmple(*hi).all()) {
                cells.entry(cell(c)).or_default().push(t as u32);
            }
        }
        Tris { s, tri_part, cells }
    }
    /// Where the line p + s u (s in [s0, s1]) crosses a triangle: (s, part), by s.
    fn hits(&self, p: DVec3, u: DVec3, s0: f64, s1: f64) -> Vec<(f64, usize)> {
        let mut seen: std::collections::HashSet<[i32; 3]> = Default::default();
        let mut out = Vec::new();
        let n = ((s1 - s0) / (0.5 * TRI_CELL)).ceil().max(1.0) as i32;
        for k in 0..=n {
            let c = cell(p + u * (s0 + (s1 - s0) * k as f64 / n as f64));
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let key = [c[0] + dx, c[1] + dy, c[2] + dz];
                        if !seen.insert(key) {
                            continue;
                        }
                        for &t in self.cells.get(&key).into_iter().flatten() {
                            let v = self.s.tris[t as usize].map(|i| self.s.pos(i as usize));
                            // Moller-Trumbore
                            let (e1, e2) = (v[1] - v[0], v[2] - v[0]);
                            let h = u.cross(e2);
                            let a = e1.dot(h);
                            if a.abs() < 1e-12 {
                                continue;
                            }
                            let f = 1.0 / a;
                            let sv = p - v[0];
                            let bu = f * sv.dot(h);
                            if !(0.0..=1.0).contains(&bu) {
                                continue;
                            }
                            let q = sv.cross(e1);
                            let bv = f * u.dot(q);
                            if bv < 0.0 || bu + bv > 1.0 {
                                continue;
                            }
                            let st = f * e2.dot(q);
                            if st >= s0 && st <= s1 {
                                out.push((st, self.tri_part[t as usize] as usize));
                            }
                        }
                    }
                }
            }
        }
        out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        out
    }
}

/// A lump stop's gap (m): the FE clearance along its line from the lump's real surface (its
/// parts and the trim it carries) to the first surface of the group its other node is on,
/// less the solid length of what lies between (each shell crossed: its gauge, fully
/// compacted; a solid: its chord).
fn stop_gap(tris: &Tris, cls: &Classification, d: &Draft, f: usize, t: usize) -> f64 {
    let (p, q) = (d.p(f), d.p(t));
    let l = p.distance(q);
    let u = (q - p) / l;
    let (gl, gt) = (d.nodes[f].group, d.nodes[t].group);
    let hits = tris.hits(p, u, -0.3, l + 0.05);
    let mine = |pi: usize| cls.host[pi] == Host::Group(gl);
    let theirs = |pi: usize| cls.host[pi] == Host::Group(gt);
    let s_lump = hits.iter().filter(|h| mine(h.1) && h.0 <= l).map(|h| h.0).fold(f64::MIN, f64::max);
    let s_lump = if s_lump == f64::MIN { 0.0 } else { s_lump };
    let s_hit = hits.iter().filter(|h| theirs(h.1) && h.0 > s_lump).map(|h| h.0).fold(l, f64::min);
    let mut solid = 0.0;
    let mut chords: std::collections::BTreeMap<usize, (f64, f64)> = Default::default();
    for &(st, pi) in hits.iter().filter(|h| h.0 > s_lump && h.0 < s_hit && !mine(h.1) && !theirs(h.1)) {
        let fp = &tris.s.model.parts[pi];
        if fp.kind == "solid" {
            let e = chords.entry(pi).or_insert((st, st));
            e.0 = e.0.min(st);
            e.1 = e.1.max(st);
        } else {
            solid += fp.thickness_m.unwrap_or(0.0);
        }
    }
    solid += chords.values().map(|c| c.1 - c.0).sum::<f64>();
    (s_hit - s_lump - solid).max(0.0)
}

/// The strongest plain beam's yield at node `n` in its own group (N).
fn strongest_at(d: &Draft, n: usize) -> Option<f64> {
    let g = d.nodes[n].group;
    d.beams
        .iter()
        .filter(|b| (b.a == n || b.b == n) && b.group == g && b.kind == BeamKind::Normal && matches!(b.role, BeamRole::Structure | BeamRole::Panel | BeamRole::Brace))
        .filter_map(|b| b.yield_n)
        .fold(None, |m: Option<f64>, y| Some(m.map_or(y, |m| m.max(y))))
}

/// Once every yield is set: the bumpers' yields, each lump stop's gap as its precompression
/// (1 - gap / L, rulebook P8), and every lump stop's and bumper seal's yield (Y11).
pub fn after_strength(d: &mut Draft, s: &Summary, cls: &Classification, index: &super::cut::CutIndex) -> FrontReport {
    let mut rep = FrontReport { bumpers: super::bumper::assign(d, s, cls, index), ..Default::default() };
    let boxes: Vec<(DVec3, DVec3)> = (0..d.groups.len())
        .filter(|&g| matches!(d.groups[g].kind, Kind::Lump | Kind::Subframe))
        .filter_map(|g| {
            let ns = d.of(g);
            let lo = ns.iter().map(|&i| d.p(i)).fold(DVec3::splat(f64::MAX), DVec3::min);
            let hi = ns.iter().map(|&i| d.p(i)).fold(DVec3::splat(f64::MIN), DVec3::max);
            (!ns.is_empty()).then(|| (lo - DVec3::splat(1.6), hi + DVec3::splat(1.6)))
        })
        .collect();
    let tris = Tris::new(s, cls, &boxes);
    for g in 0..d.groups.len() {
        let k = d.groups[g].kind;
        let stops: Vec<usize> = (0..d.beams.len()).filter(|&j| d.beams[j].group == g && d.beams[j].kind == BeamKind::Support && d.beams[j].role == BeamRole::Stop).collect();
        if stops.is_empty() || !matches!(k, Kind::Lump | Kind::Subframe | Kind::Bumper) {
            continue;
        }
        let mut sr = StopReport { group: d.groups[g].name.clone(), stops: stops.len(), ..Default::default() };
        let (mut gaps, mut ys) = (Vec::new(), Vec::new());
        for j in stops {
            let (a, b) = (d.beams[j].a, d.beams[j].b);
            // the held end and the end it bears on
            let (f, t) = if d.nodes[a].group == g { (a, b) } else { (b, a) };
            if matches!(k, Kind::Lump | Kind::Subframe) {
                let l = d.len(f, t);
                let mut gap = stop_gap(&tris, cls, d, f, t);
                if gap > (1.0 - PRECOMP_MIN) * l {
                    gap = (1.0 - PRECOMP_MIN) * l;
                    sr.floored += 1;
                }
                gaps.push(gap);
                d.precomp.insert(j, 1.0 - gap / l);
            }
            // Y11: no harder than the strongest beam at its weaker end (a lump's own beams
            // never yield: the body's end)
            let y = match (strongest_at(d, f), strongest_at(d, t)) {
                (Some(x), Some(z)) => Some(x.min(z)),
                (x, z) => x.or(z),
            };
            match y {
                Some(y) => {
                    d.beams[j].yield_n = Some(y);
                    ys.push(y);
                }
                None => sr.unyielded += 1,
            }
        }
        gaps.sort_by(|a, b| a.total_cmp(b));
        if !gaps.is_empty() {
            sr.gap_m = [gaps[gaps.len() / 2], gaps[0], gaps[gaps.len() - 1]];
        }
        ys.sort_by(|a, b| a.total_cmp(b));
        sr.yield_n_p50 = ys.get(ys.len() / 2).copied().unwrap_or(0.0);
        rep.stops.push(sr);
    }
    rep
}

#[cfg(test)]
mod bumper_tests;
