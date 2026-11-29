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

/// FE join points between two groups' parts: (held, carrier, point).
fn join_points(s: &Summary, cls: &Classification) -> Vec<(usize, usize, DVec3)> {
    let mut out = Vec::new();
    for j in &s.model.joins {
        let (Some(&a), Some(&b)) = (s.part_index.get(&j.a), s.part_index.get(&j.b)) else { continue };
        let (Host::Group(ga), Host::Group(gb)) = (cls.host[a], cls.host[b]) else { continue };
        if ga == gb {
            continue;
        }
        for p in &j.points_m {
            out.push((ga, gb, DVec3::from_array(*p)));
            out.push((gb, ga, DVec3::from_array(*p)));
        }
    }
    out
}

/// The groups a group may hang on.
fn carriers(cls: &Classification, g: usize) -> Vec<usize> {
    let k = cls.groups[g].kind;
    (0..cls.groups.len())
        .filter(|&t| {
            let tk = cls.groups[t].kind;
            match k {
                Kind::Door | Kind::Hood | Kind::Trunk | Kind::Bumper => matches!(tk, Kind::Body | Kind::Frame),
                Kind::Lump => matches!(tk, Kind::Body | Kind::Frame | Kind::Subframe),
                Kind::Subframe => matches!(tk, Kind::Body | Kind::Frame),
                Kind::Body => tk == Kind::Frame,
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
    let jp = join_points(s, cls);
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
                let cl = cluster(&pts, 0.2);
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
            Kind::Lump | Kind::Subframe | Kind::Body => {
                let r = if gr.kind == Kind::Body { 0.2 } else { 0.15 };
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
                    if gr.kind != Kind::Body && !(span(0) && span(2)) {
                        let mut k = cl.len().min(8);
                        for t in 0..cls.groups.len() {
                            let tg = &cls.groups[t];
                            if t == g || cs.contains(&t) || tg.kind != Kind::Lump || tg.mass_kg <= gr.mass_kg {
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

/// Points clustered within `r` (greedy, in order; largest clusters first).
fn cluster(pts: &[DVec3], r: f64) -> Vec<DVec3> {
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
                    s / (0.2 + l)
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
    let mut v: Vec<(f64, usize)> = d.of(g).into_iter().filter(|i| !d.rigid.contains(i)).map(|i| (d.p(i).distance(p), i)).collect();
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
        (Kind::Bumper, _) => (3, 3, 10e3, 20e3, normal, BeamRole::Mount),
        (Kind::Subframe, _) => (2, 3, 157e3, 400e3, normal, BeamRole::Mount),
        (Kind::Body, _) => (3, 3, 100e3, 200e3, normal, BeamRole::Mount),
        (Kind::Lump, _) if d.groups[site.g].name == "engine" => (2, 3, 30e3, 90e3, BeamKind::Normal, BeamRole::Mount),
        _ => (2, 3, 12e3, 45e3, normal, BeamRole::Mount),
    }
}

/// Every site's beams, the seals and the lump stops.
pub fn build(d: &mut Draft, sites: &[Site]) {
    let start = d.beams.len();
    for site in sites {
        let (nf, nt, y, br, kind, role) = spec(d, site);
        let from = nearest_nodes(d, site.g, DVec3::from_array(site.at), nf);
        let targets: Vec<usize> = d.of(site.to).into_iter().filter(|i| !d.rigid.contains(i)).collect();
        let near_to = DVec3::from_array(site.to_at);
        // the carrier's nodes near its own side of the site first
        let mut ts = targets.clone();
        ts.sort_by(|&a, &b| d.p(a).distance(near_to).total_cmp(&d.p(b).distance(near_to)).then(a.cmp(&b)));
        ts.truncate(12);
        for f in from {
            for t in spread_pick(d, f, &ts, nt, 0.6, MIN_BEAM) {
                let k = (d.groups[site.g].name == "engine").then_some(5e5);
                d.beam(DBeam { a: f, b: t, group: site.g, kind: kind.clone(), role, yield_n: Some(y), break_n: Some(br), k, break_group: Some(site.name.clone()) });
            }
        }
    }
    // rulebook N13: a centre-plane site's nearest nodes tie between a node and its image (the
    // lower index won): each hardware beam's image too, before the seals take any pair
    d.mirror_beams(start);
    stops(d, sites);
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
        let own: Vec<usize> = d.of(site.g).into_iter().filter(|i| !d.rigid.contains(i)).collect();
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
        for (_, f, t) in stop_pairs(d, &own, &targets, per, reach, grow) {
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
pub fn support_share(d: &mut Draft, sites: &[Site]) -> f64 {
    let count = |d: &Draft| d.beams.iter().filter(|b| b.kind == BeamKind::Support).count();
    let want = |d: &Draft| (SUPPORT_SHARE * (d.beams.len() - count(d)) as f64 / (1.0 - SUPPORT_SHARE)).ceil() as usize;
    let mut parts: Vec<(usize, usize)> = Vec::new();
    for st in sites {
        if matches!(d.groups[st.g].kind, Kind::Door | Kind::Hood | Kind::Trunk | Kind::Bumper) && !parts.iter().any(|x| x.0 == st.g) {
            parts.push((st.g, st.to));
        }
    }
    let mut queues: Vec<(usize, Vec<(f64, usize, usize)>, usize)> = parts
        .iter()
        .map(|&(g, to)| {
            let own: Vec<usize> = d.of(g).into_iter().filter(|i| !d.rigid.contains(i)).collect();
            let targets: Vec<usize> = d.of(to).into_iter().filter(|i| !d.rigid.contains(i)).collect();
            let have = d.beams.iter().filter(|b| b.group == g && b.kind == BeamKind::Support).count();
            (g, stop_pairs(d, &own, &targets, 2, SEAL_REACH, false), have)
        })
        .collect();
    let mut progress = true;
    while count(d) < want(d) && progress {
        progress = false;
        for q in queues.iter_mut() {
            if count(d) >= want(d) {
                break;
            }
            if q.2 >= SEALS_MAX {
                continue;
            }
            while !q.1.is_empty() {
                let (_, f, t) = q.1.remove(0);
                if support(d, q.0, f, t, None) {
                    q.2 += 1;
                    progress = true;
                    break;
                }
            }
        }
    }
    count(d) as f64 / d.beams.len().max(1) as f64
}
