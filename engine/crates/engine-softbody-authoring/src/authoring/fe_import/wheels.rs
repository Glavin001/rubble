//! The wheels: the stated v1 substitution (`fe-import.md`): raycast wheels at the summary's
//! axles (centres made symmetric per axle: the mean of the two |x|, y and z), each with the
//! FE wheel's mass (tyre and rim) and its tyre radius and width, on a 4-node hub (two axle
//! nodes 0.25 m apart, a knuckle top 0.15 m above the inner one and a bottom 0.08 m below
//! and 0.14 m ahead of it) that carries the unsprung mass (hub, brakes, knuckle, arms,
//! struts). Each hub node is held by [`LINKS`] links to the body (or frame or subframe)
//! nodes inboard of it, picked to span directions within 0.9 m: twelve links (the generated
//! cars have six named members per hub; more here share the wheel's load among more body
//! nodes and keep the hold well conditioned without solving for it), yielding at 155 kN and breaking at 300 kN (the arms' rung of the
//! failure ladder). The raycast wheel owns the travel (rulebook W7). Front wheels steer;
//! the driven axle is the rear when a heavy part sits on the rear axle's line (a
//! differential or a live axle), else the engine's end.

use super::classify::{Classification, Kind};
use super::coarse::{BeamRole, CoarseWheel};
use super::draft::{DBeam, Draft};
use super::hardware::spread_pick_from;
use super::summary::Summary;
use glam::DVec3;

mod tripod;

/// Links per hub node.
pub const LINKS: usize = 3;
/// A carrier's nodes nearest each of a hub's FE joins that its links may land on.
pub const HUB_JOIN_NODES: usize = 3;
/// How far (m) a hub node's links reach for the carrier nodes at its FE joins (a leaf
/// spring's hanger and shackle stand 0.8-0.9 m fore and aft of its axle).
pub const HUB_JOIN_REACH: f64 = 1.2;
/// Half the axle nodes' spacing (m).
pub const HUB_HALF: f64 = 0.125;

/// Each wheel's centre, symmetric per axle.
pub fn centres(cls: &Classification) -> Vec<DVec3> {
    cls.wheels
        .iter()
        .map(|w| {
            let twin = cls.wheels.iter().find(|o| o.name != w.name && (o.centre.z - w.centre.z).abs() < 0.1);
            match twin {
                Some(o) => {
                    let x = 0.5 * (w.centre.x.abs() + o.centre.x.abs());
                    DVec3::new(w.centre.x.signum() * x, 0.5 * (w.centre.y + o.centre.y), 0.5 * (w.centre.z + o.centre.z))
                }
                None => w.centre,
            }
        })
        .collect()
}

/// Where a wheel's links land on the carrier (strut top, arm inner ends): seeds for the
/// carrier's nodes, when the FE model does not join the hub's parts to a carrier
/// ([`fe_mounts`] gives those joins, seeded on their own carrier).
pub fn seeds(cls: &Classification) -> Vec<DVec3> {
    let mut out = Vec::new();
    for c in centres(cls) {
        let s = c.x.signum();
        out.push(c + DVec3::new(-s * 0.15, 0.45, 0.0));
        out.push(c + DVec3::new(-s * 0.40, -0.05, 0.25));
        out.push(c + DVec3::new(-s * 0.40, -0.05, -0.25));
    }
    out
}

/// A hub's FE joins are clustered within this (m): one link point per bushing, hanger or
/// shackle, strut top.
pub const HUB_JOIN_CLUSTER: f64 = 0.15;
/// A hub's FE joins hold it fore and aft when some stand this far (m) ahead of its wheel's
/// centre and some this far behind.
pub const HUB_SPAN: f64 = 0.3;

/// The groups a hub may hang on: the body, the ladder frame (not a pickup's bed, bolted on
/// the frame) and subframes; and a lump that is a cradle (the FE model fastens it to the
/// body or frame, and it is not the engine, whose joins to a hub are its drive shafts).
fn hub_carrier(s: &Summary, cls: &Classification, fast: &[bool], t: usize) -> bool {
    use super::classify::Host;
    let g = &cls.groups[t];
    match g.kind {
        Kind::Body | Kind::Subframe => true,
        Kind::Frame => !g.is_bed(),
        Kind::Lump if g.name != "engine" && std::env::var("FE_HUB_CRADLE").is_ok_and(|v| v == "1") => s.model.joins.iter().any(|j| {
            let (Some(&a), Some(&b)) = (s.part_index.get(&j.a), s.part_index.get(&j.b)) else { return false };
            let sprung = |y: usize| matches!(cls.host[y], Host::Group(o) if matches!(cls.groups[o].kind, Kind::Body | Kind::Frame) && !cls.groups[o].is_bed());
            let on = |x: usize, y: usize| cls.host[x] == Host::Group(t) && super::classify_gear::FASTENINGS.contains(&j.kind.as_str()) && fast[y] && sprung(y);
            on(a, b) || on(b, a)
        }),
        _ => false,
    }
}

/// Per wheel, where the FE model joins its hub's parts to a carrier part (arm bushings to a
/// subframe or cradle, strut tops to the towers, leaf spring hangers and shackles to a ladder
/// frame): (carrier group, point), clustered within [`HUB_JOIN_CLUSTER`]. A carrier's side of
/// the join is one of its own parts or trim it holds fast (`hardware::fastened`: an anti-roll
/// bar carried as the body's trim holds no hub).
pub fn fe_mounts(s: &Summary, cls: &Classification) -> Vec<Vec<(usize, DVec3)>> {
    use super::classify::Host;
    let fast = super::hardware::fastened(s, cls);
    let carrier: Vec<bool> = (0..cls.groups.len()).map(|t| hub_carrier(s, cls, &fast, t)).collect();
    let mut pts: Vec<Vec<(usize, DVec3)>> = vec![Vec::new(); cls.wheels.len()];
    for j in &s.model.joins {
        let (Some(&a), Some(&b)) = (s.part_index.get(&j.a), s.part_index.get(&j.b)) else { continue };
        for (x, y) in [(a, b), (b, a)] {
            if let (Host::Hub(w), Host::Group(t)) = (cls.host[x], cls.host[y]) {
                if carrier[t] && fast[y] {
                    pts[w].extend(j.points_m.iter().map(|p| (t, DVec3::from_array(*p))));
                }
            }
        }
    }
    let cs = centres(cls);
    pts.into_iter()
        .enumerate()
        .map(|(w, v)| {
            // the joins hold the hub only when they stand both ahead of and behind its wheel's
            // centre (a leaf spring's hanger and shackle); a strut top alone, or bushings on
            // one side, do not: then the fixed layout
            let c = cs[w].z;
            if !(v.iter().any(|x| x.1.z < c - HUB_SPAN) && v.iter().any(|x| x.1.z > c + HUB_SPAN)) {
                return Vec::new();
            }
            let mut out: Vec<(usize, DVec3)> = Vec::new();
            let mut groups: Vec<usize> = v.iter().map(|x| x.0).collect();
            groups.sort_unstable();
            groups.dedup();
            for t in groups {
                let mine: Vec<DVec3> = v.iter().filter(|x| x.0 == t).map(|x| x.1).collect();
                out.extend(super::hardware::cluster(&mine, HUB_JOIN_CLUSTER).into_iter().map(|c| (t, c)));
            }
            out
        })
        .collect()
}

/// The hub nodes (each wheel's hub group).
pub fn hub_nodes(cls: &Classification, d: &mut Draft) {
    let cs = centres(cls);
    for (g, gr) in cls.groups.iter().enumerate() {
        let Kind::Hub(w) = gr.kind else { continue };
        let c = cs[w];
        let s = c.x.signum();
        let ai = c - DVec3::new(s * HUB_HALF, 0.0, 0.0);
        let fwd = if cls.wheels[w].front { 1.0 } else { -1.0 };
        let pre = d.groups[g].prefix.clone();
        for (tag, p) in [
            ("ai", ai),
            ("ao", c + DVec3::new(s * HUB_HALF, 0.0, 0.0)),
            ("up", ai + DVec3::new(0.0, 0.15, 0.0)),
            ("lo", ai + DVec3::new(0.0, -0.08, 0.14 * fwd)),
        ] {
            d.node(g, format!("{pre}_{tag}"), p, false);
        }
    }
}

/// The driven axle: true for the rear (see the module docs), and why.
pub fn rear_driven(s: &Summary, cls: &Classification) -> (bool, String) {
    let wy = cls.wheels.iter().map(|w| w.centre.y).fold(0.0, f64::max);
    for (pi, p) in s.model.parts.iter().enumerate() {
        if p.excluded.is_some() || p.box_lo_m.is_none() || p.total_kg() < 15.0 {
            continue;
        }
        // (the body's own sheets are not a driveline)
        if let super::classify::Host::Group(g) = cls.host[pi] {
            if matches!(cls.groups[g].kind, Kind::Body | Kind::Frame | Kind::Door | Kind::Hood | Kind::Trunk | Kind::Bumper) {
                continue;
            }
        }
        let c = p.centroid();
        let wx = (p.hi() - p.lo()).x;
        if (c.z - cls.zr).abs() < 0.25 && (c.y - wy).abs() < 0.25 && c.x.abs() < 0.4 && (wx < 0.6 || wx > 1.0) {
            return (true, format!("part {} ({}, {:.1} kg) sits on the rear axle's line: rear driven", p.id, p.name, p.total_kg()));
        }
    }
    let eng = cls.groups.iter().find(|g| g.name == "engine");
    match eng {
        Some(e) if e.cg.z < 0.5 * (cls.zf + cls.zr) => (true, "the engine is in the rear half: rear driven".into()),
        Some(_) => (false, "the engine is in the front half and nothing heavy sits on the rear axle: front driven".into()),
        None => (false, "no engine lump found: front driven (default)".into()),
    }
}

/// A painted piece of a rigid group (a hub, a lump) rides that group's frame: how far its FE
/// parts reach from the group's own nodes (rulebook W8, reported). Per group the largest
/// reach of any FE part it carries (own parts and trim: every summary node's distance to the
/// group's nearest coarse node), and the parts reaching past [`FAR_REACH`].
pub const FAR_REACH: f64 = 0.3;

pub fn reach_rules(s: &Summary, cls: &Classification, d: &Draft) -> Vec<super::report::Rule> {
    use super::classify::Host;
    let mut out = Vec::new();
    for kind_hub in [true, false] {
        let (mut rows, mut far) = (Vec::new(), Vec::new());
        for (g, gr) in cls.groups.iter().enumerate() {
            let hub = match gr.kind {
                Kind::Hub(w) => Some(w),
                Kind::Lump => None,
                _ => continue,
            };
            if hub.is_some() != kind_hub {
                continue;
            }
            let ns: Vec<DVec3> = d.of(g).into_iter().map(|i| d.p(i)).collect();
            if ns.is_empty() {
                continue;
            }
            let reach_of = |pi: usize| {
                let r = s.part_nodes(pi);
                let step = (r.len() / 4000).max(1);
                r.step_by(step).map(|i| ns.iter().map(|q| q.distance(s.pos(i))).fold(f64::MAX, f64::min)).fold(0.0, f64::max)
            };
            // a lump's 8 nodes stand at its solids' ± sigma, so its own parts reach past them:
            // what is listed is what reaches farther than the lump's own parts (and 0.3 m)
            let own = if hub.is_none() { gr.parts.iter().map(|&p| reach_of(p)).fold(0.0, f64::max) } else { 0.0 };
            let mut worst = 0.0f64;
            for (pi, h) in cls.host.iter().enumerate() {
                let mine = match (h, hub) {
                    (Host::Hub(w), Some(x)) => *w == x,
                    (Host::Group(x), None) => *x == g,
                    _ => false,
                };
                if !mine {
                    continue;
                }
                let reach = reach_of(pi);
                worst = worst.max(reach);
                if reach > FAR_REACH.max(own) {
                    far.push(format!("{} {} {:.2}", gr.name, s.model.parts[pi].id, reach));
                }
            }
            rows.push(format!("{} {worst:.2}", gr.name));
        }
        let what = if kind_hub { "hub" } else { "lump" };
        out.push(super::report::Rule {
            id: "W8".into(),
            quantity: format!("largest reach of a {what} group's FE parts from its nodes (m); the parts past {FAR_REACH} m{} (group, FE id, m)", if kind_hub { "" } else { " and past the lump's own parts" }),
            value: format!("{}; past: {}", rows.join(", "), if far.is_empty() { "none".to_string() } else { far.join(", ") }),
            band: "reported (arms and links reach their pivots)".into(),
            pass: None,
        });
    }
    out
}

/// `FE_HUB_TIE=f`: the node, not already picked or beamed, whose first-pick score (the
/// spread pick's: along `first` per unit length) is within `f` of the first pick's, if any.
fn tie_partner(d: &Draft, h: usize, pool: &[usize], picks: &[usize], reach: f64, first: DVec3) -> Option<usize> {
    let f: f64 = std::env::var("FE_HUB_TIE").ok()?.parse().ok()?;
    let ph = d.p(h);
    let score = |t: usize| {
        let l = d.p(t).distance(ph);
        ((d.p(t) - ph).normalize().dot(first).max(0.0) / (0.2 + l), l)
    };
    let best = score(*picks.first()?).0;
    pool.iter()
        .copied()
        .filter(|&t| !picks.contains(&t) && !d.has(h, t))
        .map(|t| (score(t), t))
        .filter(|&((sc, l), _)| l >= 0.15 && l <= reach && sc > 0.0 && sc >= best * (1.0 - f))
        .max_by(|a, b| a.0 .0.total_cmp(&b.0 .0).then(b.1.cmp(&a.1)))
        .map(|x| x.1)
}

/// The hubs' own beams, their links to the carriers, and the raycast wheels.
pub fn build(s: &Summary, cls: &Classification, d: &mut Draft, wheel_kg: &[f64]) -> String {
    let cs = centres(cls);
    let (rear, why) = rear_driven(s, cls);
    let seed_links = std::env::var("FE_HUB_SEED_LINKS");
    let stations = if seed_links.as_deref() == Ok("tripod") {
        let pair = tripod::front(s, cls, d, &cs);
        if pair.is_none() {
            eprintln!("FE_HUB_SEED_LINKS=tripod inapplicable: retaining the original front axle");
        }
        pair
    } else {
        None
    };
    let carriers: Vec<usize> = (0..d.nodes.len())
        // (a pickup's bed is bolted on the frame and carries no suspension)
        .filter(|&i| matches!(d.groups[d.nodes[i].group].kind, Kind::Body | Kind::Frame | Kind::Subframe) && !cls.groups[d.nodes[i].group].is_bed() && !d.rigid.contains(&i))
        .collect();
    // the hubs' links land where the FE model joins the hub's parts to a carrier: on that
    // carrier's nodes nearest each join; a hub with no such join takes the carriers' nodes
    // inboard of it, as before
    let mut joins = if !std::env::var("FE_HUB_JOINS").is_ok_and(|v| v == "1") { vec![Vec::new(); cls.wheels.len()] } else { fe_mounts(s, cls) };
    // FE_HUB_SEED_LINKS=1 (off by default): a hub with no FE joins lands its links on the
    // carrier's nodes at its own fixed pickups (`seeds`, where the reduction seeded nodes for
    // them), not on whichever carrier nodes are nearest the hub: a node 8 cm behind the axle
    // took the links meant for the lower arm's rear pickup 26 cm behind, and the wheel driven
    // back in a crash pushed on nothing
    if seed_links.as_deref() == Ok("1") {
        let carrier = cls.groups.iter().position(|g| g.kind == Kind::Frame).unwrap_or(0);
        let fixed = seeds(cls);
        for (w, js) in joins.iter_mut().enumerate() {
            if js.is_empty() {
                js.extend(fixed[3 * w..3 * w + 3].iter().map(|&p| (carrier, p)));
            }
        }
    }
    for (g, gr) in cls.groups.iter().enumerate() {
        let Kind::Hub(w) = gr.kind else { continue };
        super::connect::complete(d, g);
        let hub = d.of(g);
        let c = cs[w];
        let s = c.x.signum();
        let mut at_joins: Vec<usize> = Vec::new();
        // each join's nearest carrier node (so every hanger, shackle and bushing takes links,
        // not only the nearest), then the next nearest while under four (three spanning
        // directions and a choice)
        let near: Vec<Vec<usize>> = joins[w]
            .iter()
            .map(|&(t, p)| {
                let mut ns: Vec<usize> = d.of(t).into_iter().filter(|i| !d.rigid.contains(i)).collect();
                ns.sort_by(|&a, &b| d.p(a).distance(p).total_cmp(&d.p(b).distance(p)).then(a.cmp(&b)));
                ns.truncate(HUB_JOIN_NODES);
                ns
            })
            .collect();
        for k in 0..HUB_JOIN_NODES {
            if k > 0 && at_joins.len() >= LINKS + 1 {
                break;
            }
            for ns in &near {
                if let Some(&i) = ns.get(k) {
                    if !at_joins.contains(&i) {
                        at_joins.push(i);
                    }
                }
            }
        }
        at_joins.sort_unstable();
        let (pool, reach) = if let Some(ids) = stations.as_ref().and_then(|pair| pair[w].as_ref()) {
            (ids.as_slice(), 0.9)
        } else if at_joins.is_empty() {
            (carriers.as_slice(), 0.9)
        } else {
            (at_joins.as_slice(), HUB_JOIN_REACH)
        };
        for &h in &hub {
            let ph = d.p(h);
            let inboard: Vec<usize> = pool.iter().copied().filter(|&t| d.p(t).x * s < ph.x * s - 0.05).collect();
            let tag = d.nodes[h].name.rsplit('_').next().unwrap_or("x").to_string();
            // (the first link the steepest upward, a strut, for all but the knuckle's bottom,
            // whose first goes inboard: an arm; the wheel's load is vertical)
            let first = if tag == "lo" { DVec3::new(-s, 0.0, 0.0) } else { DVec3::Y };
            let picks = spread_pick_from(d, h, &inboard, LINKS, reach, 0.15, Some(first));
            // FE_HUB_TIE=f (off by default): a strut's top is bolted over a patch of its tower,
            // not one node; when another node scores within f of the first pick's score, the
            // link is shared between the two at half strength each (the same total), so a few
            // centimetres of node placement do not move the whole strut load to another node
            let tie = tie_partner(d, h, &inboard, &picks, reach, first);
            // FE_HUB_UP_YIELD=N (off; a measurement, a bound): the strut's links (the first link
            // of every hub node but the knuckle's bottom) yield at N newtons, not 155 kN, so a
            // strut top that crushes its tower can be measured against one that holds
            let up_yield = if tag == "lo" { None } else { std::env::var("FE_HUB_UP_YIELD").ok().and_then(|v| v.parse::<f64>().ok()) };
            // FE_HUB_LINK_YIELD=N (off; a measurement, a bound): every link of every hub node yields
            // at N newtons (its break stays), to measure what the wheels driven back into the body
            // hand back as rebound
            let all_yield = std::env::var("FE_HUB_LINK_YIELD").ok().and_then(|v| v.parse::<f64>().ok());
            let link = |e: usize, share: f64, up: bool| DBeam {
                a: h,
                b: e,
                group: g,
                kind: super::coarse::BeamKind::Normal,
                role: BeamRole::Mount,
                yield_n: Some(up_yield.filter(|_| up).or(all_yield).unwrap_or(155e3) * share),
                break_n: Some(300e3 * share),
                k: None,
                break_group: Some(format!("{}_{tag}", gr.name)),
            };
            // (the first pick is halved only when its partner's beam was made)
            let shared = tie.is_some_and(|e| d.beam(link(e, 0.5, true)));
            for (k, &t) in picks.iter().enumerate() {
                d.beam(link(t, if k == 0 && shared { 0.5 } else { 1.0 }, k == 0));
            }
        }
        let wd = &cls.wheels[w];
        d.wheels.push(CoarseWheel {
            name: wd.name.clone(),
            center: super::draft::round(c).to_array(),
            radius: (wd.radius * 1e4).round() / 1e4,
            width: (wd.width * 1e4).round() / 1e4,
            mass: wheel_kg[w],
            hub: [d.nodes[hub[0]].name.clone(), d.nodes[hub[1]].name.clone()],
            arm: None,
            driven: wd.front != rear,
            steered: wd.front,
        });
    }
    tyre_stops(cls, d, None);
    why
}

/// How far (m) beyond the tyre's tread a carrier node may stand and take a tyre stop.
pub const TYRE_STOP_REACH: f64 = 0.12;
/// Least gap (m) a tyre stop keeps before it pushes.
pub const TYRE_STOP_GAP_MIN: f64 = 0.005;

/// FE_TYRE_STOPS=1 (off by default): the tyre as the solid it is. A raycast tyre has no
/// surface, so a crushed front, a wheel house or a sill reaches the hub's line without
/// meeting it, where a real tyre is met and driven back and up (the reference's crushed
/// bumper bears on its struck wheel and its nose sinks onto it). Each carrier node (body,
/// frame, subframe, bumper) within the tyre's width and within [`TYRE_STOP_REACH`] of its
/// tread at rest gets one push-only stop to the hub node nearest it, gapped (its rest
/// length shortened, precompression `1 - gap / L`) by its clearance to the tread, so it
/// pushes only once that clearance has closed: the tyre's own surface, nothing held apart
/// beyond it. Elastic, unbroken (a tyre on its rim), on the hub's group.
/// `FE_TYRE_STOP_REACH=M` (unset: [`TYRE_STOP_REACH`]): how far beyond the tread a node may stand
/// and take a stop. A crushed front reaches the tyre from well ahead of it: a node 0.5 m ahead,
/// on the tyre's line, is met by the tread once it has travelled its own gap, which its stop's
/// precompression is.
///
/// `FE_TYRE_SKIN_STOPS=1` adds a second pass over newly added collision skin
/// nodes only. Keep their centres inside the nominal tyre width. The older
/// carrier pass allows 80 mm each side for inboard structure. Both use the
/// same cylindrical tread approximation, without resolving shoulder shape.
pub(super) fn tyre_stops(cls: &Classification, d: &mut Draft, first_skin: Option<usize>) {
    if !cls.tyre_stops && !std::env::var("FE_TYRE_STOPS").is_ok_and(|v| v == "1") {
        return;
    }
    let reach = std::env::var("FE_TYRE_STOP_REACH")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(TYRE_STOP_REACH);
    let cs = centres(cls);
    for (g, gr) in cls.groups.iter().enumerate() {
        let Kind::Hub(w) = gr.kind else { continue };
        add_stops(d, g, cs[w], &cls.wheels[w], reach, first_skin);
    }
}

fn add_stops(
    d: &mut Draft,
    g: usize,
    c: DVec3,
    wd: &super::classify::WheelDef,
    reach: f64,
    first_skin: Option<usize>,
) {
    let (first, margin) = first_skin.map_or((0, 0.08), |i| (i, 0.0));
    let hub = d.of(g);
    let near: Vec<(usize, f64)> = (first..d.nodes.len())
        .filter(|&i| {
            matches!(
                d.groups[d.nodes[i].group].kind,
                Kind::Body | Kind::Frame | Kind::Subframe | Kind::Bumper
            ) && !d.rigid.contains(&i)
        })
        .filter_map(|i| {
            let p = d.p(i);
            let radial = ((p.y - c.y).powi(2) + (p.z - c.z).powi(2)).sqrt();
            let gap = radial - wd.radius;
            ((p.x - c.x).abs() < 0.5 * wd.width + margin && gap < reach && radial > 0.5 * wd.radius)
                .then_some((i, gap.max(TYRE_STOP_GAP_MIN)))
        })
        .collect();
    for (t, gap) in near {
        let Some(&h) = hub
            .iter()
            .min_by(|&&a, &&b| d.len(a, t).total_cmp(&d.len(b, t)).then(a.cmp(&b)))
        else {
            continue;
        };
        let l = d.len(h, t);
        push_stop(d, g, h, t, (1.0 - gap / l).max(super::hardware::PRECOMP_MIN));
    }
}

fn push_stop(d: &mut Draft, group: usize, a: usize, b: usize, precompression: f64) {
    if d.beam(DBeam {
        a,
        b,
        group,
        kind: super::coarse::BeamKind::Support,
        role: BeamRole::Stop,
        yield_n: None,
        break_n: None,
        k: None,
        break_group: None,
    }) {
        d.precomp.insert(d.beams.len() - 1, precompression);
    }
}

/// FE_TYRE_CARRIER_STOPS=1. The nearest load-bearing wheel-house and
/// bumper nodes can lie beyond the normal 120 mm search. Look up to half
/// a tyre radius beyond the tread, inside its nominal width. A longer
/// search must not lengthen the support's unloaded spring.
pub(super) fn carrier_stops(cls: &Classification, d: &mut Draft, first_skin: usize) {
    let cs = centres(cls);
    for (g, gr) in cls.groups.iter().enumerate() {
        let Kind::Hub(w) = gr.kind else { continue };
        add_carrier_stops(d, g, cs[w], &cls.wheels[w], first_skin);
    }
}

fn add_carrier_stops(
    d: &mut Draft,
    g: usize,
    c: DVec3,
    wd: &super::classify::WheelDef,
    first_skin: usize,
) {
    let hub = d.of(g);
    // The first two hub nodes define the axle in hub_nodes() and build().
    // The knuckle points above and below it cannot define a tread radius.
    let axle = &hub[..2];
    for t in 0..first_skin {
        let node = &d.nodes[t];
        if !matches!(
            d.groups[node.group].kind,
            Kind::Body | Kind::Frame | Kind::Subframe | Kind::Bumper
        ) || d.rigid.contains(&t)
        {
            continue;
        }
        let p = d.p(t) - c;
        let radial = p.y.hypot(p.z);
        if p.x.abs() >= 0.5 * wd.width
            || radial <= wd.radius
            || radial >= 1.5 * wd.radius
            || hub.iter().any(|&h| d.has(h, t))
        {
            continue;
        }
        let h = if d.len(axle[0], t) < d.len(axle[1], t) {
            axle[0]
        } else {
            axle[1]
        };
        // A push-only spring measured to an axle end, slack until its
        // length is below the rolling radius. Its transverse component
        // can delay engagement but never push outside that radius.
        push_stop(d, g, h, t, wd.radius / d.len(h, t));
    }
}

#[cfg(test)]
mod tests;
