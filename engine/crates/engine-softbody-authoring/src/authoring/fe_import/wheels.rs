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

/// Links per hub node.
pub const LINKS: usize = 3;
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
/// carrier's nodes.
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

/// The hubs' own beams, their links to the carriers, and the raycast wheels.
pub fn build(s: &Summary, cls: &Classification, d: &mut Draft, wheel_kg: &[f64]) -> String {
    let cs = centres(cls);
    let (rear, why) = rear_driven(s, cls);
    let carriers: Vec<usize> = (0..d.nodes.len())
        .filter(|&i| matches!(d.groups[d.nodes[i].group].kind, Kind::Body | Kind::Frame | Kind::Subframe) && !d.rigid.contains(&i))
        .collect();
    for (g, gr) in cls.groups.iter().enumerate() {
        let Kind::Hub(w) = gr.kind else { continue };
        super::connect::complete(d, g);
        let hub = d.of(g);
        let c = cs[w];
        let s = c.x.signum();
        for &h in &hub {
            let ph = d.p(h);
            let inboard: Vec<usize> = carriers.iter().copied().filter(|&t| d.p(t).x * s < ph.x * s - 0.05).collect();
            let tag = d.nodes[h].name.rsplit('_').next().unwrap_or("x").to_string();
            // (the first link the steepest upward, a strut, for all but the knuckle's bottom,
            // whose first goes inboard: an arm; the wheel's load is vertical)
            let first = if tag == "lo" { DVec3::new(-s, 0.0, 0.0) } else { DVec3::Y };
            for t in spread_pick_from(d, h, &inboard, LINKS, 0.9, 0.15, Some(first)) {
                d.beam(DBeam {
                    a: h,
                    b: t,
                    group: g,
                    kind: super::coarse::BeamKind::Normal,
                    role: BeamRole::Mount,
                    yield_n: Some(155e3),
                    break_n: Some(300e3),
                    k: None,
                    break_group: Some(format!("{}_{tag}", gr.name)),
                });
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
    why
}
