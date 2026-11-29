//! The running gear's parts (classification step 1): each wheel's cylinder, then the light
//! parts joined to it near the wheel.

use super::classify::{Class, Ctx, Host, WheelDef};
use glam::DVec3;
use std::collections::VecDeque;

/// Parts inside a wheel's cylinder (box within the tyre radius + 5 cm of the centre in y
/// and z, 0.4 m either side in x): the wheel when they reach past this share of the radius.
pub const WHEEL_REACH: f64 = 0.55;
/// A suspension part: joined to the running gear, centroid within this of the wheel's
/// centre (m), lighter than [`SUSP_MAX_KG`], smaller than [`SUSP_MAX_SIZE`].
pub const SUSP_REACH: f64 = 0.9;
pub const SUSP_MAX_KG: f64 = 20.0;
pub const SUSP_MAX_SIZE: f64 = 1.2;
/// A part in the cylinder that does not reach the tyre (a hub, knuckle, rotor) has its
/// centroid within this share of the tyre radius of the wheel's centre; a small part farther
/// in the box (a seat bracket 0.39 m from the Camry's rear wheel centre, which then drew the
/// rear seat's side parts into the hub) is not the wheel's.
pub const HUB_REACH: f64 = 0.8;
/// A welded component this heavy (kg, the subframe slot's least mass) that is not running
/// gear is a sprung carrier: a part bolted or welded to it rides it, not the wheel.
pub const CARRIER_KG: f64 = 5.0;
/// Joins that fasten two parts so they move as one (welds, shared nodes, tied contact, nodal
/// rigid bodies: bolts and clinches). Joints and discrete springs and dampers are pivots and
/// compliances: a link's ends.
pub const FASTENINGS: [&str; 6] = ["spotweld", "weld_beam", "shared_nodes", "tied_contact", "rigid_body", "extra_nodes"];

/// A part one wheel's hub may carry stays on that wheel's side of the car: its box does not
/// cross the centre plane by more than 0.1 m (an anti-roll bar, a twist beam's cross member,
/// a cross link's bushing span both wheels and ride neither hub).
pub fn one_side(p: &super::summary::FePart, wheel: DVec3) -> bool {
    let (lo, hi) = (p.lo(), p.hi());
    if wheel.x >= 0.0 {
        lo.x > -0.1
    } else {
        hi.x < 0.1
    }
}

/// Wheel `w`'s hub may carry this part as suspension or trim (rulebook W8): on its side of
/// the car ([`one_side`]) with its centroid within [`SUSP_REACH`] of the wheel's centre.
pub fn hub_may_carry(p: &super::summary::FePart, w: &WheelDef) -> bool {
    p.box_lo_m.is_some() && one_side(p, w.centre) && p.centroid().distance(w.centre) <= SUSP_REACH
}

pub(super) fn wheels(
    cx: &Ctx,
    class: &mut [Option<Class>],
    host: &mut [Host],
    reason: &mut [String],
) -> Vec<WheelDef> {
    let s = cx.s;
    let mut axles = s.model.axles.clone();
    axles.sort_by(|a, b| b.z_m.total_cmp(&a.z_m));
    let mut out = Vec::new();
    for (ai, ax) in axles.iter().enumerate() {
        let pre = match ai {
            0 => "F".to_string(),
            1 => "R".to_string(),
            _ => format!("R{ai}"),
        };
        let mut cs: Vec<DVec3> = ax.wheel_centres_m.iter().map(|c| DVec3::from_array(*c)).collect();
        cs.sort_by(|a, b| b.x.total_cmp(&a.x));
        for c in cs {
            let side = if c.x >= 0.0 { "L" } else { "R" };
            let r = ax.tyre_radius_m;
            let wi = out.len();
            let name = format!("{pre}{side}");
            let (mut width, mut wk, mut hk) = (0.0f64, 0.0, 0.0);
            for (pi, p) in s.model.parts.iter().enumerate() {
                if class[pi].is_some() || p.box_lo_m.is_none() {
                    continue;
                }
                let (lo, hi) = (p.lo(), p.hi());
                let m = r + 0.05;
                let inside = lo.x >= c.x - 0.4
                    && hi.x <= c.x + 0.4
                    && lo.y >= c.y - m
                    && hi.y <= c.y + m
                    && lo.z >= c.z - m
                    && hi.z <= c.z + m;
                if !inside {
                    continue;
                }
                let reach = 0.5 * (hi.y - lo.y).max(hi.z - lo.z);
                if reach < WHEEL_REACH * r && p.centroid().distance(c) > HUB_REACH * r {
                    continue;
                }
                class[pi] = Some(Class::RunningGear);
                if reach >= WHEEL_REACH * r {
                    host[pi] = Host::Wheel(wi);
                    width = width.max(hi.x - lo.x);
                    wk += p.total_kg();
                    reason[pi] = format!(
                        "inside wheel {name}'s cylinder, reaching {:.2} of the tyre radius: the wheel (tyre, rim)",
                        reach / r
                    );
                } else {
                    host[pi] = Host::Hub(wi);
                    hk += p.total_kg();
                    reason[pi] = format!(
                        "inside wheel {name}'s cylinder, reaching {:.2} of the tyre radius: the hub",
                        reach / r
                    );
                }
            }
            out.push(WheelDef {
                name,
                centre: c,
                radius: r,
                width: if width > 0.05 { width } else { 0.2 },
                front: ai == 0,
                wheel_kg: wk,
                hub_kg: hk,
            });
        }
    }
    out
}

/// The suspension: light, small parts joined (up to three joins away) to a wheel's running
/// gear, near the wheel, not in a welded component heavier than [`SUSP_MAX_KG`], and not
/// joined to a heavy part that is neither the body nor running gear (an engine block or a
/// transmission: the Camry's drive shaft led the walk into the engine's null shells, intake
/// manifold, alternator and water pump, 39 kg put on the front hubs). Since `fe/class2`
/// (rulebook W8) also on the wheel's side of the car ([`one_side`]) and not fastened to a
/// sprung carrier (the body, or a welded component of [`CARRIER_KG`] that is not running
/// gear): the walk stops at a link's pivot, so the hub carries the knuckle, hub, brake and
/// the links up to their pivots, and what is bolted or welded beyond them rides the carrier.
pub(super) fn suspension(
    cx: &Ctx,
    comps: &[Vec<usize>],
    wheels: &[WheelDef],
    class: &mut [Option<Class>],
    host: &mut [Host],
    reason: &mut [String],
) {
    let s = cx.s;
    let n = s.model.parts.len();
    let mut comp_kg = vec![0.0f64; n];
    for c in comps {
        let kg: f64 = c.iter().map(|&p| s.model.parts[p].total_kg()).sum();
        for &p in c {
            comp_kg[p] = kg;
        }
    }
    let mut comp_id = vec![usize::MAX; n];
    for (k, c) in comps.iter().enumerate() {
        for &p in c {
            comp_id[p] = k;
        }
    }
    let body: std::collections::HashSet<usize> = comps[0].iter().copied().collect();
    let heavy_neighbour = |o: usize, class: &[Option<Class>]| {
        cx.adj[o].iter().any(|&(q, _)| q != o && !body.contains(&q) && class[q] != Some(Class::RunningGear) && s.model.parts[q].total_kg().max(comp_kg[q]) >= SUSP_MAX_KG)
    };
    // fastened (bolted, welded) to a sprung carrier: the body, or another welded component of
    // CARRIER_KG that is not running gear (a subframe). A strut's top mount, a link's
    // body-end connector, a subframe's bushing sleeve ride the carrier (rulebook W8).
    let fastened_to_carrier = |o: usize, class: &[Option<Class>]| {
        cx.adj[o].iter().any(|&(q, j)| {
            q != o
                && FASTENINGS.contains(&s.model.joins[j].kind.as_str())
                && class[q] != Some(Class::RunningGear)
                && (body.contains(&q) || (comp_id[q] != comp_id[o] && comp_kg[q] >= CARRIER_KG))
        })
    };
    for (wi, w) in wheels.iter().enumerate() {
        let mut q: VecDeque<(usize, usize)> = (0..n)
            .filter(|&p| matches!(host[p], Host::Wheel(x) | Host::Hub(x) if x == wi))
            .map(|p| (p, 0))
            .collect();
        while let Some((p, d)) = q.pop_front() {
            if d >= 3 {
                continue;
            }
            for &(o, _) in &cx.adj[p] {
                let fp = &s.model.parts[o];
                if class[o].is_some() || body.contains(&o) || fp.is_glass() || fp.box_lo_m.is_none() {
                    continue;
                }
                let size = (fp.hi() - fp.lo()).max_element();
                let near = fp.centroid().distance(w.centre);
                if fp.total_kg() >= SUSP_MAX_KG
                    || size >= SUSP_MAX_SIZE
                    || near > SUSP_REACH
                    || comp_kg[o] >= SUSP_MAX_KG
                    || heavy_neighbour(o, class)
                    || !one_side(fp, w.centre)
                    || fastened_to_carrier(o, class)
                {
                    continue;
                }
                class[o] = Some(Class::RunningGear);
                host[o] = Host::Hub(wi);
                reason[o] = format!(
                    "joined to wheel {}'s running gear ({} joins away), {:.2} m from its centre, {:.1} kg: suspension (the hub's mass)",
                    w.name,
                    d + 1,
                    near,
                    fp.total_kg()
                );
                q.push_back((o, d + 1));
            }
        }
    }
}
