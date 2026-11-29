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
/// manifold, alternator and water pump, 39 kg put on the front hubs).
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
    let body: std::collections::HashSet<usize> = comps[0].iter().copied().collect();
    let heavy_neighbour = |o: usize, class: &[Option<Class>]| {
        cx.adj[o].iter().any(|&(q, _)| q != o && !body.contains(&q) && class[q] != Some(Class::RunningGear) && s.model.parts[q].total_kg().max(comp_kg[q]) >= SUSP_MAX_KG)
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
