//! Masses: every FE node's mass to the nearest coarse node of the group that carries its
//! part (`classify::Host`): a group's own and trim parts to that group's nodes, unjoined
//! trim to the nearest body or closure node, hub and suspension parts to the nearest hub
//! node, tyres and rims to their raycast wheel. Rigidifiers carry no FE node: each takes
//! [`RIGID_SHARE`] of its group's mass from the group's nodes in proportion (a stated
//! redistribution). A node left under [`MIN_NODE_KG`] takes the difference from its group's
//! nearest node. The total is exact (the sum in f64 of the summary's node masses); the CG
//! and inertia are compared with the summary's.

use super::classify::{Classification, Host, Kind};
use super::draft::Draft;
use super::summary::Summary;
use glam::DVec3;
use serde::Serialize;

pub const RIGID_SHARE: f64 = 0.04;
pub const MIN_NODE_KG: f64 = 0.2;
/// Carried (trim) mass spreads over its carrier's nodes within this (m; rulebook M5's radius).
pub const TRIM_REACH: f64 = 0.5;
/// A sheet part's least node mass as a share of its mean (rulebook M5's floor, `build.rs`
/// `assign_masses`).
pub const FLOOR_SHARE: f64 = 0.5;
/// A hub's least mass (kg), taken from its wheel when the FE hub is lighter.
pub const HUB_MIN_KG: f64 = 20.0;
/// The share of the FE tyre and rim on the hub's two axle nodes (the rest on the raycast
/// wheel).
pub const WHEEL_ON_AXLE: f64 = 0.5;

#[derive(Clone, Debug, Default, Serialize)]
pub struct MassReport {
    pub summary_kg: f64,
    pub coarse_kg: f64,
    pub nodes_kg: f64,
    pub wheels_kg: f64,
    pub cg_summary: [f64; 3],
    pub cg_coarse: [f64; 3],
    pub cg_error_mm: f64,
    /// xx, yy, zz about the CG: the summary's, the coarse car's, the relative error.
    pub inertia_summary: [f64; 3],
    pub inertia_coarse: [f64; 3],
    pub inertia_error: [f64; 3],
    pub rigidifier_kg: f64,
    pub hub_from_wheel_kg: f64,
    pub topped_up: Vec<(String, f64)>,
    /// Each raycast wheel's mass (kg), in the classification's order.
    pub wheel_kg: Vec<f64>,
}

fn nearest(d: &Draft, set: &[usize], p: DVec3) -> usize {
    let mut best = (f64::MAX, usize::MAX);
    for &i in set {
        let e = d.nodes[i].pos.distance_squared(p);
        if e < best.0 {
            best = (e, i);
        }
    }
    best.1
}

pub fn assign(s: &Summary, cls: &Classification, d: &mut Draft) -> Result<MassReport, String> {
    let ng = d.groups.len();
    let sets: Vec<Vec<usize>> = (0..ng).map(|g| d.of(g).into_iter().filter(|i| !d.rigid.contains(i)).collect()).collect();
    let hub_of = |w: usize| (0..ng).find(|&g| d.groups[g].kind == Kind::Hub(w));
    let open: Vec<usize> = (0..d.nodes.len())
        .filter(|&i| matches!(d.groups[d.nodes[i].group].kind, Kind::Body | Kind::Door | Kind::Hood | Kind::Trunk) && !d.rigid.contains(&i))
        .collect();
    let mut add = vec![0.0f64; d.nodes.len()];
    let mut wheel = vec![0.0f64; cls.wheels.len()];
    for (pi, h) in cls.host.iter().enumerate() {
        let set: &[usize] = match *h {
            Host::Group(g) => &sets[g],
            Host::Hub(w) => &sets[hub_of(w).ok_or("a hub group is missing")?],
            Host::Nearest => &open,
            Host::Wheel(w) => {
                wheel[w] += s.part_node_mass(pi);
                continue;
            }
            Host::None => continue,
        };
        if set.is_empty() {
            return Err(format!("part {} carried by a group with no nodes", s.model.parts[pi].id));
        }
        // a part's own mass to its nearest node; mass a part only carries (trim: seats,
        // panel, glass, wiring on the body) on the nodes within TRIM_REACH by 1/(d + 0.15),
        // rulebook M5's rule for named masses, not all on the one node nearest it
        let own = matches!(*h, Host::Group(g) if cls.groups[g].parts.contains(&pi)) || !matches!(*h, Host::Group(_));
        for i in s.part_nodes(pi) {
            let m = s.mass(i);
            if m <= 0.0 {
                continue;
            }
            let p = s.pos(i);
            if own {
                add[nearest(d, set, p)] += m;
                continue;
            }
            let mut w: Vec<(usize, f64)> = set.iter().map(|&k| (k, d.nodes[k].pos.distance(p))).filter(|x| x.1 <= TRIM_REACH).map(|(k, e)| (k, 1.0 / (e + 0.15))).collect();
            if w.is_empty() {
                w.push((nearest(d, set, p), 1.0));
            }
            let sum: f64 = w.iter().map(|x| x.1).sum();
            for (k, x) in w {
                add[k] += m * x / sum;
            }
        }
    }
    for (i, m) in add.into_iter().enumerate() {
        d.nodes[i].mass = m;
    }
    let mut rep = MassReport::default();
    // the wheel's axle nodes carry WHEEL_ON_AXLE of the tyre and rim, as a generated car's
    // wheel part does (rulebook W2, W4: the raycast wheel is the wheel less the nodes that
    // carry it); a hub still lighter than HUB_MIN_KG takes the rest from its wheel (W1)
    for g in 0..ng {
        let Kind::Hub(w) = d.groups[g].kind else { continue };
        let ns = d.of(g);
        let axle = WHEEL_ON_AXLE * wheel[w];
        wheel[w] -= axle;
        for &i in ns.iter().take(2) {
            d.nodes[i].mass += 0.5 * axle;
        }
        let have: f64 = ns.iter().map(|&i| d.nodes[i].mass).sum();
        let mut moved = axle;
        if have < HUB_MIN_KG && wheel[w] > 2.0 * HUB_MIN_KG {
            let need = HUB_MIN_KG - have;
            wheel[w] -= need;
            for &i in &ns {
                d.nodes[i].mass += need / ns.len() as f64;
            }
            moved += need;
        }
        rep.hub_from_wheel_kg += moved;
    }
    // rigidifiers: a share of their group's mass
    for g in 0..ng {
        let rig: Vec<usize> = d.of(g).into_iter().filter(|i| d.rigid.contains(i)).collect();
        if rig.is_empty() {
            continue;
        }
        let total: f64 = sets[g].iter().map(|&i| d.nodes[i].mass).sum();
        let take = RIGID_SHARE * total * rig.len() as f64;
        for &i in &sets[g] {
            d.nodes[i].mass *= 1.0 - take / total;
        }
        for &r in &rig {
            d.nodes[r].mass = take / rig.len() as f64;
        }
        rep.rigidifier_kg += take;
    }
    // rulebook M5: within a sheet part a floor of half the mean share, taken from the part's
    // nodes above the mean in proportion to their excess (the part's total exact): the FE
    // mass nearest a node is the part's own, but a node that took a sliver of it (a bumper
    // cover's edge) is lighter than any share of the part it stands for
    for g in 0..ng {
        if !cls.groups[g].kind.sheet() {
            continue;
        }
        let own: Vec<usize> = d.of(g).into_iter().filter(|i| !d.rigid.contains(i)).collect();
        if own.len() < 2 {
            continue;
        }
        let mean = own.iter().map(|&i| d.nodes[i].mass).sum::<f64>() / own.len() as f64;
        // and at N5's lower edge where the part's mean allows it (at most 0.9 of the mean): a
        // skin node on the outer panel takes little of the FE mass nearest it (the members
        // behind it take the rest), yet it stands for its share of the panel (M5: a sheet's
        // area a third to each corner)
        let n5_lo = super::budget::bands(cls.groups[g].kind).map_or(0.0, |b| b.1[0]);
        let floor = (FLOOR_SHARE * mean).max(n5_lo.min(0.9 * mean)).max(MIN_NODE_KG);
        let need: f64 = own.iter().map(|&i| (floor - d.nodes[i].mass).max(0.0)).sum();
        let excess: f64 = own.iter().map(|&i| (d.nodes[i].mass - mean).max(0.0)).sum();
        if need <= 0.0 || excess <= need {
            continue;
        }
        for &i in &own {
            let m = d.nodes[i].mass;
            if m < floor {
                rep.topped_up.push((d.nodes[i].name.clone(), floor - m));
                d.nodes[i].mass = floor;
            } else if m > mean {
                d.nodes[i].mass -= need * (m - mean) / excess;
            }
        }
    }
    // a floor under each node, from its group's nearest node
    for i in 0..d.nodes.len() {
        if d.nodes[i].mass >= MIN_NODE_KG {
            continue;
        }
        let g = d.nodes[i].group;
        let others: Vec<usize> = d.of(g).into_iter().filter(|&j| j != i && d.nodes[j].mass > 2.0 * MIN_NODE_KG).collect();
        if others.is_empty() {
            return Err(format!("node {}: no mass in its group to take", d.nodes[i].name));
        }
        let j = nearest(d, &others, d.nodes[i].pos);
        let need = MIN_NODE_KG - d.nodes[i].mass;
        d.nodes[j].mass -= need;
        d.nodes[i].mass = MIN_NODE_KG;
        rep.topped_up.push((d.nodes[i].name.clone(), need));
    }
    for (w, wd) in cls.wheels.iter().enumerate() {
        if wheel[w] <= 0.0 {
            return Err(format!("wheel {}: no tyre or rim found in its cylinder", wd.name));
        }
    }
    let centres = super::wheels::centres(cls);
    rep.wheel_kg = wheel.clone();
    rep.summary_kg = s.node_mass_total();
    rep.nodes_kg = d.nodes.iter().map(|n| n.mass).sum();
    rep.wheels_kg = wheel.iter().sum();
    rep.coarse_kg = rep.nodes_kg + rep.wheels_kg;
    let pts: Vec<(DVec3, f64)> = d
        .nodes
        .iter()
        .map(|n| (n.pos, n.mass))
        .chain(centres.iter().zip(&wheel).map(|(c, m)| (*c, *m)))
        .collect();
    let cg = pts.iter().map(|(p, m)| *p * *m).sum::<DVec3>() / rep.coarse_kg;
    let mut i = [0.0; 3];
    for (p, m) in &pts {
        let r = *p - cg;
        i[0] += m * (r.y * r.y + r.z * r.z);
        i[1] += m * (r.x * r.x + r.z * r.z);
        i[2] += m * (r.x * r.x + r.y * r.y);
    }
    let si = s.model.mass.inertia_kgm2;
    rep.cg_summary = s.model.mass.cg_m;
    rep.cg_coarse = cg.to_array();
    rep.cg_error_mm = 1e3 * cg.distance(DVec3::from_array(s.model.mass.cg_m));
    rep.inertia_summary = [si.xx, si.yy, si.zz];
    rep.inertia_coarse = i;
    rep.inertia_error = [0, 1, 2].map(|k| i[k] / rep.inertia_summary[k].max(1e-9) - 1.0);
    Ok(rep)
}
