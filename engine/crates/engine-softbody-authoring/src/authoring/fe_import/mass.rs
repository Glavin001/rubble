//! Masses: every FE node's mass to the nearest coarse node of the group that carries its
//! part (`classify::Host`): a group's own and trim parts to that group's nodes, unjoined
//! trim to the nearest body or closure node, hub and suspension parts to the nearest hub
//! node, tyres and rims to their raycast wheel. Rigidifiers carry no FE node: each takes
//! [`RIGID_SHARE`] of its group's mass from the group's nodes in proportion (a stated
//! redistribution). A node left under [`MIN_NODE_KG`] takes the difference from its group's
//! nearest node. The total is exact (the sum in f64 of the summary's node masses); the CG
//! and inertia are compared with the summary's.
//!
//! **Lumps and subframes** ([`lump_frame`], rulebook N4, M4): the lump's FE nodes (its own
//! parts and the trim it carries: mass `M`, centre `c`, per axis `σ_k² = Σ m (x_k - c_k)² / M`)
//! give its corners' place and the masses, so that the mass, the centre of mass and the three
//! second moments are the FE model's exactly:
//!
//! ```text
//! a_k  = half the span between the mass-weighted 2 % and 98 % quantiles (a robust extent)
//! ρ_k  = σ_k² / a_k²,   ρ* = min ρ_k
//! corners  c ± a (8)      w   = M ρ* / 8 each          (8 w a_k² = M ρ* a_k²)
//! axis nodes c ± a_j e_j  u_j = M (ρ_j - ρ*) / 2 each  (only for an axis j with ρ_j > ρ*)
//! centre  c               M_c = M - 8 w - Σ 2 u_j
//! ```
//!
//! so Σ m x_k² = 8 w a_k² + 2 u_k a_k² = M σ_k² on every axis, and the first moments vanish by
//! symmetry. Eight equal corners alone fit three ratios σ_k / a_k only when they are equal,
//! hence the axis nodes; an axis whose corners at σ_j / √ρ* lie within [`AXIS_TOL`] beyond its
//! extent takes that place instead (no axis nodes). The centre is interior (no contact).

use super::classify::{Classification, Host, Kind};
use super::draft::Draft;
use super::summary::Summary;
use glam::DVec3;
use serde::Serialize;

pub const RIGID_SHARE: f64 = 0.04;
pub const MIN_NODE_KG: f64 = 0.2;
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
    /// Each lump's frame (module docs).
    pub lumps: Vec<LumpFrame>,
}

/// An axis whose corners fall within this share of its extent takes no axis nodes.
pub const AXIS_TOL: f64 = 0.1;
/// The quantiles of a lump's robust extent.
pub const EXTENT_Q: [f64; 2] = [0.02, 0.98];
/// The centre keeps at least this share of the lump (else every extent grows 5 %).
pub const CENTRE_MIN: f64 = 0.05;

/// A lump's frame (module docs): mass, centre, second moments per axis, half extents, the
/// corners' mass, each axis's axis-node mass (0: none), the centre's mass.
#[derive(Clone, Debug, Serialize)]
pub struct LumpFrame {
    pub group: String,
    pub m: f64,
    pub c: [f64; 3],
    pub sigma: [f64; 3],
    pub a: [f64; 3],
    pub corner_kg: f64,
    pub axis_kg: [f64; 3],
    pub centre_kg: f64,
}

/// The FE nodes a group carries (its own parts and its trim): (position, mass).
fn carried(s: &Summary, cls: &Classification, g: usize) -> Vec<(DVec3, f64)> {
    let mut v = Vec::new();
    for (pi, h) in cls.host.iter().enumerate() {
        if *h == Host::Group(g) {
            for i in s.part_nodes(pi) {
                let m = s.mass(i);
                if m > 0.0 {
                    v.push((s.pos(i), m));
                }
            }
        }
    }
    v
}

fn quantile(v: &mut [(f64, f64)], q: f64) -> f64 {
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = v.iter().map(|x| x.1).sum();
    let mut acc = 0.0;
    for &(x, m) in v.iter() {
        acc += m;
        if acc >= q * total {
            return x;
        }
    }
    v.last().map_or(0.0, |x| x.0)
}

/// A lump's frame from the FE nodes it carries (module docs).
pub fn lump_frame(s: &Summary, cls: &Classification, g: usize) -> Option<LumpFrame> {
    let pts = carried(s, cls, g);
    let m: f64 = pts.iter().map(|x| x.1).sum();
    if m <= 0.0 {
        return None;
    }
    let c = pts.iter().map(|(p, w)| *p * *w).sum::<DVec3>() / m;
    let mut sig2 = [0.0; 3];
    let mut a = [0.0; 3];
    for k in 0..3 {
        sig2[k] = pts.iter().map(|(p, w)| w * (p[k] - c[k]).powi(2)).sum::<f64>() / m;
        let mut v: Vec<(f64, f64)> = pts.iter().map(|(p, w)| (p[k], *w)).collect();
        let (lo, hi) = (quantile(&mut v, EXTENT_Q[0]), quantile(&mut v, EXTENT_Q[1]));
        a[k] = (0.5 * (hi - lo)).max(super::nodes::LUMP_HALF).max(sig2[k].sqrt());
    }
    loop {
        let rho: Vec<f64> = (0..3).map(|k| sig2[k] / (a[k] * a[k])).collect();
        let rs = rho.iter().copied().fold(f64::MAX, f64::min);
        let mut ax = a;
        let mut u = [0.0; 3];
        for k in 0..3 {
            if rho[k] > rs {
                let at = sig2[k].sqrt() / rs.sqrt();
                if at <= (1.0 + AXIS_TOL) * a[k] {
                    ax[k] = at;
                } else {
                    u[k] = 0.5 * m * (rho[k] - rs);
                }
            }
        }
        let w = m * rs / 8.0;
        let mc = m - 8.0 * w - 2.0 * u.iter().sum::<f64>();
        if mc >= CENTRE_MIN * m {
            let name = cls.groups[g].name.clone();
            return Some(LumpFrame { group: name, m, c: c.to_array(), sigma: sig2.map(f64::sqrt), a: ax, corner_kg: w, axis_kg: u, centre_kg: mc });
        }
        a = a.map(|x| 1.05 * x);
    }
}

/// Each lump's and subframe's nodes at its frame (module docs): its 8 corners (made by
/// `nodes::place`, the first 8 of its nodes) moved to c ± a, a centre node and the axis nodes
/// made once (names after the corners'), every one's mass set. Returns the frames.
fn lump_nodes(s: &Summary, cls: &Classification, d: &mut Draft) -> Vec<LumpFrame> {
    let mut out = Vec::new();
    for g in 0..d.groups.len() {
        if !matches!(d.groups[g].kind, Kind::Lump | Kind::Subframe) {
            continue;
        }
        let Some(f) = lump_frame(s, cls, g) else { continue };
        let ns = d.of(g);
        if ns.len() < 8 {
            continue;
        }
        let (c, a) = (DVec3::from_array(f.c), DVec3::from_array(f.a));
        let mid = ns[..8].iter().map(|&i| d.p(i)).sum::<DVec3>() / 8.0;
        for &i in &ns[..8] {
            let sg = (d.p(i) - mid).signum();
            d.move_node(i, c + sg * a);
            d.nodes[i].mass = f.corner_kg;
        }
        let pre = d.groups[g].prefix.clone();
        let mut want: Vec<(DVec3, f64, bool)> = vec![(c, f.centre_kg, false)];
        for k in 0..3 {
            if f.axis_kg[k] > 0.0 {
                for sgn in [1.0, -1.0] {
                    let mut e = DVec3::ZERO;
                    e[k] = sgn * a[k];
                    want.push((c + e, f.axis_kg[k], true));
                }
            }
        }
        for (k, (p, m, contact)) in want.into_iter().enumerate() {
            let name = format!("{pre}{}", 9 + k);
            let i = match d.of(g).into_iter().find(|&i| d.nodes[i].name == name) {
                Some(i) => {
                    d.move_node(i, p);
                    i
                }
                None => d.node(g, name, p, contact),
            };
            d.nodes[i].mass = m;
        }
        out.push(f);
    }
    out
}

/// A lump's centre node (interior: no mount, stop or contact).
pub fn is_lump_centre(d: &Draft, i: usize) -> bool {
    matches!(d.groups[d.nodes[i].group].kind, Kind::Lump | Kind::Subframe) && !d.nodes[i].contact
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

/// Every node of `set` as near `p` as the nearest (to rounding).
fn nearest_all(d: &Draft, set: &[usize], p: DVec3) -> Vec<usize> {
    let e: Vec<f64> = set.iter().map(|&i| d.nodes[i].pos.distance_squared(p)).collect();
    let best = e.iter().copied().fold(f64::MAX, f64::min);
    set.iter().zip(&e).filter(|x| *x.1 <= best * (1.0 + 1e-9) + 1e-14).map(|x| *x.0).collect()
}

pub fn assign(s: &Summary, cls: &Classification, d: &mut Draft) -> Result<MassReport, String> {
    // the lumps' nodes first: they are placed by their FE nodes and take their masses exactly
    let frames = lump_nodes(s, cls, d);
    let ng = d.groups.len();
    let is_lump: Vec<bool> = (0..ng).map(|g| frames.iter().any(|f| f.group == d.groups[g].name)).collect();
    let sets: Vec<Vec<usize>> = (0..ng).map(|g| d.of(g).into_iter().filter(|i| !d.rigid.contains(i)).collect()).collect();
    let hub_of = |w: usize| (0..ng).find(|&g| d.groups[g].kind == Kind::Hub(w));
    let open: Vec<usize> = (0..d.nodes.len())
        .filter(|&i| matches!(d.groups[d.nodes[i].group].kind, Kind::Body | Kind::Door | Kind::Hood | Kind::Trunk) && !d.rigid.contains(&i))
        .collect();
    let mut add = vec![0.0f64; d.nodes.len()];
    let mut wheel = vec![0.0f64; cls.wheels.len()];
    for (pi, h) in cls.host.iter().enumerate() {
        let set: &[usize] = match *h {
            Host::Group(g) if is_lump[g] => continue,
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
        for i in s.part_nodes(pi) {
            let m = s.mass(i);
            if m > 0.0 {
                // a node equidistant from a coarse node and its mirror image (on the centre
                // plane) shares its mass between them, never to the lower index (rulebook N13)
                let near = nearest_all(d, set, s.pos(i));
                for &k in &near {
                    add[k] += m / near.len() as f64;
                }
            }
        }
    }
    for (i, m) in add.into_iter().enumerate() {
        if !is_lump[d.nodes[i].group] {
            d.nodes[i].mass = m;
        }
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
        // (at most two rigidifiers' share: a bumper's four, above and below its centreline,
        // share what its two at its own height took; four of 4 % left the Yaris's rear beam
        // no node heavy enough to give its rigidifiers the 0.2 kg floor)
        let take = RIGID_SHARE * total * rig.len().min(2) as f64;
        for &i in &sets[g] {
            d.nodes[i].mass *= 1.0 - take / total;
        }
        for &r in &rig {
            d.nodes[r].mass = take / rig.len() as f64;
        }
        rep.rigidifier_kg += take;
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
    super::symmetry::masses(d);
    for (w, wd) in cls.wheels.iter().enumerate() {
        if wheel[w] <= 0.0 {
            return Err(format!("wheel {}: no tyre or rim found in its cylinder", wd.name));
        }
    }
    let centres = super::wheels::centres(cls);
    rep.wheel_kg = wheel.clone();
    rep.lumps = frames;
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
