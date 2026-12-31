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
//! A frame with less room than that in the car (the hints' `lump_half`) takes the room's `a_k`:
//! `ρ_k` and the masses follow, so the mass, centre and moments stay exact.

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
    /// Each light lump riding as mass ([`ride`]).
    pub riding: Vec<RideRow>,
}

/// A light lump riding as mass on its carrier's nodes ([`ride`]): where its mass went and the
/// error in its own second moments that this adds (the car's inertia error is the report's).
#[derive(Clone, Debug, Default, Serialize)]
pub struct RideRow {
    pub name: String,
    pub carrier: String,
    pub kg: f64,
    /// The nodes carrying it and the mass each takes (kg).
    pub nodes: Vec<(String, f64)>,
    /// The centre of mass error (mm; to rounding when exact).
    pub cg_error_mm: f64,
    /// Its own inertia about its centre (kg m², xx yy zz): the FE nodes' and the carrier nodes'.
    pub inertia_fe: [f64; 3],
    pub inertia_nodes: [f64; 3],
    /// What the difference is of the whole car's inertia about its centre (relative).
    pub inertia_share_car: [f64; 3],
}

/// The most carrier nodes a riding lump's candidates grow to while its centre of mass lies
/// outside their span, and how many nearest its centre each round adds.
pub const RIDE_NODES_MOST: usize = 48;
pub const RIDE_STEP: usize = 8;

/// A light lump's mass on its carrier's nodes (rulebook P17). Candidates: the carrier node
/// nearest each cluster of its FE joins (within 0.15 m) and the [`RIDE_STEP`] nearest its centre
/// of mass, [`RIDE_STEP`] more each round until its centre lies in their span. Weights w ≥ 0 with
/// Σ w = M and Σ w p = M c (mass and centre exact) that add the least second moment about the
/// centre, Σ w |p − c|² ([`least_moment`]: the inertia it adds is as near the lump's own as the
/// nodes allow).
fn ride(s: &Summary, d: &Draft, set: &[usize], r: &super::classify::Riding) -> Result<(Vec<(usize, f64)>, RideRow), String> {
    let mut pts: Vec<(DVec3, f64)> = Vec::new();
    for &pi in &r.parts {
        for i in s.part_nodes(pi) {
            if s.mass(i) > 0.0 {
                pts.push((s.pos(i), s.mass(i)));
            }
        }
    }
    let m: f64 = pts.iter().map(|x| x.1).sum();
    if m <= 0.0 || set.is_empty() {
        return Err(format!("riding lump {}: no mass or no carrier nodes", r.name));
    }
    let c = pts.iter().map(|(p, w)| *p * *w).sum::<DVec3>() / m;
    let mut chosen: Vec<usize> = Vec::new();
    for j in super::hardware::cluster(&r.joins, 0.15) {
        let i = nearest(d, set, j);
        if !chosen.contains(&i) {
            chosen.push(i);
        }
    }
    let mut by_c: Vec<usize> = set.to_vec();
    by_c.sort_by(|&a, &b| d.p(a).distance(c).total_cmp(&d.p(b).distance(c)).then(a.cmp(&b)));
    let mut next = by_c.into_iter();
    let w = loop {
        // the candidates' nearest RIDE_STEP to the centre more each round
        for _ in 0..RIDE_STEP {
            if let Some(i) = next.find(|i| !chosen.contains(i)) {
                chosen.push(i);
            }
        }
        // FE_RIDE_SPREAD=even measures the weights nearest uniform first (more nodes, lighter)
        let even = std::env::var("FE_RIDE_SPREAD").is_ok_and(|v| v == "even");
        let got = if even { exact_weights(d, &chosen, c, m).or_else(|| least_moment(d, &chosen, c, m)) } else { least_moment(d, &chosen, c, m).or_else(|| exact_weights(d, &chosen, c, m)) };
        if let Some(w) = got {
            break w;
        }
        if chosen.len() >= RIDE_NODES_MOST.min(set.len()) {
            return Err(format!("riding lump {}: its centre of mass is outside its {} nearest carrier nodes' span", r.name, chosen.len()));
        }
    };
    let got: Vec<(usize, f64)> = chosen.iter().copied().zip(w).filter(|x| x.1 > 0.0).collect();
    let mc = got.iter().map(|&(i, w)| d.p(i) * w).sum::<DVec3>() / m;
    let inertia = |v: &mut dyn Iterator<Item = (DVec3, f64)>| {
        let mut out = [0.0; 3];
        for (p, w) in v {
            let q = p - c;
            out[0] += w * (q.y * q.y + q.z * q.z);
            out[1] += w * (q.x * q.x + q.z * q.z);
            out[2] += w * (q.x * q.x + q.y * q.y);
        }
        out
    };
    let ife = inertia(&mut pts.iter().copied());
    let ino = inertia(&mut got.iter().map(|&(i, w)| (d.p(i), w)));
    let car = s.model.mass.inertia_kgm2;
    let row = RideRow {
        name: r.name.clone(),
        carrier: d.groups[r.carrier].name.clone(),
        kg: m,
        nodes: got.iter().map(|&(i, w)| (d.nodes[i].name.clone(), w)).collect(),
        cg_error_mm: 1e3 * mc.distance(c),
        inertia_fe: ife,
        inertia_nodes: ino,
        inertia_share_car: [(ino[0] - ife[0]) / car.xx.max(1e-9), (ino[1] - ife[1]) / car.yy.max(1e-9), (ino[2] - ife[2]) / car.zz.max(1e-9)],
    };
    Ok((got, row))
}

/// The linear programme min Σ w |p − c|² over w ≥ 0 with Σ w = m, Σ w (p − c) = 0 on `nodes`: its
/// optimum is a basic solution on at most four nodes, so every four of them is solved and the
/// feasible one of least moment kept (ties: the first in order). None when no four span `c`
/// (all coplanar with it, or `c` outside their hull).
fn least_moment(d: &Draft, nodes: &[usize], c: DVec3, m: f64) -> Option<Vec<f64>> {
    let k = nodes.len();
    let q: Vec<DVec3> = nodes.iter().map(|&i| d.p(i) - c).collect();
    let mut best: Option<(f64, [usize; 4], [f64; 4])> = None;
    for a in 0..k {
        for b in a + 1..k {
            for e in b + 1..k {
                for f in e + 1..k {
                    let ix = [a, b, e, f];
                    // rows 1, x, y, z; columns the four nodes
                    let mut g = [[0.0f64; 4]; 4];
                    for (col, &j) in ix.iter().enumerate() {
                        g[0][col] = 1.0;
                        g[1][col] = q[j].x;
                        g[2][col] = q[j].y;
                        g[3][col] = q[j].z;
                    }
                    let Some(w) = solve4(g, [m, 0.0, 0.0, 0.0]) else { continue };
                    if w.iter().any(|&x| x < -1e-9 * m) {
                        continue;
                    }
                    let cost: f64 = ix.iter().zip(&w).map(|(&j, &x)| x.max(0.0) * q[j].length_squared()).sum();
                    if best.is_none_or(|bb| cost < bb.0 - 1e-12) {
                        best = Some((cost, ix, w));
                    }
                }
            }
        }
    }
    let (_, ix, w) = best?;
    let mut out = vec![0.0; k];
    for (&j, &x) in ix.iter().zip(&w) {
        out[j] = x.max(0.0);
    }
    // the clamp of rounding negatives keeps the total exact
    let sum: f64 = out.iter().sum();
    Some(out.into_iter().map(|x| x * m / sum).collect())
}

/// Weights w ≥ 0 on `nodes` with Σ w = m and Σ w (p - c) = 0, the least-squares nearest to the
/// uniform m / k: the equality-constrained solution, its negative weights fixed at 0 and the
/// rest solved again (an active set). None when no such weights exist on these nodes.
fn exact_weights(d: &Draft, nodes: &[usize], c: DVec3, m: f64) -> Option<Vec<f64>> {
    let k = nodes.len();
    let mut free: Vec<bool> = vec![true; k];
    for _ in 0..=k {
        let idx: Vec<usize> = (0..k).filter(|&j| free[j]).collect();
        if idx.is_empty() {
            return None;
        }
        // rows: 1, x - cx, y - cy, z - cz; w = w0 + Aᵀ λ with (A Aᵀ) λ = b - A w0
        let w0 = m / idx.len() as f64;
        let rows = |j: usize| {
            let q = d.p(nodes[j]) - c;
            [1.0, q.x, q.y, q.z]
        };
        let mut g = [[0.0f64; 4]; 4];
        let mut rhs = [m, 0.0, 0.0, 0.0];
        for &j in &idx {
            let a = rows(j);
            for r in 0..4 {
                rhs[r] -= a[r] * w0;
                for t in 0..4 {
                    g[r][t] += a[r] * a[t];
                }
            }
        }
        let lam = solve4(g, rhs)?;
        let mut w = vec![0.0; k];
        let mut neg = false;
        for &j in &idx {
            let a = rows(j);
            w[j] = w0 + (0..4).map(|r| a[r] * lam[r]).sum::<f64>();
            if w[j] < -1e-9 * m {
                neg = true;
            }
        }
        if !neg {
            // the constraints hold to rounding (checked: the system may be singular)
            let sum: f64 = w.iter().sum();
            let mom = (0..k).map(|j| (d.p(nodes[j]) - c) * w[j]).sum::<DVec3>();
            if (sum - m).abs() <= 1e-9 * m && mom.length() <= 1e-9 * m {
                return Some(w.into_iter().map(|x| x.max(0.0)).collect());
            }
            return None;
        }
        // fix the most negative at 0 and solve the rest again
        let worst = idx.iter().copied().min_by(|&a, &b| w[a].total_cmp(&w[b])).unwrap();
        free[worst] = false;
    }
    None
}

/// A 4 x 4 symmetric system by Gaussian elimination with partial pivoting; None when singular.
fn solve4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    let scale = a.iter().flatten().fold(0.0f64, |x, y| x.max(y.abs())).max(1e-30);
    for col in 0..4 {
        let p = (col..4).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[p][col].abs() < 1e-12 * scale {
            return None;
        }
        a.swap(col, p);
        b.swap(col, p);
        for r in col + 1..4 {
            let f = a[r][col] / a[col][col];
            for t in col..4 {
                a[r][t] -= f * a[col][t];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0; 4];
    for r in (0..4).rev() {
        x[r] = (b[r] - (r + 1..4).map(|t| a[r][t] * x[t]).sum::<f64>()) / a[r][r];
    }
    Some(x)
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
    let floor = super::kit_car::contact_skin::fit::half_floor(s, &cls.groups[g]);
    for k in 0..3 {
        sig2[k] = pts.iter().map(|(p, w)| w * (p[k] - c[k]).powi(2)).sum::<f64>() / m;
        let mut v: Vec<(f64, f64)> = pts.iter().map(|(p, w)| (p[k], *w)).collect();
        let (lo, hi) = (quantile(&mut v, EXTENT_Q[0]), quantile(&mut v, EXTENT_Q[1]));
        a[k] = (0.5 * (hi - lo)).max(floor).max(sig2[k].sqrt());
    }
    super::kit_car::contact_skin::fit::battery_bay(s, cls, g, c, sig2, &mut a);
    let seat = super::kit_car::contact_skin::fit::seat_limit(s, &cls.groups[g], c.y, sig2[1].sqrt());
    let runner = super::kit_car::contact_skin::fit::runner_limit(s, &cls.groups[g], c, a, sig2[2].sqrt());
    let mut limit = [f64::INFINITY, seat, runner];
    if let Some(room) = cls.lump_half.get(&cls.groups[g].name) {
        limit = std::array::from_fn(|k| limit[k].min(room[k]));
    }
    a = std::array::from_fn(|k| a[k].min(limit[k]));
    loop {
        let rho: Vec<f64> = (0..3).map(|k| sig2[k] / (a[k] * a[k])).collect();
        let rs = rho.iter().copied().fold(f64::MAX, f64::min);
        let mut ax = a;
        let mut u = [0.0; 3];
        for k in 0..3 {
            if rho[k] > rs {
                let at = sig2[k].sqrt() / rs.sqrt();
                if at <= (1.0 + AXIS_TOL) * a[k] && at <= limit[k] {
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

/// N5's least node mass (`budget::bands`) as the floor of each sheet part's nodes, where the
/// part's mean node mass allows it (otherwise 0.8 of its mean, never under [`MIN_NODE_KG`]):
/// each node under it takes the difference from its part's nearest node that stays at or over
/// the floor, so the part's mass is exact and its centre moves by the shift only. Measured,
/// off by default (`FE_NODE_FLOOR=n5`, rulebook 12.ae): it does not remove the energy the
/// contact's position step creates (the nodes that gain it are at or over their floor).
fn n5_floor(d: &mut Draft, rep: &mut MassReport) {
    for g in 0..d.groups.len() {
        let Some((_, kg)) = super::budget::bands(d.groups[g].kind) else { continue };
        let ns = d.of(g);
        if ns.len() < 2 {
            continue;
        }
        let mean = ns.iter().map(|&i| d.nodes[i].mass).sum::<f64>() / ns.len() as f64;
        let floor = kg[0].min(0.8 * mean).max(MIN_NODE_KG);
        floor_in_group(d, rep, &ns, floor);
    }
}

/// A thin assembly may have enough mass to floor every node, yet no single
/// donor above twice the floor. Split the withdrawal among its nearest donors.
fn floor_in_group(d: &mut Draft, rep: &mut MassReport, ns: &[usize], floor: f64) {
    let mut light: Vec<usize> = ns.iter().copied().filter(|&i| d.nodes[i].mass < floor).collect();
    light.sort_by(|&a, &b| d.nodes[a].mass.total_cmp(&d.nodes[b].mass).then(a.cmp(&b)));
    for i in light {
        let mut need = floor - d.nodes[i].mass;
        while need > 1e-12 {
            let donors: Vec<usize> = ns.iter().copied().filter(|&j| j != i && d.nodes[j].mass > floor + 1e-9).collect();
            if donors.is_empty() {
                break;
            }
            let j = nearest(d, &donors, d.nodes[i].pos);
            let take = need.min(d.nodes[j].mass - floor);
            d.nodes[j].mass -= take;
            d.nodes[i].mass += take;
            need -= take;
            rep.topped_up.push((d.nodes[i].name.clone(), take));
        }
    }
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
    // the light lumps ride as mass (rulebook P17, [`ride`]): their parts are not lumped node by node
    let riding: std::collections::HashSet<usize> = cls.riding.iter().flat_map(|r| r.parts.iter().copied()).collect();
    let mut rides = Vec::new();
    let mut ride_add: Vec<(usize, f64)> = Vec::new();
    for r in cls.riding.iter().filter(|r| !r.on_lump) {
        let (w, row) = ride(s, d, &sets[r.carrier], r)?;
        ride_add.extend(w);
        rides.push(row);
    }
    for (pi, h) in cls.host.iter().enumerate() {
        if riding.contains(&pi) {
            continue;
        }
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
    // N5's least node mass per part as the floor (`FE_NODE_FLOOR=n5`, measured and off:
    // rulebook 12.ae), where the part's mean allows it, before the car-wide floor
    if std::env::var("FE_NODE_FLOOR").is_ok_and(|v| v == "n5") {
        n5_floor(d, &mut rep);
    }
    for g in 0..ng {
        if d.groups[g].kind == Kind::Panel {
            let ns = d.of(g);
            if cls.groups[g].mass_kg < MIN_NODE_KG * ns.len() as f64 {
                return Err(format!("{} too light for {} panel nodes", d.groups[g].name, ns.len()));
            }
            floor_in_group(d, &mut rep, &ns, MIN_NODE_KG);
        }
    }
    // A panel's bolts still bear on the frame when its own mass leaves the
    // body's pool. Use N5's lower body mass for the mounting points only.
    for g in 0..ng {
        if d.groups[g].kind == Kind::Body && d.groups.iter().any(|gr| gr.kind == Kind::Panel) {
            let anchors: std::collections::BTreeSet<_> = d.beams.iter()
                .filter(|b| d.groups[b.group].kind == Kind::Panel && d.nodes[b.b].group == g)
                .map(|b| b.b).collect();
            let floor = super::budget::bands(Kind::Body).unwrap().1[0];
            let ns: Vec<_> = d.of(g).into_iter().filter(|i| anchors.contains(i) || d.nodes[*i].mass > floor).collect();
            floor_in_group(d, &mut rep, &ns, floor);
        }
    }
    // a floor under each node, from its group's nearest node
    for i in 0..d.nodes.len() {
        if d.nodes[i].mass >= MIN_NODE_KG {
            continue;
        }
        let g = d.nodes[i].group;
        let mut others: Vec<usize> = d.of(g).into_iter().filter(|&j| j != i && d.nodes[j].mass > 2.0 * MIN_NODE_KG).collect();
        if others.is_empty() {
            // a group too light to floor its own nodes (a small bolted beam whose rigidifiers
            // took its share) takes from the nearest node of any group that has it; this ended
            // the conversion before, so no car that converted changes
            others = (0..d.nodes.len()).filter(|&j| j != i && d.nodes[j].mass > 2.0 * MIN_NODE_KG).collect();
        }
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
    // the riding lumps after the mirror pairs' means: a battery on one side keeps its own centre
    // of mass, as its cluster did (rulebook P17)
    for (i, m) in ride_add {
        d.nodes[i].mass += m;
    }
    for (w, wd) in cls.wheels.iter().enumerate() {
        if wheel[w] <= 0.0 {
            return Err(format!("wheel {}: no tyre or rim found in its cylinder", wd.name));
        }
    }
    let centres = super::wheels::centres(cls);
    rep.wheel_kg = wheel.clone();
    rep.lumps = frames;
    rep.riding = rides;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_panel_floors_from_multiple_own_donors() {
        let mut d = Draft::default();
        for (i, m) in [0.06, 0.27, 0.30, 2.0].into_iter().enumerate() {
            let j = d.node(usize::from(i == 3), format!("n{i}"), DVec3::X * i as f64, true);
            d.nodes[j].mass = m;
        }
        let mut report = MassReport::default();
        floor_in_group(&mut d, &mut report, &[0, 1, 2], MIN_NODE_KG);
        assert_eq!(report.topped_up.len(), 2);
        assert!(d.nodes[..3].iter().all(|n| n.mass >= MIN_NODE_KG));
        assert!((d.nodes[..3].iter().map(|n| n.mass).sum::<f64>() - 0.63).abs() < 1e-12);
        assert_eq!(d.nodes[3].mass, 2.0);
    }

    /// A riding lump's weights (rulebook P17): mass and centre of mass exact, every weight
    /// non-negative, on a cube's corners and a node off it, for centres inside the span; none
    /// for a centre outside it.
    #[test]
    fn riding_weights_keep_mass_and_centre() {
        let mut d = Draft::default();
        let mut ns = Vec::new();
        for (k, p) in [(0.0, 0.0, 0.0), (0.4, 0.0, 0.0), (0.0, 0.3, 0.0), (0.4, 0.3, 0.0), (0.0, 0.0, 0.5), (0.4, 0.0, 0.5), (0.0, 0.3, 0.5), (0.4, 0.3, 0.5), (0.9, 0.1, 0.2)].iter().enumerate() {
            ns.push(d.node(0, format!("n{k}"), DVec3::new(p.0, p.1, p.2), true));
        }
        let m = 20.8;
        for c in [DVec3::new(0.2, 0.15, 0.25), DVec3::new(0.05, 0.28, 0.1), DVec3::new(0.6, 0.12, 0.22)] {
            for w in [least_moment(&d, &ns, c, m), exact_weights(&d, &ns, c, m)] {
                let w = w.expect("a centre inside the span has weights");
                assert!(w.iter().all(|&x| x >= 0.0));
                let sum: f64 = w.iter().sum();
                let mc = ns.iter().zip(&w).map(|(&i, &x)| d.p(i) * x).sum::<DVec3>() / sum;
                assert!((sum - m).abs() < 1e-9 * m, "mass {sum} against {m}");
                assert!(mc.distance(c) < 1e-9, "centre {mc} against {c}");
            }
        }
        assert!(least_moment(&d, &ns, DVec3::new(0.2, 0.9, 0.25), m).is_none());
    }
}
