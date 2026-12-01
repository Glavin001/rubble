//! Rulebook P16: a lump's parked sag on its mounts, from the fitted springs.
//!
//! A lump (engine, transmission, cradle, tank) hangs on its mounts alone: its stops have their
//! real gaps (P8) and carry nothing parked. Its static sag under its own weight, the carriers
//! (body, frame) held where they are:
//!
//! ```text
//! rigid lump:   δ = W / Σ_links k cos²θ          (θ each link's angle to the vertical)
//! as built:     K u = f over every lump's and subframe's nodes and the carrier nodes their
//!               links land on (all their beams, the fitted springs; f the lumps' weight), the
//!               rest of the body fixed; δ = the largest downward u_y of the lump's nodes
//! ```
//!
//! The first is the mounts' share; the second adds the lump's own lattice (a heavy centre
//! node held by light corners), a lump carried by another (an engine on its cradle) and the
//! mount's own wall (the carrier node on its beams: on the box car 1.4 mm with the carrier
//! nodes fixed, 2.1 mm parked, 2.0 mm with them free). A
//! horizontal link holds nothing up (cos θ = 0): the mounts must have beams with a real
//! vertical component. Band: δ ≤ [`SAG_MAX`], and no stop closes its gap at rest (each stop's
//! ends approach by less than its gap).

use super::coarse::{BeamKind, BeamRole, CoarseCar, PartClass};
use super::fit::Fitted;
use super::report::Rule;
use glam::DVec3;
use serde::Serialize;
use std::collections::HashMap;

/// The largest parked sag of a lump on its mounts (m): half of P14's 5 mm parked drift, the
/// other half the body's own parked deflection under the mounts (the lump's nodes drift by
/// both). A real engine on rubber mounts sinks 2-4 mm into them under its weight; the FE
/// model's geometry is that loaded position, so the converted car's sag is a departure from
/// design and P14 counts it.
pub const SAG_MAX: f64 = 0.0025;
const G: f64 = 9.81;

#[derive(Clone, Debug, Default, Serialize)]
pub struct LumpSag {
    pub group: String,
    pub kg: f64,
    /// Its links (beams to a node of another group, stops left out) and Σ k cos²θ (N/m).
    pub links: usize,
    pub k_vertical: f64,
    /// W / Σ k cos²θ (m): the rigid lump on its links.
    pub rigid_m: f64,
    /// The static solve's largest downward displacement of its nodes (m) and that node.
    pub sag_m: f64,
    pub at: String,
    /// Its stops' least margin: gap less the ends' approach at rest (m; negative: it carries).
    pub stop_margin_m: f64,
}

/// Dense Gaussian elimination with partial pivoting (n ≤ a few hundred).
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c].abs() < 1e-9 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            if f != 0.0 {
                for k in c..n {
                    a[r][k] -= f * a[c][k];
                }
                b[r] -= f * b[c];
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| a[r][k] * x[k]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    Some(x)
}

/// Every lump's sag (module docs).
pub fn measure(cc: &CoarseCar, fitted: &Fitted) -> Vec<LumpSag> {
    let k: Vec<f64> = fitted.rig.car.beams.iter().map(|b| b.k as f64).collect();
    measure_k(cc, &k)
}

/// [`measure`] at the springs `k` (N/m, one per beam of `cc`).
pub fn measure_k(cc: &CoarseCar, k: &[f64]) -> Vec<LumpSag> {
    let lump: HashMap<&str, bool> = cc.parts.iter().map(|p| (p.name.as_str(), p.class == PartClass::Lump)).collect();
    let id: HashMap<&str, usize> = cc.nodes.iter().enumerate().map(|(i, n)| (n.name.as_str(), i)).collect();
    // free: every lump's nodes and the carrier nodes their links land on (the mount's own wall:
    // its beams to the rest of the body are its local stiffness); the rest of the body fixed
    let mut is_free: Vec<bool> = (0..cc.nodes.len()).map(|i| lump[cc.nodes[i].part.as_str()]).collect();
    for b in cc.beams.iter().filter(|b| b.kind == BeamKind::Normal) {
        let (ia, ib) = (id[b.a.as_str()], id[b.b.as_str()]);
        let (la, lb) = (lump[cc.nodes[ia].part.as_str()], lump[cc.nodes[ib].part.as_str()]);
        if la != lb {
            is_free[if la { ib } else { ia }] = true;
        }
    }
    // FE_SAG_FIX (measuring only): "carriers" holds the carrier nodes, or a part's name holds
    // that part's nodes
    if let Ok(v) = std::env::var("FE_SAG_FIX") {
        for i in 0..cc.nodes.len() {
            let l = lump[cc.nodes[i].part.as_str()];
            if (v == "carriers" && !l) || cc.nodes[i].part == v {
                is_free[i] = false;
            }
        }
    }
    let free: Vec<usize> = (0..cc.nodes.len()).filter(|&i| is_free[i]).collect();
    let dof: HashMap<usize, usize> = free.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let n = 3 * free.len();
    let mut a = vec![vec![0.0; n]; n];
    let mut f = vec![0.0; n];
    let p = |i: usize| DVec3::from_array(cc.nodes[i].pos);
    for (j, b) in cc.beams.iter().enumerate() {
        if b.kind != BeamKind::Normal {
            continue;
        }
        let (ia, ib) = (id[b.a.as_str()], id[b.b.as_str()]);
        if !dof.contains_key(&ia) && !dof.contains_key(&ib) {
            continue;
        }
        let u = (p(ib) - p(ia)).normalize_or_zero();
        let k = k[j];
        // k u uᵀ between the two ends (a fixed end drops out)
        for (x, sx) in [(ia, 1.0), (ib, -1.0)] {
            for (y, sy) in [(ia, 1.0), (ib, -1.0)] {
                let (Some(&dx), Some(&dy)) = (dof.get(&x), dof.get(&y)) else { continue };
                for r in 0..3 {
                    for c in 0..3 {
                        a[3 * dx + r][3 * dy + c] += sx * sy * k * u[r] * u[c];
                    }
                }
            }
        }
    }
    for (&i, &k) in &dof {
        if lump[cc.nodes[i].part.as_str()] {
            f[3 * k + 1] = -cc.nodes[i].mass * G;
        }
    }
    let u = solve(a, f).unwrap_or_else(|| vec![f64::NAN; n]);
    let disp = |i: usize| dof.get(&i).map_or(DVec3::ZERO, |&k| DVec3::new(u[3 * k], u[3 * k + 1], u[3 * k + 2]));
    if let Ok(g) = std::env::var("FE_SAG_NODES") {
        // each free node of the named lump and the carrier nodes its links land on: u (mm)
        for &i in &free {
            let n = &cc.nodes[i];
            let linked = cc.beams.iter().any(|b| {
                let (ia, ib) = (id[b.a.as_str()], id[b.b.as_str()]);
                (ia == i && cc.nodes[ib].part == g) || (ib == i && cc.nodes[ia].part == g)
            });
            if n.part == g || linked {
                eprintln!("sag node {} ({}) at {:?}: u {:.3?} mm", n.name, n.part, n.pos, (disp(i) * 1e3).to_array());
            }
        }
    }
    let mut out = Vec::new();
    for part in cc.parts.iter().filter(|p| p.class == PartClass::Lump) {
        let mine: Vec<usize> = free.iter().copied().filter(|&i| cc.nodes[i].part == part.name).collect();
        if mine.is_empty() {
            continue;
        }
        let kg: f64 = mine.iter().map(|&i| cc.nodes[i].mass).sum();
        let mut s = LumpSag { group: part.name.clone(), kg, stop_margin_m: f64::INFINITY, ..Default::default() };
        for (j, b) in cc.beams.iter().enumerate() {
            let (ia, ib) = (id[b.a.as_str()], id[b.b.as_str()]);
            let (ma, mb) = (cc.nodes[ia].part == part.name, cc.nodes[ib].part == part.name);
            if ma == mb {
                continue;
            }
            let d = p(ib) - p(ia);
            let l = d.length();
            let uu = d / l;
            if b.kind == BeamKind::Support && b.role == BeamRole::Stop {
                // its gap: the rest length is l × precompression (P8); the approach at rest
                let gap = l * (1.0 - b.precompression.unwrap_or(1.0));
                let close = -(disp(ib) - disp(ia)).dot(uu);
                s.stop_margin_m = s.stop_margin_m.min(gap - close);
                continue;
            }
            if b.kind != BeamKind::Normal {
                continue;
            }
            s.links += 1;
            s.k_vertical += k[j] * uu.y * uu.y;
        }
        s.rigid_m = kg * G / s.k_vertical.max(1e-9);
        let (sag, at) = mine.iter().map(|&i| (-disp(i).y, i)).fold((f64::MIN, 0), |m, x| if x.0 > m.0 { x } else { m });
        s.sag_m = sag;
        s.at = cc.nodes[at].name.clone();
        out.push(s);
    }
    out
}

/// The P16 row: the largest sag over the lumps, and every stop open at rest.
pub fn rule(sags: &[LumpSag]) -> Rule {
    let worst = sags.iter().max_by(|a, b| a.sag_m.total_cmp(&b.sag_m));
    let stop = sags.iter().map(|s| s.stop_margin_m).fold(f64::INFINITY, f64::min);
    let (value, pass) = match worst {
        Some(w) => (
            format!(
                "{:.2} mm at {} ({}: rigid {:.2} mm on Σk cos² {:.3e} N/m, {} links); stops' least open margin at rest {:.1} mm",
                w.sag_m * 1e3,
                w.at,
                w.group,
                w.rigid_m * 1e3,
                w.k_vertical,
                w.links,
                if stop.is_finite() { stop * 1e3 } else { f64::NAN }
            ),
            w.sag_m.is_finite() && w.sag_m <= SAG_MAX && !(stop < 0.0),
        ),
        None => ("no lumps".into(), true),
    };
    Rule { id: "P16".into(), quantity: "a lump's parked sag on its mounts (static solve, fitted springs; largest)".into(), value, band: format!("<= {:.1} mm, every stop open", SAG_MAX * 1e3), pass: Some(pass) }
}
