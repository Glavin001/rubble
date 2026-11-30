//! Rulebook P15: a mount's beams hold the parked load without yielding.
//!
//! Each held group (a wheel's hub, a lump, a subframe) puts its static weight on the carrier
//! nodes its links land on. A hub's weight is its wheel's static load (the whole car's weight
//! split between the axles by the centre of mass, half a wheel each); a lump's its own nodes'
//! mass. Each link takes a share in proportion to the square of its vertical direction
//! cosine (a vertical link carries, a horizontal one does not). At each carrier node the
//! vertical capacity is the sum over its own group's beams (not the links) of yield × |cos|
//! to the vertical: what the node's beams can hold up before any of them yields. A node whose
//! beams all lie flat (a mount landing on a 1 mm floor pan) has almost none. The margin is
//! capacity / load; the band is at least [`MOUNT_MARGIN`], the dead-load factor of
//! structural design (1.35-1.5 on permanent load, EN 1990 6.4.3.2). A node that fails is a
//! conversion fault (the mount sits on the wrong steel), not a yield to raise.

use super::classify::{Classification, Kind};
use super::draft::Draft;
use super::report::Rule;
use glam::DVec3;
use std::collections::BTreeMap;

/// Least capacity over parked load at a mount node.
pub const MOUNT_MARGIN: f64 = 1.5;
const G: f64 = 9.81;

/// The P15 row: the least margin and its node.
pub fn rule(cls: &Classification, d: &Draft) -> Rule {
    let held = |g: usize| matches!(d.groups[g].kind, Kind::Hub(_) | Kind::Lump | Kind::Subframe);
    let m_all: f64 = d.nodes.iter().map(|n| n.mass).sum::<f64>() + cls.wheels.iter().map(|w| w.wheel_kg).sum::<f64>();
    let zcg = d.nodes.iter().map(|n| n.mass * n.pos.z).sum::<f64>() / d.nodes.iter().map(|n| n.mass).sum::<f64>().max(1e-9);
    let front = ((zcg - cls.zr) / (cls.zf - cls.zr)).clamp(0.0, 1.0);
    let mut weight: BTreeMap<usize, f64> = BTreeMap::new();
    for (g, gr) in d.groups.iter().enumerate() {
        let w = match gr.kind {
            Kind::Hub(wi) => {
                let f = if cls.wheels.get(wi).is_none_or(|w| w.front) { front } else { 1.0 - front };
                0.5 * f * m_all * G
            }
            Kind::Lump | Kind::Subframe => d.of(g).iter().map(|&i| d.nodes[i].mass).sum::<f64>() * G,
            _ => continue,
        };
        weight.insert(g, w);
    }
    // each held group's links (beams to another group) and their vertical shares
    let mut load: BTreeMap<usize, f64> = BTreeMap::new();
    for (&g, &w) in &weight {
        let links: Vec<(usize, f64)> = d
            .beams
            .iter()
            .filter_map(|b| {
                let (ga, gb) = (d.nodes[b.a].group, d.nodes[b.b].group);
                let carrier = if ga == g && gb != g && !held(gb) { b.b } else if gb == g && ga != g && !held(ga) { b.a } else { return None };
                let u = (d.p(b.b) - d.p(b.a)).normalize_or_zero();
                Some((carrier, u.dot(DVec3::Y).powi(2)))
            })
            .collect();
        let sum: f64 = links.iter().map(|x| x.1).sum();
        if sum <= 0.0 {
            continue;
        }
        for (n, s) in links {
            *load.entry(n).or_insert(0.0) += w * s / sum;
        }
    }
    let mut worst: Option<(f64, usize, f64, f64)> = None;
    for (&n, &w) in &load {
        let g = d.nodes[n].group;
        let cap: f64 = d
            .beams
            .iter()
            .filter(|b| (b.a == n || b.b == n) && d.nodes[b.a].group == g && d.nodes[b.b].group == g)
            .map(|b| b.yield_n.unwrap_or(f64::INFINITY) * (d.p(b.b) - d.p(b.a)).normalize_or_zero().dot(DVec3::Y).abs())
            .sum();
        let m = if w > 0.0 { cap / w } else { f64::INFINITY };
        if worst.is_none_or(|x| m < x.0) {
            worst = Some((m, n, cap, w));
        }
    }
    let (value, pass) = match worst {
        Some((m, n, cap, w)) => (format!("{m:.2} at {} ({:.1} kN against {:.1} kN parked)", d.nodes[n].name, cap * 1e-3, w * 1e-3), m >= MOUNT_MARGIN),
        None => ("no mounts".into(), true),
    };
    Rule { id: "P15".into(), quantity: "a mount node's vertical yield capacity / its parked load (least)".into(), value, band: format!(">= {MOUNT_MARGIN}"), pass: Some(pass) }
}
