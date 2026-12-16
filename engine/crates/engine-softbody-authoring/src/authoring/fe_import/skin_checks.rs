//! The skin's rules as code inside the reduction: the lint's own checks
//! (`lint::collision_skin`, `lint::rest_penetration`) run on the draft as the gate will see
//! it (the same names, positions, contacters and self-collision groups), and the skin's
//! measures per part (triangles, edge p50, holes, slivers, the distance from the FE outer
//! surface to the skin).

use super::draft::Draft;
use super::skin_mesh;
use super::skin_surface::Sample;
use crate::authoring::lint::{self, Finding, Level};
use engine_softbody::desc::{SoftNode, SoftTriangle, SoftVehicleDesc};
use glam::DVec3;
use serde::Serialize;
use std::collections::HashMap;

/// The draft's nodes and skin as a desc (what the lint reads).
pub fn desc(d: &Draft) -> SoftVehicleDesc {
    let nodes = d
        .nodes
        .iter()
        .map(|n| SoftNode {
            name: n.name.clone(),
            position: n.pos.as_vec3().to_array(),
            mass: n.mass as f32,
            collision: n.contact,
            self_collision: n.contact,
            self_group: n.group as u32 + 1,
            ..Default::default()
        })
        .collect();
    let triangles = d.tris.iter().map(|t| {
        let mut tri = SoftTriangle { nodes: t.n.map(|i| i as u32), ..Default::default() };
        if t.inner {
            tri.aero[..2].fill(0.0);
        }
        tri
    }).collect();
    SoftVehicleDesc { name: "fe_skin".into(), nodes, triangles, ..Default::default() }
}

/// The skin's hard findings that fail, with every node named in their offenders.
pub fn failures(d: &Draft) -> Vec<(Finding, Vec<usize>)> {
    let ds = desc(d);
    let by: HashMap<&str, usize> = d.nodes.iter().enumerate().map(|(i, n)| (n.name.as_str(), i)).collect();
    let mut f = lint::collision_skin(&ds);
    f.push(lint::rest_penetration(&ds));
    f.into_iter()
        .filter(|x| x.hard && x.level == Level::Fail)
        .map(|x| {
            let mut who: Vec<usize> = Vec::new();
            for o in &x.offenders {
                for tok in o.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
                    if let Some(&i) = by.get(tok) {
                        if !who.contains(&i) {
                            who.push(i);
                        }
                    }
                }
            }
            (x, who)
        })
        .collect()
}

/// One part's skin, measured.
#[derive(Clone, Debug, Default, Serialize)]
pub struct PartSkin {
    pub part: String,
    /// "surface", "hull" (the fallback) or "none".
    pub method: String,
    pub skin_nodes: usize,
    pub nodes_left_out: usize,
    pub triangles: usize,
    pub edge_p50_m: f64,
    /// Loops of open edges under 2.5 m round; and the longer ones (openings).
    pub holes: usize,
    pub openings: usize,
    pub slivers: usize,
    pub surface_m2: f64,
    /// Of it, glass and trim standing in as the part's skin.
    pub stand_in_m2: f64,
    /// FE outer surface (this part's samples) to this part's skin (m): area-weighted mean,
    /// p99, max.
    pub fe_to_skin_mean_m: f64,
    pub fe_to_skin_p99_m: f64,
    pub fe_to_skin_max_m: f64,
    /// Outer surface farther than 5 cm from the skin (m²): concave places spanned or lost.
    pub lost_m2: f64,
    /// Outer surface farther than C1's band from every part's skin (m²): this part's share of
    /// what C1 judges (`skin_fit` grows the parts that hold it).
    pub far_m2: f64,
    /// The underside (rulebook C11): its area (m²), its distance to this part's skin (m;
    /// p99), its triangles (facing down: outward normal's y under -0.3).
    pub under_m2: f64,
    pub under_p99_m: f64,
    pub under_triangles: usize,
    /// The part's colliding nodes (not rigidifiers) and how many lie on a triangle (the
    /// census: 88-97 % of a unibody shell's nodes).
    pub colliding_nodes: usize,
    pub nodes_on_triangle: usize,
}

/// The underside's measures and the nodes on a triangle into `p` ([`PartSkin`]).
pub fn measure_under(d: &Draft, g: usize, under: &[Sample], p: &mut PartSkin) {
    let tris: Vec<[usize; 3]> = d.tris.iter().filter(|t| t.group == g).map(|t| t.n).collect();
    let world: Vec<[DVec3; 3]> = tris.iter().map(|t| t.map(|i| d.p(i))).collect();
    p.under_m2 = under.iter().map(|s| s.area).sum();
    p.under_p99_m = weighted(under, &distances(under, &world)).1;
    p.under_triangles = world.iter().filter(|t| (t[1] - t[0]).cross(t[2] - t[0]).normalize_or_zero().y < -0.3).count();
    let on: std::collections::BTreeSet<usize> = tris.iter().flatten().copied().collect();
    let mine: Vec<usize> = d.of(g).into_iter().filter(|i| d.nodes[*i].contact && !d.rigid.contains(i)).collect();
    p.colliding_nodes = mine.len();
    p.nodes_on_triangle = mine.iter().filter(|i| on.contains(i)).count();
}

pub fn tri_dist(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> f64 {
    lint::tri_dist_pub(p.as_vec3(), a.as_vec3(), b.as_vec3(), c.as_vec3()) as f64
}

/// Each sample's distance to the nearest of `tris` (capped at 1 m).
pub fn distances(samples: &[Sample], tris: &[[DVec3; 3]]) -> Vec<f64> {
    let boxes: Vec<(DVec3, DVec3)> = tris.iter().map(|t| (t[0].min(t[1]).min(t[2]), t[0].max(t[1]).max(t[2]))).collect();
    samples
        .iter()
        .map(|s| {
            let mut best = 1.0f64;
            for (t, (lo, hi)) in tris.iter().zip(&boxes) {
                let out = (*lo - s.p).max(s.p - *hi).max(DVec3::ZERO).length();
                if out < best {
                    best = best.min(tri_dist(s.p, t[0], t[1], t[2]));
                }
            }
            best
        })
        .collect()
}

/// (area-weighted mean, p99, max) of `v` weighted by the samples' areas.
pub fn weighted(samples: &[Sample], v: &[f64]) -> (f64, f64, f64) {
    let total: f64 = samples.iter().map(|s| s.area).sum();
    if total <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let mean = samples.iter().zip(v).map(|(s, x)| s.area * x).sum::<f64>() / total;
    let mut o: Vec<(f64, f64)> = v.iter().copied().zip(samples.iter().map(|s| s.area)).collect();
    o.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut acc = 0.0;
    let mut p99 = o.last().map_or(0.0, |x| x.0);
    for (x, a) in &o {
        acc += a;
        if acc >= 0.99 * total {
            p99 = *x;
            break;
        }
    }
    (mean, p99, o.last().map_or(0.0, |x| x.0))
}

/// The measures of one part's patch.
pub fn measure(d: &Draft, g: usize, samples: &[Sample], method: &str, skin_nodes: usize, left_out: usize) -> PartSkin {
    let tris: Vec<[usize; 3]> = d.tris.iter().filter(|t| t.group == g).map(|t| t.n).collect();
    let world: Vec<[DVec3; 3]> = tris.iter().map(|t| t.map(|i| d.p(i))).collect();
    let mut edges: Vec<(usize, usize)> = tris.iter().flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]).map(|(a, b)| (a.min(b), a.max(b))).collect();
    edges.sort_unstable();
    edges.dedup();
    let mut el: Vec<f64> = edges.iter().map(|&(a, b)| d.len(a, b)).collect();
    el.sort_by(|a, b| a.total_cmp(b));
    let (mut holes, mut openings) = (0, 0);
    let pos: Vec<DVec3> = (0..d.nodes.len()).map(|i| d.p(i)).collect();
    let complete = d.groups[g].kind == super::classify::Kind::Panel && d.groups[g].name.starts_with("fender_")
        && skin_mesh::whole_sheet(d.of(g).iter().filter(|&&i| d.nodes[i].contact).count(), &tris);
    for round in skin_mesh::loop_lengths(&pos, &tris) {
        if round < skin_mesh::FILL_MAX && !complete {
            holes += 1;
        } else {
            openings += 1;
        }
    }
    let slivers = world.iter().filter(|t| {
        let l = (t[0] - t[1]).length().max((t[1] - t[2]).length()).max((t[2] - t[0]).length());
        l > 0.0 && (t[1] - t[0]).cross(t[2] - t[0]).length() / l < skin_mesh::SLIVER * l
    }).count();
    let dist = distances(samples, &world);
    let (mean, p99, max) = weighted(samples, &dist);
    let lost = samples.iter().zip(&dist).filter(|(_, &x)| x > 0.05).map(|(s, _)| s.area).sum();
    if std::env::var("FE_SKIN_DEBUG").is_ok() {
        // where the surface farther than C1's 0.127 m from the skin is, by 0.3 m cell, most first
        let mut at: std::collections::BTreeMap<[i64; 3], (f64, f64, u8)> = Default::default();
        for (s, &x) in samples.iter().zip(&dist).filter(|(_, &x)| x > 0.127) {
            let k = (s.p / 0.3).floor();
            let e = at.entry([k.x as i64, k.y as i64, k.z as i64]).or_default();
            e.0 += s.area;
            e.1 = e.1.max(x);
            e.2 |= 1 << s.kind;
        }
        let mut v: Vec<_> = at.into_iter().collect();
        v.sort_by(|a, b| (b.1 .0).total_cmp(&(a.1 .0)));
        for (k, (a, m, kinds)) in v.iter().take(12) {
            eprintln!("  lost {}: {:.3} m2 at ({:.2}, {:.2}, {:.2}), up to {:.2} m, kinds {kinds:b}", d.groups[g].name, a, k[0] as f64 * 0.3 + 0.15, k[1] as f64 * 0.3 + 0.15, k[2] as f64 * 0.3 + 0.15, m);
        }
    }
    PartSkin {
        part: d.groups[g].name.clone(),
        method: method.into(),
        skin_nodes,
        nodes_left_out: left_out,
        triangles: tris.len(),
        edge_p50_m: el.get(el.len() / 2).copied().unwrap_or(0.0),
        holes,
        openings,
        slivers,
        surface_m2: samples.iter().map(|s| s.area).sum(),
        stand_in_m2: samples.iter().filter(|s| s.kind != super::skin_surface::OWN).map(|s| s.area).sum(),
        fe_to_skin_mean_m: mean,
        fe_to_skin_p99_m: p99,
        fe_to_skin_max_m: max,
        lost_m2: lost,
        ..Default::default()
    }
}
