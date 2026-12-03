//! An assembly built from a fit file (`tools/vehicle-kit/fit.py`): every part of a measured
//! object as the kit's general shapes, a member as a section swept along its path, a panel
//! as a grid, each at its own gauge and material. The fit file is data and stays where it
//! was made; this code knows nothing of what it was fitted to.
//!
//! Fastening: body pieces are welded wherever they touch ([`weld_touching`]); a closure, a
//! bolted piece or a pane is held to the body pieces it touches. A piece that touches
//! nothing is reported by [`Assembly::resolve`], never fastened across a gap.

use super::asm::{Assembly, Axle, Fasten, Piece, Place, Role};
use super::{prim, JoinKind, Material};
use crate::structure::Grade;
use glam::DVec3;
use serde_json::Value;

fn v3(v: &Value) -> Option<DVec3> {
    Some(DVec3::new(v.get(0)?.as_f64()?, v.get(1)?.as_f64()?, v.get(2)?.as_f64()?))
}

/// A material from its yield: a named grade within 5 %, else a metal by its own numbers.
pub fn material(yield_pa: f64) -> Material {
    [Grade::Mild, Grade::Bh, Grade::Hsla, Grade::Dp600, Grade::Boron]
        .into_iter()
        .find(|g| (g.yield_pa() - yield_pa).abs() <= 0.05 * g.yield_pa())
        .map_or(Material::Metal { density: crate::structure::RHO_STEEL, e_pa: 2.1e11, yield_pa, flow_pa: 1.25 * yield_pa }, Material::Steel)
}

/// What a catalog part is in an assembly, by its name.
pub fn role(catalog: &str) -> Role {
    let c = catalog;
    if c.starts_with("door") || c.starts_with("hood") || c.starts_with("trunk") || c.starts_with("decklid") || c.starts_with("tailgate") {
        Role::Closure
    } else if c.starts_with("fender") || c.starts_with("bumper") || c.contains("cover") || c.contains("glass") || c.contains("lamp") || c.starts_with("subframe") {
        Role::Bolted
    } else {
        Role::Body
    }
}

fn member(m: &Value) -> Result<(super::shape::Tri, bool), String> {
    let pts = |k: &str| -> Result<Vec<DVec3>, String> { m[k].as_array().ok_or(format!("member: no `{k}`"))?.iter().map(|p| v3(p).ok_or(format!("member: a bad point in `{k}`"))).collect() };
    let (path, u, v) = (pts("path")?, pts("u")?, pts("v")?);
    let secs = m["sections"].as_array().ok_or("member: no sections")?;
    if secs.len() != path.len() || u.len() != path.len() || v.len() != path.len() {
        return Err(format!("member: {} path points, {} sections, {} u, {} v", path.len(), secs.len(), u.len(), v.len()));
    }
    let st: Vec<prim::Station> = (0..path.len())
        .map(|i| {
            let ring: Option<Vec<[f64; 2]>> = secs[i].as_array().map(|r| r.iter().filter_map(|q| Some([q.get(0)?.as_f64()?, q.get(1)?.as_f64()?])).collect());
            Ok(prim::Station { at: path[i], u: u[i], v: v[i], ring: ring.ok_or(format!("member: section {i} is not a list"))? })
        })
        .collect::<Result<_, String>>()?;
    let closed = m["closed"].as_bool().unwrap_or(true);
    Ok((prim::sweep(&st, closed)?, closed))
}

fn panel(p: &Value) -> Result<super::shape::Tri, String> {
    let rows: Vec<Vec<Option<DVec3>>> = p["grid"].as_array().ok_or("panel: no grid")?.iter().map(|r| r.as_array().map_or_else(Vec::new, |r| r.iter().map(v3).collect())).collect();
    prim::grid(&rows)
}

/// Pairs of pieces (by index) whose boxes come within `reach`, and the places they touch.
fn touching(a: &Assembly, i: usize, j: usize, reach: f64, pitch: f64) -> Option<Vec<DVec3>> {
    let ((alo, ahi), (blo, bhi)) = (a.pieces[i].bbox(), a.pieces[j].bbox());
    if (alo - bhi).max(blo - ahi).max_element() > reach {
        return None;
    }
    let f = Fasten { a: a.pieces[i].name.clone(), b: a.pieces[j].name.clone(), kind: JoinKind::Weld, place: Place::Touch { reach, pitch } };
    let mut probe = Assembly { pieces: vec![a.pieces[i].clone(), a.pieces[j].clone()], fastens: vec![f], ..Assembly::default() };
    probe.pieces.iter_mut().for_each(|p| p.role = Role::Body);
    probe.resolve().ok().and_then(|r| r.joins.into_iter().next()).map(|j| j.points)
}

/// Weld every two body pieces that touch; hold every other piece to the body pieces it
/// touches (a closure and a bolted piece by bolts, at most `bolts` a pair; a pane bonded).
pub fn weld_touching(a: &mut Assembly, reach: f64, pitch: f64, bolts: usize) {
    let n = a.pieces.len();
    let mut add = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            let (ri, rj) = (a.pieces[i].role, a.pieces[j].role);
            if ri == Role::Block || rj == Role::Block || (ri != Role::Body && rj != Role::Body) {
                continue;
            }
            let Some(pts) = touching(a, i, j, reach, pitch) else { continue };
            let pane = a.pieces[i].material == Material::Glass || a.pieces[j].material == Material::Glass;
            let (kind, pts) = if ri == Role::Body && rj == Role::Body {
                (JoinKind::Weld, pts)
            } else if pane {
                (JoinKind::Bond, pts)
            } else {
                (JoinKind::Bolt, pts.iter().step_by((pts.len() / bolts.max(1)).max(1)).take(bolts).copied().collect())
            };
            add.push(Fasten { a: a.pieces[i].name.clone(), b: a.pieces[j].name.clone(), kind, place: Place::Points(pts) });
        }
    }
    a.fastens.extend(add);
}

/// The assembly a fit file describes: parameters `{"fit": PATH}`.
pub fn from_fit(params: &str) -> Result<Assembly, String> {
    let p: Value = serde_json::from_str(if params.trim().is_empty() { "{}" } else { params }).map_err(|e| format!("parameters: {e}"))?;
    let path = p["fit"].as_str().ok_or("give the fit file: {\"fit\": \"PATH\"} (tools/vehicle-kit/fit.py writes it)")?;
    let fit: Value = serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?).map_err(|e| format!("{path}: {e}"))?;
    let mut a = Assembly::new("kit_fit");
    let mut skipped = Vec::new();
    let parts = fit["parts"].as_object().ok_or("fit: no parts")?;
    for (name, part) in parts {
        let catalog = part["catalog"].as_str().unwrap_or(name);
        let gauge = part["gauge_m"].as_f64().unwrap_or(1.0e-3).clamp(0.4e-3, 6.0e-3);
        let mat = if catalog.contains("glass") { Material::Glass } else if catalog.contains("cover") || catalog.contains("lamp") { Material::Plastic } else { material(part["yield_pa"].as_f64().unwrap_or(240e6)) };
        let mesh = match part["form"].as_str() {
            Some("member") => member(&part["member"]).map(|m| m.0),
            Some("panel") => panel(&part["panel"]),
            f => Err(format!("form {f:?}")),
        };
        match mesh {
            Ok(mesh) => {
                let mut piece = Piece::sheet(name.clone(), role(catalog), mat, gauge, mesh);
                piece.outer = catalog.contains("outer") || matches!(role(catalog), Role::Closure | Role::Bolted) || catalog.starts_with("roof_panel");
                a.add(piece);
            }
            Err(e) => skipped.push(format!("{name}: {e}")),
        }
    }
    if !skipped.is_empty() {
        return Err(format!("fit: {} parts could not be built: {}", skipped.len(), skipped.join("; ")));
    }
    let l = &fit["layout"];
    let num = |k: &str| l[k]["value"].as_f64().ok_or(format!("fit layout: no `{k}`"));
    let (track, tyre_r) = (num("track")?, num("tyre_radius")?);
    a.axles = vec![Axle { wheel_y: num("wheel_centre_y").unwrap_or(tyre_r), ..Axle::car(num("axle_front_z")?, track, tyre_r) }, Axle { wheel_y: num("wheel_centre_y").unwrap_or(tyre_r), ..Axle::car(num("axle_rear_z")?, track, tyre_r) }];
    weld_touching(&mut a, p["reach"].as_f64().unwrap_or(0.015), 0.045, 4);
    Ok(a)
}
