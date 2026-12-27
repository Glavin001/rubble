//! An assembly built from a fit file (`tools/vehicle-kit/fit.py`): every part of a measured
//! object as the kit's general shapes, a member as a section swept along its path, a panel
//! as a grid, each at its own gauge and material. The fit file is data and stays where it
//! was made; this code knows nothing of what it was fitted to.
//!
//! Fastening: body pieces are welded wherever they touch ([`weld_touching`]); a bolted piece
//! or a pane is held to the body pieces it touches; a closure hangs on two hinges and a latch
//! at its own edges ([`hang_closures`]). A piece that touches nothing is reported by
//! [`Assembly::resolve`], never fastened across a gap.

use super::asm::{Assembly, Axle, Fasten, Piece, Place, Role, Swept};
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

/// A material from its yield and, when the fit measured it (`fit.py` `FIT_FLOW=1`), its own flow
/// stress: a named grade only when both lie within 5 % of the grade's, else a metal by its own
/// numbers (a grade's flow is the mean of its yield and ultimate; a measured sheet hardens as its
/// own curve does, 510-523 MPa for a 350-380 MPa floor rail against the grade's 395).
pub fn material_flow(yield_pa: f64, flow_pa: Option<f64>) -> Material {
    let Some(flow_pa) = flow_pa.filter(|f| *f > 0.0) else { return material(yield_pa) };
    match material(yield_pa) {
        Material::Steel(g) if (g.flow_pa() - flow_pa).abs() <= 0.05 * g.flow_pa() => Material::Steel(g),
        _ => Material::Metal { density: crate::structure::RHO_STEEL, e_pa: 2.1e11, yield_pa, flow_pa },
    }
}

/// Which closure a catalog part belongs to (a door's outer, inner, beam and window are the door).
fn closure_of(catalog: &str) -> String {
    catalog.trim_start_matches("glass_").trim_end_matches("_outer").trim_end_matches("_inner").trim_end_matches("_beam").to_string()
}

/// What a catalog part is in an assembly, by its name.
pub fn role(catalog: &str) -> Role {
    let c = catalog;
    // a door's window is the door's: it rides on the door's window rails (held to the body
    // pillars it touches, it strapped each door to the ring across its shut line)
    if c.starts_with("door") || c.starts_with("glass_door") || c.starts_with("hood") || c.starts_with("trunk") || c.starts_with("decklid") || c.starts_with("tailgate") {
        Role::Closure
    } else if c.starts_with("fender") || c.starts_with("bumper") || c.contains("cover") || c.contains("glass") || c.contains("lamp") || c.starts_with("subframe") {
        Role::Bolted
    } else {
        Role::Body
    }
}

/// A member swept through its stations: one mesh, or with `split` one per run of its wall
/// ([`super::wall_runs`], open where `open_at` says), each with its wall relative to the
/// member's mean; with `layers` each run as the nested sheets measured ([`super::wall_runs::nested`]).
#[allow(clippy::type_complexity)]
fn member(m: &Value, split: usize, layers: bool) -> Result<(Vec<(super::shape::Tri, f64, Option<Swept>)>, bool), String> {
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
    let along: Vec<f64> = path.iter().scan((0.0, path[0]), |s, p| { s.0 += (*p - s.1).length(); s.1 = *p; Some(s.0) }).collect();
    let wall: Vec<f64> = m["wall_m"].as_array().map_or_else(Vec::new, |w| w.iter().filter_map(Value::as_f64).collect());
    let runs = if split > 0 { super::wall_runs::runs_most(&along, &wall, split) } else { vec![(0, st.len() - 1, 1.0)] };
    let lay: Vec<Vec<f64>> = m["layers_m"].as_array().map_or_else(Vec::new, |v| v.iter().map(|l| l.as_array().map_or_else(Vec::new, |l| l.iter().filter_map(Value::as_f64).collect())).collect());
    let gaps: Vec<Option<[usize; 2]>> = m["open_at"].as_array().map_or_else(Vec::new, |g| g.iter().map(|x| Some([x.get(0)?.as_u64()? as usize, x.get(1)?.as_u64()? as usize])).collect());
    let runs = if closed && gaps.len() == st.len() { super::wall_runs::open_runs(&runs, &gaps) } else { runs.into_iter().map(|(a, b, w)| (a, b, w, None)).collect() };
    let mut out = Vec::new();
    for &(a, b, w, gap) in &runs {
        let shares = if layers && lay.len() == st.len() { super::wall_runs::nested(&lay[a..=b]) } else { vec![1.0] };
        for (j, share) in shares.into_iter().enumerate() {
            let ring = |s: &prim::Station| super::wall_runs::inset(&s.ring, j as f64 * super::wall_runs::LAYER_GAP);
            // (a gap round all but one point of an outline leaves nothing to sweep: that station
            // keeps its whole outline, swept open as the run is)
            let opened = |s: &prim::Station, g: [usize; 2]| Some(super::wall_runs::open_ring(&ring(s), g)).filter(|r| r.len() >= 2).unwrap_or_else(|| ring(s));
            let inset: Vec<prim::Station> = st[a..=b].iter().map(|s| prim::Station { ring: gap.map_or_else(|| ring(s), |g| opened(s, g)), ..s.clone() }).collect();
            let sheets = if lay.len() == st.len() && !layers { 1.0 / super::wall_runs::nested(&lay[a..=b]).iter().map(|s| s * s).sum::<f64>() } else { 1.0 };
            let whole = closed && gap.is_none();
            out.push((prim::sweep(&inset, whole)?, w * share, Some(Swept { stations: inset, closed: whole, sheets })));
        }
    }
    Ok((out, closed))
}

/// A part pressed round several faces: one panel per face, in one mesh (the panels meet at the
/// bends). A patch narrower than one grid cell is left out (its steel stays in the part's gauge).
fn panels(p: &Value) -> Result<super::shape::Tri, String> {
    let mut out: super::shape::Tri = (Vec::new(), Vec::new());
    for q in p["panels"].as_array().ok_or("panels: none")? {
        let Ok((v, t)) = panel(q) else { continue };
        let base = out.0.len() as u32;
        out.0.extend(v);
        out.1.extend(t.into_iter().map(|t| t.map(|i| i + base)));
    }
    if out.1.is_empty() {
        return Err("panels: no patch makes a cell".into());
    }
    Ok(out)
}

/// A part pressed round several faces as one mesh per face (the faces that make a cell).
fn panel_faces(p: &Value) -> Result<Vec<(super::shape::Tri, f64, Option<Swept>)>, String> {
    let out: Vec<(super::shape::Tri, f64, Option<Swept>)> = p["panels"].as_array().ok_or("panels: none")?.iter().filter_map(|q| panel(q).ok()).map(|m| (m, 1.0, None)).collect();
    if out.is_empty() {
        return Err("panels: no patch makes a cell".into());
    }
    Ok(out)
}

fn panel(p: &Value) -> Result<super::shape::Tri, String> {
    let rows: Vec<Vec<Option<DVec3>>> = p["grid"].as_array().ok_or("panel: no grid")?.iter().map(|r| r.as_array().map_or_else(Vec::new, |r| r.iter().map(v3).collect())).collect();
    prim::grid_trimmed(&rows)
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

/// Each seat-frame piece's group: the seat pieces joined to it by a chain of joins between seat
/// pieces (name -> the group's least piece index).
fn seat_groups(a: &Assembly) -> std::collections::HashMap<&str, usize> {
    let idx: std::collections::HashMap<&str, usize> = a.pieces.iter().enumerate().filter(|(_, p)| p.name.starts_with("seat_frame")).map(|(i, p)| (p.name.as_str(), i)).collect();
    let mut up: Vec<usize> = (0..a.pieces.len()).collect();
    fn root(up: &mut [usize], mut i: usize) -> usize {
        while up[i] != i {
            up[i] = up[up[i]];
            i = up[i];
        }
        i
    }
    for f in &a.fastens {
        if let (Some(&i), Some(&j)) = (idx.get(f.a.as_str()), idx.get(f.b.as_str())) {
            let (ri, rj) = (root(&mut up, i), root(&mut up, j));
            up[ri.max(rj)] = ri.min(rj);
        }
    }
    idx.iter().map(|(&nm, &i)| (nm, root(&mut up, i))).collect()
}

/// Weld every two body pieces that touch; hold every other piece to the body pieces it
/// touches (a closure and a bolted piece by bolts, at most `bolts` a pair; a pane bonded).
/// Pieces named in `module` are one bolted assembly: welded to each other where they touch.
pub fn weld_touching(a: &mut Assembly, reach: f64, pitch: f64, bolts: usize, module: &std::collections::HashSet<String>) {
    let n = a.pieces.len();
    let mut add = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            let (ri, rj) = (a.pieces[i].role, a.pieces[j].role);
            let together = module.contains(&a.pieces[i].name) && module.contains(&a.pieces[j].name);
            if ri == Role::Block || rj == Role::Block || (ri != Role::Body && rj != Role::Body && !together) || ri == Role::Closure || rj == Role::Closure {
                continue;
            }
            let Some(pts) = touching(a, i, j, reach, pitch) else { continue };
            let pane = a.pieces[i].material == Material::Glass || a.pieces[j].material == Material::Glass;
            let (kind, pts) = if (ri == Role::Body && rj == Role::Body) || together {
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
    // a bolted piece that touches nothing is held by brackets: bolted to the body or bolted
    // pieces (a subframe's own parts) it comes within a bracket's length of (`3 reach`), at most `bolts` a pair
    let held: std::collections::HashSet<String> = a.fastens.iter().flat_map(|f| [f.a.clone(), f.b.clone()]).collect();
    // (a seat frame's piece, `seat_frame`: part_classify SEAT_BODY_GROUPS, is body as its
    // reference's reduction makes it, held to the floor by its rails' brackets: one that
    // touches nothing is welded the same way, to the body within a bracket's length)
    let seat = |i: usize| a.pieces[i].role == Role::Body && a.pieces[i].name.starts_with("seat_frame");
    // (seat pieces welded only to each other, the runs of one seat member, are loose together:
    // a group is held when any of its pieces is joined to something that is not seat frame)
    let seat_group = seat_groups(a);
    let off_seat: std::collections::HashSet<usize> = a.fastens.iter().filter(|f| !(f.a.starts_with("seat_frame") && f.b.starts_with("seat_frame"))).flat_map(|f| [&f.a, &f.b]).filter_map(|nm| seat_group.get(nm.as_str()).copied()).collect();
    let loose: Vec<usize> = (0..n).filter(|i| if seat(*i) { seat_group.get(a.pieces[*i].name.as_str()).is_some_and(|g| !off_seat.contains(g)) } else { a.pieces[*i].role == Role::Bolted && !held.contains(&a.pieces[*i].name) }).collect();
    let mut more = Vec::new();
    for i in loose {
        for j in (0..n).filter(|j| *j != i && matches!(a.pieces[*j].role, Role::Body | Role::Bolted)) {
            if let Some(pts) = touching(a, i, j, 3.0 * reach, pitch) {
                let pts: Vec<DVec3> = pts.iter().step_by((pts.len() / bolts.max(1)).max(1)).take(bolts).copied().collect();
                let kind = if seat(i) && a.pieces[j].role == Role::Body { JoinKind::Weld } else { JoinKind::Bolt };
                more.push(Fasten { a: a.pieces[i].name.clone(), b: a.pieces[j].name.clone(), kind, place: Place::Points(pts) });
            }
        }
    }
    a.fastens.extend(more);
}

/// A piece the fit files under a closure but that lies outside that closure's largest piece
/// (by more than `tol`) is not part of what opens (a hinge bracket, a striker, a bracket
/// under the floor): it is body. With `whole` (`closure_whole`), the lead's whole catalog part on its side; with `main`
/// (`closure_main`), each of the closure's pieces on that side at least half the lead's span (a split inner's sash passes the skin).
fn apart_from_closures(a: &mut Assembly, catalog: &dyn Fn(&str) -> String, tol: f64, whole: bool, main: bool) {
    let what = |n: &str| closure_of(&catalog(n));
    let side = |n: &str| n.rsplit('_').find(|s| matches!(*s, "l" | "r" | "c")).unwrap_or("c").to_string();
    let ids: Vec<usize> = (0..a.pieces.len()).filter(|i| a.pieces[*i].role == Role::Closure).collect();
    let mut moved = Vec::new();
    for &i in &ids {
        let (w, s) = (what(&a.pieces[i].name), side(&a.pieces[i].name));
        // the closure's widest piece on this side, or the centre's (a hood or lid is one): by
        // extent, since a door's inner reaches round the window but may be the lesser area
        let span = |k: usize| {
            let (lo, hi) = a.pieces[k].bbox();
            (hi - lo).length()
        };
        let lead = ids.iter().copied().filter(|k| what(&a.pieces[*k].name) == w && (side(&a.pieces[*k].name) == s || side(&a.pieces[*k].name) == "c")).max_by(|x, y| span(*x).total_cmp(&span(*y)));
        let Some(lead) = lead.filter(|l| *l != i) else { continue };
        let same = |k: &usize| *k == lead || whole && catalog(&a.pieces[*k].name) == catalog(&a.pieces[lead].name) && side(&a.pieces[*k].name) == side(&a.pieces[lead].name) || main && what(&a.pieces[*k].name) == w && side(&a.pieces[*k].name) == side(&a.pieces[lead].name) && span(*k) >= 0.5 * span(lead);
        let ((lo, hi), (plo, phi)) = (ids.iter().filter(|k| same(k)).map(|k| a.pieces[*k].bbox()).fold((DVec3::MAX, DVec3::MIN), |(l, h), (bl, bh)| (l.min(bl), h.max(bh))), a.pieces[i].bbox());
        if (lo - plo).max(phi - hi).max_element() > tol {
            moved.push(i);
        }
    }
    for i in moved {
        a.pieces[i].role = Role::Body;
        a.notes.push(format!("{}: filed under a closure but outside it, fastened as body", a.pieces[i].name));
    }
}

/// How a closure opens, from what it is: the edge its hinges are on and the edge its latch
/// is on, each as (axis, which end: +1 the larger coordinate), and the axis the two hinges
/// stand apart along. A side door hinges at its front and latches at its rear; a hood hinges
/// at its rear and latches at its nose; a lid hinges at its front; a tailgate at its top.
fn opens(catalog: &str) -> Option<((usize, f64), (usize, f64), usize)> {
    let (x, y, z) = (0, 1, 2);
    if catalog.starts_with("door") {
        Some(((z, 1.0), (z, -1.0), y))
    } else if catalog.starts_with("hood") {
        Some(((z, -1.0), (z, 1.0), x))
    } else if catalog.starts_with("trunk") || catalog.starts_with("decklid") {
        Some(((z, 1.0), (z, -1.0), x))
    } else if catalog.starts_with("tailgate") {
        Some(((y, 1.0), (y, -1.0), x))
    } else {
        None
    }
}

/// The piece's own vertex nearest `p`.
fn on(piece: &Piece, p: DVec3) -> DVec3 {
    piece.mesh.0.iter().copied().min_by(|a, b| (*a - p).length_squared().total_cmp(&(*b - p).length_squared())).unwrap_or(p)
}

/// Hang every closure on two hinges and one latch at its own edges, each fastened to the
/// body piece nearest it (`catalog` names each piece's catalog part). A hinge and a latch are
/// brackets, so `reach` is a bracket's length (0.15 m by default), not a weld's. A closure that does
/// not say how it opens is an error, as is one with no body piece within `reach`.
pub fn hang_closures(a: &mut Assembly, catalog: &dyn Fn(&str) -> String, reach: f64, places: &Value, module: &std::collections::HashSet<String>) -> Result<(), String> {
    // (a bolted module's pieces hold closures as body does: a hood's latch on a bolted radiator support)
    let body: Vec<usize> = (0..a.pieces.len()).filter(|i| a.pieces[*i].role == Role::Body || module.contains(&a.pieces[*i].name)).collect();
    // a closure is its pieces together (a door's outer, inner and beam): keyed by what it is
    // and its side, hung once from its inner panel (its outer when it has none), the rest
    // welded to it where they touch
    let key = |n: &str| {
        let what = closure_of(&catalog(n));
        let side = n.rsplit('_').find(|s| matches!(*s, "l" | "r" | "c")).unwrap_or("c").to_string();
        (what, side)
    };
    // (`closure_centre`: a lid in the middle of the car keeps the pieces of its two edges, which hung on hinges of their own)
    let centre: std::collections::BTreeSet<String> = a.pieces.iter().filter(|p| p.role == Role::Closure && places["_centre"] == true).map(|p| key(&p.name)).filter(|k| k.1 == "c").map(|k| k.0).collect();
    let key = |n: &str| match key(n) {
        (what, _) if centre.contains(&what) => (what, "c".to_string()),
        k => k,
    };
    let mut groups: std::collections::BTreeMap<(String, String), Vec<usize>> = std::collections::BTreeMap::new();
    for (i, p) in a.pieces.iter().enumerate().filter(|(_, p)| p.role == Role::Closure) {
        groups.entry(key(&p.name)).or_default().push(i);
    }
    let mut add = Vec::new();
    for ((what, side), ids) in &groups {
        let rank = |i: &usize| match catalog(&a.pieces[*i].name) {
            c if c.ends_with("_inner") => 0,
            c if c.ends_with("_outer") || !c.ends_with("_beam") => 1,
            _ => 2,
        };
        let lead = *ids.iter().min_by_key(|i| (rank(i), std::cmp::Reverse((a.pieces[**i].area() * 1e6) as i64))).ok_or("a closure with no pieces")?;
        // every two of its pieces that touch are welded, a window bonded (a skin hemmed to its inner and
        // welded to its beam), and together they must be one whole
        let mut whole: Vec<usize> = (0..ids.len()).collect();
        fn root(w: &mut [usize], mut i: usize) -> usize {
            while w[i] != i { w[i] = w[w[i]]; i = w[i]; }
            i
        }
        // (a second pass, the other way round, for pieces still apart, sampled every 1 cm: a small bracket meeting its panel at a corner fell between samples 3 cm apart)
        for late in [false, true] { for x in 0..ids.len() {
            for y in x + 1..ids.len() {
                if late && root(&mut whole, x) == root(&mut whole, y) { continue; }
                if let Some(pts) = if late { touching(a, ids[y], ids[x], 0.02, 0.02) } else { touching(a, ids[x], ids[y], 0.02, 0.06) } {
                    let pane = a.pieces[ids[x]].material == Material::Glass || a.pieces[ids[y]].material == Material::Glass;
                    add.push(Fasten { a: a.pieces[ids[x]].name.clone(), b: a.pieces[ids[y]].name.clone(), kind: if pane { JoinKind::Bond } else { JoinKind::Weld }, place: Place::Points(pts) });
                    let (rx, ry) = (root(&mut whole, x), root(&mut whole, y));
                    whole[rx] = ry;
                }
            }
        } }
        let l = ids.iter().position(|i| *i == lead).unwrap_or(0);
        let rl = root(&mut whole, l);
        if let Some(x) = (0..ids.len()).find(|x| root(&mut whole, *x) != rl) {
            let (d, near) = ids.iter().filter(|j| **j != ids[x]).map(|j| (prim::samples(&a.pieces[ids[x]].mesh, 0.01).iter().map(|p| prim::nearest(*p, &a.pieces[*j].mesh).0).fold(f64::MAX, f64::min), a.pieces[*j].name.as_str())).fold((f64::MAX, ""), |m, v| if v.0 < m.0 { v } else { m });
            return Err(format!("{}: part of {} but not fastened to the rest of it (no piece of it within 20 mm; nearest {near}, {:.0} mm)", a.pieces[ids[x]].name, what, 1e3 * d));
        }
        let c = &a.pieces[lead];
        let (hinge, latch, apart) = opens(what).ok_or_else(|| format!("{}: a closure ({what}) that does not say how it opens", c.name))?;
        let (lo, hi) = ids.iter().map(|i| a.pieces[*i].bbox()).fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(l, h), (bl, bh)| (l.min(bl), h.max(bh)));
        let (mid, ext) = (0.5 * (lo + hi), hi - lo);
        // a hinge or a latch is where the closure's edge comes nearest the body: of the lead's points
        // in the edge's band (its last eighth) near the station along the edge, the one nearest the body
        // the lead's catalog part, all its pieces when fitted as several (`fit.py` FIT_APART; a split door inner's hinges on its largest piece alone sat 15 cm behind its front)
        let mine: Vec<&Piece> = ids.iter().map(|k| &a.pieces[*k]).filter(|q| catalog(&q.name) == catalog(&c.name)).collect();
        let place = |(axis, end): (usize, f64), f: f64| -> Result<(DVec3, String, String), String> {
            let edge = if end > 0.0 { hi[axis] } else { lo[axis] };
            let at = lo[apart] + f * ext[apart];
            let cand: Vec<(DVec3, &str)> = mine.iter().flat_map(|q| q.mesh.0.iter().map(move |v| (*v, q.name.as_str()))).filter(|(v, _)| (v[axis] - edge).abs() <= 0.125 * ext[axis] && (v[apart] - at).abs() <= 0.1 * ext[apart]).collect();
            let cand = if cand.is_empty() { vec![({ let mut p = mid; p[axis] = edge; p[apart] = at; on(c, p) }, c.name.as_str())] } else { cand };
            let best = cand
                .iter()
                .flat_map(|(v, q)| body.iter().map(move |i| (*v, *q, *i)))
                .map(|(v, q, i)| (prim::nearest(v, &a.pieces[i].mesh).0, v, q, i))
                .min_by(|x, y| x.0.total_cmp(&y.0))
                .ok_or("no body")?;
            if best.0 > reach {
                return Err(format!("{}: its {} edge comes no nearer the body than {:.0} mm (a bracket reaches {:.0} mm)", c.name, ["x", "y", "z"][axis], best.0 * 1e3, reach * 1e3));
            }
            Ok((best.1, a.pieces[best.3].name.clone(), best.2.to_string()))
        };
        // given places: the vertex nearest each of the lead's catalog part, fastened to the body piece nearest it
        let at = |q: DVec3| -> Result<(DVec3, String, String), String> {
            let (v, cp) = mine.iter().map(|cp| (on(cp, q), cp)).min_by(|x, y| (x.0 - q).length().total_cmp(&(y.0 - q).length())).unwrap_or((on(c, q), &c));
            let (d, i) = body.iter().map(|&i| (prim::nearest(v, &a.pieces[i].mesh).0, i)).min_by(|x, y| x.0.total_cmp(&y.0)).ok_or("no body")?;
            if d > reach {
                return Err(format!("{}: its place {q:.3?} is {:.0} mm from the body (a bracket reaches {:.0} mm)", c.name, d * 1e3, reach * 1e3));
            }
            Ok((v, a.pieces[i].name.clone(), cp.name.clone()))
        };
        let given = &places[format!("{what}_{side}")];
        let hs: Vec<DVec3> = given["hinges"].as_array().map_or_else(Vec::new, |v| v.iter().filter_map(v3).collect());
        let hinges = if hs.is_empty() { (if apart == 0 && places["_side"] == true { [0.04, 0.96] } else { [0.25, 0.75] }).iter().map(|&f| place(hinge, f)).collect::<Result<Vec<_>, _>>()? } else { hs.into_iter().map(at).collect::<Result<_, _>>()? };
        for (p, b, on_c) in hinges {
            add.push(Fasten { a: on_c, b, kind: JoinKind::Hinge, place: Place::Points(vec![p]) });
        }
        let (p, b, on_c) = match v3(&given["latch"]) {
            Some(q) => at(q)?,
            None => place(latch, 0.5)?,
        };
        add.push(Fasten { a: on_c, b, kind: JoinKind::Latch, place: Place::Points(vec![p]) });
    }
    a.fastens.extend(add);
    Ok(())
}

/// The assembly a fit file describes: parameters `{"fit": PATH, "lumps": PATH}` (the
/// second from `fit_lumps.py`; without it the assembly is body, closures and skin only).
/// An open member (a hat or a channel, `k` points a section) welded by its lips to the sheet it
/// stands on makes a closed cell with it (a floor cross member, a roof bow). Its lip points within
/// `reach` of another body sheet are laid on it: fitted apart, a few millimetres short, the cell
/// stays open and carries a channel's strength, not a box's. Returns the points moved.
pub fn close_open_members(a: &mut Assembly, open: &[(String, usize)], reach: f64) -> usize {
    let mut moved = 0;
    for (name, k) in open {
        let Some(i) = a.pieces.iter().position(|p| &p.name == name && p.role == Role::Body) else { continue };
        if *k < 2 {
            continue;
        }
        let (lo, hi) = a.pieces[i].bbox();
        let near: Vec<usize> = (0..a.pieces.len())
            .filter(|&j| j != i && a.pieces[j].role == Role::Body && {
                let (l, h) = a.pieces[j].bbox();
                (lo - h).max(l - hi).max_element() <= reach
            })
            .collect();
        let n = a.pieces[i].mesh.0.len();
        for v in (0..n).filter(|v| v % k == 0 || v % k == k - 1) {
            let p = a.pieces[i].mesh.0[v];
            let best = near.iter().map(|&j| prim::nearest(p, &a.pieces[j].mesh)).min_by(|x, y| x.0.total_cmp(&y.0));
            if let Some((_, q)) = best.filter(|b| b.0 <= reach && b.0 > 1e-6) {
                a.pieces[i].mesh.0[v] = q;
                moved += 1;
            }
        }
    }
    moved
}

/// Where two body members are welded, a hard point (the reduction keeps a node there): a
/// frame's joints carry its nodes, so a member's beams run joint to joint along its own steel
/// (a roof bow from rail to rail) instead of across the sheet beside it. One point a pair, on
/// the first member at the middle of the welds.
/// A joint whose welds run longer than this (m; the reduction's least beam) is held at both
/// ends of the run with `joint_ends`: a wide foot (a pillar on the sill) carries a moment only
/// through two nodes, at one it is a hinge.
pub const JOINT_SPAN: f64 = 0.12;

pub fn member_joints(a: &mut Assembly, members: &[String], ends: bool) {
    let is = |n: &str| members.iter().any(|m| m == n) && a.piece(n).is_some_and(|p| p.role == Role::Body);
    let mut pts = Vec::new();
    for f in &a.fastens {
        // (a member's own segments meet at a seam, not a joint)
        if f.kind != JoinKind::Weld || !is(&f.a) || !is(&f.b) || super::wall_runs::member_of(&f.a) == super::wall_runs::member_of(&f.b) {
            continue;
        }
        let Place::Points(ws) = &f.place else { continue };
        if ws.is_empty() {
            continue;
        }
        let mid = ws.iter().copied().sum::<DVec3>() / ws.len() as f64;
        let on = |q: DVec3| a.piece(&f.a).map_or(q, |p| prim::nearest(q, &p.mesh).1);
        // the run's two ends: the weld point farthest from the middle, and the one farthest from it
        let far = |from: DVec3| ws.iter().copied().max_by(|x, y| x.distance(from).total_cmp(&y.distance(from))).unwrap_or(from);
        let (e0, e1) = (far(mid), far(far(mid)));
        if ends && e0.distance(e1) > JOINT_SPAN {
            pts.push((format!("joint_{}_{}_a", f.a, f.b), f.a.clone(), on(e0)));
            pts.push((format!("joint_{}_{}_b", f.a, f.b), f.a.clone(), on(e1)));
        } else {
            pts.push((format!("joint_{}_{}", f.a, f.b), f.a.clone(), on(mid)));
        }
    }
    for (n, sheet, at) in pts {
        a.point(&n, &sheet, at);
    }
}

/// A parameter that is a file's path (read as JSON) or the value itself (a committed design
/// carries its fit and lumps inline, so it builds from source alone).
fn inline_or_file(v: &Value) -> Result<Option<Value>, String> {
    match v {
        Value::String(path) => serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?).map(Some).map_err(|e| format!("{path}: {e}")),
        Value::Object(_) => Ok(Some(v.clone())),
        _ => Ok(None),
    }
}

pub fn from_fit(params: &str) -> Result<Assembly, String> {
    let p: Value = serde_json::from_str(if params.trim().is_empty() { "{}" } else { params }).map_err(|e| format!("parameters: {e}"))?;
    let fit = inline_or_file(&p["fit"])?.ok_or("give the fit file: {\"fit\": \"PATH\"} (tools/vehicle-kit/fit.py writes it), or the fit itself")?;
    let mut a = Assembly::new("kit_fit");
    let mut skipped = Vec::new();
    let mut open = Vec::new();
    let parts = fit["parts"].as_object().ok_or("fit: no parts")?;
    let bolted: Vec<&str> = p["bolted"].as_array().map_or_else(Vec::new, |v| v.iter().filter_map(Value::as_str).collect());
    let module_parts: Vec<&str> = p["bolted_assembly"].as_array().map_or_else(Vec::new, |v| v.iter().filter_map(Value::as_str).collect());
    let mut module = std::collections::HashSet::new();
    for (name, part) in parts {
        let catalog = part["catalog"].as_str().unwrap_or(name);
        let gauge = part["gauge_m"].as_f64().unwrap_or(1.0e-3).clamp(0.4e-3, 6.0e-3);
        let yield_pa = part["yield_pa"].as_f64().unwrap_or(240e6);
        // a fit that carries the material's own density (`fit.py` `density_kg_m3`): a light
        // metal (aluminium) is a metal by its own numbers, not steel of the nearest grade
        let light = part["density_kg_m3"].as_f64().filter(|d| *d < 5000.0 && !catalog.contains("glass") && !catalog.contains("cover") && !catalog.contains("lamp"));
        let flow_pa = part["flow_pa"].as_f64();
        let mat = if catalog.contains("glass") { Material::Glass } else if catalog.contains("cover") || catalog.contains("lamp") { Material::Plastic } else { light.map_or_else(|| material_flow(yield_pa, flow_pa), |density| Material::Metal { density, e_pa: part["e_pa"].as_f64().unwrap_or(7.0e10), yield_pa, flow_pa: flow_pa.unwrap_or(1.25 * yield_pa) }) };
        let steel = matches!(mat, Material::Steel(_) | Material::Metal { .. });
        // `whole_across`: a member running across the car stays one sheet, so the reduction's
        // cuts across the car (which take parts whose steel runs across) see its closed cell; `whole`: the catalog parts listed, too
        let across = super::stations::across(part) && p["whole_across"].as_bool().unwrap_or(false) || p["whole"].as_array().is_some_and(|v| v.iter().any(|x| x.as_str() == Some(catalog)));
        let split = steel && role(catalog) == Role::Body && p["wall_runs"].as_bool().unwrap_or(true) && !across;
        let meshes = match part["form"].as_str() {
            Some("member") => member(&part["member"], if split { p["wall_runs_most"].as_u64().map_or(super::wall_runs::RUNS, |v| v as usize) } else { 0 }, /* `wall_runs_most`, default 3 */ p["layers"].as_bool().unwrap_or(false) || p["layers"].as_array().is_some_and(|v| v.iter().any(|x| x.as_str() == Some(catalog)))).map(|(m, closed)| {
                if !closed {
                    open.push((name.clone(), part["member"]["sections"][0].as_array().map_or(0, Vec::len)));
                }
                m
            }),
            Some("panel") => panel(&part["panel"]).map(|m| vec![(m, 1.0, None)]),
            // (with `panel_pieces`, each face its own piece, welded at the bends: a reduction
            // judges a part's load path by its whole shape, and one piece round several faces
            // reads as the face with the most steel)
            // (`panel_pieces` true: every such part; a list: the fit keys or catalog parts named)
            Some("panels") if split && (p["panel_pieces"].as_bool().unwrap_or(false) || p["panel_pieces"].as_array().is_some_and(|v| v.iter().any(|x| x.as_str() == Some(name.as_str()) || x.as_str() == Some(catalog)))) => panel_faces(&part["panels"]),
            Some("panels") => panels(&part["panels"]).map(|m| vec![(m, 1.0, None)]),
            f => Err(format!("form {f:?}")),
        };
        match meshes {
            Ok(meshes) => {
                // the wall that keeps the part's steel: one fitted outline stands for nested
                // sheets (a pillar's outer, reinforcement and inner), so its gauge is the part's
                // mass over the fitted area (each run of a member's wall in proportion), within
                // sheet gauges, 0.4 to 6 mm
                let area = |m: &super::shape::Tri| -> f64 { m.1.iter().map(|t| 0.5 * (m.0[t[1] as usize] - m.0[t[0] as usize]).cross(m.0[t[2] as usize] - m.0[t[0] as usize]).length()).sum() };
                let kg = part["mass_kg"].as_f64().unwrap_or(0.0);
                let wa: f64 = meshes.iter().map(|(m, w, _)| area(m) * w).sum();
                let n = meshes.len();
                let opened = open.last().filter(|o: &&(String, usize)| &o.0 == name).cloned();
                for (k, (mesh, w, swept)) in meshes.into_iter().enumerate() {
                    let kept = steel && (p["measured_gauge"] == true || p["measured_gauge"].as_array().is_some_and(|v| v.iter().any(|x| x == catalog))); // the sheets' gauge (all, or the catalog parts listed); what the outline lacks rides
                    let measured = gauge;
                    let gauge = if kept { gauge } else if kg > 0.0 && wa > 0.0 && steel { (w * kg / (wa * mat.density())).clamp(0.4e-3, 6.0e-3) } else { gauge };
                    // a cover or pane with its own density (or a kept gauge) keeps its measured mass
                    let short = if (kept || !steel && part["density_kg_m3"].is_number()) && wa > 0.0 { (w * kg * area(&mesh) / wa - area(&mesh) * gauge * mat.density()).max(0.0) } else { 0.0 };
                    let mut piece = Piece::sheet(if k == 0 { name.clone() } else { format!("{name}_s{}", k + 1) }, role(catalog), mat, gauge, mesh);
                    piece.swept = swept;
                    piece.measured = Some(measured);
                    piece.deep = part["residual_detail_mm"]["ref_to_fit"][1].as_f64().map(|mm| 1e-3 * mm);
                    // (a catalog part the measured car bolts to the body, not welded: `bolted`)
                    if bolted.contains(&catalog) && piece.role == Role::Body {
                        piece.role = Role::Bolted;
                    }
                    // (`bolted_assembly`, off: catalog parts the measured car welds into one module
                    // bolted to the body: a bumper beam with its crash boxes and radiator support)
                    if module_parts.contains(&catalog) {
                        piece.role = Role::Bolted;
                        module.insert(piece.name.clone());
                    }
                    // (what rides on the part in the measured object: sealer, trim, wiring)
                    piece.mass = part["added_kg"].as_f64().unwrap_or(0.0) / n as f64 + short;
                    piece.drawn = super::drawn::of(part, k);
                    piece.insert = super::drawn::inserts_of(part, piece.drawn.as_ref());
                    // (on by default, KIT_BEAM_BARE=0 turns it off: a bumper beam is bolted but stands behind
                    // its cover, bare steel; drawn as paint it was bound as a skin over its
                    // group's outer nodes 0.3 m away and stood through the crushed cover)
                    let behind = catalog.starts_with("bumper_beam") && std::env::var("KIT_BEAM_BARE").as_deref() != Ok("0");
                    piece.outer = !behind && (catalog.contains("outer") || matches!(role(catalog), Role::Closure | Role::Bolted) || catalog.starts_with("roof_panel"));
                    if let Some(o) = opened.as_ref().filter(|_| k > 0) {
                        open.push((piece.name.clone(), o.1));
                    }
                    a.add(piece);
                }
                if let Some(e) = super::fitted_rides::entries(part) { super::fitted_rides::place(&mut a, name, &e); }
            }
            Err(e) => skipped.push(format!("{name}: {e}")),
        }
    }
    if !skipped.is_empty() {
        return Err(format!("fit: {} parts could not be built: {}", skipped.len(), skipped.join("; ")));
    }
    // (on by default, KIT_DRAW_SHUT=0 turns it off: the painted panels' and lamps' drawn gaps at their shut
    // lines narrowed to a real shut line's width, `kit::drawn_stitch::shut_lines`; drawing only)
    if std::env::var("KIT_DRAW_SHUT").as_deref() != Ok("0") {
        let owner_of = |n: &str| super::wall_runs::member_of(n).to_string();
        let mut names: Vec<String> = Vec::new();
        let mut grids: Vec<&mut super::shape::Tri> = Vec::new();
        for q in a.pieces.iter_mut().filter(|q| (q.outer || q.name.contains("lamp")) && q.material != Material::Glass) {
            // (a lamp drawn as its physics mesh gets its own copy to move: the mesh stays)
            if q.drawn.is_none() && q.name.contains("lamp") {
                q.drawn = Some(q.mesh.clone());
            }
            if let Some(d) = q.drawn.as_mut() {
                names.push(owner_of(&q.name));
                grids.push(d);
            }
        }
        let owner: Vec<usize> = names.iter().map(|n| names.iter().position(|m| m == n).unwrap_or(0)).collect();
        // (three rounds: each moves from both edges' last positions, so facing edges whose
        // nearest partners differ still close)
        let moved: usize = (0..3).map(|_| super::drawn_stitch::shut_lines(&mut grids, &owner)).sum();
        a.notes.push(format!("drawn shut lines: {moved} edge points moved to a {:.0} mm gap", 1e3 * super::drawn_stitch::SHUT_GAP));
    }
    let l = &fit["layout"];
    let num = |k: &str| l[k]["value"].as_f64().ok_or(format!("fit layout: no `{k}`"));
    let (track, tyre_r) = (num("track")?, num("tyre_radius")?);
    a.axles = vec![Axle { wheel_y: num("wheel_centre_y").unwrap_or(tyre_r), ..Axle::car(num("axle_front_z")?, track, tyre_r) }, Axle { wheel_y: num("wheel_centre_y").unwrap_or(tyre_r), ..Axle::car(num("axle_rear_z")?, track, tyre_r) }];
    // (a member's segments are its catalog part too)
    let cats: std::collections::HashMap<String, String> = a.pieces.iter().filter_map(|q| parts.get(super::wall_runs::member_of(&q.name)).map(|v| (q.name.clone(), v["catalog"].as_str().unwrap_or(&q.name).to_string()))).collect();
    apart_from_closures(&mut a, &|n: &str| cats.get(n).cloned().unwrap_or_default(), 0.03, p["closure_whole"].as_bool().unwrap_or(false), p["closure_main"].as_bool().unwrap_or(false));
    let lips = close_open_members(&mut a, &open, p["lip_reach"].as_f64().unwrap_or(0.03));
    a.notes.push(format!("open members: {} lip points laid on the sheet beside them", lips));
    weld_touching(&mut a, p["reach"].as_f64().unwrap_or(0.015), 0.045, 4, &module);
    let dropped = super::partners::keep_measured(&mut a, parts, &cats);
    let declared = super::stations::declared(&mut a, parts); // (the parts' own `points`)
    a.notes.extend((dropped > 0).then(|| format!("skin held only where the measured object holds it: {dropped} fastenings dropped")).into_iter().chain((declared > 0).then(|| format!("{declared} hard points the parts declare"))));
    let members: Vec<String> = a.pieces.iter().filter(|q| parts.get(super::wall_runs::member_of(&q.name)).is_some_and(|v| v["form"] == "member")).filter(|q| !p["joint_skip"].as_array().is_some_and(|s| s.iter().filter_map(Value::as_str).any(|x| cats.get(&q.name).is_some_and(|c| c.starts_with(x))))).map(|q| q.name.clone()).collect(); // (`joint_skip`: catalog prefixes whose joints get no hard point)
    let listed: Vec<&str> = p["member_stations"].as_array().map_or_else(Vec::new, |v| v.iter().filter_map(Value::as_str).collect()); // (`member_stations`, off: the members listed by catalog part get stations too)
    let first = p["stations_first"] == true; // (`stations_first`, off: stations seed before the joints; a joint on a neighbour 8 cm off took a roof bow's end, its own node never placed)
    let mut n = if first { super::stations::add(&mut a, parts, p["across_stations"].as_bool().unwrap_or(false), &listed) } else { 0 };
    p["member_joints"].as_bool().unwrap_or(true).then(|| member_joints(&mut a, &members, p["joint_ends"].as_bool().unwrap_or(false)));
    let sc = if p["sill_corners"].as_bool().unwrap_or(false) { super::sill_corners::add(&mut a) } else { 0 }; a.notes.extend((sc > 0).then(|| format!("{sc} sill corners at member joints")));
    n += if first { 0 } else { super::stations::add(&mut a, parts, p["across_stations"].as_bool().unwrap_or(false), &listed) }; a.notes.extend((n > 0).then(|| format!("stations along members: {n} hard points")));
    let lumps = inline_or_file(&p["lumps"])?;
    // (`closure_places`: closures hang at the lumps file's measured `closures`; a list names which)
    let cp = &p["closure_places"];
    let mut places = lumps.as_ref().filter(|_| cp.as_bool().unwrap_or(cp.is_array())).map_or(Value::Null, |l| match (cp.as_array(), l["closures"].as_object()) { (Some(k), Some(o)) => Value::Object(o.iter().filter(|(n, _)| k.iter().any(|x| x == *n)).map(|(n, v)| (n.clone(), v.clone())).collect()), _ => l["closures"].clone() });
    if p["side_hinges"] == true { if !places.is_object() { places = serde_json::json!({}); } places["_side"] = true.into(); } // (`side_hinges`, off: a hood or lid hinges at its sides)
    if p["closure_centre"] == true { if !places.is_object() { places = serde_json::json!({}); } places["_centre"] = true.into(); } // (`closure_centre`, off: a lid's side pieces are the lid's)
    hang_closures(&mut a, &|n: &str| cats.get(n).cloned().unwrap_or_default(), p["closure_reach"].as_f64().unwrap_or(0.15), &places, &module)?;
    // (`cover_places_partners`, off: a cover's bolt place may also go to a piece of the catalog
    // parts the measured car fastens that cover to, its `fastened_to`; `lumps::bolt_covers`)
    let lumps = lumps.map(|mut l| {
        if p["cover_places_partners"] == true {
            l["covers_partners"] = parts.iter().filter_map(|(n, q)| Some((n.clone(), q.get("fastened_to")?.clone()))).collect::<serde_json::Map<_, _>>().into();
        }
        l
    });
    if let Some(lumps) = &lumps {
        super::lumps::add_lumps(&mut a, lumps, p["mount_reach"].as_f64().unwrap_or(0.08), p["cover_places"].as_bool().unwrap_or(false).then_some(p["cover_reach"].as_f64().unwrap_or(0.2)), p["cover_lamp_places"].as_bool().unwrap_or(false))?;
    }
    super::cover_lip::add_if(&mut a, &p, &cats); // (`cover_lip`, off: the covers' lower lips in the skin)
    Ok(a)
}
