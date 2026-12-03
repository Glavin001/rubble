//! An assembly built from a fit file (`tools/vehicle-kit/fit.py`): every part of a measured
//! object as the kit's general shapes, a member as a section swept along its path, a panel
//! as a grid, each at its own gauge and material. The fit file is data and stays where it
//! was made; this code knows nothing of what it was fitted to.
//!
//! Fastening: body pieces are welded wherever they touch ([`weld_touching`]); a bolted piece
//! or a pane is held to the body pieces it touches; a closure hangs on two hinges and a latch
//! at its own edges ([`hang_closures`]). A piece that touches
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
/// ([`super::wall_runs`]), each with its wall relative to the member's mean.
fn member(m: &Value, split: bool) -> Result<(Vec<(super::shape::Tri, f64)>, bool), String> {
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
    let runs = if split { super::wall_runs::runs(&along, &wall) } else { vec![(0, st.len() - 1, 1.0)] };
    Ok((runs.iter().map(|&(a, b, w)| prim::sweep(&st[a..=b], closed).map(|t| (t, w))).collect::<Result<_, _>>()?, closed))
}

/// A part pressed round several faces: one panel per face, in one mesh (the panels meet at
/// the bends, so one piece holds them). A patch narrower than one grid cell makes no cell
/// and is left out (its steel stays in the part's gauge).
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

/// Weld every two body pieces that touch; hold every other piece to the body pieces it
/// touches (a closure and a bolted piece by bolts, at most `bolts` a pair; a pane bonded).
pub fn weld_touching(a: &mut Assembly, reach: f64, pitch: f64, bolts: usize) {
    let n = a.pieces.len();
    let mut add = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            let (ri, rj) = (a.pieces[i].role, a.pieces[j].role);
            if ri == Role::Block || rj == Role::Block || (ri != Role::Body && rj != Role::Body) || ri == Role::Closure || rj == Role::Closure {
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
    // a bolted piece that touches nothing is held by brackets: bolted to the body or bolted
    // pieces (a subframe's own parts) it comes within a bracket's length of (`3 reach`), at most `bolts` a pair
    let held: std::collections::HashSet<String> = a.fastens.iter().flat_map(|f| [f.a.clone(), f.b.clone()]).collect();
    let loose: Vec<usize> = (0..n).filter(|i| a.pieces[*i].role == Role::Bolted && !held.contains(&a.pieces[*i].name)).collect();
    let mut more = Vec::new();
    for i in loose {
        for j in (0..n).filter(|j| *j != i && matches!(a.pieces[*j].role, Role::Body | Role::Bolted)) {
            if let Some(pts) = touching(a, i, j, 3.0 * reach, pitch) {
                let pts: Vec<DVec3> = pts.iter().step_by((pts.len() / bolts.max(1)).max(1)).take(bolts).copied().collect();
                more.push(Fasten { a: a.pieces[i].name.clone(), b: a.pieces[j].name.clone(), kind: JoinKind::Bolt, place: Place::Points(pts) });
            }
        }
    }
    a.fastens.extend(more);
}

/// A piece the fit files under a closure but that lies outside that closure's largest piece
/// (by more than `tol`) is not part of what opens (a hinge bracket, a striker, a bracket
/// under the floor): it is body, and the assembly's notes say so.
fn apart_from_closures(a: &mut Assembly, catalog: &dyn Fn(&str) -> String, tol: f64) {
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
        let ((lo, hi), (plo, phi)) = (a.pieces[lead].bbox(), a.pieces[i].bbox());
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
/// stand apart along. A side door hinges at its front and latches at its rear; a hood
/// hinges at its rear and latches at its nose; a lid hinges at its front; a tailgate at
/// its top.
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
pub fn hang_closures(a: &mut Assembly, catalog: &dyn Fn(&str) -> String, reach: f64) -> Result<(), String> {
    let body: Vec<usize> = (0..a.pieces.len()).filter(|i| a.pieces[*i].role == Role::Body).collect();
    // a closure is its pieces together (a door's outer, inner and beam): keyed by what it is
    // and its side, hung once from its inner panel (its outer when it has none), the rest
    // welded to it where they touch
    let key = |n: &str| {
        let what = closure_of(&catalog(n));
        let side = n.rsplit('_').find(|s| matches!(*s, "l" | "r" | "c")).unwrap_or("c").to_string();
        (what, side)
    };
    let mut groups: std::collections::BTreeMap<(String, String), Vec<usize>> = std::collections::BTreeMap::new();
    for (i, p) in a.pieces.iter().enumerate().filter(|(_, p)| p.role == Role::Closure) {
        groups.entry(key(&p.name)).or_default().push(i);
    }
    let mut add = Vec::new();
    for ((what, _), ids) in &groups {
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
            while w[i] != i {
                w[i] = w[w[i]];
                i = w[i];
            }
            i
        }
        for x in 0..ids.len() {
            for y in x + 1..ids.len() {
                if let Some(pts) = touching(a, ids[x], ids[y], 0.02, 0.06) {
                    let pane = a.pieces[ids[x]].material == Material::Glass || a.pieces[ids[y]].material == Material::Glass;
                    add.push(Fasten { a: a.pieces[ids[x]].name.clone(), b: a.pieces[ids[y]].name.clone(), kind: if pane { JoinKind::Bond } else { JoinKind::Weld }, place: Place::Points(pts) });
                    let (rx, ry) = (root(&mut whole, x), root(&mut whole, y));
                    whole[rx] = ry;
                }
            }
        }
        let l = ids.iter().position(|i| *i == lead).unwrap_or(0);
        let rl = root(&mut whole, l);
        if let Some(x) = (0..ids.len()).find(|x| root(&mut whole, *x) != rl) {
            return Err(format!("{}: part of {} but not fastened to the rest of it (no piece of it within 20 mm)", a.pieces[ids[x]].name, what));
        }
        let c = &a.pieces[lead];
        let (hinge, latch, apart) = opens(what).ok_or_else(|| format!("{}: a closure ({what}) that does not say how it opens", c.name))?;
        let (lo, hi) = ids.iter().map(|i| a.pieces[*i].bbox()).fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(l, h), (bl, bh)| (l.min(bl), h.max(bh)));
        let mid = 0.5 * (lo + hi);
        // a hinge or a latch is where the closure's edge comes nearest the body: of the lead
        // piece's points in the edge's band (the last eighth of its extent) and near the
        // station along the edge, the one nearest a body piece
        let ext = hi - lo;
        let place = |(axis, end): (usize, f64), f: f64| -> Result<(DVec3, String), String> {
            let edge = if end > 0.0 { hi[axis] } else { lo[axis] };
            let at = lo[apart] + f * ext[apart];
            let cand: Vec<DVec3> = c.mesh.0.iter().copied().filter(|v| (v[axis] - edge).abs() <= 0.125 * ext[axis] && (v[apart] - at).abs() <= 0.1 * ext[apart]).collect();
            let cand = if cand.is_empty() { vec![{ let mut p = mid; p[axis] = edge; p[apart] = at; on(c, p) }] } else { cand };
            let best = cand
                .iter()
                .flat_map(|v| body.iter().map(move |i| (*v, *i)))
                .map(|(v, i)| (prim::nearest(v, &a.pieces[i].mesh).0, v, i))
                .min_by(|x, y| x.0.total_cmp(&y.0))
                .ok_or("no body")?;
            if best.0 > reach {
                return Err(format!("{}: its {} edge comes no nearer the body than {:.0} mm (a bracket reaches {:.0} mm)", c.name, ["x", "y", "z"][axis], best.0 * 1e3, reach * 1e3));
            }
            Ok((best.1, a.pieces[best.2].name.clone()))
        };
        for f in [0.25, 0.75] {
            let (p, b) = place(hinge, f)?;
            add.push(Fasten { a: c.name.clone(), b, kind: JoinKind::Hinge, place: Place::Points(vec![p]) });
        }
        let (p, b) = place(latch, 0.5)?;
        add.push(Fasten { a: c.name.clone(), b, kind: JoinKind::Latch, place: Place::Points(vec![p]) });
    }
    a.fastens.extend(add);
    Ok(())
}

/// The lumps a lumps file states (`tools/vehicle-kit/fit_lumps.py`): each block bolted at its
/// mounts to the metal piece (body or bolted frame) nearest each (an error when none is within `reach`), each riding
/// mass on the body piece nearest its mass centre, and each axle's wheel and hub mass.
/// Half the side of a riding mass's box (m).
const RIDE_HALF: f64 = 0.05;

pub fn add_lumps(a: &mut Assembly, lumps: &Value, reach: f64) -> Result<(), String> {
    // (a lump is mounted on metal: the body or a bolted frame, at the mounts nearest them.
    // Not on another block: the reduction makes blocks fastened together one rigid group)
    let body: Vec<usize> = (0..a.pieces.len()).filter(|i| matches!(a.pieces[*i].role, Role::Body | Role::Bolted) && matches!(a.pieces[*i].material, Material::Steel(_) | Material::Metal { .. })).collect();
    let nearest = |a: &Assembly, p: DVec3| body.iter().map(|i| (prim::nearest(p, &a.pieces[*i].mesh).0, *i)).min_by(|x, y| x.0.total_cmp(&y.0));
    for b in lumps["blocks"].as_array().map_or(&[][..], Vec::as_slice) {
        let name = format!("lump_{}", b["name"].as_str().unwrap_or("block"));
        let (lo, hi) = (v3(&b["lo"]).ok_or(format!("{name}: no box"))?, v3(&b["hi"]).ok_or(format!("{name}: no box"))?);
        // the block about its measured mass centre, inside its extent: a block's mass is
        // spread over its faces, so its box's middle is where its mass is
        let cg = v3(&b["cg"]).map_or(0.5 * (lo + hi), |c| c.clamp(lo, hi));
        // the uniform box with the group's own mass spread (`half`), kept inside its extent;
        // without it, the largest box about the mass centre inside the extent
        let room = (cg - lo).min(hi - cg);
        let half = v3(&b["half"]).map_or(room, |h| h.min(room)).max(DVec3::splat(0.02));
        a.add(Piece::block(&name, b["mass_kg"].as_f64().unwrap_or(0.0), prim::cuboid(cg - half, cg + half)));
        let pts = |v: &Value| -> Vec<DVec3> { v.as_array().map_or_else(Vec::new, |m| m.iter().filter_map(v3).collect()) };
        let mut by: std::collections::BTreeMap<usize, Vec<DVec3>> = std::collections::BTreeMap::new();
        for m in pts(&b["mounts"]) {
            match nearest(a, m) {
                Some((d, i)) if d <= reach => by.entry(i).or_default().push(m),
                Some((d, i)) => return Err(format!("{name}: its mount at {m:.2?} is {:.0} mm from the nearest body piece ({}); the body is not where the mount is", d * 1e3, a.pieces[i].name)),
                None => return Err(format!("{name}: no body to mount on")),
            }
        }
        for (i, pts) in by {
            a.fastens.push(Fasten { a: name.clone(), b: a.pieces[i].name.clone(), kind: JoinKind::Bolt, place: Place::Points(pts) });
        }
    }
    // every block is held by the body
    for p in a.pieces.iter().filter(|p| p.role == Role::Block) {
        if !a.fastens.iter().any(|f| f.a == p.name || f.b == p.name) {
            return Err(format!("{}: no mounts", p.name));
        }
    }
    // what rides (seats, interior, trim; per cell of the measured car, `fit_lumps.py`) is a
    // small light plastic box at its mass centre, bonded at its lower corners to the one metal
    // piece nearest that centre, a closure's included: the reduction carries plastic as mass on
    // the nodes round it, so the mass stays where it is. (Body only put a door's trim on the
    // pillars and sill round it, 45 kg on the door ring that the measured car carries in its
    // doors; a corner each to its own nearest piece strapped a box across a shut line)
    let carriers: Vec<usize> = (0..a.pieces.len()).filter(|i| a.pieces[*i].role != Role::Block && matches!(a.pieces[*i].material, Material::Steel(_) | Material::Metal { .. })).collect();
    for (k, r) in lumps["rides"].as_array().map_or(&[][..], Vec::as_slice).iter().enumerate() {
        let name = format!("rides_{}", r["group"].as_str().unwrap_or("mass").trim_start_matches("other_"));
        let cg = v3(&r["cg"]).ok_or("a riding mass with no mass centre")?;
        let (lo, hi) = (v3(&r["lo"]).unwrap_or(cg), v3(&r["hi"]).unwrap_or(cg));
        // a small box: it only carries its mass at its place (a larger one's own plastic
        // outweighed a light cell's mass, and at the car's edge it read as outer surface)
        let half = (cg - lo).min(hi - cg).clamp(DVec3::splat(0.01), DVec3::splat(RIDE_HALF));
        let mut piece = Piece::sheet(if a.piece(&name).is_some() { format!("{name}_{k}") } else { name }, Role::Bolted, Material::Plastic, 0.5e-3, prim::cuboid(cg - half, cg + half));
        piece.mass = (r["mass_kg"].as_f64().unwrap_or(0.0) - piece.own_mass()).max(0.0);
        let i = carriers.iter().map(|i| (prim::nearest(cg, &a.pieces[*i].mesh).0, *i)).min_by(|x, y| x.0.total_cmp(&y.0)).ok_or("riding mass: no metal")?.1;
        // fastened at its four lower corners (a seat bolted to the floor at its feet): one
        // fastening put the whole mass on one node
        for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            let corner = cg + DVec3::new(sx * half.x, -half.y, sz * half.z);
            let at = prim::nearest(corner, &a.pieces[i].mesh).1;
            a.fastens.push(Fasten { a: piece.name.clone(), b: a.pieces[i].name.clone(), kind: JoinKind::Bond, place: Place::Points(vec![0.5 * (at + corner)]) });
        }
        a.add(piece);
    }
    let mut axles = a.axles.clone();
    axles.sort_by(|p, q| q.z.total_cmp(&p.z));
    for (ax, l) in axles.iter_mut().zip(lumps["axles"].as_array().map_or(&[][..], Vec::as_slice)) {
        ax.wheel_kg = l["wheel_kg"].as_f64().filter(|m| *m > 0.0).unwrap_or(ax.wheel_kg);
        ax.hub_kg = l["hub_kg"].as_f64().filter(|m| *m > 0.0).unwrap_or(ax.hub_kg);
    }
    a.axles = axles;
    Ok(())
}

/// The assembly a fit file describes: parameters `{"fit": PATH, "lumps": PATH}` (the
/// second from `fit_lumps.py`; without it the assembly is body, closures and skin only).
/// An open member (a hat or a channel, `k` points a section) is welded by its lips to the
/// sheet it stands on, and with that sheet makes a closed cell (a floor cross member on the
/// floor, a roof bow under the roof). Its lip points within `reach` of another body sheet
/// are laid on that sheet: fitted apart, a few millimetres short, the cell stays open and
/// the member carries a channel's strength, not a box's. Returns the points moved.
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
pub fn member_joints(a: &mut Assembly, members: &[String]) {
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
        let on = a.piece(&f.a).map_or(mid, |p| prim::nearest(mid, &p.mesh).1);
        pts.push((format!("joint_{}_{}", f.a, f.b), f.a.clone(), on));
    }
    for (n, sheet, at) in pts {
        a.point(&n, &sheet, at);
    }
}

pub fn from_fit(params: &str) -> Result<Assembly, String> {
    let p: Value = serde_json::from_str(if params.trim().is_empty() { "{}" } else { params }).map_err(|e| format!("parameters: {e}"))?;
    let path = p["fit"].as_str().ok_or("give the fit file: {\"fit\": \"PATH\"} (tools/vehicle-kit/fit.py writes it)")?;
    let fit: Value = serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?).map_err(|e| format!("{path}: {e}"))?;
    let mut a = Assembly::new("kit_fit");
    let mut skipped = Vec::new();
    let mut open = Vec::new();
    let parts = fit["parts"].as_object().ok_or("fit: no parts")?;
    for (name, part) in parts {
        let catalog = part["catalog"].as_str().unwrap_or(name);
        let gauge = part["gauge_m"].as_f64().unwrap_or(1.0e-3).clamp(0.4e-3, 6.0e-3);
        let mat = if catalog.contains("glass") { Material::Glass } else if catalog.contains("cover") || catalog.contains("lamp") { Material::Plastic } else { material(part["yield_pa"].as_f64().unwrap_or(240e6)) };
        let steel = matches!(mat, Material::Steel(_) | Material::Metal { .. });
        let split = steel && role(catalog) == Role::Body && p["wall_runs"].as_bool().unwrap_or(true);
        let meshes = match part["form"].as_str() {
            Some("member") => member(&part["member"], split).map(|(m, closed)| {
                if !closed {
                    open.push((name.clone(), part["member"]["sections"][0].as_array().map_or(0, Vec::len)));
                }
                m
            }),
            Some("panel") => panel(&part["panel"]).map(|m| vec![(m, 1.0)]),
            Some("panels") => panels(&part["panels"]).map(|m| vec![(m, 1.0)]),
            f => Err(format!("form {f:?}")),
        };
        match meshes {
            Ok(meshes) => {
                // the wall that keeps the part's steel: one fitted outline stands for nested
                // sheets (a pillar's outer, reinforcement and inner), so its gauge is the
                // part's mass over the fitted area (each run of a member's wall in proportion to
                // it), which keeps the mass and the wall a section cut through it carries
                // (within sheet gauges, 0.4 to 6 mm)
                let area = |m: &super::shape::Tri| -> f64 { m.1.iter().map(|t| 0.5 * (m.0[t[1] as usize] - m.0[t[0] as usize]).cross(m.0[t[2] as usize] - m.0[t[0] as usize]).length()).sum() };
                let kg = part["mass_kg"].as_f64().unwrap_or(0.0);
                let wa: f64 = meshes.iter().map(|(m, w)| area(m) * w).sum();
                let n = meshes.len();
                let opened = open.last().filter(|o: &&(String, usize)| &o.0 == name).cloned();
                for (k, (mesh, w)) in meshes.into_iter().enumerate() {
                    let gauge = if kg > 0.0 && wa > 0.0 && steel { (w * kg / (wa * mat.density())).clamp(0.4e-3, 6.0e-3) } else { gauge };
                    let mut piece = Piece::sheet(if k == 0 { name.clone() } else { format!("{name}_s{}", k + 1) }, role(catalog), mat, gauge, mesh);
                    // (what rides on the part in the measured object: sealer, trim, wiring)
                    piece.mass = part["added_kg"].as_f64().unwrap_or(0.0) / n as f64;
                    piece.outer = catalog.contains("outer") || matches!(role(catalog), Role::Closure | Role::Bolted) || catalog.starts_with("roof_panel");
                    if let Some(o) = opened.as_ref().filter(|_| k > 0) {
                        open.push((piece.name.clone(), o.1));
                    }
                    a.add(piece);
                }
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
    // (a member's segments are its catalog part too)
    let cats: std::collections::HashMap<String, String> = a.pieces.iter().filter_map(|q| parts.get(super::wall_runs::member_of(&q.name)).map(|v| (q.name.clone(), v["catalog"].as_str().unwrap_or(&q.name).to_string()))).collect();
    apart_from_closures(&mut a, &|n: &str| cats.get(n).cloned().unwrap_or_default(), 0.03);
    let lips = close_open_members(&mut a, &open, p["lip_reach"].as_f64().unwrap_or(0.03));
    a.notes.push(format!("open members: {} lip points laid on the sheet beside them", lips));
    weld_touching(&mut a, p["reach"].as_f64().unwrap_or(0.015), 0.045, 4);
    let members: Vec<String> = a.pieces.iter().filter(|q| parts.get(super::wall_runs::member_of(&q.name)).is_some_and(|v| v["form"] == "member")).map(|q| q.name.clone()).collect();
    if p["member_joints"].as_bool().unwrap_or(true) {
        member_joints(&mut a, &members);
    }
    hang_closures(&mut a, &|n: &str| cats.get(n).cloned().unwrap_or_default(), p["closure_reach"].as_f64().unwrap_or(0.15))?;
    if let Some(lp) = p["lumps"].as_str() {
        let lumps: Value = serde_json::from_str(&std::fs::read_to_string(lp).map_err(|e| format!("{lp}: {e}"))?).map_err(|e| format!("{lp}: {e}"))?;
        add_lumps(&mut a, &lumps, p["mount_reach"].as_f64().unwrap_or(0.08))?;
    }
    Ok(a)
}
