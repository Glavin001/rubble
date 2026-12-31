//! The collision skin's surface nodes: where a part's outer surface has no node of the part
//! on it within [`super::skin_surface::SURFACE_GAP`] (a wheel-arch lip, the cowl, a roof's
//! corner, a bumper's corner), a node there (`skin_surface::surface_nodes`).
//!
//! They are added after the part's beams, the hardware and the suspension links are made:
//! those take the nearest nodes of their part whatever their mass, and a surface node placed
//! with the others moved them (on the box car a 0.4 kg surface node took a rear arm link and
//! the car parked 6.6-22 mm off design against 2.5; the Yaris 6.8 mm). Each is held to its
//! own part by [`HOLD`] beams spanning three directions and one to its nearest rigidifier
//! (a closure's or bumper's depth behind its skin; `hardware::spread_pick`, within
//! [`HOLD_REACH`], at least the solver's least length), with the part's own beam role and
//! placeholder yield (`connect::yield_for`); a symmetric part's are mirrored, and a right
//! door gets its left twin's mirror images. The reduction then gives every node its FE mass
//! again (`mass::assign`): a surface node takes the FE mass nearest it, as every node does,
//! never invented mass. Named `<prefix>s<k>` (`l`, `r`, `c` on a symmetric part).

use super::classify::{Classification, Kind};
use super::coarse::{BeamKind, BeamRole};
use super::connect::{yield_for, zone_at};
use super::draft::{dir_tensor, spread, DBeam, Draft, MIN_BEAM};
use super::hardware::spread_pick;
use super::nodes::{GROUND_CLEAR, SNAP};
use super::skin_surface::{self, Sample};
use glam::DVec3;

/// Beams holding each surface node to its part.
pub const HOLD: usize = 5;
/// Their reach (m).
pub const HOLD_REACH: f64 = 0.6;
/// The least beam-direction spread a hold leaves at the node it holds onto (the B3 braces'
/// own target, `connect`).
pub const HOLD_SPREAD: f64 = 0.03;

/// When every hold of node `n` lies near one plane through it (a node on a flat roof held
/// only by the roof's nodes: the Yaris's sagged 6.8 mm parked), its nearest node of the part
/// out of that plane (|cos| to the plane's normal at least [`OUT_OF_PLANE`], within
/// [`OUT_OF_PLANE_REACH`]), so the node is held in all three directions.
fn out_of_plane(d: &Draft, n: usize, targets: &[usize], picks: &[usize]) -> Option<usize> {
    let dir = |t: usize| (d.p(t) - d.p(n)).normalize_or_zero();
    let (&a, rest) = picks.split_first()?;
    let b = rest.iter().copied().max_by(|&x, &y| dir(x).cross(dir(a)).length().total_cmp(&dir(y).cross(dir(a)).length()).then(y.cmp(&x)))?;
    let nrm = dir(a).cross(dir(b)).normalize_or_zero();
    if nrm == glam::DVec3::ZERO || picks.iter().any(|&t| dir(t).dot(nrm).abs() >= OUT_OF_PLANE) {
        return None;
    }
    targets
        .iter()
        .copied()
        .filter(|&t| t != n && !picks.contains(&t) && !d.has(n, t) && dir(t).dot(nrm).abs() >= OUT_OF_PLANE)
        .filter(|&t| (MIN_BEAM..=OUT_OF_PLANE_REACH).contains(&d.len(n, t)))
        .min_by(|&x, &y| d.len(n, x).total_cmp(&d.len(n, y)).then(x.cmp(&y)))
}

/// The places a part passes over at most because it could not hold a node there (`add`).
pub const UNHELD_MOST: usize = 4;
/// A hold out of the others' plane leans at least this far out of it (|cos| to its normal).
pub const OUT_OF_PLANE: f64 = 0.3;
/// Its reach (m).
pub const OUT_OF_PLANE_REACH: f64 = 1.2;

/// A hold through the air (`FE_HOLD_AIR=1`, off by default): longer than [`AIR_SPAN`] with no
/// other node of its part within [`AIR`] of its middle. A flat roof's skin nodes were held out
/// of their plane by beams to the tunnel through the cabin (1.0 to 1.2 m): posts no car has.
/// The generated sedan had 16 of them yielding at 101 kN together, and its roof could not
/// come down on its floor (2 to 15 mm in the offset block and the pole where the converted
/// cars' roofs came 14 to 267 mm). Measured, not adopted: without them the roof comes 0.2 to
/// 0.6 m, because the floor drops (`docs/generated-vehicles-lessons.md` §30.9).
pub const AIR_SPAN: f64 = 0.9;
pub const AIR: f64 = 0.45;

fn through_air(d: &Draft, g: usize, n: usize, t: usize, brace: bool) -> bool {
    // (`2`: the one brace out of a flat node's plane may cross the air, its in-plane holds not)
    let mode = std::env::var("FE_HOLD_AIR").unwrap_or_default();
    if mode == "3" {
        // a hold is local (0.8 m); only the brace out of a flat node's plane reaches farther
        return !brace && d.len(n, t) > 0.8;
    }
    if !(mode == "1" || mode == "2" && !brace) || d.len(n, t) <= AIR_SPAN {
        return false;
    }
    let mid = 0.5 * (d.p(n) + d.p(t));
    d.of(g).into_iter().all(|o| o == n || o == t || d.p(o).distance(mid) >= AIR)
}

fn hold(d: &mut Draft, cls: &Classification, g: usize, n: usize) {
    let kind = d.groups[g].kind;
    let role = if matches!(kind, Kind::Body | Kind::Frame) { BeamRole::Structure } else { BeamRole::Panel };
    // a hold lies in the panel's plane at the node it holds onto: it may not leave that node's
    // own beams flatter than the B3 brace target (0.03; on the Camry the rear bumper's
    // surface nodes left two of its nodes at 0.02, which the braces could not repair)
    let mut dirs: std::collections::HashMap<usize, Vec<DVec3>> = Default::default();
    for b in d.beams.iter().filter(|b| d.nodes[b.a].group == g && d.nodes[b.b].group == g) {
        dirs.entry(b.a).or_default().push(d.p(b.b) - d.p(b.a));
        dirs.entry(b.b).or_default().push(d.p(b.a) - d.p(b.b));
    }
    // (a symmetric part's holds stay on the node's own side, so the mirror image of a hold
    // lands on the mirror of a node checked here; a centre-plane node takes both)
    let (pn, sym) = (d.p(n), kind != Kind::Door);
    let keeps = |t: usize| {
        let pt = d.p(t);
        let mut v = dirs.get(&t).cloned().unwrap_or_default();
        v.push(pn - pt);
        if sym && pt.x == 0.0 && pn.x != 0.0 {
            v.push(DVec3::new(-pn.x, pn.y, pn.z) - pt);
        }
        (!sym || pt.x * pn.x >= 0.0) && spread(dir_tensor(v.into_iter())).0 >= HOLD_SPREAD
    };
    let targets: Vec<usize> = d.of(g).into_iter().filter(|&t| t != n && keeps(t) && !through_air(d, g, n, t, false)).collect();
    let mut picks = spread_pick(d, n, &targets, HOLD, HOLD_REACH, MIN_BEAM);
    // and its part's nearest rigidifier (behind the skin: a thin panel's depth)
    let rig = targets.iter().copied().filter(|t| d.rigid.contains(t) && !picks.contains(t)).min_by(|&a, &b| d.len(n, a).total_cmp(&d.len(n, b)).then(a.cmp(&b)));
    picks.extend(rig);
    picks.extend(out_of_plane(d, n, &targets, &picks));
    // rulebook B3 by construction on the skin node itself: while its holds (and its part's
    // beams it already has) spread under the target, the target that leans most out of their
    // weak plane per length (|cos| at least OUT_OF_PLANE, within OUT_OF_PLANE_REACH), as
    // `connect::hold_all` braces. One hold at |cos| 0.3 among six leaves the spread near 0.015:
    // the Taurus's rear cover's wrap-round ends (`bprs4`) on its side wall were flat
    // (`FE_ROOF_TIE=1`, a measurement: a body's node in the top tenth of its height takes one
    // brace out of its holds' weak plane whatever their spread; lessons §30.11)
    let roof_tie = matches!(kind, Kind::Body) && std::env::var("FE_ROOF_TIE").is_ok_and(|v| v == "1") && pn.y > 0.9 * d.of(g).into_iter().map(|t| d.p(t).y).fold(f64::MIN, f64::max);
    for round in 0..2 {
        let mut v: Vec<DVec3> = picks.iter().map(|&t| d.p(t) - pn).collect();
        v.extend(dirs.get(&n).cloned().unwrap_or_default());
        let (s0, weak) = spread(dir_tensor(v.into_iter()));
        if s0 >= HOLD_SPREAD && !(roof_tie && round == 0) {
            break;
        }
        // any node of the part on the node's own side: a brace out of a plane flattens no one
        // (the holds' own targets keep their spread, which a skin node not yet held has none of)
        let side: Vec<usize> = d.of(g).into_iter().filter(|&t| t != n && (!sym || d.p(t).x * pn.x >= 0.0)).collect();
        let best = side
            .iter()
            .copied()
            .filter(|&t| !picks.contains(&t) && !d.has(n, t) && (MIN_BEAM..=OUT_OF_PLANE_REACH).contains(&d.len(n, t)) && !through_air(d, g, n, t, true))
            .map(|t| (t, ((d.p(t) - pn) / d.len(n, t)).dot(weak).abs() / (0.3 + d.len(n, t))))
            .filter(|&(t, _)| ((d.p(t) - pn) / d.len(n, t)).dot(weak).abs() >= OUT_OF_PLANE)
            .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
        if std::env::var("FE_SKIN_DEBUG").is_ok() {
            let all: Vec<String> = d.of(g).into_iter().filter(|&t| t != n && (MIN_BEAM..=OUT_OF_PLANE_REACH).contains(&d.len(n, t))).map(|t| format!("{} {:.2} m cos {:.2} target {}", d.nodes[t].name, d.len(n, t), ((d.p(t) - pn) / d.len(n, t)).dot(weak).abs(), targets.contains(&t))).collect();
            eprintln!("hold flat {} ({s0:.3}, weak {weak:.2}): {:?} from {all:?}", d.nodes[n].name, best.map(|b| d.nodes[b.0].name.clone()));
        }
        let Some((t, _)) = best else { break };
        picks.push(t);
    }
    for t in picks {
        let y = yield_for(kind, role, zone_at(cls, 0.5 * (d.p(n) + d.p(t))));
        d.beam(DBeam { a: n, b: t, group: g, kind: BeamKind::Normal, role, yield_n: y, break_n: None, k: None, break_group: None });
    }
}

/// A node of part `g` whose own beams lie near one plane (spread under [`HOLD_SPREAD`], rulebook
/// B3) takes a beam to the surface node of `new` that leans farthest out of that plane (|cos| to
/// its weak axis at least [`OUT_OF_PLANE`], within [`OUT_OF_PLANE_REACH`]), when that lifts it
/// to the target: a surface node near a flat place braces it, as a low one at the rear
/// bumper's side braced the Camry's `bpr3l` before the ends pass took that node's place.
fn brace_flat(d: &mut Draft, cls: &Classification, g: usize, new: &[usize]) {
    let kind = d.groups[g].kind;
    let role = if matches!(kind, Kind::Body | Kind::Frame) { BeamRole::Structure } else { BeamRole::Panel };
    let mut dirs: std::collections::HashMap<usize, Vec<DVec3>> = Default::default();
    for b in d.beams.iter().filter(|b| d.nodes[b.a].group == g && d.nodes[b.b].group == g) {
        dirs.entry(b.a).or_default().push(d.p(b.b) - d.p(b.a));
        dirs.entry(b.b).or_default().push(d.p(b.a) - d.p(b.b));
    }
    let sym = kind != Kind::Door;
    for f in d.of(g) {
        let pf = d.p(f);
        // a symmetric part's left half and centre plane (the right is the mirror's)
        if d.rigid.contains(&f) || new.contains(&f) || (sym && pf.x < 0.0) {
            continue;
        }
        let v = dirs.get(&f).cloned().unwrap_or_default();
        let (s0, weak) = spread(dir_tensor(v.iter().copied()));
        if v.is_empty() || s0 >= HOLD_SPREAD {
            continue;
        }
        let lifts = |t: usize| {
            let mut w = v.clone();
            w.push(d.p(t) - pf);
            spread(dir_tensor(w.into_iter())).0 >= HOLD_SPREAD
        };
        let best = new
            .iter()
            .copied()
            .filter(|&t| !d.has(f, t) && (!sym || d.p(t).x * pf.x >= 0.0 || pf.x == 0.0))
            .filter(|&t| (MIN_BEAM..=OUT_OF_PLANE_REACH).contains(&d.len(f, t)))
            .filter(|&t| (d.p(t) - pf).normalize_or_zero().dot(weak).abs() >= OUT_OF_PLANE && lifts(t))
            .min_by(|&a, &b| d.len(f, a).total_cmp(&d.len(f, b)).then(a.cmp(&b)));
        if std::env::var("FE_SKIN_DEBUG").is_ok() {
            let c: Vec<String> = new.iter().map(|&t| format!("{} {:.2} m cos {:.2} lifts {}", d.nodes[t].name, d.len(f, t), (d.p(t) - pf).normalize_or_zero().dot(weak).abs(), lifts(t))).collect();
            eprintln!("brace flat {} ({s0:.3}): {:?} from {c:?}", d.nodes[f].name, best.map(|t| d.nodes[t].name.clone()));
        }
        if let Some(t) = best {
            let y = yield_for(kind, role, zone_at(cls, 0.5 * (pf + d.p(t))));
            d.beam(DBeam { a: f, b: t, group: g, kind: BeamKind::Normal, role, yield_n: y, break_n: None, k: None, break_group: None });
            dirs.entry(f).or_default().push(d.p(t) - pf);
        }
    }
}

/// Rulebook B2 by construction: a node of part `g` that is no corner of a beamed tetrahedron
/// of its part (`report::in_tetra`) once the skin's nodes took their share of the count (a
/// cover's lower nodes, the Rogue's and the Yaris's `bpr0`, `bpr1`) gets one: two of its own
/// neighbours and a third node of the part within [`OUT_OF_PLANE_REACH`], the fewest new
/// beams first, then the fullest tetrahedron (volume over its longest edge cubed, at least
/// twice `connect::TETRA_MIN`); on a symmetric part on the node's own side, mirrored
/// (`left`: the left half and the centre plane only).
fn close_tetra(d: &mut Draft, cls: &Classification, g: usize, left: bool) {
    let kind = d.groups[g].kind;
    let role = if matches!(kind, Kind::Body | Kind::Frame) { BeamRole::Structure } else { BeamRole::Panel };
    let sym = kind != Kind::Door;
    let side = |p: DVec3, q: DVec3| !sym || p.x * q.x >= 0.0 || q.x == 0.0;
    for f in d.of(g) {
        let pf = d.p(f);
        if (left && sym && pf.x < 0.0) || super::report::in_tetra(d, f) {
            continue;
        }
        // its own neighbours first (any node of the part within reach on its side)
        let mut near: Vec<usize> = d.of(g).into_iter().filter(|&m| m != f && side(pf, d.p(m)) && (d.has(f, m) || (MIN_BEAM..=OUT_OF_PLANE_REACH).contains(&d.len(f, m)))).collect();
        near.sort_by(|&x, &y| (!d.has(f, x), d.len(f, x)).partial_cmp(&(!d.has(f, y), d.len(f, y))).unwrap().then(x.cmp(&y)));
        near.truncate(24);
        let mut best: Option<(usize, f64, [usize; 3])> = None;
        for (i, &a) in near.iter().enumerate() {
            for (j, &b) in near.iter().enumerate().skip(i + 1) {
                for &c in &near[j + 1..] {
                    let pairs = [(f, a), (f, b), (f, c), (a, b), (a, c), (b, c)];
                    if pairs.iter().any(|&(x, y)| !d.has(x, y) && (d.len(x, y) < MIN_BEAM || d.len(x, y) > OUT_OF_PLANE_REACH || !side(d.p(x), d.p(y)))) {
                        continue;
                    }
                    let (pa, pb, pc) = (d.p(a), d.p(b), d.p(c));
                    let v = (pa - pf).dot((pb - pf).cross(pc - pf)).abs() / 6.0;
                    let l = [pa - pf, pb - pf, pc - pf, pb - pa, pc - pa, pc - pb].iter().map(|e| e.length()).fold(0.0, f64::max);
                    let q = v / l.powi(3);
                    if q < 2.0 * super::connect::TETRA_MIN {
                        continue;
                    }
                    let new = pairs.iter().filter(|&&(x, y)| !d.has(x, y)).count();
                    if best.is_none_or(|(bn, bq, _)| new < bn || (new == bn && q > bq)) {
                        best = Some((new, q, [a, b, c]));
                    }
                }
            }
        }
        if std::env::var("FE_SKIN_DEBUG").is_ok() {
            eprintln!("close tetra {}: {:?}", d.nodes[f].name, best.map(|(n, q, t)| (n, q, t.map(|k| d.nodes[k].name.clone()))));
        }
        let Some((_, _, [a, b, c])) = best else { continue };
        for (x, y) in [(f, a), (f, b), (f, c), (a, b), (a, c), (b, c)] {
            if !d.has(x, y) {
                let yv = yield_for(kind, role, zone_at(cls, 0.5 * (d.p(x) + d.p(y))));
                d.beam(DBeam { a: x, b: y, group: g, kind: BeamKind::Normal, role, yield_n: yv, break_n: None, k: None, break_group: None });
            }
        }
    }
}

/// A surface node's image this far off its part's FE surface (m) is not on it: rulebook
/// N6's "over 5 cm", judged as N6 is (the part's FE points).
pub const IMAGE_OFF: f64 = 0.05;

/// Where a surface node's mirror image `q` stands (rulebook N6, 12.ao). An FE part is not
/// always symmetric (the Silverado's right rear door is a closure and its left one is welded
/// into the body, so the body's left side has a door's surface the right has not): an image
/// farther than [`IMAGE_OFF`] from both the part's own steel (`fe`, N6's measure) and its
/// outer surface (`own`) goes to the nearest of that surface within `nodes::MIRROR_REACH`, as the structure's images do; with none in reach, or when
/// that place is nearer than a beam's least length to a node the part has, it stands for
/// nothing and is not placed.
pub fn image(d: &Draft, g: usize, fe: Option<&super::summary::Grid>, own: &super::summary::Grid, q: DVec3) -> Option<DVec3> {
    let near = own.nearest(q, super::nodes::MIRROR_REACH);
    if fe.is_none_or(|f| f.dist(q, super::nodes::MIRROR_REACH) <= IMAGE_OFF) || near.is_some_and(|n| n.1 <= IMAGE_OFF) {
        return Some(q);
    }
    match near {
        Some((i, _)) => Some(own.pts[i as usize]).filter(|m| d.of(g).into_iter().all(|o| d.p(o).distance(*m) >= MIN_BEAM)),
        None => None,
    }
}

/// Move the existing nodes near the paint onto it ([`super::skin_snap`]), then add every
/// skinned part's surface nodes and their beams, within each part's node budget
/// (`budget::Budget::room`: the skin's nodes are counted in the part's count, never on top);
/// returns how many nodes were moved or added (the masses are assigned again when any).
pub fn add<F: skin_surface::Faces + ?Sized>(d: &mut Draft, cls: &Classification, faces: &F, budget: &super::budget::Budget, cands: &[Option<super::nodes::Cands>], locals: &[(usize, DVec3)]) -> usize {
    if std::env::var("FE_SKIN_DEBUG").is_ok() {
        eprintln!("flat before the skin's nodes (B3): {:?}", super::report::flat_nodes(d));
    }
    let surface = faces.side();
    // the underside and the body's bottom: a floor's, a sill's or a rail's node within reach
    // of the body's own lowest steel moves onto it, as onto the paint (placement is free,
    // `deciding-tradeoffs` rule 7; mount nodes stay)
    let low: Option<Vec<Vec<Sample>>> = faces.under().map(|u| u.iter().enumerate().map(|(g, v)| v.iter().chain(faces.bottom().and_then(|b| b.get(g)).into_iter().flatten()).copied().collect()).collect());
    if std::env::var("FE_NODE_USE").is_ok() {
        // the body's structure before the snap: within 2 cm of its surface, within the snap's reach
        for (g, gr) in cls.groups.iter().enumerate() {
            if !matches!(gr.kind, Kind::Body | Kind::Frame) || gr.mirror.is_some() {
                continue;
            }
            let pts: Vec<DVec3> = surface[g].iter().chain(low.as_ref().map_or(&[][..], |l| &l[g][..])).filter(|s| s.kind != skin_surface::GLASS).map(|s| s.p).collect();
            let grid = super::summary::Grid::new(pts, 0.05);
            let ns: Vec<usize> = d.of(g).into_iter().filter(|&i| d.nodes[i].contact && !d.rigid.contains(&i)).collect();
            let dist: Vec<f64> = ns.iter().map(|&i| grid.dist(d.p(i), 0.2)).collect();
            let c = |lo: f64, hi: f64| dist.iter().filter(|&&x| x > lo && x <= hi).count();
            eprintln!("pre-snap {}: {} structure nodes; within 2 cm {}, 2-3 cm {}, 3-10 cm {}, 10-20 cm {}, farther {}", gr.name, ns.len(), c(-1.0, 0.02), c(0.02, 0.03), c(0.03, 0.10), c(0.10, 0.20), c(0.20, f64::MAX));
        }
    }
    let apart: Vec<Vec<usize>> = (0..cls.groups.len()).map(|g| d.of(g).into_iter().filter(|&i| !locals.is_empty() && super::local_points::others(locals, g, &[d.p(i)]).is_empty()).collect()).collect();
    let moved = if std::env::var("FE_SKIN_SNAP").is_ok_and(|v| v == "0") { Vec::new() } else { super::skin_snap::snap(d, cls, surface, low.as_deref()) };
    if std::env::var("FE_NODE_USE").is_ok() {
        eprintln!("snapped onto the surface: {} nodes", moved.len());
    }
    if std::env::var("FE_SKIN_DEBUG").is_ok() {
        eprintln!("snapped onto the paint: {} nodes {:?}", moved.len(), moved);
    }
    let before = d.nodes.len() - moved.len();
    for (g, gr) in cls.groups.iter().enumerate() {
        if !skin_surface::skinned(gr.kind) || gr.mirror.is_some() {
            continue;
        }
        let sym = !matches!(gr.kind, Kind::Door);
        let own: Vec<usize> = d.of(g).into_iter().filter(|i| !d.rigid.contains(i)).collect();
        let have: Vec<DVec3> = own.iter().filter(|i| !apart[g].contains(i)).map(|&i| d.p(i)).collect();
        // within the budget's room (the car's ends first, then the farthest gaps)
        let mut room = budget.room(g, own.len());
        let others = super::summary::Grid::new((0..surface.len()).filter(|&h| h != g).flat_map(|h| surface[h].iter().filter(|s| s.kind != skin_surface::GLASS).map(|s| s.p)).collect(), 0.05);
        // rulebook B3 by construction: a place where the part could not hold a node out of its
        // plane (every node of the part within the holds reach lies near one plane through it:
        // the forward end of the Taurus rear cover on the side wall, a strip one node high) is
        // passed over as if covered, and the room goes to the next widest gap
        // OFF by default (`FE_SKIN_UNHELD=1`, rulebook 12.aj): measured only together with
        // `FE_SNAP_B3`, and the two created 32-76 J in a step in the Taurus's wall crash
        let part: Vec<DVec3> = d.of(g).into_iter().map(|i| d.p(i)).collect();
        let mut skip: Vec<DVec3> = Vec::new();
        let mut pts;
        loop {
            let seen: Vec<DVec3> = have.iter().chain(&skip).copied().collect();
            pts = skin_surface::surface_nodes_within(&surface[g], &seen, cls, g, sym, MIN_BEAM, GROUND_CLEAR, SNAP, room, Some(&others), cands[g].as_ref().map(|c| &c.grid));
            if gr.name == "bumper_beam_F" && std::env::var("FE_FITTED_COVER").as_deref() == Ok("1") && room == 2 {
                if let Some(p) = cands[g].as_ref().and_then(|c| super::hardware::cover_receiver::web(&c.grid, &seen)) {
                    pts = vec![p];
                }
            }
            if gr.name == "bumper_F" && room == 3 && std::env::var("FE_COVER_WRAP").as_deref() == Ok("1")
                && std::env::var("FE_FITTED_COVER").as_deref() == Ok("1")
            {
                if let Some(pair) = pts.iter_mut().find(|p| p.x > 0.) {
                    if let Some(crest) = wrap::crest(surface[g].iter().map(|s| s.p), *pair, &seen) {
                        *pair = crest;
                    }
                }
            }
            let all: Vec<DVec3> = part.iter().copied().chain(pts.iter().flat_map(|q| if sym && q.x != 0.0 { vec![*q, DVec3::new(-q.x, q.y, q.z)] } else { vec![*q] })).collect();
            let unheld = |p: DVec3| {
                let v: Vec<DVec3> = all.iter().filter(|q| (!sym || q.x * p.x >= 0.0) && (MIN_BEAM..=OUT_OF_PLANE_REACH).contains(&q.distance(p))).map(|&q| q - p).collect();
                // flat, and no node leans out of that plane as far as a brace must (the holds rule)
                let (s, weak) = spread(dir_tensor(v.iter().copied()));
                v.len() >= 3 && s < super::report::B3_SPREAD && v.iter().all(|u| u.normalize_or_zero().dot(weak).abs() < OUT_OF_PLANE)
            };
            let bad = if skip.len() >= 2 * UNHELD_MOST || !std::env::var("FE_SKIN_UNHELD").is_ok_and(|v| v == "1") { None } else { pts.iter().copied().find(|&p| unheld(p)) };
            let Some(p) = bad else { break };
            if std::env::var("FE_SKIN_DEBUG").is_ok() {
                eprintln!("surface node of {} at {p:.3} passed over: the part has no node off its plane (B3)", gr.name);
            }
            skip.push(p);
            if sym && p.x != 0.0 {
                skip.push(DVec3::new(-p.x, p.y, p.z));
            }
        }
        if std::env::var("FE_BUDGET_DEBUG").is_ok() {
            eprintln!("skin {}: have {}, room {room}, want {}", gr.name, have.len(), pts.len());
        }
        pts.retain(|p| {
            let u = if sym && p.x != 0.0 { 2 } else { 1 };
            let ok = u <= room;
            room -= if ok { u } else { 0 };
            ok
        });
        if pts.is_empty() {
            continue;
        }
        let twin = cls.groups.iter().position(|o| o.mirror == Some(g));
        let own = super::summary::Grid::new(surface[g].iter().filter(|s| s.kind != skin_surface::GLASS).map(|s| s.p).collect(), 0.05);
        let start = d.beams.len();
        let pre = d.groups[g].prefix.clone();
        let mut new = Vec::new();
        for (k, p) in pts.iter().enumerate() {
            if !sym {
                new.push(d.node(g, format!("{pre}s{k}"), *p, true));
                if let Some(t) = twin {
                    let tp = d.groups[t].prefix.clone();
                    d.node(t, format!("{tp}s{k}"), DVec3::new(-p.x, p.y, p.z), true);
                }
            } else if p.x == 0.0 {
                new.push(d.node(g, format!("{pre}s{k}c"), *p, true));
            } else {
                new.push(d.node(g, format!("{pre}s{k}l"), *p, true));
                if let Some(q) = image(d, g, cands[g].as_ref().map(|c| &c.grid), &own, DVec3::new(-p.x, p.y, p.z)) {
                    d.node(g, format!("{pre}s{k}r"), q, true);
                }
            }
        }
        // each node's holds mirrored before the next is held, so each sees the beams so far
        for &n in &new {
            let from = d.beams.len();
            hold(d, cls, g, n);
            if sym || twin.is_some() {
                d.mirror_beams(from);
            }
        }
        let from = d.beams.len();
        brace_flat(d, cls, g, &new);
        if sym || twin.is_some() {
            d.mirror_beams(from);
        }
        let _ = start;
    }
    // B2 on every skinned part once its skin's nodes are in (`close_tetra`)
    for (g, gr) in cls.groups.iter().enumerate() {
        if !skin_surface::skinned(gr.kind) || gr.mirror.is_some() {
            continue;
        }
        let twin = cls.groups.iter().position(|o| o.mirror == Some(g));
        // the left half and the centre plane, mirrored; then a right node whose left image
        // is not its mirror (an FE part's asymmetry), mirrored back
        for left in [true, false] {
            let from = d.beams.len();
            close_tetra(d, cls, g, left);
            if gr.kind != Kind::Door || twin.is_some() {
                d.mirror_beams(from);
            }
        }
    }
    if std::env::var("FE_SKIN_DEBUG").is_ok() {
        eprintln!("flat after the skin's nodes (B3): {:?}", super::report::flat_nodes(d));
    }
    d.nodes.len() - before
}

mod wrap;
