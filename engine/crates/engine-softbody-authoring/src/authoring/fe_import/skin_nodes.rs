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

/// A hold out of the others' plane leans at least this far out of it (|cos| to its normal).
pub const OUT_OF_PLANE: f64 = 0.3;
/// Its reach (m).
pub const OUT_OF_PLANE_REACH: f64 = 1.2;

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
    let targets: Vec<usize> = d.of(g).into_iter().filter(|&t| t != n && keeps(t)).collect();
    let mut picks = spread_pick(d, n, &targets, HOLD, HOLD_REACH, MIN_BEAM);
    // and its part's nearest rigidifier (behind the skin: a thin panel's depth)
    let rig = targets.iter().copied().filter(|t| d.rigid.contains(t) && !picks.contains(t)).min_by(|&a, &b| d.len(n, a).total_cmp(&d.len(n, b)).then(a.cmp(&b)));
    picks.extend(rig);
    picks.extend(out_of_plane(d, n, &targets, &picks));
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

/// Move the existing nodes near the paint onto it ([`super::skin_snap`]), then add every
/// skinned part's surface nodes and their beams, within each part's node budget
/// (`budget::Budget::room`: the skin's nodes are counted in the part's count, never on top);
/// returns how many nodes were moved or added (the masses are assigned again when any).
pub fn add<F: skin_surface::Faces + ?Sized>(d: &mut Draft, cls: &Classification, faces: &F, budget: &super::budget::Budget) -> usize {
    if std::env::var("FE_SKIN_DEBUG").is_ok() {
        eprintln!("flat before the skin's nodes (B3): {:?}", super::report::flat_nodes(d));
    }
    let surface = faces.side();
    // the underside and the body's bottom: a floor's, a sill's or a rail's node within reach
    // of the body's own lowest steel moves onto it, as onto the paint (placement is free,
    // `deciding-tradeoffs` rule 7; mount nodes stay)
    let low: Option<Vec<Vec<Sample>>> = faces.under().map(|u| u.iter().enumerate().map(|(g, v)| v.iter().chain(faces.bottom().and_then(|b| b.get(g)).into_iter().flatten()).copied().collect()).collect());
    let moved = if std::env::var("FE_SKIN_SNAP").is_ok_and(|v| v == "0") { Vec::new() } else { super::skin_snap::snap(d, cls, surface, low.as_deref()) };
    if std::env::var("FE_SKIN_DEBUG").is_ok() {
        eprintln!("snapped onto the paint: {} nodes {:?}", moved.len(), moved);
    }
    let before = d.nodes.len() - moved.len();
    for (g, gr) in cls.groups.iter().enumerate() {
        if !skin_surface::skinned(gr.kind) || gr.mirror.is_some() {
            continue;
        }
        let sym = !matches!(gr.kind, Kind::Door);
        let have: Vec<DVec3> = d.of(g).into_iter().filter(|i| !d.rigid.contains(i)).map(|i| d.p(i)).collect();
        // within the budget's room (the car's ends first, then the farthest gaps)
        let mut room = budget.room(g, have.len());
        let others = super::summary::Grid::new((0..surface.len()).filter(|&h| h != g).flat_map(|h| surface[h].iter().filter(|s| s.kind != skin_surface::GLASS).map(|s| s.p)).collect(), 0.05);
        let mut pts = skin_surface::surface_nodes_within(&surface[g], &have, cls, g, sym, MIN_BEAM, GROUND_CLEAR, SNAP, room, Some(&others));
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
                d.node(g, format!("{pre}s{k}r"), DVec3::new(-p.x, p.y, p.z), true);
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
    if std::env::var("FE_SKIN_DEBUG").is_ok() {
        eprintln!("flat after the skin's nodes (B3): {:?}", super::report::flat_nodes(d));
    }
    d.nodes.len() - before
}
