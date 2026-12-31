//! What comes off ([`engine_vehiclegen::kit::loose`]), made on the finished coarse car: each part a
//! body of its own on its own bolts, every hinge and mount letting go once it is drawn out, and the
//! wheels solid to walls and to other cars.
//!
//! **A part.** Its mass leaves the nodes that carried it, nearest first. Its frame ([`hull`]) is a ring
//! of nodes at the end of each bay along it, and bends between two rings at what its own sheet holds.
//! No part of the car is a block that cannot give ([`gives`], rule B16).
//!
//! **A fastening.** The design's own points where the part is fastened to something else, those
//! within [`ONE_MOUNT`] taken as one. Links run from the part's two nearest nodes to three of the
//! carrier's that span three directions. n links spread over all directions hold n/3 of one link's
//! force in any one, so each is given 3/n of the fastening's. They yield at 0.6 of it (a bracket
//! bends before its bolt tears out) and go together, by force or once drawn out by `travel_m`.
//!
//! **A wheel** is otherwise a ray to the ground, which no wall stops. Six points round the tread on
//! each shoulder, from just above the ground at the front, over the top, to the back, ride the hub's
//! carrier. They do not turn with the wheel, so nothing drags on them, and they meet the ground only
//! when the car is off its wheels. Their spokes are one spring for the tyre and the rim behind it: on
//! a wall at 100 km/h the axle comes 5 cm nearer than the tread, at 190 km/h 13 cm.
//! The sill, the hinge pillar and the door behind a wheel that a wall drives back are held off its axle
//! by push-only stops of the tyre's radius: without them the cabin ran on 40 cm past it at 100 km/h.
//!
//! **Faces.** Only a part that stands clear of the car has any. A hull packed among the car's own
//! panels is pressed on from all sides, and there contact made energy (0.26 % of a pole crash's, and
//! none once the hulls were gone). The rest meet walls and other cars by their points and by the beams
//! between them. A tyre has faces on the side that looks out of the car, ahead of a front wheel and
//! behind a rear one: with none, two cars' wheels ran through each other head-on, and with faces all
//! round, those against its own sill made 0.12 % of energy.
pub(super) mod gives;
mod hull;

use super::super::bumper::{clips::divisors, COVER_CLIP};
use super::super::coarse::*;
use super::super::draft::MIN_BEAM;
use super::super::report::{Report, Rule};
use super::super::summary::Summary;
use crate::glb::Glb;
use engine_vehiclegen::crash::Zone;
use engine_vehiclegen::kit::loose::{right, Breakaway, Loose};
use glam::DVec3;
use std::collections::{BTreeMap, HashMap, HashSet};

/// How far (m) a hull's corner may stand from the drawing's.
const MOVE_MOST: f64 = 0.20;
/// The contact range (m): what starts nearer than this never collides.
pub(super) const APART: f32 = 0.021;
const ONE_MOUNT: f64 = 0.12;
/// How far (m) a fastening's links reach into the carrier.
const REACH: f64 = 0.65;
/// A tyre's points: on each shoulder, and the first and last angle (degrees from straight ahead, up).
const ROUND: usize = 6;
const ANGLES: [f64; 2] = [-20.0, 200.0];
/// A tyre and its wheel's outer half, of the hub's own mass (kg), and one spoke's spring (N/m), stiffer
/// than air alone: with half of it the axle came 5 cm further into the tyre at 190 km/h.
const TYRE_KG: f64 = 6.0;
const SPOKE: f64 = 8.0e5;
/// What a tyre can be driven against: how far beside its width it may stand, and beyond its tread (m).
const BESIDE: f64 = 0.08;
const AHEAD: f64 = 0.40;

/// A part made: its name, and the drawn meshes that go with it.
pub(super) struct Made {
    pub name: String,
    pub meshes: Vec<String>,
    pub faces: bool,
}

fn link(part: &str, a: &str, b: &str, role: BeamRole) -> CoarseBeam {
    CoarseBeam {
        a: a.into(),
        b: b.into(),
        part: part.into(),
        role,
        kind: BeamKind::Normal,
        yield_n: None,
        break_n: None,
        k: None,
        break_group: None,
        deform_group: None,
        deform_limit: None,
        deform_limit_expansion: None,
        break_at_expansion: false,
        tension_yield_n: None,
        sheet_sites: None,
        precompression: None,
    }
}

fn at(car: &CoarseCar, i: usize) -> DVec3 {
    DVec3::from_array(car.nodes[i].pos)
}

/// Every fastening the design lists between this part and what stays: its point, and the group that
/// carries it there.
fn fastenings(part: &Loose, meshes: &[String], flip: bool, s: &Summary, host: &HashMap<String, String>) -> Vec<(DVec3, String)> {
    if let Some(d) = &part.drawn {
        let on = if flip { right(d.on) } else { d.on.into() };
        let side = if flip { -1.0 } else { 1.0 };
        return d.bolts.iter().map(|p| (DVec3::new(side * p[0], p[1], p[2]), on.clone())).collect();
    }
    let named = |id: i64| s.part_index.get(&id).map(|&i| s.model.parts[i].name.as_str());
    let mut out = Vec::new();
    for j in &s.model.joins {
        let (Some(a), Some(b)) = (named(j.a), named(j.b)) else { continue };
        let of = |n: &str| meshes.iter().any(|m| m == n);
        let to = match (of(a), of(b)) {
            (true, false) => b,
            (false, true) => a,
            _ => continue,
        };
        if let Some(h) = host.get(to) {
            out.extend(j.points_m.iter().map(|&p| (DVec3::from_array(p), h.clone())));
        }
    }
    out
}

/// Fastenings close together on one carrier hold as one: where, on what, and how many.
fn mounts(points: Vec<(DVec3, String)>) -> Vec<(DVec3, String, f64)> {
    let mut out: Vec<(DVec3, String, f64)> = Vec::new();
    for (p, h) in points {
        match out.iter_mut().find(|m| m.1 == h && m.0.distance(p) < ONE_MOUNT) {
            Some(m) => {
                m.0 = (m.0 * m.2 + p) / (m.2 + 1.0);
                m.2 += 1.0;
            }
            None => out.push((p, h, 1.0)),
        }
    }
    out
}

type Face = [glam::Vec3; 3];

/// The faces of every part whose faces close round a solid.
fn solids(car: &CoarseCar, pos: &HashMap<&str, glam::Vec3>) -> Vec<Vec<Face>> {
    let mut out = Vec::new();
    for p in &car.parts {
        let own: Vec<&CoarseTri> = car.triangles.iter().filter(|t| t.part == p.name).collect();
        let mut edges: HashMap<(&str, &str), i32> = HashMap::new();
        for t in &own {
            for k in 0..3 {
                let (a, b) = (t.nodes[k].as_str(), t.nodes[(k + 1) % 3].as_str());
                *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
            }
        }
        if !own.is_empty() && edges.values().all(|&n| n == 0) {
            out.push(own.iter().map(|t| t.nodes.each_ref().map(|n| pos[n.as_str()])).collect());
        }
    }
    out
}

/// Whether a line from `p` leaves the solid once more than it enters.
fn within(solid: &[Face], p: glam::Vec3) -> bool {
    let d = glam::Vec3::new(0.531, 0.642, 0.553).normalize();
    let hits = solid.iter().filter(|t| {
        let (e, f) = (t[1] - t[0], t[2] - t[0]);
        let h = d.cross(f);
        let det = e.dot(h);
        if det.abs() < 1e-12 {
            return false;
        }
        let s = p - t[0];
        let u = s.dot(h) / det;
        let q = s.cross(e);
        let v = d.dot(q) / det;
        u >= 0.0 && v >= 0.0 && u + v <= 1.0 && f.dot(q) / det > 0.0
    });
    hits.count() % 2 == 1
}

/// The hull where it crosses nothing of the car at rest: a coarse skin cuts through a lamp or a skirt
/// that lies in it. Of the smaller and shifted hulls that are clear, the one whose corners move least
/// from the drawing, and how far (m) the worst corner moves; none past [`MOVE_MOST`].
fn beside(car: &CoarseCar, pts: &[DVec3], faces: &[[usize; 3]], meets: &dyn Fn(usize) -> bool) -> Option<(Vec<DVec3>, f64)> {
    let pos: HashMap<&str, glam::Vec3> = car.nodes.iter().map(|n| (n.name.as_str(), DVec3::from_array(n.pos).as_vec3())).collect();
    let mid = pts.iter().sum::<DVec3>() / pts.len() as f64;
    let reach = pts.iter().map(|p| p.distance(mid)).fold(0.0, f64::max) + MOVE_MOST + 0.05;
    let near: Vec<Face> = car
        .triangles
        .iter()
        .map(|t| t.nodes.each_ref().map(|n| pos[n.as_str()]))
        .filter(|t| super::contact_skin::reaches(*t, mid.as_vec3(), reach as f32))
        .collect();
    let corners: Vec<glam::Vec3> = car.nodes.iter().filter(|n| n.contact).map(|n| DVec3::from_array(n.pos).as_vec3()).filter(|p| f64::from(p.distance(mid.as_vec3())) < reach).collect();
    let solids = solids(car, &pos);
    let mut tries: Vec<(f64, Vec<DVec3>)> = Vec::new();
    for s in [1.0, 0.9, 0.8, 0.7, 0.6] {
        for k in 0..343 {
            let shift = 0.04 * (DVec3::new((k % 7) as f64, (k / 7 % 7) as f64, (k / 49) as f64) - 3.0);
            let q: Vec<DVec3> = pts.iter().map(|p| mid + (*p - mid) * s + shift).collect();
            let moved = q.iter().zip(pts).map(|(a, b)| a.distance(*b)).fold(0.0, f64::max);
            if moved <= MOVE_MOST {
                tries.push((moved, q));
            }
        }
    }
    tries.sort_by(|a, b| a.0.total_cmp(&b.0));
    tries.into_iter().find(|(_, q)| {
        let p: Vec<glam::Vec3> = q.iter().map(|p| p.as_vec3()).collect();
        let free = |p: glam::Vec3| near.iter().all(|&o| !super::contact_skin::reaches(o, p, APART)) && !solids.iter().any(|s| within(s, p));
        p.iter().enumerate().all(|(i, &p)| !meets(i) || free(p))
            && faces.iter().map(|f| f.map(|i| p[i])).all(|f| {
                near.iter().all(|&o| super::contact_skin::clears(f, o)) && corners.iter().all(|&c| !super::contact_skin::reaches(f, c, APART))
            })
    }).map(|(m, q)| (q, m))
}

/// Three of the carrier's nodes round a fastening: the nearest, then the one most across it, then the
/// one most out of their plane.
fn holders(car: &CoarseCar, carrier: &[usize], from: DVec3, at_m: DVec3) -> Vec<usize> {
    let mut picks: Vec<(usize, DVec3)> = Vec::new();
    for k in 0..3 {
        let best = carrier
            .iter()
            .filter(|&&i| !picks.iter().any(|p| p.0 == i) && at(car, i).distance(from) >= MIN_BEAM && at(car, i).distance(at_m) < REACH)
            .map(|&i| {
                let d = (at(car, i) - from).normalize();
                let new = match k {
                    0 => 1.0,
                    1 => 1.0 - d.dot(picks[0].1).powi(2),
                    _ => d.dot(picks[0].1.cross(picks[1].1).normalize_or_zero()).abs(),
                };
                (i, d, new / (at(car, i).distance(at_m) + 0.1))
            })
            .max_by(|a, b| a.2.total_cmp(&b.2));
        let Some((i, d, _)) = best else { break };
        picks.push((i, d));
    }
    picks.into_iter().map(|p| p.0).collect()
}

/// Take `kg` from the nodes of `from`, the nearest to `p` first and at most half of any.
fn lighten(car: &mut CoarseCar, from: &str, p: DVec3, kg: f64) -> Result<(), String> {
    let own: Vec<usize> = (0..car.nodes.len()).filter(|&i| car.nodes[i].part == from).collect();
    let mut left = kg;
    let floor: HashMap<usize, f64> = own.iter().map(|&i| (i, 0.5 * car.nodes[i].mass)).collect();
    for _ in 0..60 {
        let near = |i: usize| 1.0 / (at(car, i).distance_squared(p) + 0.04);
        let free: Vec<(usize, f64)> = own.iter().filter(|&&i| car.nodes[i].mass > floor[&i] + 1e-9).map(|&i| (i, near(i))).collect();
        let sum: f64 = free.iter().map(|f| f.1).sum();
        if left < 1e-9 || free.is_empty() {
            break;
        }
        let share = left / sum;
        for (i, w) in free {
            let take = (w * share).min(car.nodes[i].mass - floor[&i]);
            car.nodes[i].mass -= take;
            left -= take;
        }
    }
    if left > 1e-6 {
        return Err(format!("{from} cannot give up {kg:.1} kg"));
    }
    Ok(())
}

fn one(car: &mut CoarseCar, part: &Loose, flip: bool, travel: f64, s: &Summary, glb: &Glb, host: &HashMap<String, String>, notes: &mut Vec<String>) -> Result<Made, String> {
    let name = if flip { right(part.name) } else { part.name.into() };
    let meshes: Vec<String> = part.meshes.iter().map(|m| if flip { right(m) } else { (*m).into() }).collect();
    let (mut lo, mut hi) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
    let mut drawn: Vec<[DVec3; 3]> = Vec::new();
    for p in glb.meshes.iter().filter(|m| meshes.contains(&m.name)).flat_map(|m| &m.prims) {
        drawn.extend(p.idx.chunks_exact(3).map(|t| [t[0], t[1], t[2]].map(|i| DVec3::from(p.pos[i as usize].map(f64::from)))));
    }
    for p in drawn.iter().flatten() {
        (lo, hi) = (lo.min(*p), hi.max(*p));
    }
    if lo.x > hi.x {
        return Err(format!("{name}: nothing drawn"));
    }
    let sheets: Vec<_> = s.model.parts.iter().filter(|p| meshes.contains(&p.name)).collect();
    let (kg, from) = match &part.drawn {
        Some(d) => (d.kg, if flip { right(d.on) } else { d.on.into() }),
        None => {
            let first = sheets.first().ok_or_else(|| format!("{name}: no such sheet"))?;
            let from = host.get(&first.name).ok_or_else(|| format!("{name}: nothing carries it"))?;
            (sheets.iter().map(|p| p.total_kg()).sum(), from.clone())
        }
    };
    let mid = (lo + hi) * 0.5;
    lighten(car, &from, mid, kg)?;
    let carrier = car.parts.iter().find(|p| p.name == from).ok_or_else(|| format!("{name}: no part {from}"))?;
    // (what unbolts from the survival cell is no part of it)
    let zone = if carrier.zone == Zone::Cabin { Zone::Door } else { carrier.zone };
    let own = carrier.self_group.clone().unwrap_or(from.clone());
    car.parts.push(CoarsePart { name: name.clone(), class: PartClass::Other, zone, self_group: Some(own) });
    let mut h = hull::frame(&drawn, DVec3::new(0.0, 0.6, 0.0), part.deep_m);
    let whole = part.gives_n.or_else(|| hull::strength(&sheets, (hi - lo).max_element())).ok_or_else(|| format!("{name}: nothing says at what force it gives"))?;
    let faces = if part.faces { std::mem::take(&mut h.faces) } else { Vec::new() };
    let (pts, moved) = beside(car, &h.pts, &faces, &|i| !h.ghost(i)).ok_or_else(|| format!("{name}: no room for its hull beside the car's skin"))?;
    let first = car.nodes.len();
    let ids: Vec<String> = (0..pts.len()).map(|i| format!("{name}_n{i}")).collect();
    for (i, p) in pts.iter().enumerate() {
        car.nodes.push(CoarseNode {
            name: ids[i].clone(),
            part: name.clone(),
            pos: p.to_array().map(|x| (x * 1e4).round() / 1e4),
            mass: kg * h.share[i],
            contact: true,
            zone: None,
        });
        for j in 0..i {
            if h.linked(j, i) {
                if pts[j].distance(*p) <= MIN_BEAM + 1e-3 {
                    return Err(format!("{name}: two points of its frame are too near for a link, and without one it folds for nothing"));
                }
                car.beams.push(link(&name, &ids[j], &ids[i], BeamRole::Brace));
            }
        }
    }
    let (own, links) = gives::frame_of(car, &name);
    let each = gives::give(car, &own, &links, whole);
    if let Some(less) = h.behind {
        let behind: HashSet<&String> = (0..pts.len()).filter(|&i| h.ghost(i)).map(|i| &ids[i]).collect();
        for b in links.iter().map(|&i| i) {
            let b = &mut car.beams[b];
            if behind.contains(&b.a) || behind.contains(&b.b) {
                b.yield_n = Some(each * less);
            }
        }
    }
    for f in faces {
        car.triangles.push(CoarseTri { nodes: f.map(|k| ids[k].clone()), part: name.clone(), inner: true, break_group: None });
    }
    let bolts = mounts(fastenings(part, &meshes, flip, s, host));
    if bolts.is_empty() {
        return Err(format!("{name}: nothing fastens it"));
    }
    let mut taken: HashSet<(usize, usize)> = Default::default();
    for (k, (p, on, n)) in bolts.iter().enumerate() {
        let carrier: Vec<usize> = (0..first).filter(|&i| car.nodes[i].part == *on).collect();
        let mut near: Vec<usize> = (0..pts.len()).filter(|&i| !h.ghost(i)).map(|i| first + i).collect();
        near.sort_by(|&a, &b| at(car, a).distance(*p).total_cmp(&at(car, b).distance(*p)));
        let few = if bolts.len() < 3 { 3 } else { 2 };
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for &a in near.iter().take(few) {
            let free: Vec<usize> = carrier.iter().copied().filter(|&b| !taken.contains(&(a, b))).collect();
            pairs.extend(holders(car, &free, at(car, a), *p).into_iter().map(|b| (a, b)));
        }
        taken.extend(&pairs);
        if pairs.len() < 4 {
            return Err(format!("{name}: {on} has too few nodes round its fastening at {p:.2}"));
        }
        let each = 3.0 * part.hold_n * n / pairs.len() as f64;
        for (a, b) in pairs {
            let long = at(car, a).distance(at(car, b));
            car.beams.push(CoarseBeam {
                yield_n: Some(0.6 * each),
                break_n: Some(each),
                break_group: Some(format!("{name}_bolt{k}")),
                break_at_expansion: true,
                deform_limit_expansion: Some(travel / long),
                ..link(&name, &car.nodes[a].name, &car.nodes[b].name, BeamRole::Mount)
            });
        }
    }
    notes.push(format!("{name}: {kg:.1} kg off {from}, on {} fastenings of {:.1} kN; its hull {:.0} mm from its drawing; {} bays that give at {:.0} kN", bolts.len(), part.hold_n * 1e-3, moved * 1e3, h.bays(), whole * 1e-3));
    Ok(Made { name, meshes, faces: part.faces })
}

/// Hinges, latches and mounts let go once drawn out by `travel`, whatever their force.
fn let_go(car: &mut CoarseCar, travel: f64) -> usize {
    let pos: HashMap<String, DVec3> = car.nodes.iter().map(|n| (n.name.clone(), DVec3::from_array(n.pos))).collect();
    let mut n = 0;
    for b in &mut car.beams {
        if b.break_group.is_some() && b.break_n.is_some() && b.yield_n.is_some() && b.kind == BeamKind::Normal && !b.break_at_expansion && b.sheet_sites.is_none() {
            b.break_at_expansion = true;
            b.deform_limit_expansion = Some(travel / pos[&b.a].distance(pos[&b.b]));
            n += 1;
        }
    }
    n
}

/// Whether a node is one of `reduce`'s rigidifiers by its name (`rg`, a number).
pub(super) fn is_depth(n: &str) -> bool {
    n.split_once("rg").is_some_and(|(_, k)| k.starts_with(|c: char| c.is_ascii_digit()))
}

/// The points that give a door, a bonnet or a boot lid its depth (`reduce`'s `rg`) have no face, and met nothing: at
/// 200 km/h the bonnet's were 0.41 m in the wall. They meet walls and other cars now, and still not their own.
fn depth_points_meet_walls(car: &mut CoarseCar) -> usize {
    let mut k = 0;
    for n in car.nodes.iter_mut().filter(|n| !n.contact && is_depth(&n.name)) {
        n.contact = true;
        k += 1;
    }
    k
}

/// A point on a face of its own part meets nothing that the face does not, and the strictest contact
/// takes no car that has one: it is met by the face alone.
fn faces_own_points(car: &mut CoarseCar) -> usize {
    let pos: HashMap<&str, glam::Vec3> = car.nodes.iter().map(|n| (n.name.as_str(), DVec3::from_array(n.pos).as_vec3())).collect();
    let on: Vec<usize> = (0..car.nodes.len())
        .filter(|&i| {
            let n = &car.nodes[i];
            let mut own = car.triangles.iter().filter(|t| t.part == n.part).peekable();
            n.contact
                && own.peek().is_some()
                && !car.triangles.iter().any(|t| t.nodes.contains(&n.name))
                && own.any(|t| super::contact_skin::reaches(t.nodes.each_ref().map(|k| pos[k.as_str()]), pos[n.name.as_str()], 1e-3))
        })
        .collect();
    for &i in &on {
        car.nodes[i].contact = false;
    }
    on.len()
}

fn tyres(car: &mut CoarseCar, body: &str, loose: &[Made]) -> Result<(), String> {
    let hubs: Vec<String> = car.parts.iter().filter(|p| p.class == PartClass::Wheel).map(|p| p.name.clone()).collect();
    let structure: Vec<usize> = (0..car.nodes.len())
        .filter(|&i| car.nodes[i].contact && !hubs.contains(&car.nodes[i].part) && !loose.iter().any(|m| m.name == car.nodes[i].part))
        .collect();
    let middle = car.wheels.iter().map(|w| w.center[2]).sum::<f64>() / car.wheels.len().max(1) as f64;
    for w in car.wheels.clone() {
        let hub = car.nodes.iter().find(|n| n.name == w.hub[0]).ok_or("a wheel without its hub")?.part.clone();
        let zone = car.parts.iter().find(|p| p.name == hub).ok_or("a hub without its part")?.zone;
        let name = format!("tyre_{}", w.name.to_ascii_lowercase());
        let c = DVec3::from_array(w.center);
        lighten(car, &hub, c, TYRE_KG)?;
        let knuckle: Vec<usize> = (0..car.nodes.len()).filter(|&i| car.nodes[i].part == hub).collect();
        // What stands round the tread comes no nearer the axle than the tyre's radius.
        for &i in &structure {
            let p = at(car, i);
            let round = (p - c).with_x(0.0).length();
            if (p.x - c.x).abs() < 0.5 * w.width + BESIDE && round > w.radius && round < w.radius + AHEAD {
                let far = |n: &String| car.nodes.iter().find(|x| x.name == *n).map_or(f64::MAX, |x| DVec3::from_array(x.pos).distance(p));
                let axle = w.hub.iter().min_by(|a, b| far(a).total_cmp(&far(b))).unwrap();
                let precompression = Some(w.radius / far(axle));
                let row = CoarseBeam { kind: BeamKind::Support, k: Some(SPOKE), precompression, ..link(&hub, axle, &car.nodes[i].name, BeamRole::Stop) };
                match car.beams.iter().position(|b| (&b.a, &b.b) == (&row.a, &row.b) || (&b.a, &b.b) == (&row.b, &row.a)) {
                    None => car.beams.push(row),
                    // (a softer stop that it had already)
                    Some(j) if car.beams[j].kind == BeamKind::Support => car.beams[j] = row,
                    Some(_) => {}
                }
            }
        }
        // The knuckle itself stops at a wall too, when a tyre has been folded aside.
        for &i in &knuckle {
            car.nodes[i].contact = true;
        }
        car.parts.push(CoarsePart { name: name.clone(), class: PartClass::Tyre, zone, self_group: Some(body.into()) });
        let out = c.x.signum();
        let id = |k: usize, side: usize| format!("{name}_{k}{}", ["i", "o"][side]);
        for k in 0..ROUND {
            let a = (ANGLES[0] + (ANGLES[1] - ANGLES[0]) * k as f64 / (ROUND - 1) as f64).to_radians();
            for side in 0..2 {
                let across = out * w.width * (side as f64 - 0.5);
                let p = c + DVec3::new(across, w.radius * a.sin(), w.radius * a.cos());
                car.nodes.push(CoarseNode { name: id(k, side), part: name.clone(), pos: p.to_array().map(|x| (x * 1e4).round() / 1e4), mass: TYRE_KG / (2 * ROUND) as f64, contact: true, zone: None });
                for &h in &knuckle {
                    if at(car, h).distance(p) > MIN_BEAM + 1e-3 {
                        let to = car.nodes[h].name.clone();
                        car.beams.push(CoarseBeam { k: Some(SPOKE), ..link(&name, &id(k, side), &to, BeamRole::Brace) });
                    }
                }
            }
            car.beams.push(CoarseBeam { k: Some(SPOKE), ..link(&name, &id(k, 0), &id(k, 1), BeamRole::Brace) });
            for (p, q) in [(0, 0), (1, 1), (0, 1), (1, 0)].into_iter().filter(|_| k > 0) {
                car.beams.push(CoarseBeam { k: Some(SPOKE), ..link(&name, &id(k - 1, p), &id(k, q), BeamRole::Brace) });
            }
            // A face to what comes from outside the car, ahead of a front wheel and behind a rear one.
            let mid = (ROUND - 1) as f64 / 2.0;
            if k > 0 && (k as f64 - 0.5 < mid) == (c.z > middle) && k as f64 - 0.5 != mid {
                let quad = [id(k - 1, 0), id(k - 1, 1), id(k, 1), id(k, 0)];
                for t in [[0, 1, 2], [0, 2, 3]] {
                    let t = if out > 0.0 { t } else { [t[0], t[2], t[1]] };
                    car.triangles.push(CoarseTri { nodes: t.map(|i| quad[i].clone()), part: name.clone(), inner: true, break_group: None });
                }
            }
        }
    }
    Ok(())
}

/// The links of each of a bumper cover's fastenings, by the fastening's name.
fn cover_sites(car: &CoarseCar, cover: &str) -> BTreeMap<String, Vec<usize>> {
    let own: HashSet<&str> = car.nodes.iter().filter(|n| n.part == cover).map(|n| n.name.as_str()).collect();
    let mut sites: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, b) in car.beams.iter().enumerate() {
        let Some(g) = &b.break_group else { continue };
        if b.part == cover && b.kind == BeamKind::Normal && own.contains(b.a.as_str()) != own.contains(b.b.as_str()) {
            sites.entry(g.clone()).or_default().push(i);
        }
    }
    sites
}

/// The links of each joint between the wheels' knuckles and the car, by the joint's name.
fn knuckle_sites(car: &CoarseCar) -> BTreeMap<String, Vec<usize>> {
    let hubs: HashSet<&str> = car.parts.iter().filter(|p| p.class == PartClass::Wheel).map(|p| p.name.as_str()).collect();
    let mut sites: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, b) in car.beams.iter().enumerate() {
        let Some(g) = &b.break_group else { continue };
        if b.role == BeamRole::Mount && b.kind == BeamKind::Normal && hubs.contains(b.part.as_str()) {
            sites.entry(g.clone()).or_default().push(i);
        }
    }
    sites
}

/// The links of one fastening hold `hold_n` between them, whichever way it is pulled.
fn hold(car: &mut CoarseCar, links: &[usize], hold_n: f64) {
    let each = 3.0 * hold_n / links.len() as f64;
    for &i in links {
        (car.beams[i].yield_n, car.beams[i].break_n) = (Some(0.6 * each), Some(each));
    }
}

/// A wheel leaves with its knuckle when its joints give. The converter gives each of a knuckle's twelve links the whole
/// strength of a suspension arm, 3,600 kN a wheel, and no pole or wall ever took one off.
fn knuckles(car: &mut CoarseCar, b: &Breakaway) -> Result<String, String> {
    let sites = knuckle_sites(car);
    if sites.len() < 2 * car.wheels.len() {
        return Err(format!("{} joints hold {} wheels", sites.len(), car.wheels.len()));
    }
    sites.values().for_each(|links| hold(car, links, b.knuckle_n));
    Ok(format!("{} wheels on {} joints of {:.1} kN", car.wheels.len(), sites.len(), b.knuckle_n * 1e-3))
}

/// A bumper cover's fastenings hold what one of its bolts does, shared by the links as a part's are. The converter gives
/// each of about nine links the whole of a clip's strength, and a cover held that way ties the struck side of the nose
/// to the other: 1,032 kN in all on the rally car.
fn covers(car: &mut CoarseCar, b: &Breakaway) -> Result<Vec<String>, String> {
    let mut notes = Vec::new();
    for &(cover, hold_n) in b.covers {
        let sites = cover_sites(car, cover);
        if sites.is_empty() {
            return Err(format!("{cover}: nothing fastens it"));
        }
        sites.values().for_each(|links| hold(car, links, hold_n));
        notes.push(format!("{cover}: on {} fastenings of {:.1} kN", sites.len(), hold_n * 1e-3));
    }
    Ok(notes)
}

/// What one joint of a wheel's knuckle may hold (N): the force at which the whole wheel leaves in the failure ladder (P11).
const KNUCKLE_MOST: f64 = 168e3;

/// Rules P3 and P11 on the finished car: what one fastening of a bumper cover, and one joint of a wheel's knuckle, holds
/// in all, in the direction where its links hold most (`bumper::clips::divisors`), against the most it may. Judged on a
/// design that says how it comes apart.
fn clip_rule(car: &CoarseCar, judged: bool) -> Vec<Rule> {
    let pos: HashMap<&str, DVec3> = car.nodes.iter().map(|n| (n.name.as_str(), DVec3::from_array(n.pos))).collect();
    let mut out = Vec::new();
    for (id, what, one, most, sites) in [
        ("P3", "bumper_F", "fastenings", COVER_CLIP[1], cover_sites(car, "bumper_F")),
        ("P3", "bumper_R", "fastenings", COVER_CLIP[1], cover_sites(car, "bumper_R")),
        ("P11", "the wheels", "joints", KNUCKLE_MOST, knuckle_sites(car)),
    ] {
        let holds: Vec<f64> = sites
            .values()
            .map(|links| {
                let dirs: Vec<DVec3> = links.iter().map(|&i| pos[car.beams[i].b.as_str()] - pos[car.beams[i].a.as_str()]).collect();
                let each = links.iter().filter_map(|&i| car.beams[i].break_n).fold(0.0, f64::max);
                each * divisors(&dirs).0
            })
            .collect();
        let Some(top) = holds.iter().copied().reduce(f64::max) else { continue };
        out.push(Rule {
            id: id.into(),
            quantity: format!("{what}: the most one of the {} {one} holds (kN)", holds.len()),
            value: format!("{:.1}", top * 1e-3),
            band: if judged { format!("<= {:.0}", most * 1e-3) } else { "reported".into() },
            pass: judged.then_some(top <= most * 1.001),
        });
    }
    out
}

/// The engine, the tank, the knuckles and the wheels' spokes give at what the design says they hold.
fn solids_give(car: &mut CoarseCar, b: &Breakaway, s: &Summary, host: &HashMap<String, String>) -> Result<Vec<String>, String> {
    let mut notes = Vec::new();
    for &(part, core, whole) in b.solids {
        let (each, steel) = gives::solid(car, s, host, part, core, whole)?;
        let frame = steel.map_or(String::new(), |f| format!("; its steel frame at {:.0} kN a link", f * 1e-3));
        notes.push(format!("{part}: {core} gives at {:.0} kN, {:.0} kN a link{frame}", whole * 1e-3, each * 1e-3));
    }
    let of = |car: &CoarseCar, class: PartClass| -> Vec<String> { car.parts.iter().filter(|p| p.class == class).map(|p| p.name.clone()).collect() };
    for hub in of(car, PartClass::Wheel) {
        let (nodes, links) = gives::frame_of(car, &hub);
        gives::give(car, &nodes, &links, b.knuckle_gives_n);
    }
    for tyre in of(car, PartClass::Tyre) {
        for l in car.beams.iter_mut().filter(|l| l.part == tyre && l.yield_n.is_none()) {
            l.yield_n = Some(b.spoke_n);
        }
    }
    Ok(notes)
}

fn apply(car: &mut CoarseCar, b: &Breakaway, s: &Summary, glb: &Glb, host: &HashMap<String, String>, notes: &mut Vec<String>) -> Result<Vec<Made>, String> {
    let mut made = Vec::new();
    for part in b.parts {
        for flip in [false, true].into_iter().take(if part.paired() { 2 } else { 1 }) {
            made.push(one(car, part, flip, b.travel_m, s, glb, host, notes)?);
        }
    }
    notes.extend(covers(car, b)?);
    notes.push(knuckles(car, b)?);
    let n = let_go(car, b.travel_m);
    notes.push(format!("{n} links of hinges, latches and mounts let go once drawn out {:.0} mm", b.travel_m * 1e3));
    if b.tyres {
        let body = car.parts.iter().find(|p| p.name == "body").ok_or("no body")?;
        let group = body.self_group.clone().unwrap_or(body.name.clone());
        tyres(car, &group, &made)?;
    }
    notes.extend(solids_give(car, b, s, host)?);
    let deep = depth_points_meet_walls(car);
    notes.push(format!("{deep} points that give panels their depth meet walls"));
    let n = faces_own_points(car);
    notes.push(format!("{n} points in the middle of a face of their own part are met by the face"));
    car.validate()?;
    Ok(made)
}

/// What a design's breakaway parts leave for the rest of the build to know.
#[derive(Default)]
pub(super) struct Loosened {
    /// The drawings that go with them.
    pub meshes: Vec<String>,
    /// Those met by their points alone ([`Loose::faces`]).
    pub points: Vec<String>,
    pub tyres: bool,
}

/// What the design `name` says comes off, each a body of its own that its drawing goes with. Nothing
/// for a design that says nothing.
pub(super) fn of_design(name: &str, car: &mut CoarseCar, s: &Summary, glb: &Glb, host: &mut HashMap<String, String>, groups: &mut Vec<String>, rep: &mut Report) -> Result<Loosened, String> {
    let Some(b) = engine_vehiclegen::kit::wholes::whole(name).and_then(|w| w.breakaway) else {
        let judged = engine_vehiclegen::kit::wholes::judged(name);
        rep.rules.extend(clip_rule(car, judged));
        rep.rules.push(gives::rule(car, judged));
        rep.rules.push(gives::strongest(car, judged));
        return Ok(Loosened::default());
    };
    let mut out = Loosened { tyres: b.tyres, ..Default::default() };
    for m in apply(car, b, s, glb, host, &mut rep.substitutions)? {
        host.extend(m.meshes.iter().map(|x| (x.clone(), m.name.clone())));
        out.meshes.extend(m.meshes);
        if !m.faces {
            out.points.push(m.name.clone());
        }
        groups.push(m.name);
    }
    rep.rules.extend(clip_rule(car, true));
    rep.rules.push(gives::rule(car, true));
    rep.rules.push(gives::strongest(car, true));
    rep.rules.push(super::contact_skin::solid::rule(car, b.solids));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cover on one fastening of nine links, each with the whole of a clip's strength, as the converter leaves it.
    fn car() -> CoarseCar {
        let node = |name: String, part: &str, pos: [f64; 3]| CoarseNode { name, part: part.into(), pos, mass: 1.0, contact: true, zone: None };
        let of = |n: &str| n.to_string();
        let refs = Refs { origin: of("b0"), back: of("b1"), left: of("b2"), up: of("c0") };
        let mut car = super::super::super::draft::Draft::default().to_coarse("fixture", "test", refs, vec![]);
        for i in 0..3 {
            let mut at = [0.0; 3];
            at[i] = 0.1;
            car.nodes.push(node(format!("c{i}"), "bumper_F", at));
            at[i] = -0.3;
            car.nodes.push(node(format!("b{i}"), "body", at));
        }
        for i in 0..9 {
            let (a, b) = (format!("c{}", i / 3), format!("b{}", i % 3));
            car.beams.push(CoarseBeam { yield_n: Some(COVER_CLIP[0]), break_n: Some(COVER_CLIP[1]), break_group: Some("clip".into()), ..link("bumper_F", &a, &b, BeamRole::Mount) });
        }
        car
    }

    #[test]
    fn a_cover_whose_every_link_holds_a_whole_clip_fails_the_build() {
        let mut car = car();
        assert_eq!(clip_rule(&car, true)[0].pass, Some(false));
        assert_eq!(clip_rule(&car, false)[0].pass, None);
        let b = Breakaway { parts: &[], covers: &[("bumper_F", 2.9e3)], knuckle_n: 57e3, solids: &[], bend_nodes: 0, knuckle_gives_n: 1e6, spoke_n: 1e5, travel_m: 0.02, tyres: false };
        covers(&mut car, &b).unwrap();
        assert_eq!(clip_rule(&car, true)[0].pass, Some(true));
        let all: f64 = car.beams.iter().filter_map(|b| b.break_n).sum();
        assert!((all - 3.0 * 2.9e3).abs() < 1e-6, "{all}");
    }

    #[test]
    fn a_block_that_cannot_give_fails_the_build() {
        let mut car = car();
        car.beams = [(0, 1), (0, 2), (1, 2)].map(|(a, b)| link("bumper_F", &format!("c{a}"), &format!("c{b}"), BeamRole::Brace)).to_vec();
        assert_eq!(gives::rule(&car, true).pass, Some(false));
        assert_eq!(gives::rule(&car, false).pass, None);
        let (nodes, links) = gives::frame_of(&car, "bumper_F");
        gives::give(&mut car, &nodes, &links, 10e3);
        assert_eq!(gives::rule(&car, true).pass, Some(true));
        // The two links that leave the one node at an end hold the whole between them.
        let along: f64 = links.iter().map(|&i| &car.beams[i]).filter(|b| b.a == "c0").map(|b| b.yield_n.unwrap() / 2f64.sqrt()).sum();
        assert!((along - 10e3).abs() < 1.0, "{along}");
    }

    #[test]
    fn a_knuckle_whose_every_link_holds_a_whole_arm_fails_the_build() {
        let mut car = car();
        car.parts.push(CoarsePart { name: "hub_fl".into(), class: PartClass::Wheel, zone: Zone::Door, self_group: None });
        for b in &mut car.beams {
            (b.part, b.yield_n, b.break_n) = ("hub_fl".into(), Some(155e3), Some(300e3));
        }
        assert_eq!(clip_rule(&car, true)[0].pass, Some(false));
        knuckles(&mut car, &Breakaway { parts: &[], covers: &[], knuckle_n: 57e3, solids: &[], bend_nodes: 0, knuckle_gives_n: 1e6, spoke_n: 1e5, travel_m: 0.02, tyres: false }).unwrap();
        assert_eq!(clip_rule(&car, true)[0].pass, Some(true));
    }
}
