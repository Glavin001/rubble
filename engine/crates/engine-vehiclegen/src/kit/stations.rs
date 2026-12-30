//! Stations along the members that run across the car (`across_stations`, a fit parameter,
//! off by default).
//!
//! The reduction finds members along the car by cutting across it and gives each nodes at
//! bays of at most rulebook N9's 0.50 m. Its cuts across the car take only parts whose own
//! steel runs across, so a cross member that is an open hat closed by the floor or the roof
//! it is welded to (a heel kick, a seat cross member, a roof bow) is never a cell there and
//! gets no node: the twin's floor carried 148-173 kN across its centre where the measured
//! car's carries 338. The kit knows its members, so it declares their stations as hard
//! points: both ends and every [`BAY`] or less between, each on the member's own sheet.

use super::asm::Assembly;
use super::prim;
use glam::DVec3;
use serde_json::Value;

/// The longest bay between stations (m): rulebook N9's spacing along members.
pub const BAY: f64 = 0.50;

/// Whether a fitted part is a member running across the car: its box at least twice as long
/// across as it is high or long.
pub fn across(part: &Value) -> bool {
    let bb = |k: usize| part["bbox"][1][k].as_f64().unwrap_or(0.0) - part["bbox"][0][k].as_f64().unwrap_or(0.0);
    part["form"] == "member" && bb(0) > 2.0 * bb(1).max(bb(2))
}

/// Hard points at the stations of every body member of `parts` that runs across the car (with
/// `across_on`) and of every member whose catalog part `listed` names (`member_stations`, off
/// by default); returns how many.
///
/// The second is for members along or up the car: the mid-size twin's reduction spent the
/// body's nodes elsewhere and left its A-pillar one beam from the cowl to the roof, where the
/// measured car's keeps two nodes along it, and its door frame folded back in the frontal walls.
pub fn add(a: &mut Assembly, parts: &serde_json::Map<String, Value>, across_on: bool, listed: &[&str]) -> usize {
    let mut pts = Vec::new();
    for (name, part) in parts {
        let named = part["form"] == "member" && part["catalog"].as_str().is_some_and(|c| listed.contains(&c));
        if !(across_on && across(part) || named) {
            continue;
        }
        // A member split into wall runs is `name`, `name_s2`, ...: a station goes on the
        // nearest of them.
        let pieces: Vec<&super::asm::Piece> = a
            .pieces
            .iter()
            .filter(|p| p.role == super::asm::Role::Body && (p.name == *name || p.name.strip_prefix(name.as_str()).and_then(|s| s.strip_prefix("_s")).is_some_and(|k| k.parse::<u32>().is_ok())))
            .collect();
        if pieces.is_empty() {
            continue;
        }
        let path: Vec<DVec3> = part["member"]["path"].as_array().into_iter().flatten().filter_map(|q| Some(DVec3::new(q[0].as_f64()?, q[1].as_f64()?, q[2].as_f64()?))).collect();
        if path.len() < 2 {
            continue;
        }
        let cum: Vec<f64> = std::iter::once(0.0).chain(path.windows(2).scan(0.0, |s, w| { *s += w[0].distance(w[1]); Some(*s) })).collect();
        let len = *cum.last().unwrap();
        let n = (len / BAY).ceil().max(1.0) as usize;
        for k in 0..=n {
            let s = len * k as f64 / n as f64;
            let i = cum.partition_point(|&c| c < s).clamp(1, path.len() - 1);
            let f = ((s - cum[i - 1]) / (cum[i] - cum[i - 1]).max(1e-12)).clamp(0.0, 1.0);
            let q = path[i - 1].lerp(path[i], f);
            let (_, at, sheet) = pieces.iter().map(|p| { let (d, at) = prim::nearest(q, &p.mesh); (d, at, p.name.clone()) }).min_by(|x, y| x.0.total_cmp(&y.0)).unwrap();
            pts.push((format!("station_{name}_{k}"), sheet, at));
        }
    }
    let count = pts.len();
    for (n, sheet, at) in pts {
        a.point(&n, &sheet, at);
    }
    count
}

/// Hard points a fitted part declares itself (`"points": [[x, y, z], ...]`, absent by default):
/// where the measured car keeps a node on that part (a closure's corners and middle, so its
/// collision skin spans the panel rather than the line of its beam). Each lands on the part's
/// nearest piece; one farther than `points_reach` (default 0.05 m) from it is not on this
/// sheet and is left out. Returns how many were placed.
pub fn declared(a: &mut Assembly, parts: &serde_json::Map<String, Value>) -> usize {
    let mut pts = Vec::new();
    // a part's `local_points` are placed the same way, named `local_...`: the reduction adds them
    // without moving the car's other nodes (`fe_import::local_points`)
    for (name, part, tag) in parts.iter().flat_map(|(n, p)| [(n, p, "declared"), (n, p, "local")]) {
        let Some(list) = part[if tag == "local" { "local_points" } else { "points" }].as_array() else { continue };
        let reach = part["points_reach"].as_f64().unwrap_or(0.05);
        let mine = |p: &&super::asm::Piece| p.name == *name || p.name.strip_prefix(name.as_str()).and_then(|s| s.strip_prefix("_s")).is_some_and(|k| k.parse::<u32>().is_ok());
        let pieces: Vec<&super::asm::Piece> = a.pieces.iter().filter(mine).collect();
        for (k, q) in list.iter().enumerate() {
            let Some(q) = (|| Some(DVec3::new(q[0].as_f64()?, q[1].as_f64()?, q[2].as_f64()?)))() else { continue };
            let best = pieces.iter().map(|p| { let (d, at) = prim::nearest(q, &p.mesh); (d, at, p.name.clone()) }).min_by(|x, y| x.0.total_cmp(&y.0));
            if let Some((_, at, sheet)) = best.filter(|b| b.0 <= reach) {
                pts.push((format!("{tag}_{name}_{k}"), sheet, at));
            }
        }
    }
    let count = pts.len();
    for (n, sheet, at) in pts {
        a.point(&n, &sheet, at);
    }
    count
}
