//! Local hard points: a kit's hard points named `local_...` (a part's `local_points` in its fit),
//! placed without moving the rest of the car's nodes.
//!
//! The placement is a farthest-point sample from the seeds with one count a group, so a seed
//! added at one place shifts every later pick: points added on a sill moved roof, B-pillar and
//! front-structure nodes by 5-22 cm, and the same physics scored anywhere in a band of about
//! twelve of 67 card rows. Here the nodes are placed once without the local points; then
//! again with the local points first and the first placement's nodes after them. The sample
//! takes its seeds in order, so the second placement keeps every other node where the first
//! put it. The points are added, not swapped for nodes elsewhere: the group's count grows by
//! the points taken, less the first placement's nodes within [`MIN_SEP`] of one (which the
//! sample skips). A car with no local points is placed once, as before.

use super::classify::{Classification, Host};
use super::budget::Budget;
use super::draft::{DGroup, Draft};
use super::nodes::{MIN_SEP, SNAP};
use super::summary::Summary;
use super::report::Rule;
use glam::DVec3;

/// The name prefix of a local hard point.
pub const PREFIX: &str = "local_";

pub fn is_local(name: &str) -> bool {
    name.starts_with(PREFIX)
}

/// Each local hard point's group and place.
pub fn of(s: &Summary, cls: &Classification) -> Vec<(usize, DVec3)> {
    s.model
        .hard_points
        .iter()
        .filter(|h| is_local(&h.name))
        .filter_map(|h| match s.part_index.get(&h.part).map(|&i| cls.host[i]) {
            Some(Host::Group(g)) => Some((g, DVec3::from_array(h.pos_m))),
            _ => None,
        })
        .collect()
}

/// The placed nodes with those at local points last, so that they take the last numbers and every other node keeps
/// the name it has without them (a design's contact sheets, liners and rail stops go by name).
pub fn number_last(s: &Summary, cls: &Classification, g: usize, placed: &mut [DVec3]) {
    let mine: Vec<DVec3> = of(s, cls).into_iter().filter(|l| l.0 == g).map(|l| l.1).collect();
    placed.sort_by_key(|&p| at(&mine, p));
}

/// Whether a node of the points' own group stands at one of them, on either side (no other node is this near).
fn at(points: &[DVec3], p: DVec3) -> bool {
    let side = |p: DVec3| DVec3::new(p.x.abs(), p.y, p.z);
    points.iter().any(|&q| side(q).distance(side(p)) < MIN_SEP)
}

/// Group `g`'s nodes that stand at no local point: what its skin's own nodes are placed by, so that these stay too.
pub fn others(locals: &[(usize, DVec3)], g: usize, have: &[DVec3]) -> Vec<DVec3> {
    let mine: Vec<DVec3> = locals.iter().filter(|l| l.0 == g).map(|l| l.1).collect();
    have.iter().copied().filter(|&p| !at(&mine, p)).collect()
}

/// With local points: places the nodes without them (`place` on a draft of `d`'s groups) and
/// sets the seeds of each group that has them to those points, then the first placement's
/// nodes in their order less the one nearest each point. Returns how many points.
pub fn second_pass(s: &Summary, cls: &Classification, d: &Draft, seeds: &mut [Vec<DVec3>], tags: &mut [Vec<String>], budget: &mut Budget, place: impl FnOnce(&[Vec<DVec3>], &mut Budget, &mut Draft)) -> usize {
    let locals = of(s, cls);
    if locals.is_empty() {
        return 0;
    }
    let mut first = Draft::default();
    first.groups = d.groups.iter().map(|g| DGroup { name: g.name.clone(), kind: g.kind, zone: g.zone, mirror: g.mirror, prefix: g.prefix.clone() }).collect();
    place(seeds, &mut budget.clone(), &mut first);
    let side = |p: DVec3| DVec3::new(p.x.abs(), p.y, p.z);
    for g in 0..seeds.len() {
        let mine: Vec<DVec3> = locals.iter().filter(|l| l.0 == g).map(|l| l.1).collect();
        if mine.is_empty() {
            continue;
        }
        let had: Vec<DVec3> = first.of(g).into_iter().map(|i| first.p(i)).filter(|p| p.x > -SNAP).collect();
        // the points the sample takes (one within MIN_SEP of an earlier one is skipped), and the
        // first placement's nodes it then skips; the count grows by the difference, in units
        // (an off-centre node of a symmetric group is two)
        let units = |p: DVec3| if p.x.abs() >= SNAP { 2 } else { 1 };
        let mut taken: Vec<DVec3> = Vec::new();
        for &p in &mine {
            if taken.iter().all(|q| side(*q).distance(side(p)) >= MIN_SEP) {
                taken.push(p);
            }
        }
        let lost: usize = had.iter().filter(|h| taken.iter().any(|q| side(*q).distance(side(**h)) < MIN_SEP)).map(|h| units(*h)).sum();
        let gained: usize = taken.iter().map(|q| units(*q)).sum();
        if let Some(Some(pb)) = budget.parts.get_mut(g) {
            pb.count = (pb.count + gained).saturating_sub(lost);
            pb.structure = (pb.structure + gained).saturating_sub(lost);
            pb.local_extra = gained.saturating_sub(lost);
        }
        tags[g] = std::iter::repeat_n("local point".to_string(), mine.len()).chain(std::iter::repeat_n("first placement".to_string(), had.len())).collect();
        seeds[g] = mine.into_iter().chain(had).collect();
    }
    locals.len()
}

/// N1 and each part's N2 or N3 judged without the nodes it was given at local points: the bands are counts read off
/// other cars, and rule N9 is why a design puts a node where its own member had none and could not bend.
pub fn count_rules(rules: &mut [Rule], local: &[(String, usize)]) {
    super::skin_fit::count_without(rules, local, "nodes that the design puts where a member must bend, rule N9");
}
