//! FE_HUB_SEED_LINKS=tripod, a front axle experiment for kits without
//! suspension joins. Restrict each hub node's three existing links to one
//! point per fixed station. The wider search in mode 1 can replace a pickup
//! with a second point on the front rail. The stations approximate a strut
//! top and fore/aft inner arm mounts, not measured suspension hardpoints.

use super::super::classify::Host;
use super::{seeds, Classification, DVec3, Draft, Kind, Summary, LINKS};

/// Apply to both sides or neither. Never override source joins, including
/// incomplete sets discarded by fe_mounts(), or a separate ladder frame.
pub(super) fn front(
    s: &Summary,
    cls: &Classification,
    d: &Draft,
    centres: &[DVec3],
) -> Option<Vec<Option<[usize; LINKS]>>> {
    if cls.groups.iter().any(|g| g.kind == Kind::Frame)
        || s.model.joins.iter().any(|j| {
            [j.a, j.b].iter().any(|id| {
                s.part_index
                    .get(id)
                    .is_some_and(|&i| matches!(cls.host[i], Host::Hub(w) if cls.wheels[w].front))
            })
        })
    {
        return None;
    }
    let body = cls.groups.iter().position(|g| g.kind == Kind::Body)?;
    let fixed = seeds(cls);
    let mut pair = vec![None; centres.len()];
    let mut sides = [false; 2];
    for (g, gr) in cls.groups.iter().enumerate() {
        let Kind::Hub(w) = gr.kind else { continue };
        if !cls.wheels[w].front {
            continue;
        }
        let c = centres[w];
        let side = usize::from(c.x > 0.);
        if sides[side] {
            return None;
        }
        sides[side] = true;
        pair[w] = Some(pickups(d, body, &d.of(g), c, &fixed[3 * w..3 * w + 3])?);
    }
    (sides == [true, true]).then_some(pair)
}

pub(super) fn pickups(
    d: &Draft,
    body: usize,
    hub: &[usize],
    c: DVec3,
    fixed: &[DVec3],
) -> Option<[usize; LINKS]> {
    let side = c.x.signum();
    let nodes = d.of(body);
    let nearest = |p: DVec3| {
        nodes
            .iter()
            .copied()
            .filter(|i| !d.rigid.contains(i))
            .min_by(|&a, &b| {
                d.p(a)
                    .distance(p)
                    .total_cmp(&d.p(b).distance(p))
                    .then(a.cmp(&b))
            })
    };
    let ids = [nearest(fixed[0])?, nearest(fixed[1])?, nearest(fixed[2])?];
    let [tower, fore, aft] = ids.map(|i| d.p(i));
    if hub.len() != 4 || fore.z <= c.z || aft.z >= c.z || tower.y <= fore.y.max(aft.y) {
        return None;
    }
    for &h in hub {
        // Require all twelve links to survive the usual inboard, reach
        // and length checks. A collapsed station or coplanar fan would
        // leave at least one direction locally unsupported.
        if tower.y <= d.p(h).y
            || ids.iter().any(|&t| {
                d.p(t).x * side <= 0.
                    || d.p(t).x * side >= d.p(h).x * side - 0.05
                    || !(0.15..=0.9).contains(&d.len(h, t))
                    || d.has(h, t)
            })
        {
            return None;
        }
        let [a, b, r] = ids.map(|i| (d.p(i) - d.p(h)).normalize());
        if a.cross(b).dot(r).abs() <= f64::EPSILON.sqrt() {
            return None;
        }
    }
    Some(ids)
}
