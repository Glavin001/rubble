//! Optional transverse control for a welded kit floor. Give the inboard
//! ends of the floor crossmembers a chance to take a structure slot, using
//! the existing placement budget, mirror policy and minimum spacing.
use super::{classify::Host, Classification, Kind, Summary};
use glam::DVec3;
use std::collections::BTreeMap;

fn centre(points: &mut Vec<[f64; 3]>) -> Option<DVec3> {
    if points.is_empty() || !points.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    // Adjacent tunnel stampings may name the same weld. Count it once.
    points.sort_by(|a, b| a.partial_cmp(b).unwrap());
    points.dedup();
    Some(points.iter().copied().map(DVec3::from_array).sum::<DVec3>() / points.len() as f64)
}

pub(super) fn seed(
    s: &Summary,
    cls: &Classification,
    seeds: &mut [Vec<DVec3>],
    tags: &mut [Vec<String>],
) {
    let mut by_member = BTreeMap::new();
    for join in &s.model.joins {
        if join.kind != "spotweld" {
            continue;
        }
        for (a, b) in [(join.a, join.b), (join.b, join.a)] {
            let (Some(&i), Some(&j)) = (s.part_index.get(&a), s.part_index.get(&b)) else {
                continue;
            };
            let name = &s.model.parts[i].name;
            if !name.starts_with("floor_cross_member_")
                || !s.model.parts[j].name.starts_with("tunnel_")
            {
                continue;
            }
            let (Host::Group(g), Host::Group(h)) = (cls.host[i], cls.host[j]) else {
                continue;
            };
            if g == h && cls.groups[g].kind == Kind::Body {
                by_member
                    .entry((g, name))
                    .or_insert_with(Vec::new)
                    .extend_from_slice(&join.points_m);
            }
        }
    }
    for ((g, name), mut points) in by_member {
        if let Some(p) = centre(&mut points) {
            relocate(&mut seeds[g], &mut tags[g], p, name);
        }
    }
}

// Move only existing pan samples on the source side. The other side is
// mirrored during placement. Centreline samples also support the tunnel.
fn relocate(seeds: &mut [DVec3], tags: &mut [String], p: DVec3, name: &str) {
    if let Some((i, _)) = seeds
        .iter()
        .enumerate()
        .filter(|(i, q)| {
            tags[*i].starts_with("hard point declared_floor_pan_")
                && q.x.abs() > 0.001
                && q.x.signum() == p.x.signum()
        })
        .min_by(|(_, a), (_, b)| a.distance_squared(p).total_cmp(&b.distance_squared(p)))
    {
        seeds[i] = p;
        tags[i] = format!("tunnel welds of {name}");
    }
}

#[test]
fn shared_weld_has_one_vote() {
    let (a, b) = ([0.1, 0.2, -1.5], [0.14, 0.26, -1.54]);
    let p = centre(&mut vec![a, b, a]).unwrap();
    assert!((p - DVec3::new(0.12, 0.23, -1.52)).length() < 1e-12);
    assert_eq!(centre(&mut vec![b, a]), Some(p));
    assert!(centre(&mut vec![]).is_none());
    assert!(centre(&mut vec![[f64::NAN; 3]]).is_none());
}

#[test]
fn welds_use_only_the_nearest_available_pan_sample_on_the_same_side() {
    let base = DVec3::new(0.1, 0.2, -1.5);
    let mut poses = [
        base,
        base * DVec3::new(-1., 1., 1.),
        base.with_x(0.),
        base.with_x(0.4),
        base.with_x(0.3),
    ];
    let mut tags = [
        "hard point declared_sill_l_0",
        "hard point declared_floor_pan_c_0",
        "hard point declared_floor_pan_c_1",
        "hard point declared_floor_pan_c_2",
        "hard point declared_floor_pan_c_3",
    ]
    .map(str::to_owned);
    let original = poses;
    relocate(&mut poses, &mut tags, base, "rear");
    assert_eq!(tags[4], "tunnel welds of rear");
    relocate(&mut poses, &mut tags, base.with_z(-1.25), "front");
    assert_eq!(tags[3], "tunnel welds of front");
    assert_eq!(poses[4], base);
    assert_eq!(poses[3], base.with_z(-1.25));
    relocate(&mut poses, &mut tags, base, "extra");
    assert_eq!(poses[..3], original[..3]);
    assert!(!tags.iter().any(|t| t.ends_with("extra")));
}
