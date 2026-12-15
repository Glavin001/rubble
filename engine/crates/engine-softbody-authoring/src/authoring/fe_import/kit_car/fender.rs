//! Fit the leading collision edge to the finished pressing. The coarse steel
//! and the finished wheel arch have different leading stations. The original
//! upper corner extends ahead of the pressing and its chord to the arch cuts
//! inside the visible panel. Keep all original supports and fastener paths.
use super::super::coarse::{CoarseCar, CoarseNode, CoarseTri};
use super::super::draft::{round, MIN_BEAM};
use crate::glb::Glb;
use glam::DVec3;
use std::collections::BTreeMap;

// Look along the axle. Checking the whole chord matters because both ends
// can be well clear and still send a collision edge through the tread.
fn radial_distance(center: DVec3, a: DVec3, b: DVec3) -> f64 {
    let v = (b - a).with_x(0.);
    let p = (a - center).with_x(0.);
    let t = if v.length_squared() > 0. {
        (-p.dot(v) / v.length_squared()).clamp(0., 1.)
    } else {
        0.
    };
    (p + t * v).length()
}

fn closest_sample(
    tip: DVec3,
    neighbours: &[DVec3],
    candidates: impl Iterator<Item = DVec3>,
) -> Result<DVec3, String> {
    // Leave room for both ends to be rounded at emission (0.1 mm grid).
    candidates
        .filter(|p| {
            neighbours
                .iter()
                .all(|q| p.distance(*q) >= MIN_BEAM + 0.0002)
        })
        .min_by(|a, b| a.distance_squared(tip).total_cmp(&b.distance_squared(tip)))
        .filter(|p| p.distance(tip) < MIN_BEAM)
        .ok_or_else(|| "no nearby fender sample preserves all beam spans".into())
}

// The rear leg ends at the lower trailing corner of the pressing. Projecting
// straight down from the reduced leg stops short of the hem and brings
// the collision face too close to a body node. Use the side-view corner as a
// target only. The actual node must still be on the pressing.
fn sill_corner(lateral: f64, samples: impl Iterator<Item = DVec3>) -> DVec3 {
    let bounds = samples.fold(DVec3::splat(f64::INFINITY), DVec3::min);
    DVec3::new(lateral, bounds.y, bounds.z)
}

fn insert_shoulder(face: &CoarseTri, tip: &str, back: &str, shoulder: &str) -> [CoarseTri; 2] {
    [back, tip].map(|end| {
        let mut child = face.clone();
        for node in &mut child.nodes {
            if node == end {
                *node = shoulder.to_owned();
            }
        }
        child
    })
}

fn arch_edge<'a>(
    car: &CoarseCar,
    nodes: &[&'a CoarseNode],
    part: &str,
    leg: &CoarseNode,
) -> Result<(&'a CoarseNode, &'a CoarseNode), String> {
    // Recover the wheel clearance lost by extending the leg. The most
    // forward corner on its face is the free end of the arch. Preserve
    // clearance on both incident boundary edges, even at the shoulder
    // of the tyre where its drawn tread is narrower than its envelope.
    let arch = *nodes
        .iter()
        .filter(|n| {
            n.name != leg.name
                && car
                    .triangles
                    .iter()
                    .any(|t| t.nodes.contains(&leg.name) && t.nodes.contains(&n.name))
        })
        .max_by(|a, b| a.pos[2].total_cmp(&b.pos[2]))
        .ok_or_else(|| format!("missing arch on {part}"))?;
    if car.nodes.iter().any(|n| {
        n.part != part
            && car
                .beams
                .iter()
                .any(|e| (e.a == n.name && e.b == arch.name) || (e.b == n.name && e.a == arch.name))
    }) {
        return Err(format!("expected an unmounted arch on {part}"));
    }
    let next = *nodes
        .iter()
        .filter(|n| {
            n.name != arch.name
                && n.name != leg.name
                && car
                    .triangles
                    .iter()
                    .filter(|t| t.nodes.contains(&arch.name) && t.nodes.contains(&n.name))
                    .count()
                    == 1
        })
        .min_by(|a, b| a.pos[1].total_cmp(&b.pos[1]))
        .ok_or_else(|| format!("missing wheel opening on {part}"))?;

    Ok((arch, next))
}

fn continues_uphill(
    car: &CoarseCar,
    nodes: &[&CoarseNode],
    back: &CoarseNode,
    linked: &impl Fn(&str, &str) -> bool,
) -> bool {
    nodes.iter().any(|q| {
        q.pos[1] > back.pos[1]
            && q.pos[2] < back.pos[2]
            && linked(&back.name, &q.name)
            && car
                .triangles
                .iter()
                .filter(|t| t.nodes.contains(&back.name) && t.nodes.contains(&q.name))
                .count()
                == 1
    })
}

fn verify_winding(
    car: &CoarseCar,
    part: &str,
    moved: &BTreeMap<String, DVec3>,
    slot: usize,
    split: Option<&[CoarseTri; 2]>,
) -> Result<(), String> {
    // Check every moved face against the original triangle, including
    // the long arch edge and the two children of the upper triangle.
    let normal = |t: &CoarseTri, fitted: bool| {
        let [a, b, c] = t.nodes.each_ref().map(|name| {
            if fitted {
                if let Some(pos) = moved.get(name) {
                    return *pos;
                }
            }
            DVec3::from_array(car.nodes.iter().find(|n| &n.name == name).unwrap().pos)
        });
        (b - a).cross(c - a)
    };
    for (i, t) in car
        .triangles
        .iter()
        .enumerate()
        .filter(|(_, t)| t.nodes.iter().any(|n| moved.contains_key(n)))
    {
        let original = normal(t, false);
        let same_side = |child: &CoarseTri| normal(child, true).dot(original) > 0.;
        let ok = if let Some(children) = split.filter(|_| i == slot) {
            children.iter().all(same_side)
        } else {
            same_side(t)
        };
        if !ok {
            return Err(format!(
                "flipped or collapsed {part} triangle {:?}",
                t.nodes
            ));
        }
    }

    Ok(())
}

// Keep the source reduction metrics intact. Record the changes made between
// reduction and emission separately so the two geometries can be traced.
pub(super) fn apply(
    car: &mut CoarseCar,
    drawing: &Glb,
    notes: &mut Vec<String>,
) -> Result<(), String> {
    let original = (std::env::var("FE_FRAME_SUPPORT").as_deref() == Ok("1")).then(|| {
        car.nodes
            .iter()
            .map(|n| (n.name.clone(), DVec3::from_array(n.pos)))
            .collect()
    });
    let before = car.triangles.len();
    for side in ["L", "R"] {
        let part = format!("fender_{side}");
        let mesh = part.to_lowercase();
        let source = drawing
            .meshes
            .iter()
            .find(|m| m.name == mesh)
            .ok_or_else(|| format!("missing drawing for {part}"))?;
        let nodes: Vec<_> = car
            .nodes
            .iter()
            .filter(|n| n.part == part && n.contact)
            .collect();
        let tip = *nodes
            .iter()
            .max_by(|a, b| a.pos[2].total_cmp(&b.pos[2]))
            .ok_or_else(|| format!("missing physical panel for {part}"))?;
        let p = DVec3::from_array(tip.pos);
        // The upper edge is still carried by a contact node that had no
        // incident face. Include it in the patch when the tip moves down.
        let shoulder = nodes
            .iter()
            .filter(|n| !car.triangles.iter().any(|t| t.nodes.contains(&n.name)))
            .min_by(|a, b| {
                DVec3::from_array(a.pos)
                    .distance_squared(p)
                    .total_cmp(&DVec3::from_array(b.pos).distance_squared(p))
            })
            .copied();
        if shoulder.is_none() && std::env::var("FE_LAMP_TIP").as_deref() != Ok("span") {
            return Err(format!("missing unused shoulder for {part}"));
        }
        let back = *nodes
            .iter()
            .filter(|n| {
                n.pos[1] > tip.pos[1]
                    && car
                        .triangles
                        .iter()
                        .any(|t| t.nodes.contains(&tip.name) && t.nodes.contains(&n.name))
            })
            .max_by(|a, b| a.pos[1].total_cmp(&b.pos[1]))
            .ok_or_else(|| format!("missing upper edge for {part}"))?;
        let faces: Vec<_> = car
            .triangles
            .iter()
            .enumerate()
            .filter(|(_, t)| t.nodes.contains(&tip.name) && t.nodes.contains(&back.name))
            .collect();
        let [(slot, face)] = faces.as_slice() else {
            return Err(format!("expected a boundary edge on {part}"));
        };
        let linked = |a: &str, b: &str| {
            car.beams
                .iter()
                .any(|e| (e.a == a && e.b == b) || (e.a == b && e.b == a))
        };
        let split = if let Some(shoulder) = shoulder {
            if !face.nodes.iter().all(|n| linked(n, &shoulder.name)) {
                return Err(format!("missing support across {part} shoulder"));
            }
            Some(insert_shoulder(face, &tip.name, &back.name, &shoulder.name))
        } else {
            // When the lamp moves clear the original shoulder can already
            // be on the boundary. Require a supported continuation uphill
            // and keep the existing faces.
            if !continues_uphill(car, &nodes, back, &linked) || !linked(&tip.name, &back.name) {
                return Err(format!("missing supported upper shoulder on {part}"));
            }
            None
        };
        // Changes to earlier nodes constrain the next fit. Retain both
        // geometries until every affected triangle passes its winding test.
        let mut moved = BTreeMap::new();
        let neighbours = |name: &str, changes: &BTreeMap<String, DVec3>| {
            car.nodes
                .iter()
                .filter(|n| linked(&n.name, name))
                .map(|n| {
                    changes
                        .get(&n.name)
                        .copied()
                        .unwrap_or_else(|| DVec3::from_array(n.pos))
                })
                .collect::<Vec<_>>()
        };
        let samples = || {
            source.prims.iter().flat_map(|prim| {
                prim.idx
                    .iter()
                    .map(|&i| DVec3::from(prim.pos[i as usize].map(f64::from)))
            })
        };
        let q = round(closest_sample(
            p,
            &neighbours(&tip.name, &moved),
            samples(),
        )?);
        moved.insert(tip.name.clone(), q);
        // The bottom edge of the rear leg stops short of the painted sill.
        let leg = *nodes
            .iter()
            .min_by(|a, b| a.pos[1].total_cmp(&b.pos[1]))
            .unwrap();
        let foot = DVec3::from_array(leg.pos);
        let target = sill_corner(foot.x, samples());
        if leg.name == tip.name
            || car
                .nodes
                .iter()
                .any(|n| n.part != part && linked(&n.name, &leg.name))
        {
            return Err(format!("expected an unmounted lower leg on {part}"));
        }
        let heel = round(closest_sample(
            target,
            &neighbours(&leg.name, &moved),
            samples(),
        )?);
        moved.insert(leg.name.clone(), heel);
        let (arch, next) = arch_edge(car, &nodes, &part, leg)?;
        let wheel = car
            .wheels
            .iter()
            .find(|w| w.name == format!("F{side}"))
            .ok_or_else(|| format!("missing wheel on {part}"))?;
        let center = DVec3::from_array(wheel.center);
        let old = DVec3::from_array(arch.pos);
        let apex = DVec3::from_array(next.pos);
        let distance = |a, b| radial_distance(center, a, b);
        let rear_min = distance(foot, old).max(wheel.radius);
        let top_min = distance(old, apex).max(wheel.radius);
        let fitted_arch = round(closest_sample(
            old,
            &neighbours(&arch.name, &moved),
            samples().filter(|&x| {
                distance(heel, round(x)) >= rear_min && distance(round(x), apex) >= top_min
            }),
        )?);
        moved.insert(arch.name.clone(), fitted_arch);
        verify_winding(car, &part, &moved, *slot, split.as_ref())?;
        let status = shoulder.map_or_else(
            || "already carries the shoulder".to_owned(),
            |n| format!("now passes through {}", n.name),
        );
        notes.push(format!(
            "{part} upper edge {}–{} {status}. Rear and top arch clearances {:.1} and {:.1} mm.",
            tip.name,
            back.name,
            1000. * (distance(heel, fitted_arch) - wheel.radius),
            1000. * (distance(fitted_arch, apex) - wheel.radius)
        ));
        let slot = *slot;
        for node in &mut car.nodes {
            if let Some(pos) = moved.get(&node.name) {
                notes.push(format!(
                    "{} fitted after reduction from {:?} to {:?} m.",
                    node.name,
                    node.pos,
                    pos.to_array()
                ));
                node.pos = pos.to_array();
            }
        }
        if let Some([front, rear]) = split {
            car.triangles[slot] = front;
            car.triangles.push(rear);
        }
    }
    notes.push(format!(
        "Fender fit after reduction. Source skin and rule rows describe the reduced layout ({before} faces). The bound car has {} collision faces.",
        car.triangles.len()
    ));
    if let Some(original) = original {
        super::super::panels::carrier::reshare(car, &original, notes)?;
    }
    car.validate()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heel_follows_the_trailing_hem_on_both_sides() {
        for side in [-1., 1.] {
            let foot = DVec3::new(side * 0.89, 0.43, -0.45);
            let hem = DVec3::new(side * 0.88, 0.27, -0.47);
            let lip = DVec3::new(foot.x, 0.27, foot.z);
            let back = DVec3::new(side * 0.86, 0.65, -0.475);
            let panel = [lip, hem, back];
            let target = sill_corner(foot.x, panel.into_iter());
            assert_eq!(target, DVec3::new(foot.x, lip.y, back.z));
            assert_eq!(closest_sample(target, &[], panel.into_iter()).unwrap(), hem);
        }
    }

    #[test]
    fn arch_clearance_uses_the_chord_in_the_wheel_plane() {
        let c = DVec3::new(0.8, 0.3, 0.);
        let a = c + DVec3::new(0.02, 0.2, -0.4);
        let b = c + DVec3::new(0.03, 0.2, 0.4);
        assert!((radial_distance(c, a, b) - 0.2).abs() < 1e-9);
        assert!((radial_distance(c, a, a + DVec3::X) - 0.2f64.hypot(0.4)).abs() < 1e-9);
    }

    #[test]
    fn nearest_sample_must_leave_room_for_every_attachment() {
        let tip = DVec3::ZERO;
        let near = DVec3::X * 0.05;
        let good = DVec3::Y * 0.08;
        let other = DVec3::Y * 0.10;
        let neighbours = [-DVec3::Z, DVec3::X * 0.16];
        assert_eq!(
            closest_sample(tip, &neighbours, [near, other, good].into_iter()).unwrap(),
            good
        );
        assert!(closest_sample(tip, &neighbours, [near, DVec3::X].into_iter()).is_err());
    }

    #[test]
    fn shoulder_inherits_both_windings_and_the_contact_owner() {
        for nodes in [["tip", "middle", "back"], ["tip", "back", "middle"]] {
            let t = CoarseTri {
                part: "panel".into(),
                nodes: nodes.map(str::to_owned),
                inner: false,
                break_group: None,
            };
            let [a, b] = insert_shoulder(&t, "tip", "back", "shoulder");
            assert_eq!(a.part, t.part);
            assert_eq!(b.part, t.part);
            let edge = |tri: &CoarseTri, u: &str, v: &str| {
                (0..3).any(|i| tri.nodes[i] == u && tri.nodes[(i + 1) % 3] == v)
            };
            let forward = edge(&t, "tip", "back");
            assert_eq!(forward, edge(&a, "tip", "shoulder"));
            assert_eq!(forward, edge(&b, "shoulder", "back"));
            assert_eq!(
                edge(&a, "middle", "shoulder"),
                edge(&b, "shoulder", "middle")
            );
            assert!(a.nodes.iter().all(|n| n != "back") && b.nodes.iter().all(|n| n != "tip"));
        }
    }
}
