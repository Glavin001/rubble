//! Fit the two inboard supports of a wraparound lamp to the finished
//! lens and the source housing. Keep the original mounts and truss, and
//! leave every triangle vertex where the collision hull put it. The span
//! trial fits before reduction in panels and checks the result here.
use super::super::coarse::{BeamRole, CoarseCar};
use super::super::connect::SPREAD_MIN;
use super::super::draft::{dir_tensor, round, spread, MIN_BEAM};
use super::super::summary::Summary;
use crate::glb::Glb;
use glam::DVec3;

// Check the finished drawing, independently of the reduction's candidate
// grid. A closed truss alone can sit well behind a wraparound lens.
fn extremity_gap(lens: &[DVec3], contacts: &[DVec3], tips: &[DVec3; 3]) -> Result<f64, String> {
    if lens.is_empty() || lens.iter().chain(contacts).any(|p| !p.is_finite()) {
        return Err("missing or invalid headlamp geometry".into());
    }
    // Each prescribed corner must be present in the indexed glass and
    // occupied by a physical node to within one export increment.
    for tip in tips {
        for points in [lens, contacts] {
            if !points.iter().any(|q| q.distance(*tip) <= 0.0001) {
                return Err(format!("unrepresented lens corner {tip:?}"));
            }
        }
    }
    // The rolled return can extend past the nominal corner. Check the
    // wall-normal error along the front and both lateral directions.
    let worst = [DVec3::Z, DVec3::X, -DVec3::X]
        .into_iter()
        .map(|axis| {
            let extent = |points: &[DVec3]| {
                points
                    .iter()
                    .map(|p| p.dot(axis))
                    .fold(f64::NEG_INFINITY, f64::max)
            };
            extent(lens) - extent(contacts)
        })
        .fold(0., f64::max);
    if worst > 0.002 {
        return Err(format!(
            "lens extends {:.1} mm beyond contact nodes",
            1000. * worst
        ));
    }
    Ok(worst)
}

pub(super) fn verify_span(
    car: &CoarseCar,
    drawing: &Glb,
    notes: &mut Vec<String>,
) -> Result<(), String> {
    for side in ["l", "r"] {
        let part = format!("headlamp_{side}");
        let contacts: Vec<_> = car
            .nodes
            .iter()
            .filter(|n| n.part == part && n.contact)
            .map(|n| DVec3::from_array(n.pos))
            .collect();
        if contacts.len() != 9 {
            return Err(format!("{part}: expected nine contact nodes"));
        }
        let lens: Vec<_> = drawing
            .meshes
            .iter()
            .filter(|m| m.name == format!("{part}_lens"))
            .flat_map(|m| &m.prims)
            .flat_map(|p| {
                p.idx
                    .iter()
                    .map(|&i| DVec3::from(p.pos[i as usize].map(f64::from)))
            })
            .collect();
        let tips = super::super::panels::lens_tips(if side == "l" { 1. } else { -1. });
        for tip in tips {
            let on_hull = car.nodes.iter().any(|n| {
                n.part == part
                    && n.contact
                    && DVec3::from_array(n.pos).distance(tip) <= 0.0001
                    && car
                        .triangles
                        .iter()
                        .any(|t| t.part == part && t.nodes.contains(&n.name))
            });
            if !on_hull {
                return Err(format!("{part}: no collision face at lens corner {tip:?}"));
            }
        }
        let gap = extremity_gap(&lens, &contacts, &tips).map_err(|e| format!("{part}: {e}"))?;
        notes.push(format!("{part} housing includes three lens extremities. Maximum front or lateral overhang {:.1} mm.",1000.*gap));
    }
    Ok(())
}

fn depth(points: &[DVec3]) -> f64 {
    points
        .iter()
        .map(|p| {
            spread(dir_tensor(
                points.iter().filter(|q| *q != p).map(|q| *q - *p),
            ))
            .0
        })
        .fold(1., f64::min)
}

// Check all lengths in the exported frame. Retain a grid increment of
// clearance at both ends before emission rounds the neighbours.
fn fits(x: DVec3, adjacent: &[DVec3]) -> bool {
    adjacent.iter().all(|p| p.distance(x) >= MIN_BEAM + 0.0002)
}

/// The cover tab's pull-through travel was converted to a fraction of
/// the original link in bumper::release. Preserve that distance when
/// fitting its lamp end. Material strain limits and bolts stay unchanged.
fn move_support(car: &mut CoarseCar, i: usize, p: DVec3) -> Result<(), String> {
    let node = &car.nodes[i];
    for b in &mut car.beams {
        if b.role != BeamRole::Mount || !b.break_at_expansion {
            continue;
        }
        let other = if b.a == node.name {
            &b.b
        } else if b.b == node.name {
            &b.a
        } else {
            continue;
        };
        let end = car
            .nodes
            .iter()
            .find(|n| &n.name == other)
            .ok_or("unknown lamp tab endpoint")?;
        if end.part != "bumper_F" {
            continue;
        }
        let q = DVec3::from_array(end.pos);
        let len = p.distance(q);
        let limit = b
            .deform_limit_expansion
            .as_mut()
            .ok_or("missing lamp tab extension")?;
        let travel = *limit * DVec3::from_array(node.pos).distance(q);
        if !(len >= MIN_BEAM && len.is_finite() && travel > 0. && travel.is_finite()) {
            return Err(format!(
                "{}–{other}: invalid lamp tab travel or span",
                node.name
            ));
        }
        *limit = travel / len;
    }
    car.nodes[i].pos = p.to_array();
    Ok(())
}

fn fit(
    hull: &[DVec3],
    lens: &mut Vec<DVec3>,
    shell: &[DVec3],
    mounts: [&[DVec3]; 2],
) -> Option<[DVec3; 2]> {
    // hull[0] and [1] are the front and rear supports to fit. Both
    // are off the hull triangles. The housing truss is fully braced.
    let tip = *lens.iter().max_by(|a, b| a.z.total_cmp(&b.z))?;
    lens.sort_by(|a, b| a.distance_squared(tip).total_cmp(&b.distance_squared(tip)));
    lens.dedup();
    let valid = |x: DVec3, i: usize| {
        x.distance(hull[i]) < MIN_BEAM / 2. && fits(x, &hull[2..]) && fits(x, mounts[i])
    };
    let shell: Vec<_> = shell.iter().copied().filter(|&x| valid(x, 1)).collect();
    let mut probe = hull.to_vec();
    for front in lens
        .iter()
        .copied()
        .take_while(|x| x.distance(tip) < hull[0].distance(tip))
    {
        if !valid(front, 0) {
            continue;
        }
        probe[0] = front;
        let mut best = None;
        for &rear in &shell {
            if !fits(rear, &[front]) {
                continue;
            }
            probe[1] = rear;
            let score = depth(&probe);
            if score >= SPREAD_MIN && best.is_none_or(|(s, _)| score > s) {
                best = Some((score, rear));
            }
        }
        if let Some((_, rear)) = best {
            return Some([front, rear]);
        }
    }
    None
}

pub(super) fn apply(
    car: &mut CoarseCar,
    drawing: &Glb,
    s: &Summary,
    notes: &mut Vec<String>,
) -> Result<(), String> {
    let lens = drawing
        .meshes
        .iter()
        .find(|m| m.name == "headlamp_l_lens")
        .ok_or("missing lens")?;
    let mut samples: Vec<_> = lens
        .prims
        .iter()
        .flat_map(|prim| {
            prim.idx
                .iter()
                .map(|&i| round(DVec3::from(prim.pos[i as usize].map(f64::from))))
        })
        .collect();
    let pi = s
        .model
        .parts
        .iter()
        .position(|p| p.name == "headlamp_l")
        .ok_or("missing housing")?;
    let shell: Vec<_> = s.part_nodes(pi).map(|i| round(s.pos(i))).collect();
    // As in panels::place the right truss mirrors the left. The rear
    // support is the next inboard contact point without a hull face.
    let mut left: Option<[DVec3; 2]> = None;
    for side in ["l", "r"] {
        let name = format!("headlamp_{side}");
        let mut ids: Vec<_> = car
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.part == name && n.contact)
            .map(|(i, _)| i)
            .collect();
        let on_face = |i: usize| {
            car.triangles
                .iter()
                .any(|f| f.nodes.contains(&car.nodes[i].name))
        };
        ids.sort_by(|&a, &b| {
            on_face(a).cmp(&on_face(b)).then(
                car.nodes[a].pos[0]
                    .abs()
                    .total_cmp(&car.nodes[b].pos[0].abs()),
            )
        });
        if ids.len() != 9 || on_face(ids[1]) {
            return Err(format!("{name}: expected two unmeshed inboard supports"));
        }
        // B3 below assumes all pairwise directions carry load.
        for (k, &i) in ids.iter().enumerate() {
            let a = &car.nodes[i].name;
            for &j in &ids[..k] {
                let b = &car.nodes[j].name;
                if !car
                    .beams
                    .iter()
                    .any(|e| (&e.a == a && &e.b == b) || (&e.b == a && &e.a == b))
                {
                    return Err(format!("{name}: missing housing member {a}–{b}"));
                }
            }
        }
        let mut pos: Vec<_> = ids
            .iter()
            .map(|&i| DVec3::from_array(car.nodes[i].pos))
            .collect();
        let mut mounts = [Vec::new(), Vec::new()];
        for (k, m) in mounts.iter_mut().enumerate() {
            let n = &car.nodes[ids[k]].name;
            for e in &car.beams {
                let other = if &e.a == n {
                    &e.b
                } else if &e.b == n {
                    &e.a
                } else {
                    continue;
                };
                let q = car
                    .nodes
                    .iter()
                    .find(|j| &j.name == other)
                    .ok_or("unknown beam endpoint")?;
                if q.part != name {
                    m.push(DVec3::from_array(q.pos));
                }
            }
        }
        let fitted = if let Some(pair) = left {
            pair.map(|x| x.with_x(-x.x))
        } else {
            let pair = fit(&pos, &mut samples, &shell, [&mounts[0], &mounts[1]])
                .ok_or("no lens endpoint fit preserves housing depth and beam spans")?;
            left = Some(pair);
            pair
        };
        pos[..2].copy_from_slice(&fitted);
        if depth(&pos) < SPREAD_MIN
            || !fits(fitted[0], &pos[1..])
            || !fits(fitted[1], &pos[2..])
            || (0..2).any(|i| !fits(fitted[i], &mounts[i]))
        {
            return Err(format!("{name}: lens fit violates truss geometry"));
        }
        // N6 in the reduction report describes the input to this pass.
        // Recheck the emitted supports against this side's own housing.
        let part = s
            .model
            .parts
            .iter()
            .position(|p| p.name == name)
            .ok_or("missing housing")?;
        let source = super::super::nodes::candidates(s, &[part], 0.025);
        let gaps: Vec<_> = pos.iter().map(|&p| source.grid.dist(p, 0.2)).collect();
        let near = gaps.iter().filter(|&&g| g <= 0.02).count();
        let far = gaps.iter().copied().fold(0., f64::max);
        if near * 5 < 4 * pos.len() || far > 0.05 {
            return Err(format!(
                "{name}: fitted supports exceed N6 housing surface limits"
            ));
        }
        notes.push(format!("{name} after lens fit N6 {near}/{} within 20 mm, maximum {:.1} mm. Original reduction metrics precede this fit.",pos.len(),far*1000.));
        for (k, p) in fitted.into_iter().enumerate() {
            let n = &car.nodes[ids[k]];
            notes.push(format!(
                "{} fitted to lamp assembly from {:?} to {:?} m.",
                n.name,
                n.pos,
                p.to_array()
            ));
            move_support(car, ids[k], p)?;
        }
    }
    car.validate()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drawing_detects_unprotected_lens_tips_on_either_side() {
        for sign in [1., -1.] {
            let lens = [DVec3::X * sign, DVec3::Z, DVec3::X * sign * 0.5];
            assert_eq!(extremity_gap(&lens, &lens, &lens).unwrap(), 0.);
            assert!(extremity_gap(&lens, &lens[1..], &lens).is_err());
            assert!(extremity_gap(&lens, &lens[..1], &lens).is_err());
            assert!(extremity_gap(&[], &lens, &lens).is_err());
            let mut bowed = lens.to_vec();
            bowed.push(DVec3::Z * 1.02);
            assert!(extremity_gap(&bowed, &lens, &lens).is_err());
        }
    }

    #[test]
    fn fitting_a_lamp_keeps_both_tab_strokes_in_metres() {
        use serde_json::json;
        let node = |name: &str, part: &str, x: f64| json!({"name":name, "part":part, "pos":[x,0.,0.], "mass":1, "contact":true});
        let tab = |a: &str, b: &str, role: &str| {
            json!({"a":a, "b":b, "part":"headlamp_l", "kind":"normal", "role":role,
                   "break_at_expansion":true, "deform_limit_expansion":0.1})
        };
        let mut car: CoarseCar = serde_json::from_value(json!({
            "name":"lamp","format":1,"parts":[],"triangles":[],"wheels":[],
            "refs":{"ref":"A","left":"B","up":"C","back":"D"},"expect":{"total_mass":4.},
            "nodes":[node("A","headlamp_l",0.), node("B","bumper_F",0.2),
                     node("C","bumper_F",-0.2),node("D","headlamp_l",0.4)],
            "beams":[tab("A","B","mount"),tab("C","A","mount"),tab("A","D","panel")]
        }))
        .unwrap();
        let original = car.beams[2].clone();
        move_support(&mut car, 0, DVec3::X * 0.05).unwrap();
        for (i, length) in [0.15, 0.25].into_iter().enumerate() {
            let travel = car.beams[i].deform_limit_expansion.unwrap() * length;
            assert!((travel - 0.02).abs() < 1e-12);
        }
        assert_eq!(car.beams[2], original);
        assert!(move_support(&mut car, 0, DVec3::X * 0.2).is_err());
    }

    #[test]
    fn lens_tip_fit_uses_real_samples_and_respects_mounts() {
        let shell = [DVec3::ZERO, DVec3::X * 0.2, DVec3::Y * 0.2, DVec3::Z * 0.2];
        let mut hull = shell;
        hull.swap(0, 3);
        let edge = DVec3::Z * 0.25;
        let next = DVec3::Z * 0.22;
        let blocked = [DVec3::Z * 0.35];
        let rear = DVec3::X * 0.21;
        let mut glass = vec![next, edge, edge];
        let pair = fit(&hull, &mut glass, &[rear], [&blocked, &[]]).unwrap();
        assert_eq!(pair, [next, rear]);
        assert_eq!(
            fit(&hull, &mut glass, &[rear], [&[], &[]]).unwrap()[0],
            edge
        );
        assert!(fit(&hull, &mut glass, &[rear], [&[], &[rear]]).is_none());
    }

    #[test]
    fn lens_cannot_flatten_the_housing() {
        let plane = [
            DVec3::ZERO,
            DVec3::X * 0.2,
            DVec3::Y * 0.2,
            (DVec3::X + DVec3::Y) * 0.2,
        ];
        let mut lens = vec![DVec3::Z * 0.005];
        assert!(fit(&plane, &mut lens, &plane[1..2], [&[], &[]]).is_none());
    }
}
