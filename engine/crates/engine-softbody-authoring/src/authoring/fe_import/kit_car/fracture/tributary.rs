//! Surface edges carry material from the triangles meeting them. Give
//! each triangle three equal shares of its area. A supported edge's
//! effective width is its accumulated area divided by its rest length.
//! Normalize supported shares over the sheet to keep the same sum of
//! yield force × length (work per common plastic strain increment).
//! This is a uniform-gauge skin hypothesis, not measured tear energy.
//! An absent edge is not a beam. Do not redirect its entire share into
//! the other two edges, which may already carry a neighbouring patch.
use super::CoarseCar;
use crate::authoring::fe_import::summary::FePart;
use glam::DVec3;
use std::collections::HashMap;

fn edge(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

fn weights(
    points: &[DVec3],
    faces: impl Iterator<Item = [usize; 3]>,
) -> Result<HashMap<(usize, usize), f64>, String> {
    let mut widths = HashMap::new();
    for [a, b, c] in faces {
        let third = (points[b] - points[a])
            .cross(points[c] - points[a])
            .length()
            / 6.;
        if !third.is_finite() || third <= 0. {
            return Err("degenerate hood triangle in tributary fit".into());
        }
        for (i, j) in [(a, b), (b, c), (c, a)] {
            *widths.entry(edge(i, j)).or_insert(0.) += third / points[i].distance(points[j]);
        }
    }
    Ok(widths)
}

/// Two sheet sections in parallel at equal width. Preserve the formed
/// inner panel's share of the section fit. Only the continuous outer sheet
/// uses the uniform membrane distribution. No change to the rupture gauge.
pub(super) fn skin_share(parts: &[FePart]) -> Result<f64, String> {
    let capacity = |name: &str| -> Result<f64, String> {
        let mut found = parts
            .iter()
            .filter(|p| p.name == name && p.excluded.is_none());
        let sheet = found.next().ok_or_else(|| format!("missing {name}"))?;
        if found.next().is_some() || sheet.kind != "shell" {
            return Err(format!("expected one active {name} shell"));
        }
        let valid = |x: &f64| x.is_finite() && *x > 0.;
        let t = sheet
            .thickness_m
            .filter(valid)
            .ok_or_else(|| format!("invalid {name} thickness"))?;
        let y = sheet
            .mat()
            .yield_pa
            .filter(valid)
            .ok_or_else(|| format!("invalid {name} yield stress"))?;
        Ok(t * y)
    };
    let outer = capacity("hood_outer_c")?;
    let inner = capacity("hood_inner_c")?;
    let share = outer / (outer + inner);
    if !(share > 0. && share < 1.) {
        return Err("invalid hood layer capacity ratio".into());
    }
    Ok(share)
}

pub(super) fn apply(car: &mut CoarseCar, share: f64) -> Result<(), String> {
    let ids: HashMap<_, _> = car
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.name.as_str(), i))
        .collect();
    let points: Vec<_> = car.nodes.iter().map(|n| DVec3::from_array(n.pos)).collect();
    let faces = car
        .triangles
        .iter()
        .filter(|t| t.part == "hood")
        .map(|t| t.nodes.each_ref().map(|n| ids[n.as_str()]));
    let widths = weights(&points, faces)?;
    let mut changes = Vec::new();
    let mut work = 0.;
    let mut area = 0.;
    for (k, b) in car.beams.iter().enumerate() {
        if b.part != "hood" || !b.break_at_expansion || b.break_group.is_some() {
            continue;
        }
        let (i, j) = (ids[b.a.as_str()], ids[b.b.as_str()]);
        let Some(&width) = widths.get(&edge(i, j)) else {
            continue; // The virtual braces retain their own yield and tear sites.
        };
        let length = points[i].distance(points[j]);
        work += length * b.yield_n.ok_or("missing hood edge yield")?;
        area += length * width;
        changes.push((k, width));
    }
    let capacity = work / area;
    if !capacity.is_finite() || capacity <= 0. {
        return Err("invalid hood membrane capacity".into());
    }
    for (k, width) in changes {
        let old = car.beams[k].yield_n.unwrap();
        car.beams[k].yield_n = Some((1. - share) * old + share * capacity * width);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn common_strain_work_and_virtual_braces_survive_unequal_patches() {
        // Two right triangles of areas 1 and 2 share the 2 m edge A-B.
        let nodes: Vec<_> = [
            ("A", [0., 0., 0.]),
            ("B", [2., 0., 0.]),
            ("C", [0., 1., 0.]),
            ("D", [0., -2., 0.]),
        ]
        .into_iter()
        .map(|(name, pos)| json!({"name":name, "pos":pos, "part":"hood","mass":1,"contact":true}))
        .collect();
        let beams: Vec<_> = [
            ("A", "B"),
            ("A", "C"),
            ("C", "B"),
            ("A", "D"),
            ("B", "D"),
            ("C", "D"),
        ]
        .into_iter()
        .map(|(a, b)| {
            json!({
                "a":a, "b":b, "part":"hood", "kind":"normal", "role":"panel",
                "yield_n":200., "break_at_expansion":true, "deform_limit_expansion":0.32
            })
        })
        .collect();
        let mut car: CoarseCar = serde_json::from_value(json!({
            "name":"coupon","format":1,"nodes":nodes,"beams":beams,"wheels":[],"parts":[],
            "triangles":[{"part":"hood","nodes":["A","B","C"]},{"part":"hood","nodes":["B","A","D"]}],
            "refs":{"ref":"A","left":"B","up":"C","back":"D"},"expect":{"total_mass":4.}
        })).unwrap();
        let before = car.clone();
        let work = |car: &CoarseCar| {
            car.beams
                .iter()
                .zip([2., 1., 5f64.sqrt(), 2., 8f64.sqrt(), 3.])
                .map(|(b, l)| b.yield_n.unwrap() * l)
                .sum::<f64>()
        };
        apply(&mut car, 1.).unwrap();
        assert!((work(&before) - work(&car)).abs() < 1e-10);
        assert_eq!(car.beams[5], before.beams[5]);
        // The same width for A-C and A-D. A-B carries both contributions.
        let y = |i: usize| car.beams[i].yield_n.unwrap();
        assert!((y(0) / y(1) - 1.5).abs() < 1e-12);
        assert_eq!(y(1), y(3));
        let mut layered = before.clone();
        apply(&mut layered, 0.6).unwrap();
        assert!((work(&before) - work(&layered)).abs() < 1e-10);
        for (k, b) in layered.beams.iter().enumerate() {
            assert!((b.yield_n.unwrap() - (0.4 * 200. + 0.6 * y(k))).abs() < 1e-10);
        }
        for (b, orig) in car.beams.iter_mut().zip(&before.beams) {
            b.yield_n = orig.yield_n;
        }
        assert_eq!(car, before);
    }

    #[test]
    fn reject_zero_area_before_refitting() {
        assert!(weights(
            &[DVec3::ZERO, DVec3::X, 2. * DVec3::X],
            [[0, 1, 2]].into_iter()
        )
        .is_err());
    }

    #[test]
    fn both_authored_gauges_and_yield_stresses_determine_the_skin_share() {
        let shell = |name: &str, t: f64, y: f64| -> FePart {
            serde_json::from_value(json!({
                "id":1, "kind":"shell", "name":name, "mass_kg":1.,
                "node_start":0,"node_count":3,"tri_start":0,"tri_count":1,
                "thickness_m":t,"material":{"yield_pa":y}
            }))
            .unwrap()
        };
        let outer = shell("hood_outer_c", 0.0009, 200e6);
        let mut inner = shell("hood_inner_c", 0.0006, 300e6);
        assert!((skin_share(&[outer.clone(), inner.clone()]).unwrap() - 0.5).abs() < 1e-10);
        assert!(skin_share(std::slice::from_ref(&outer)).is_err());
        inner.thickness_m = Some(0.);
        assert!(skin_share(&[outer, inner]).is_err());
    }
}
