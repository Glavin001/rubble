//! Experimental tensile failure of the stock hood. The kit supplies sheet yield
//! and geometry. Until its grades carry measured rupture data, use the light
//! sheet and lid-frame elongations as proxies for plastic strain at failure.
use super::super::coarse::{BeamKind, CoarseCar, PartClass};
use crate::authoring::material::Grades;
use std::collections::{HashMap, HashSet};

mod patches;

pub(super) fn apply(car: &mut CoarseCar, material: &[(String, [f64; 3])]) -> Result<(), String> {
    let grades = Grades::default();
    if !car
        .parts
        .iter()
        .any(|p| p.name == "hood" && p.class == PartClass::Closure)
    {
        return Err("hood fracture requires an independent closure".into());
    }
    let hood: HashMap<_, _> = car
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.part == "hood")
        .map(|(i, n)| (n.name.as_str(), (i, n.contact)))
        .collect();
    let edge = |a: usize, b: usize| (a.min(b), a.max(b));
    let mut edges = HashSet::new();
    for b in &mut car.beams {
        let (Some(&(a, skin_a)), Some(&(z, skin_z))) =
            (hood.get(b.a.as_str()), hood.get(b.b.as_str()))
        else {
            continue; // Leave hinges, latch and stops alone.
        };
        // Include the internal bracing. A permanent diagonal would quietly
        // carry tension across an otherwise open tear.
        if b.kind != BeamKind::Normal
            || b.yield_n.is_none()
            || b.break_n.is_some()
            || b.break_group.is_some()
            || b.deform_limit_expansion.is_some()
        {
            return Err(format!(
                "unexpected hood link {}–{} for plastic rupture",
                b.a, b.b
            ));
        }
        let grade = if skin_a && skin_z {
            &grades.panel
        } else {
            &grades.frame
        };
        b.deform_limit_expansion = Some(f64::from(grade.elong));
        b.break_at_expansion = true;
        edges.insert(edge(a, z));
    }
    // Face invalidation follows broken edges on both solvers. Two distinct
    // edges span all three vertices, so no live face can straddle a split.
    let mut count = 0;
    for t in car.triangles.iter().filter(|t| t.part == "hood") {
        let mut supported = 0;
        for i in 0..3 {
            let vertex = |i: usize| hood.get(t.nodes[i].as_str()).map(|n| n.0);
            if let (Some(a), Some(b)) = (vertex(i), vertex((i + 1) % 3)) {
                supported += usize::from(edges.contains(&edge(a, b)));
            }
        }
        if supported < 2 {
            return Err(format!("hood triangle {:?} could bridge a tear", t.nodes));
        }
        count += 1;
    }
    if count == 0 {
        return Err("hood fracture requires a collision skin".into());
    }
    if std::env::var("FE_HOOD_PATCHES").as_deref() == Ok("1") {
        patches::apply(car, material)?;
    }
    Ok(())
}
