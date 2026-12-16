//! Experimental tensile failure of the stock hood and front cover. The kit supplies sheet yield
//! and geometry. Until its grades carry measured rupture data, use the light
//! sheet and lid-frame elongations as proxies for plastic strain at failure.
use super::super::coarse::{BeamKind, CoarseCar, PartClass};
use crate::authoring::material::Grades;
use std::collections::{HashMap, HashSet};

mod patches;
mod tributary;
pub(super) mod tension;

pub(super) fn apply(
    car: &mut CoarseCar,
    material: &[(String, [f64; 3])],
    parts: &[super::super::summary::FePart],
) -> Result<(), String> {
    let grades = Grades::default();
    if !car
        .parts
        .iter()
        .any(|p| p.name == "hood" && p.class == PartClass::Closure)
    {
        return Err("hood fracture requires an independent closure".into());
    }
    let skin = f64::from(grades.panel.elong);
    let frame = f64::from(grades.frame.elong);
    sheet(car, "hood", skin, frame)?;
    let rim = match std::env::var("FE_HOOD_RIM").as_deref() {
        Err(_) | Ok("0") => None,
        Ok("1") => Some(skin),
        Ok(_) => return Err("FE_HOOD_RIM expects 0 or 1".into()),
    };
    match std::env::var("FE_HOOD_TRIBUTARY").as_deref() {
        Err(_) | Ok("0") if rim.is_some() => {
            return Err("FE_HOOD_RIM needs FE_HOOD_TRIBUTARY".into())
        }
        Err(_) | Ok("0") => {}
        Ok("1") => tributary::apply(car, 1., rim)?,
        Ok("layers") => tributary::apply(car, tributary::skin_share(parts)?, rim)?,
        Ok(_) => return Err("FE_HOOD_TRIBUTARY expects 0, 1 or layers".into()),
    }
    if std::env::var("FE_HOOD_PATCHES").as_deref() == Ok("1") {
        patches::apply(car, "hood", material)?;
    }
    Ok(())
}

/// The kit's plastic cover grade encodes its plastic strain at break as
/// (ultimate − yield) / axial rigidity (Material::steel). Transfer that
/// strain, not a metal strength, to the reducer's individual Y13 strips.
/// This is a grade proxy, not a measured rate-dependent tear envelope.
pub(super) fn cover(car: &mut CoarseCar) -> Result<(), String> {
    let limit = super::super::bumper::clips::plastic_strain();
    sheet(car, "bumper_F", limit, limit)?;
    patches::apply(car, "bumper_F", &[])
}

fn sheet(car: &mut CoarseCar, part: &str, skin: f64, frame: f64) -> Result<(), String> {
    let nodes: HashMap<_, _> = car
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.part == part)
        .map(|(i, n)| (n.name.as_str(), (i, n.contact)))
        .collect();
    let edge = |a: usize, b: usize| (a.min(b), a.max(b));
    let mut edges = HashSet::new();
    for b in &mut car.beams {
        let (Some(&(a, skin_a)), Some(&(z, skin_z))) =
            (nodes.get(b.a.as_str()), nodes.get(b.b.as_str()))
        else {
            continue; // Leave hinges, latch and stops alone.
        };
        // Include the internal bracing. A permanent diagonal would quietly
        // carry tension across an otherwise open tear.
        if b.part != part
            || b.kind != BeamKind::Normal
            || b.yield_n.is_none()
            || b.break_n.is_some()
            || b.break_group.is_some()
            || b.deform_limit_expansion.is_some()
        {
            return Err(format!(
                "unexpected {part} link {}–{} for plastic rupture",
                b.a, b.b
            ));
        }
        b.deform_limit_expansion = Some(if skin_a && skin_z { skin } else { frame });
        b.break_at_expansion = true;
        edges.insert(edge(a, z));
    }
    // Face invalidation follows broken edges on both solvers. Two distinct
    // edges span all three vertices, so no live face can straddle a split.
    let mut count = 0;
    for t in car.triangles.iter().filter(|t| t.part == part) {
        let mut supported = 0;
        for i in 0..3 {
            let vertex = |i: usize| nodes.get(t.nodes[i].as_str()).map(|n| n.0);
            if let (Some(a), Some(b)) = (vertex(i), vertex((i + 1) % 3)) {
                supported += usize::from(edges.contains(&edge(a, b)));
            }
        }
        if supported < 2 {
            return Err(format!("{part} triangle {:?} could bridge a tear", t.nodes));
        }
        count += 1;
    }
    if count == 0 {
        return Err(format!("{part} fracture requires a collision skin"));
    }
    Ok(())
}
