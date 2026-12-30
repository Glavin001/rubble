//! In tension an unfolded sheet uses its full strip width. Winter's
//! effective width describes how much of the strip resists buckling.
//! Never apply either rating to the fasteners that hang from the sheet.
use super::super::super::bumper::BumperReport;
use super::{BeamKind, CoarseCar};
use std::collections::HashSet;

fn full_section(sheet: &BumperReport) -> Result<f64, String> {
    let f = sheet.yield_pa * sheet.t_m * sheet.strip_m;
    if ![
        sheet.yield_pa,
        sheet.t_m,
        sheet.strip_m,
        sheet.strip_n,
        sheet.rho,
        f,
    ]
    .into_iter()
    .all(|v| v.is_finite() && v > 0.)
        || sheet.rho > 1.
        || (f * sheet.rho - sheet.strip_n).abs() > 1e-6 * sheet.strip_n
        || sheet.fallback != 0
    {
        return Err("invalid cover strip or inconsistent compressive yield".into());
    }
    Ok(f)
}

pub(in super::super) fn apply(car: &mut CoarseCar, reports: &[BumperReport]) -> Result<(), String> {
    let mut matching = reports
        .iter()
        .filter(|r| r.group == "bumper_F" && r.part == "cover");
    let sheet = matching.next().ok_or("missing cover material")?;
    if matching.next().is_some() {
        return Err("multiple front cover material records".into());
    }
    let tensile = full_section(sheet)?;
    let nodes: HashSet<_> = car
        .nodes
        .iter()
        .filter(|n| n.part == sheet.group)
        .map(|n| n.name.as_str())
        .collect();
    let mut count = 0;
    for b in &mut car.beams {
        if nodes.contains(b.a.as_str()) && nodes.contains(b.b.as_str()) {
            if b.kind != BeamKind::Normal
                || !b.break_at_expansion
                || b.part != sheet.group
                || b.yield_n != Some(sheet.strip_n)
                || b.tension_yield_n.is_some()
            {
                return Err(format!("unaccounted cover strip {}–{}", b.a, b.b));
            }
            b.tension_yield_n = Some(tensile);
            count += 1;
        }
    }
    if count == 0 || count != sheet.beams {
        return Err(format!(
            "expected {} front cover strips, found {count}",
            sheet.beams
        ));
    }
    Ok(())
}

#[test]
fn full_width_checks_the_original_compression_calculation() {
    let mut s = BumperReport {
        yield_pa: 25e6,
        t_m: 0.001,
        strip_m: 0.08,
        rho: 0.2,
        strip_n: 400.,
        ..Default::default()
    };
    assert_eq!(full_section(&s).unwrap(), 2000.);
    s.strip_m *= 2.;
    assert!(full_section(&s).is_err());
    s.strip_n = 800.;
    assert_eq!(full_section(&s).unwrap(), 4000.);
    s.rho = f64::NAN;
    assert!(full_section(&s).is_err());
}
