//! A cover grip bolted to the adjacent wing is still made of cover plastic.
//! Limit the whole directional fan at the common tab, even if the bracket
//! and its fasteners could sustain more. Never touch a fender-to-body bolt.
use super::{BeamKind, BeamRole, CoarseCar, DVec3, Draft, COVER};
use std::collections::BTreeMap;

fn scale(dirs: &[DVec3], proof: f64, limit: f64) -> Result<f64, String> {
    if dirs.is_empty()
        || dirs
            .iter()
            .any(|d| !d.is_finite() || d.length_squared() == 0.)
        || [proof, limit].iter().any(|x| !x.is_finite() || *x <= 0.)
    {
        return Err("missing plastic tab section or adjacent panel force".into());
    }
    let (bound, _) = super::super::clips::divisors(dirs);
    Ok((limit / (proof * bound)).min(1.))
}

pub(super) fn apply(car: &mut CoarseCar, d: &Draft, limit: f64) -> Result<(), String> {
    let mut fans = BTreeMap::<String, Vec<(usize, usize, DVec3)>>::new();
    let mut wings = [false; 2];
    for (i, (b, src)) in car.beams.iter().zip(&d.beams).enumerate() {
        let Some(side) = ["fender_L", "fender_R"]
            .iter()
            .position(|name| *name == b.part)
        else {
            continue;
        };
        if b.kind != BeamKind::Normal || b.role != BeamRole::Mount {
            continue;
        }
        let Some(tab) = [src.a, src.b]
            .into_iter()
            .find(|&j| d.groups[d.nodes[j].group].name == COVER)
        else {
            continue;
        };
        if !b.break_at_expansion || b.break_n.is_none() {
            return Err("expected a breakable fender-to-cover seam".into());
        }
        let site = b.break_group.clone().ok_or("missing fender grip group")?;
        fans.entry(site)
            .or_default()
            .push((i, tab, d.p(src.a) - d.p(src.b)));
        wings[side] = true;
    }
    if wings != [true; 2] {
        return Err("expected a cover grip on each fender".into());
    }
    for (site, fan) in fans {
        let (start, tab, _) = fan[0];
        let proof = car.beams[start].yield_n.ok_or("unrated fender grip")?;
        let dirs: Vec<_> = fan.iter().map(|&(_, _, v)| v).collect();
        let factor = scale(&dirs, proof, limit)?;
        for (i, anchor, _) in fan {
            let b = &mut car.beams[i];
            if anchor != tab || b.yield_n != Some(proof) {
                return Err(format!(
                    "{site}: expected a single fender tab with shared proof"
                ));
            }
            b.yield_n = Some(proof * factor);
            b.break_n = b.break_n.map(|n| n * factor);
        }
    }
    Ok(())
}

#[test]
fn the_cover_end_of_a_fender_bolt_can_limit_the_site() {
    let dirs = [DVec3::Y, DVec3::X, DVec3::X + DVec3::Y];
    let proof = 3946.;
    let limit = 1920.;
    let a = scale(&dirs, proof, limit).unwrap();
    assert!(a > 0. && a < 1.);
    for v in dirs {
        let pressure = dirs
            .iter()
            .map(|q| q.normalize().dot(v.normalize()).abs())
            .sum::<f64>();
        assert!(pressure * proof * a <= limit + 1e-6);
    }
    let b = scale(&dirs.repeat(2), proof / 2., limit).unwrap();
    assert!((a - b).abs() < 1e-8);
    assert_eq!(scale(&dirs, 10., limit), Ok(1.));
    assert!(scale(&dirs, proof, 0.).is_err());
    assert!(scale(&[DVec3::ZERO], proof, limit).is_err());
}
