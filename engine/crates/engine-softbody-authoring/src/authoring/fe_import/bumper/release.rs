//! Optional stock front cover retention. The ordinary three-nearest fan
//! captures unrelated cover rows up to half a metre from the join. A clip
//! should hold only the local tab, so the rest can rotate and peel.
//!
//! Retain the P3 force envelope per hardware site. In addition the tab can
//! pull through after yielding. Model its deforming ligament as one local
//! Y13 strip, with the kit plastic's extension at rupture. Neither the
//! ligament length nor the fastener release stroke is a measured property.
use super::super::{
    coarse::{BeamKind, BeamRole, CoarseCar},
    draft::Draft,
    hardware::{FrontReport, Site},
};
use crate::authoring::lint::HARDWARE_REACH;
use glam::DVec3;

const COVER: &str = "bumper_F";
const REACH: f64 = HARDWARE_REACH as f64;

/// Restrict the *candidates*, not just the spread pick's initial radius.
/// Otherwise spread_pick grows its search until three anchors are found,
/// even if they are across the car. Permit one patch diameter to the
/// reduction's carrier node (e.g. the next crossmember station).
pub(in super::super) fn select(
    d: &Draft,
    site: &Site,
    from: &mut Vec<usize>,
    targets: &mut Vec<usize>,
) {
    if d.groups[site.g].name != COVER {
        return;
    }
    let at = DVec3::from_array(site.at);
    from.retain(|&i| d.p(i).distance(at) <= REACH);
    let to = DVec3::from_array(site.to_at);
    targets.retain(|&i| d.p(i).distance(to) <= 2. * REACH);
}

/// The plastic stroke is a property of the tab. Convert to a fractional
/// extension separately on each link. The elastic part is handled by the
/// solver before this limit is tested. Never attach a tear event to a stop.
pub(in super::super) fn apply(
    car: &mut CoarseCar,
    d: &Draft,
    front: &FrontReport,
) -> Result<(), String> {
    let sheet = front
        .bumpers
        .iter()
        .find(|b| b.group == COVER)
        .ok_or("missing front cover for FE_COVER_RELEASE")?;
    let stroke = sheet.strip_m * super::clips::plastic_strain();
    if !stroke.is_finite() || stroke <= 0. {
        return Err("missing front cover strip or plastic strain".into());
    }
    // The plastic ligament and the retaining hardware are in series.
    // Do not let a strong clip turn thin plastic into a steel anchor.
    // One strip per site or up to two ligaments on opposite edges of
    // the patch. Bound the width by physical span, never link count.
    // This tests a tensile upper bound, not measured pull-through loads.
    let mode = std::env::var("FE_COVER_TAB").unwrap_or_else(|_| "0".into());
    if !matches!(mode.as_str(), "0" | "1" | "patch") {
        return Err("FE_COVER_TAB expects 0, 1 or patch".into());
    }
    let mut ends = std::collections::BTreeMap::new();
    for (b, src) in car.beams.iter().zip(&d.beams) {
        if b.part == COVER && b.kind == BeamKind::Normal && b.role == BeamRole::Mount {
            let key = b
                .break_group
                .clone()
                .ok_or("missing front cover clip group")?;
            ends.entry(key).or_insert_with(Vec::new).push(d.p(src.a));
        }
    }
    let seams = std::env::var("FE_COVER_SEAMS").as_deref() == Ok("1");
    let mut links = 0;
    let mut ties = 0;
    for (b, src) in car.beams.iter_mut().zip(&d.beams) {
        // A tied interface authored by a neighbouring panel still pulls on
        // this same plastic. Bound its plastic travel at the cover end.
        // Preserve its own joint rating, never modify panel-to-body bolts.
        if seams
            && b.part != COVER
            && b.role == BeamRole::Mount
            && b.kind == BeamKind::Normal
            && d.groups[src.group].kind == super::Kind::Panel
            && [src.a, src.b]
                .iter()
                .any(|&i| d.groups[d.nodes[i].group].name == COVER)
        {
            let length = d.len(src.a, src.b);
            if !length.is_finite()
                || length <= 0.
                || b.break_group.is_none()
                || b.break_n.is_none()
                || b.yield_n.is_none()
                || b.k.is_none()
            {
                return Err(format!(
                    "{}: missing panel-to-cover tie rating or span",
                    b.part
                ));
            }
            b.deform_limit_expansion = Some(stroke / length);
            b.break_at_expansion = true;
            ties += 1;
            continue;
        }
        if b.part != COVER || b.kind != BeamKind::Normal || b.role != BeamRole::Mount {
            continue;
        }
        if b.break_group.is_none() || b.break_n.is_none() || b.yield_n.is_none() || b.k.is_none() {
            return Err("FE_COVER_RELEASE requires shared local front clip ratings".into());
        }
        let scale = if mode == "0" {
            1.
        } else {
            let pts = &ends[b.break_group.as_ref().unwrap()];
            let width = if mode == "patch" {
                patch_width(sheet.strip_m, pts)
            } else {
                sheet.strip_m
            };
            tab_fraction(sheet.t_m, width, sheet.yield_pa)?
        };
        b.yield_n = b.yield_n.map(|n| n * scale);
        b.break_n = b.break_n.map(|n| n * scale);
        b.deform_limit_expansion = Some(stroke / d.len(src.a, src.b));
        b.break_at_expansion = true;
        links += 1;
    }
    if links == 0 {
        return Err("front cover has no local clips".into());
    }
    if seams && ties == 0 {
        return Err("FE_COVER_SEAMS needs mounted panels tied to the front cover".into());
    }
    Ok(())
}

fn patch_width(strip: f64, points: &[DVec3]) -> f64 {
    let span = points
        .iter()
        .flat_map(|a| points.iter().map(move |b| a.distance(*b)))
        .fold(0., f64::max);
    strip + span.min(strip)
}

#[test]
fn patch_ratings_follow_span_even_when_links_are_duplicated() {
    let a = DVec3::ZERO;
    let b = DVec3::X * 0.05;
    assert_eq!(patch_width(0.08, &[a, a, a]), 0.08);
    assert_eq!(patch_width(0.08, &[a, b, a, b]), 0.13);
    assert_eq!(patch_width(0.08, &[a, b, DVec3::X]), 0.16);
}

fn tab_fraction(thickness: f64, width: f64, yield_pa: f64) -> Result<f64, String> {
    if [thickness, width, yield_pa]
        .iter()
        .any(|x| !x.is_finite() || *x <= 0.)
    {
        return Err("front bumper tab requires positive thickness, width and yield stress".into());
    }
    Ok((thickness * width * yield_pa / super::COVER_CLIP[0]).min(1.))
}

#[test]
fn sheet_or_clip_limits_each_site() {
    let rating = super::COVER_CLIP[0];
    let tab = tab_fraction(0.001, 0.08, 25e6).unwrap();
    assert!((rating * tab - 2000.).abs() < 1e-8);
    assert_eq!(tab_fraction(0.005, 0.08, 25e6), Ok(1.));
    assert!(tab_fraction(0., 0.08, 25e6).is_err());
    assert!(tab_fraction(0.001, f64::NAN, 25e6).is_err());
}
