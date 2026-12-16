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

mod backing;
mod fold;
mod retainer;
mod tabs;

/// The initial frame pass has no independent panels yet. Validate the
/// requested switches here, then verify both real tabs on the panel pass.
pub(in super::super) fn check_options() -> Result<(), String> {
    fold::enabled()?;
    let on = |name: &str| std::env::var(name).as_deref() == Ok("1");
    let tab = std::env::var("FE_COVER_TAB");
    if !on("FE_COVER_RELEASE")
        && (tab.as_ref().is_ok_and(|v| v != "0") || on("FE_COVER_SEAMS") || on("FE_COVER_RETAINER"))
    {
        return Err(
            "FE_COVER_TAB, FE_COVER_SEAMS and FE_COVER_RETAINER require FE_COVER_RELEASE=1".into(),
        );
    }
    if on("FE_COVER_WING_TAB")
        && !(on("FE_FITTED_COVER") && on("FE_COVER_SEAMS") && tab.as_deref() == Ok("grip"))
    {
        return Err("FE_COVER_WING_TAB requires fitted cover seams and FE_COVER_TAB=grip".into());
    }
    Ok(())
}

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
    let support = if site.from_fe && std::env::var("FE_COVER_BACKING").as_deref() == Ok("1") {
        backing::support(d, to, from, targets)
    } else {
        None
    };
    targets.retain(|&i| Some(i) == support || d.p(i).distance(to) <= 2. * REACH);
}

/// Each sampled seam attachment is a local tie, not a structural bracket.
/// The body bolts locate the lamp. A single axial link here lets the cover
/// rotate at that tie without a diagonal brace to another row. Keep both
/// its endpoints and the link itself within a patch diameter. Prefer the
/// most local valid pair from the site's physically separated candidates.
pub(in super::super) fn lamp_tabs(
    car: &mut CoarseCar,
    d: &mut Draft,
    sites: &[Site],
) -> Result<(), String> {
    if ["FE_COVER_RELEASE", "FE_COVER_SEAMS"]
        .iter()
        .any(|k| std::env::var(k).as_deref() != Ok("1"))
    {
        return Err("FE_LAMP_TAB requires FE_COVER_RELEASE=1 and FE_COVER_SEAMS=1".into());
    }
    use super::super::hardware::SiteKind;
    let mut remove = std::collections::HashSet::new();
    let mut sampled = 0;
    for site in sites.iter().filter(|s| {
        s.kind == SiteKind::Bond
            && d.groups[s.g].name.starts_with("headlamp_")
            && d.groups[s.to].name == COVER
    }) {
        sampled += 1;
        let fan: Vec<_> = d
            .beams
            .iter()
            .enumerate()
            .filter(|(_, b)| b.group == site.g && b.break_group.as_deref() == Some(&site.name))
            .collect();
        if fan.iter().any(|(_, b)| {
            b.role != BeamRole::Mount
                || b.kind != BeamKind::Normal
                || d.nodes[b.a].group != site.g
                || d.nodes[b.b].group != site.to
        }) {
            return Err(format!("{}: unrelated links in lamp attachment", site.name));
        }
        let pairs: Vec<_> = fan.iter().map(|(_, b)| (b.a, b.b)).collect();
        let tab = local_pair(
            d,
            DVec3::from_array(site.at),
            DVec3::from_array(site.to_at),
            &pairs,
        )
        .ok_or_else(|| format!("{}: missing local lamp-to-cover attachment", site.name))?;
        for (i, b) in fan {
            if (b.a, b.b) != tab {
                remove.insert(i);
            }
        }
    }
    if sampled == 0 {
        return Err("FE_LAMP_TAB requires a mounted lamp and front cover".into());
    }
    if remove.is_empty() {
        return Ok(());
    }
    // Removing remote ties frees numerical stiffness budget. Reassigning
    // that budget stiffens unrelated strips and changes the peel test.
    // Preserve the original per-link ceilings before sharing site loads.
    let fit = super::super::fit::fit(car);
    for (i, b) in car.beams.iter_mut().enumerate() {
        if b.part == COVER || b.part.starts_with("headlamp_") {
            b.k = Some(f64::from(fit.rig.car.beams[i].k));
        }
    }
    d.remove_beams(&remove);
    let mut i = 0;
    car.beams.retain(|_| {
        let keep = !remove.contains(&i);
        i += 1;
        keep
    });
    Ok(())
}

fn local_pair(d: &Draft, at: DVec3, to: DVec3, pairs: &[(usize, usize)]) -> Option<(usize, usize)> {
    pairs
        .iter()
        .copied()
        .filter_map(|(a, b)| {
            let da = d.p(a).distance(at);
            let db = d.p(b).distance(to);
            (da <= 2. * REACH && db <= 2. * REACH && d.len(a, b) <= 2. * REACH)
                .then_some((da * da + db * db, (a, b)))
        })
        .min_by(|x, y| x.0.total_cmp(&y.0))
        .map(|x| x.1)
}

/// The plastic stroke is a property of the tab. Convert to a fractional
/// extension separately on each link. The elastic part is handled by the
/// solver before this limit is tested. Never attach a tear event to a stop.
pub(in super::super) fn apply(
    car: &mut CoarseCar,
    d: &mut Draft,
    front: &FrontReport,
    sites: &[Site],
) -> Result<(), String> {
    let sheet = front
        .bumpers
        .iter()
        .find(|b| b.group == COVER)
        .ok_or("missing front cover for FE_COVER_RELEASE")?;
    let mode = std::env::var("FE_COVER_TAB").unwrap_or_else(|_| "0".into());
    if !matches!(mode.as_str(), "0" | "1" | "patch" | "grip") {
        return Err("FE_COVER_TAB expects 0, 1, patch or grip".into());
    }
    let (strip, length) = tab_dimensions(&mode, sheet.strip_m);
    let fold_tabs = fold::enabled()?;
    let stroke = length * super::clips::plastic_strain();
    if !stroke.is_finite() || stroke <= 0. {
        return Err("missing front cover strip or plastic strain".into());
    }
    // The plastic ligament and the retaining hardware are in series.
    // Do not let a strong clip turn thin plastic into a steel anchor.
    // One strip per site or up to two ligaments on opposite edges of
    // the patch. Bound the width by physical span, never link count.
    // This tests a tensile upper bound, not measured pull-through loads.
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
    let lamp_tab = std::env::var("FE_LAMP_TAB").as_deref() == Ok("1");
    let mut links = 0;
    let mut ties = 0;
    for (b, src) in car.beams.iter_mut().zip(&d.beams) {
        // A tied interface authored by a neighbouring panel still pulls on
        // this same plastic. Bound its plastic travel at the cover end.
        // Panel-to-body bolts keep their own stroke and capacity.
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
            if lamp_tab && b.part.starts_with("headlamp_") {
                // A single grip can pull through one tensile strip of the cover.
                // Preserve the bond's proof/ultimate ratio below that limit.
                let y = b.yield_n.unwrap();
                let limit = sheet.t_m * strip * sheet.yield_pa;
                if !(y > 0. && y.is_finite() && limit > 0. && limit.is_finite()) {
                    return Err(format!("{}: invalid lamp tab capacity", b.part));
                }
                b.yield_n = Some(y.min(limit));
                b.break_n = b.break_n.map(|n| n * (limit / y).min(1.));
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
                strip
            };
            tab_fraction(sheet.t_m, width, sheet.yield_pa)?
        };
        b.yield_n = b.yield_n.map(|n| n * scale);
        b.break_n = b.break_n.map(|n| n * scale);
        b.deform_limit_expansion = Some(stroke / d.len(src.a, src.b));
        b.break_at_expansion = true;
        if fold_tabs {
            fold::apply(b, sheet.t_m, length)?;
        }
        links += 1;
    }
    if links == 0 {
        return Err("front cover has no local clips".into());
    }
    if seams && ties == 0 {
        return Err("FE_COVER_SEAMS needs mounted panels tied to the front cover".into());
    }
    if std::env::var("FE_COVER_WING_TAB").as_deref() == Ok("1") {
        tabs::apply(car, d, sheet.t_m * strip * sheet.yield_pa)?;
    }
    if std::env::var("FE_COVER_RETAINER").as_deref() == Ok("1") {
        if !(seams && lamp_tab) {
            return Err("FE_COVER_RETAINER needs FE_COVER_SEAMS and FE_LAMP_TAB".into());
        }
        retainer::apply(d, car, sites)?;
    }
    Ok(())
}

// Sensitivity trial only. S&R Fastener 2019, 26-3, item 416226
// lists a 32 x 39 mm bumper clip. Use its footprint as an estimate
// of the engaged polymer strip, not a measured rupture force. One
// grip per sampled site regardless of how far apart the nodes are.
fn tab_dimensions(mode: &str, strip: f64) -> (f64, f64) {
    if mode == "grip" {
        (strip.min(0.032), strip.min(0.039))
    } else {
        (strip, strip)
    }
}

#[test]
fn grip_uses_local_dimensions_without_enlarging_a_narrow_tab() {
    assert_eq!(tab_dimensions("grip", 0.082), (0.032, 0.039));
    assert_eq!(tab_dimensions("grip", 0.015), (0.015, 0.015));
    assert_eq!(tab_dimensions("patch", 0.082), (0.082, 0.082));
}

pub(in super::super) fn patch_width(strip: f64, points: &[DVec3]) -> f64 {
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

#[test]
fn lamp_tab_uses_the_nearest_site_pair_and_rejects_remote_links() {
    let mut d = Draft::default();
    let [a, b, c, remote] =
        [-0.10, 0.05, 0.24, 0.39].map(|x| d.node(0, x.to_string(), DVec3::X * x, true));
    let pick = |pairs: &[(usize, usize)]| local_pair(&d, DVec3::ZERO, DVec3::ZERO, pairs);
    // A short span near a different station and a long span across this
    // station are both invalid, even if the site has no other candidate.
    assert_eq!(pick(&[(a, c), (c, remote)]), None);
    assert_eq!(pick(&[(b, c), (a, b)]), Some((a, b)));
    assert_eq!(pick(&[(a, b), (b, c)]), Some((a, b)));
}
