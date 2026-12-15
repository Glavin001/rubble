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
    let mut links = 0;
    for (b, src) in car.beams.iter_mut().zip(&d.beams) {
        if b.part != COVER || b.kind != BeamKind::Normal || b.role != BeamRole::Mount {
            continue;
        }
        if b.break_group.is_none() || b.break_n.is_none() || b.yield_n.is_none() || b.k.is_none() {
            return Err("FE_COVER_RELEASE requires shared local front clip ratings".into());
        }
        b.deform_limit_expansion = Some(stroke / d.len(src.a, src.b));
        b.break_at_expansion = true;
        links += 1;
    }
    if links == 0 {
        return Err("front cover has no local clips".into());
    }
    Ok(())
}
