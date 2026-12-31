//! FE_RAIL_FOOTPRINT=1 tests the initial clearance of push-only contacts
//! between the steel bumper and the lower rails. A nearest-neighbour stop
//! can span empty space beside the can and start pushing at the first bend.
//! This rest-axis approximation cannot track a moving contact patch. Keep the
//! experiment off by default while checking single-car contact work.
use super::super::{
    coarse::{BeamKind, BeamRole, CoarseBeam, CoarseCar, CoarseNode},
    hardware::PRECOMP_MIN,
    summary::FePart,
};
use std::collections::HashMap;

pub(super) fn apply(
    car: &mut CoarseCar,
    parts: &[FePart],
    notes: &mut Vec<String>,
) -> Result<(), String> {
    let nodes: HashMap<_, _> = car.nodes.iter().map(|n| (n.name.as_str(), n)).collect();
    for side in ["l", "r"] {
        let name = format!("front_rail_{side}_s4");
        let (lo, hi) = parts
            .iter()
            .find(|p| p.name == name)
            .and_then(|p| p.box_lo_m.zip(p.box_hi_m))
            .ok_or_else(|| format!("{name} needs a source cross-section for bumper clearance"))?;
        let width = hi[0] - lo[0];
        if !width.is_finite() || width <= 0. {
            return Err(format!("{name} has invalid lateral width {width}"));
        }
        let count = gap_stops(&mut car.beams, &nodes, side, width)?;
        notes.push(format!(
            "{name}: {count} diagonal steel bumper stops use the {width:.4} m tip footprint"
        ));
    }
    Ok(())
}

fn gap_stops(
    beams: &mut [CoarseBeam],
    nodes: &HashMap<&str, &CoarseNode>,
    side: &str,
    width: f64,
) -> Result<usize, String> {
    // Same lower rail web as contact_skin::nose_patches. Exclude the upper
    // radiator support and centre post even when they share a bumper site.
    let web = [10, 20, 22, 50].map(|i| format!("b{i}{side}"));
    let mut count = 0;
    for b in beams {
        if b.part != "bumper_beam_F" || b.kind != BeamKind::Support || b.role != BeamRole::Stop {
            continue;
        }
        let (tip, bar) = if web.contains(&b.a) {
            (&b.a, &b.b)
        } else if web.contains(&b.b) {
            (&b.b, &b.a)
        } else {
            continue;
        };
        let node = |name: &String| {
            nodes
                .get(name.as_str())
                .ok_or_else(|| format!("missing node {name}"))
        };
        let (tip, bar) = (node(tip)?, node(bar)?);
        if tip.part != "body" || bar.part != b.part || b.precompression.is_some() {
            return Err(format!(
                "unexpected front rail stop {} / {}",
                tip.name, bar.name
            ));
        }
        // With the footprint centred at the rail sample, the lateral offset
        // after closing to fraction r of the original chord is r * |dx|.
        // Engage at its edge. An axial stop inside the footprint is unchanged.
        let dx = (tip.pos[0] - bar.pos[0]).abs();
        if dx > width * 0.5 {
            b.precompression = Some((width * 0.5 / dx).max(PRECOMP_MIN));
            count += 1;
        }
    }
    if count == 0 {
        return Err(format!("no off-axis bumper stops found on rail {side}"));
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_off_axis_clearance_changes_on_the_selected_web() {
        let nodes = [
            ("b10l", 0.5),
            ("b10r", -0.5),
            ("b7c", 0.0),
            ("near", 0.47),
            ("far", 0.25),
        ]
        .map(|(name, x)| CoarseNode {
            name: name.into(),
            part: if name.starts_with('b') {
                "body"
            } else {
                "bumper_beam_F"
            }
            .into(),
            pos: [x, 0., 0.],
            mass: 1.,
            contact: true,
            zone: None,
        });
        let map = nodes.iter().map(|n| (n.name.as_str(), n)).collect();
        let stop = |a: &str, b: &str| -> CoarseBeam {
            serde_json::from_value(json!({
                "a":a, "b":b, "part":"bumper_beam_F", "kind":"support", "role":"stop", "yield_n":1000.
            })).unwrap()
        };
        let mut beams = [
            stop("b10l", "far"),
            stop("near", "b10l"),
            stop("far", "b7c"),
            stop("far", "b10r"),
            stop("far", "b10l"),
        ];
        beams[4].kind = BeamKind::Normal;
        beams[4].role = BeamRole::Mount;
        let mut expected = beams.clone();
        expected[0].precompression = Some(0.25);
        assert_eq!(gap_stops(&mut beams, &map, "l", 0.125).unwrap(), 1);
        assert_eq!(beams, expected);
        assert!(gap_stops(&mut beams, &map, "l", 0.125).is_err());
        assert!(gap_stops(&mut beams[1..3], &map, "r", 0.125).is_err());
        assert_eq!(gap_stops(&mut beams, &map, "r", 0.125).unwrap(), 1);
        expected[3].precompression = Some(PRECOMP_MIN);
        assert_eq!(beams, expected);
    }
}
