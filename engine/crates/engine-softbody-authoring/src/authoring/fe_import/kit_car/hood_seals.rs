//! A closure stop only pushes. If its body end is above the skin,
//! compression drives the hood into the bay. Verify the final fit too,
//! because the panel can move after the reduction selected its stops.
use super::super::{
    coarse::{BeamKind, CoarseCar},
    hardware::{SEALS_MIN, SEAL_INWARD_COS},
};
use glam::DVec3;

fn check(hood: DVec3, body: DVec3) -> Result<f64, String> {
    let delta = hood - body;
    let up = delta.normalize_or_zero().y;
    if !delta.is_finite() || up < SEAL_INWARD_COS {
        return Err(format!(
            "invalid support direction, upward component {up:.3}"
        ));
    }
    Ok(up)
}

pub(super) fn verify(car: &CoarseCar, notes: &mut Vec<String>) -> Result<(), String> {
    let mut count = 0;
    let mut minimum = 1.0_f64;
    for beam in car
        .beams
        .iter()
        .filter(|b| b.part == "hood" && b.kind == BeamKind::Support)
    {
        let node = |id: &str, part: &str| {
            car.nodes
                .iter()
                .find(|n| n.name == id && n.part == part && n.contact)
                .map(|n| DVec3::from_array(n.pos))
                .ok_or_else(|| format!("missing {part} contact point {id} for hood seal"))
        };
        let up = check(node(&beam.a, "hood")?, node(&beam.b, "body")?)
            .map_err(|e| format!("hood seal {}–{}: {e}", beam.a, beam.b))?;
        minimum = minimum.min(up);
        count += 1;
    }
    if count < SEALS_MIN {
        return Err(format!(
            "only {count} hood seals support the finished panel"
        ));
    }
    notes.push(format!(
        "{count} inward hood seals. Minimum upward component {minimum:.3}."
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hood_seals_reject_sideways_and_inverted_seats() {
        let lip = DVec3::new(0.733, 0.8426, 0.4276);
        for offset in [
            DVec3::ZERO,
            DVec3::Y,
            DVec3::new(0.038, 0.046, 0.221),
            DVec3::new(0.063, -0.002, 0.153),
            DVec3::NAN,
        ] {
            assert!(check(lip, lip + offset).is_err());
        }
        for x in [-0.157, 0.157] {
            assert!(check(lip, lip + DVec3::new(x, -0.194, 0.081)).unwrap() > 0.73);
        }
    }
}
