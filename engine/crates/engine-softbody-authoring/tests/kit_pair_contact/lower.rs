//! KIT_RAIL_LOADS=1 adds the load paths crossing the two rail-tip boundaries.
//! Positive force pushes a tip forward in the registered cabin frame. This
//! is the elastic term at the current, post-yield rest length. Beam.force
//! can be pre-yield, so neither one is a measured contact impulse.
use super::*;
use engine_softbody::explicit_beams::ExplicitKind;
use engine_softbody_authoring::vehicle_compare::Fit;

pub(super) fn sample(
    car: &SoftVehicleDesc,
    s: &ExplicitBeams,
    fit: Fit,
    web: &[usize],
    origin: &mut Option<f64>,
) -> Value {
    let mut links = Vec::new();
    for (b, stored) in s.beams.iter().zip(elastic_terms(s)) {
        let a = b.a as usize;
        let z = b.b as usize;
        let (tip, other) = match (web.contains(&a), web.contains(&z)) {
            (true, false) => (a, z),
            (false, true) => (z, a),
            _ => continue,
        };
        if !matches!(
            b.kind,
            ExplicitKind::JbeamPlain | ExplicitKind::JbeamSupport
        ) {
            continue;
        }
        let v = s.nodes[tip].pos - s.nodes[other].pos;
        let length = v.length();
        let extension = length - b.rest;
        let active = !b.broken && (b.kind == ExplicitKind::JbeamPlain || extension < 0.);
        let force = if active { -b.k * extension } else { 0. };
        let axis = fit.r * v.as_dvec3().normalize_or_zero();
        assert!((stored + 0.5 * f64::from(force) * f64::from(extension)).abs() < 0.001);
        links.push(json!({
            "tip": car.nodes[tip].name, "other": car.nodes[other].name,
            "elastic_j": stored, "elastic_forward_n": f64::from(force) * axis.z,
            "compression_yield_n": b.tc, "rest_change_mm": 1000.*(b.rest - b.rest0),
            "broken": b.broken
        }));
    }
    assert!(!links.is_empty(), "expected midsize rail support links");
    let speed = s
        .nodes
        .iter()
        .map(|n| f64::from(n.mass) * f64::from(n.vel.z))
        .sum::<f64>()
        / s.nodes.iter().map(|n| f64::from(n.mass)).sum::<f64>();
    // The reference marker follows the roof. Use the eight cabin landmarks'
    // centroid for a camera-independent proxy, zeroed at the measured kick.
    let z = fit.c1.z + f64::from(s.origin.z);
    let travel = z - *origin.get_or_insert(z);
    json!({"links":links,"world_vz_mps":speed,"cabin_travel_mm":1000.*travel})
}
