//! KIT_PAIR_CARGO=1 on compact_hood adds fixed cargo before solver construction.
//! CPU sensitivity only. NHTSA 7371 vehicle-detail-info records 1 and 2 list
//! 1345 kg each but different longitudinal CGs and occupant layouts (see
//! offset_profile.py). Neither the occupant restraints nor test inertias are
//! reconstructed here. Adding mass inside this rig cannot match B's CG.
//!
//! Apply the same vertical load distribution to both cars. The compact audit
//! rear_floor_{l,r} centroids are 3.0623 and 3.0625 m behind the axle.
//! Distribute the payload over the four supporting body nodes bracketing
//! that station by simple beam reactions, with no new springs or mass scale.
use super::*;

const TEST_KG: f64 = 1345.;
const CARGO_AFT: f64 = 3.0624;
const SUPPORTS: [(&str, [f32; 3]); 4] = [
    ("b43l", [0.5126, 0.4344, -2.7782]),
    ("b43r", [-0.5126, 0.4344, -2.7782]),
    ("b44l", [0.4944, 0.4147, -3.1915]),
    ("b44r", [-0.4944, 0.4147, -3.1915]),
];

fn with_cargo(car: &SoftVehicleDesc, kg: f64) -> SoftVehicleDesc {
    assert!(kg.is_finite() && kg > 0.);
    let mut result = car.clone();
    let front = -f64::from(SUPPORTS[0].1[2]);
    let rear = -f64::from(SUPPORTS[2].1[2]);
    let w = (CARGO_AFT - front) / (rear - front);
    for ((name, position), fraction) in SUPPORTS.into_iter().zip([1. - w, 1. - w, w, w]) {
        let mut matches = result.nodes.iter_mut().filter(|n| n.name == name);
        let n = matches.next().expect("missing cargo support");
        assert!(matches.next().is_none() && !n.fixed && n.mass > 0.);
        assert!(
            Vec3::from_array(n.position).distance(Vec3::from_array(position)) < 0.0002,
            "shifted compact cargo support {name}"
        );
        n.mass += (kg * fraction * 0.5) as f32;
    }
    result
}

pub(super) fn control(
    car: &SoftVehicleDesc,
    cars: &[Value],
    trial: bool,
) -> Option<SoftVehicleDesc> {
    if env::var("KIT_PAIR_CARGO").as_deref() != Ok("1") {
        return None;
    }
    assert!(!trial, "run cargo separately from KIT_PAIR_TRIAL");
    assert_eq!(cars.len(), 2);
    // Use the verified emitted node masses including raycast wheel loading.
    let mass = |c: &Value| {
        let words = c["n"].as_array().unwrap();
        assert_eq!(words.len(), 12 * car.nodes.len() + 4);
        words
            .chunks_exact(12)
            .map(|p| p[3].as_f64().unwrap())
            .sum::<f64>()
    };
    let base = mass(&cars[0]);
    assert_eq!(base, mass(&cars[1]));
    let kg = TEST_KG - base;
    println!(
        "{}",
        json!({"compact_cargo_kg_each":kg,"base_kg_each":base,"cargo_aft_m":CARGO_AFT,
        "target_kg_each":TEST_KG,"matches_cg_or_inertia":false})
    );
    Some(with_cargo(car, kg))
}

pub(super) fn verify(world: &ExplicitBeamsWorld) {
    assert_eq!(world.vehicles.len(), 2);
    for car in &world.vehicles {
        let kg = car.nodes.iter().map(|n| f64::from(n.mass)).sum::<f64>();
        assert!((kg - TEST_KG).abs() < 0.001, "wrong launched mass {kg} kg");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_softbody::desc::SoftNode;

    fn specimen() -> SoftVehicleDesc {
        let mut nodes: Vec<_> = SUPPORTS
            .into_iter()
            .map(|(name, position)| SoftNode {
                name: name.into(),
                position,
                mass: 8.,
                ..Default::default()
            })
            .collect();
        nodes.push(SoftNode::default());
        SoftVehicleDesc {
            nodes,
            ..Default::default()
        }
    }

    #[test]
    fn preserves_other_nodes_and_balances_the_payload() {
        let base = specimen();
        let loaded = with_cargo(&base, 86.5114);
        let mut mass = 0.;
        let mut moment = Vec3::ZERO;
        for (i, (a, b)) in base.nodes.iter().zip(&loaded.nodes).enumerate() {
            let added = b.mass - a.mass;
            assert_eq!(added > 0., i < 4);
            if i == 4 {
                assert_eq!(a, b);
            }
            moment += Vec3::from_array(b.position) * added;
            mass += added;
        }
        assert!((mass - 86.5114).abs() < 0.0001);
        assert!(moment.x.abs() < 0.0001);
        assert!((moment.z / mass + CARGO_AFT as f32).abs() < 0.00001);
    }

    #[test]
    #[should_panic(expected = "shifted compact cargo support")]
    fn rejects_reassigned_body_ids() {
        let mut car = specimen();
        car.nodes[0].position[1] += 0.1;
        with_cargo(&car, 86.);
    }
}
