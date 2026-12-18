//! End-of-run contact diagnostic. The signed minimum separation of two
//! oriented boxes measures their deepest overlap. Volume divided by the
//! original common area distinguishes a tipped corner from a sunken face.
use serde_json::Value;
use stress_ref::{
    builders::oracle_concrete,
    math::{Mat3, Vec3},
    polytope::Polytope,
};

fn shape(b: &Value, owner: u8) -> Polytope {
    let xyz = |key: &str| Vec3::from_array(serde_json::from_value(b[key].clone()).unwrap());
    let rotation = Mat3 {
        m: serde_json::from_value(b["rotation"].clone()).unwrap(),
    };
    Polytope::cuboid(xyz("center"), rotation, xyz("half"), owner)
}

pub fn report(shot: &Value) {
    let last = shot["frames"].as_array().unwrap().last().unwrap();
    assert_eq!(last["step"], 3000);
    let h = shot["height"].as_f64().unwrap();
    let m = oracle_concrete(None);
    let stroke = 2. * m.fracture_energy.compression / m.compressive_strength;
    let boxes = last["boxes"].as_array().unwrap();
    let mut worst = (0., 0, 0);
    for split in last["breaks"].as_array().unwrap() {
        let [a, b]: [usize; 2] = serde_json::from_value(split.clone()).unwrap();
        // Only within the regular wall, excluding buried feet and fixtures.
        if !(6..42).contains(&a) || !(6..42).contains(&b) {
            continue;
        }
        assert_eq!(boxes[a]["id"], serde_json::json!([0, a]));
        assert_eq!(boxes[b]["id"], serde_json::json!([0, b]));
        let area = match a.abs_diff(b) {
            1 => h * 0.2,
            6 => 0.4 * 0.2,
            _ => panic!("invalid wall joint"),
        };
        let intersection = shape(&boxes[a], 1).intersect(&shape(&boxes[b], 2));
        if let Some(props) = intersection.mass_properties() {
            if props.volume / area > worst.0 {
                worst = (props.volume / area, a, b);
            }
        }
    }
    // Mechanical energy includes gravity for the fixtures, too. "elastic"
    // in the snapshot is only joint energy. This trace has no impactors.
    let potential: f64 = boxes
        .iter()
        .map(|b| {
            let mass = if b["id"][0] == 1 {
                1000.
            } else {
                m.density * 0.4 * 0.2 * h
            };
            9.81 * mass * b["center"][2].as_f64().unwrap()
        })
        .sum();
    let energy = |key: &str| last["energy"][key].as_f64().unwrap();
    let contact = energy("mechanical") - energy("kinetic") - energy("elastic") - potential;
    println!(
        "lane {} · kinetic {:.6} J · contact stored {:.6} J · contact dissipated {:.3} J",
        shot["lane"],
        energy("kinetic"),
        contact,
        energy("contact_dissipation")
    );
    if worst.0 > 0. {
        // A geometric flag only. This includes elastic closure, and a
        // broken pair can separate and touch again between saved samples.
        println!(
            "lane {} · final maximum V/A {:.5} mm at {} and {} · nominal stroke {:.5} mm",
            shot["lane"],
            1000. * worst.0,
            worst.1,
            worst.2,
            1000. * stroke
        );
    }
}
