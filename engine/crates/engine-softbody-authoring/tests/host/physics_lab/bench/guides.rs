//! The same contract applies to the silent suite and the offline recording.
//! Targets and measured results always come from the experiment itself.
use super::{Protocol, Report};
use serde_json::Value;

pub(super) fn checked(reports: &[Report]) -> Value {
    let mut guides: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tools/physics-lab/guides.json"
    )))
    .unwrap();
    for r in reports {
        if let Some(label) = r.scene.name.strip_prefix("Uniform sheet · ") {
            let hard = label.starts_with("hard");
            let left = label.ends_with("left");
            let side = if left { "left" } else { "right" };
            let speed = if hard { 15. } else { 0.6 };
            guides[r.scene.name] = serde_json::json!({
                "mode":"Free impact",
                "question":"Does moving the hit move the first tear?",
                "setup":format!("A 1 kg punch travels at {speed} m/s, 135 mm {side} of centre. Each trial starts from the same intact 600 mm sheet."),
                "expect":if hard {"Exercise local failure after yielding. Keep at least 99% of the original material and collision area."} else {"Stop the light strike without breaking links or losing surface area."},
                "why":"A tear should open as material separates. Losing entire grid triangles can create a false hole. This tests one synthetic sheet, not a steel grade.",
                "driver":{"node":49,"label":"Punch tip"},
                "target":{"node":24,"label":"Sheet centre"},
                "check":"Retained sheet area", "vector":[0,0,-1], "camera":[-0.64,0.28],
                "compare":format!("Uniform sheet · {} {side}",if hard {"light"} else {"hard"})
            });
        }
        if let "Wall punch · left rim" | "Wall punch · right rim" | "Wall punch · punch alone" =
            r.scene.name
        {
            let mut g = guides["Wall punch · opening"].clone();
            let control = r.scene.name == "Wall punch · punch alone";
            g["question"] =
                "How much energy does contact remove after the designed plug releases?".into();
            g["why"] = "A narrow band sets the square release path. This checks later contact only. Compare the punch alone to isolate the added work after 40 ms.".into();
            if control {
                g["setup"] = "Launch just the 1 kg punch at 5 m/s. Keep the panel and the observation window unchanged.".into();
                g["expect"] = "The punch should clear the panel. Any later contact work here happens without a second probe.".into();
                g["compare"] = "Wall punch · left rim".into();
            } else {
                g["setup"] = "Launch a 1 kg punch and a 0.5 kg probe at 5 m/s. The probe starts further back and hits the rim about 45 ms after launch.".into();
                g["expect"] = "The rim should stop the second probe. Losing more than 0.3125 J to contact exceeds 5% of its incoming energy.".into();
                g["driver"] = serde_json::json!({"node":17,"label":"Second probe"});
                g["check"] = "Later contact work".into();
                g["compare"] = "Wall punch · punch alone".into();
            }
            g["camera"] = serde_json::json!([-0.67, 0.36]);
            guides[r.scene.name] = g;
        }
        if let Protocol::Springback {
            source,
            expected,
            carriage_kg,
            ..
        } = r.scene.protocol
        {
            let mut g = guides[source].clone();
            g["question"] = "How much deformation remains after release?".into();
            g["mode"] = "Partial return, then free motion".into();
            g["setup"]=format!("Drive to peak and hold for 50 ms. Return half the elastic travel over 100 ms. Disconnect the drive and let the specimen settle. Each released point carries a {carriage_kg:.3} kg damped test carriage.").into();
            g["expect"]=format!("The material law predicts {expected:.4} {} remaining. The solver must reach this on its own and stay within 2% of the elastic stroke for the last 50 ms.",r.scene.unit).into();
            g["check"] = "Residual deformation".into();
            g["why"]="The carriages allow stable release at 2,000 Hz. Their inertia and drag affect recovery time. This checks the final shape.".into();
            g["compare"] = source.into();
            guides[r.scene.name] = g;
        }
    }
    let names = reports
        .iter()
        .map(|r| r.scene.name)
        .collect::<std::collections::HashSet<_>>();
    assert_eq!(names.len(), reports.len(), "Duplicate scene name");
    for r in reports {
        let name = r.scene.name;
        let g = &guides[name];
        for k in ["mode", "question", "setup", "expect", "why", "check"] {
            assert!(
                g[k].as_str().is_some_and(|s| !s.trim().is_empty()),
                "{name} needs guide field {k}"
            );
        }
        assert_eq!(
            r.checks.iter().filter(|q| g["check"] == q.label).count(),
            1,
            "{name} needs a unique measured check"
        );
        for k in ["driver", "target"] {
            assert!(
                g[k]["label"].as_str().is_some_and(|s| !s.trim().is_empty()),
                "{name} needs a {k} label"
            );
            assert!(
                g[k]["node"]
                    .as_u64()
                    .is_some_and(|i| i < r.node_count as u64),
                "{name} has an invalid {k} anchor"
            );
        }
        assert_ne!(
            g["driver"]["node"], g["target"]["node"],
            "{name} needs distinct anchors"
        );
        for (k, n) in [("vector", 3), ("camera", 2)] {
            assert!(
                g[k].as_array()
                    .is_some_and(|a| a.len() == n && a.iter().all(Value::is_number)),
                "{name} has invalid {k}"
            );
        }
        assert!(
            g["vector"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v.as_f64() != Some(0.0)),
            "{name} has no direction"
        );
        if let Some(section) = g.get("section") {
            let row = section.as_array().expect("Expected centre row");
            assert!(
                row.len() >= 2
                    && row
                        .iter()
                        .all(|i| i.as_u64().is_some_and(|i| i < r.node_count as u64)),
                "{name} needs a valid section"
            );
        }
        if let Some(c) = g.get("compare") {
            assert!(
                c.as_str().is_some_and(|s| s != name && names.contains(s)),
                "{name} needs a valid comparison"
            );
        }
        if let Some(m) = g.get("gain") {
            assert!(
                matches!(m.as_u64(), Some(1 | 5 | 25)),
                "{name} needs a supported display gain"
            );
        }
    }
    assert_eq!(
        guides.as_object().unwrap().len(),
        names.len(),
        "Remove unused guides"
    );
    guides
}
