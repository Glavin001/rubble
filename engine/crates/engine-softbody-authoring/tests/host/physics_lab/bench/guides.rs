//! The same contract applies to the silent suite and the offline recording.
//! Targets and measured results always come from the experiment itself.
use super::Report;
use serde_json::Value;

pub(super) fn checked(reports: &[Report]) -> Value {
    let guides: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tools/physics-lab/guides.json"
    )))
    .unwrap();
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
