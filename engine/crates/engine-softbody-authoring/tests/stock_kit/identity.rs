//! Shared by stock tests and the production comparison staged on both revisions.
pub fn verify(files: &[(String, Vec<u8>)]) {
    let configs: Vec<_> = files.iter().filter(|(p, _)| p.ends_with(".pc")).collect();
    assert_eq!(configs.len(), 1, "expected one stock configuration");
    assert_eq!(configs[0].0, "kit_midsize/kit_midsize.pc");
    let config: serde_json::Value = serde_json::from_slice(&configs[0].1).unwrap();
    for key in ["model", "mainPartName"] {
        assert_eq!(config[key], "kit_midsize", "wrong KIT_CORNER_RIG identity");
    }
    assert_eq!(config["parts"]["kit_midsize_body"], "kit_midsize_body");
    for part in ["kit_midsize_mirror_l", "kit_midsize_mirror_r"] {
        assert_eq!(config["parts"][part], part, "stale stock export lacks {part}");
    }
    for part in config["parts"].as_object().unwrap().values() {
        let path = format!("kit_midsize/{}.jbeam", part.as_str().unwrap());
        assert!(
            files
                .iter()
                .any(|(p, bytes)| p == &path && !bytes.is_empty()),
            "missing {path}"
        );
    }
}
