//! Write a replay candidate in a new folder without touching the source export.

pub(in super::super) fn publish(
    base: &std::path::Path,
    target: &std::path::Path,
    source: &[u8],
    skin: &crate::flexskin::Skin,
) {
    use std::fs;
    skin.packable().unwrap();
    let candidate = skin.encode();
    assert!(source != candidate);
    let list = fs::read(base.join("files.json")).unwrap();
    let files: Vec<String> = serde_json::from_slice(&list).unwrap();
    fs::create_dir(&target).unwrap();
    fs::create_dir(target.join("kit_midsize")).unwrap();
    for name in &files {
        assert_eq!(
            std::path::Path::new(name).parent().unwrap().to_str(),
            Some("kit_midsize")
        );
        if name == "kit_midsize/kit_midsize.rskin" {
            fs::write(target.join(name), &candidate).unwrap();
        } else {
            fs::copy(base.join(name), target.join(name)).unwrap();
        }
    }
    fs::write(target.join("files.json"), list).unwrap();
}
