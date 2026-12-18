//! V3. Replay the midsize's physical front cover under compliant pulls.
//! A fixture stroke specifies tool travel, never a prescribed vehicle pose.
use engine_softbody_authoring::crash_templates;
#[path = "bumper_mounts/pulls.rs"]
mod pulls;
#[test]
#[ignore = "full midsize export with trial cover. Use the V3 acceptance runner"]
fn bumper_mounts() {
    let t = crash_templates::template("kit_midsize").unwrap();
    let runs = pulls::run(&t, |_, _, _| {});
    let folder = std::env::var_os("RUBBLE_LAB_OUT")
        .map(std::path::PathBuf::from)
        .expect("set RUBBLE_LAB_OUT for bumper_mounts.py");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(
        folder.join("bumper_mounts.json"),
        serde_json::to_vec(&runs).unwrap(),
    )
    .unwrap();
}
