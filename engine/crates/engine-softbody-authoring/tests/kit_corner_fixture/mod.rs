//! Reuse one exported car for contact and flexbody probes, including its
//! generated physical parts, visual model and the exact packed skin.
pub fn files() -> Vec<(String, Vec<u8>)> {
    let dir = std::path::PathBuf::from(std::env::var_os("KIT_CORNER_RIG").unwrap());
    let list: Vec<String> =
        serde_json::from_slice(&std::fs::read(dir.join("files.json")).unwrap()).unwrap();
    list.into_iter()
        .map(|n| {
            let bytes = std::fs::read(dir.join(&n)).unwrap();
            (n, bytes)
        })
        .collect()
}
