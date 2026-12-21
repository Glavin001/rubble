//! The same exported stock design drives physics and the flexbody replay.
//! KIT_CORNER_RIG can reuse a current stock export across test binaries.
use engine_softbody::crash_reference::Template;
use engine_softbody_authoring::{authoring::fe_import::kit_car, crash_templates};

#[path = "../kit_corner_fixture/mod.rs"]
mod kit_corner_fixture;

fn exported() -> Vec<(String, Vec<u8>)> {
    if std::env::var_os("KIT_CORNER_RIG").is_some() {
        return kit_corner_fixture::files();
    }
    // Separate cargo test threads may build the rig concurrently.
    let path = std::env::temp_dir().join(format!(
        "stock-midsize-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir(&path).unwrap();
    let built = kit_car::build("kit_midsize", "{}", &path);
    std::fs::remove_dir_all(&path).unwrap();
    built.unwrap().files
}

mod identity;

pub fn files() -> Vec<(String, Vec<u8>)> {
    let files = exported();
    identity::verify(&files);
    files
}

#[allow(dead_code)] // The visual exporter uses files() directly.
pub fn template() -> Template {
    static STOCK: std::sync::OnceLock<Template> = std::sync::OnceLock::new();
    STOCK
        .get_or_init(|| crash_templates::template_from_files("kit_midsize", &files()).unwrap())
        .clone()
}
