//! Bundle the exact Vehicle Lab modules inside the standalone replay.
//! The recorder has no JS build dependency and does not require a web server.
pub(super) fn embed(template: &str) -> String {
    macro_rules! modules {
        ($($file:literal),+) => {
            [$(($file,include_str!(concat!(env!("CARGO_MANIFEST_DIR"),"/../engine-webgpu/",$file)))),+]
        };
    }
    let sources = modules!(
        "vehicle-lab-film.mjs",
        "crash-facility.mjs",
        "fx-particles.mjs",
        "rim-tear.mjs",
        "panel-detail.mjs",
        "fragment-skin-wgsl.mjs",
        "fragment-skin.mjs",
        "showcase-car-render.mjs"
    );
    let js = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tools/physics-lab/specimen-render.js"
    ));
    let input = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tools/physics-lab/actuation.js"
    ));
    let template = template.replace(
        r#"<script src="actuation.js"></script>"#,
        &format!("<script>{input}</script>"),
    );
    let modules = serde_json::to_string(&sources)
        .unwrap()
        .replace('<', "\\u003c");
    template.replace("<!--LAB_MODULES-->", &modules).replace(
        r#"<script src="specimen-render.js"></script>"#,
        &format!("<script>{js}</script>"),
    )
}
