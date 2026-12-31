//! Static validation of the renderer's panel-local fracture passes.
#[test]
fn fragment_skin_wgsl() {
    let src = include_str!("../fragment-skin-wgsl.mjs");
    let (_, wgsl) = src.split_once("/* wgsl */ `").unwrap();
    let (wgsl, _) = wgsl.split_once('`').unwrap();
    let module =
        naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|e| panic!("{}", e.emit_to_string(wgsl)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(wgsl)));
}
