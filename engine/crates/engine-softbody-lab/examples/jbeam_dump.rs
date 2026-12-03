//! A JBeam vehicle configuration as loaded (nodes, beams, collision triangles, node groups),
//! as JSON on stdout: what `tools/fe-import/node_beam_breakdown.py` draws.
//!
//! ```bash
//! cargo run --release -p engine-softbody-lab --example jbeam_dump -- <vehicles-dir> <name> <config.pc> > car.json
//! ```
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [dir, name, pc] = &a[..] else {
        panic!("usage: <vehicles-dir> <name> <config.pc>");
    };
    let dir = std::path::Path::new(dir);
    let texts = engine_softbody::jbeam::read_vehicle_dir(dir, name).unwrap();
    let files: Vec<(&str, &str)> = texts.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    let pc = std::fs::read_to_string(dir.join(name).join(pc)).unwrap();
    let car = engine_softbody::jbeam::load_jbeam(&files, Some(&pc)).unwrap();
    println!("{}", serde_json::to_string(&car).unwrap());
}
