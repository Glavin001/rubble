//! Match the V8 one-car recording layout. The paint sidecar keeps the
//! original solver nodes. JSON carries the offset contact skin and a
//! second (non-vehicle) mesh for the bay in the same world coordinates.
use super::*;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

pub(super) fn header(
    dir: &Path,
    meshes: &[Value],
    incident: f64,
    strength: f32,
) -> BufWriter<File> {
    let mut out = BufWriter::new(File::create_new(dir.join("chain.jsonl")).unwrap());
    let data = json!({
        "design":"kit_midsize", "speed":28.8, "hz":2000, "end":1200, "incident":incident,
        "edges":meshes[0]["beams"], "faces":meshes[0]["faces"],
        "bayFaces":meshes[1]["faces"], "bayBeams":meshes[1]["beams"], "strength":strength
    });
    writeln!(out, "{data}").unwrap();
    out
}

pub(super) fn brackets(b: &ExplicitBeams) -> [bool; 2] {
    let i = b.beams.len() - 2;
    [b.beams[i].broken, b.beams[i + 1].broken]
}

pub(super) fn sample(
    out: &mut impl Write,
    step: usize,
    w: &ExplicitBeamsWorld,
    base: &ExplicitBeams,
    capture: bool,
    delta: f64,
    crossings: usize,
    demand: [Option<[f64; 3]>; 2],
) {
    let car = &w.vehicles[0];
    let bay = &w.vehicles[1];
    let d = w.continuous.as_ref().unwrap();
    let mut plastic = vec![];
    let mut broken = vec![];
    for (k, (b, r)) in car.beams.iter().zip(&base.beams).enumerate() {
        if b.broken {
            broken.push(k);
        } else if b.rest != r.rest {
            plastic.push(k);
        }
    }
    let flags = brackets(bay);
    let mut row = json!({
        "step":step, "crossings":crossings, "unresolved":d.last.ccd.unresolved,
        "work":d.total.contact_work,"delta":delta,"cars":[{"set":plastic.len(),"broken":broken.len()}],
        "bracketLoads":demand, "bracketBroken":flags, "broken":flags.iter().filter(|&&v|v).count(),
    });
    if capture {
        let xyz: Vec<_> = contact_surface_positions(car)
            .iter()
            .map(|p| (*p + car.origin).to_array())
            .collect();
        let retired: Vec<_> = car
            .tri_dead
            .iter()
            .enumerate()
            .filter_map(|(k, &v)| v.then_some(k))
            .collect();
        row["cars"][0]["mesh"] = json!({"xyz":xyz,"retired":retired,"set":plastic,"broken":broken});
        row["bay"] = json!(bay
            .nodes
            .iter()
            .map(|n| (n.pos + bay.origin).to_array())
            .collect::<Vec<_>>());
    }
    writeln!(out, "{row}").unwrap();
}
