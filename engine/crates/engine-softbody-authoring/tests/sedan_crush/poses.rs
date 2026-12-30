//! Compact flexbody sidecar. Geometry in the JSONL audit is the offset contact
//! surface. Rendering instead uses world-space solver nodes in export order.
use super::ExplicitBeams;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

pub fn create(dir: &Path, cars: &[ExplicitBeams]) -> BufWriter<File> {
    let mut out = BufWriter::new(File::create_new(dir.join("poses.bin")).unwrap());
    let nodes = cars[0].nodes.len();
    let beams = cars[0].beams.len();
    assert!(cars
        .iter()
        .all(|c| c.nodes.len() == nodes && c.beams.len() == beams));
    for word in [cars.len(), nodes, beams] {
        out.write_all(&u32::try_from(word).unwrap().to_le_bytes())
            .unwrap();
    }
    out
}

pub fn capture(step: usize, new_pair: bool, delta: f64) -> bool {
    step % 4 == 0 || new_pair || delta > 0.0001
}

pub fn write(out: &mut impl Write, step: usize, cars: &[ExplicitBeams]) {
    out.write_all(&u32::try_from(step).unwrap().to_le_bytes())
        .unwrap();
    for car in cars {
        for n in &car.nodes {
            for v in (car.origin + n.pos)
                .to_array()
                .into_iter()
                .chain(n.vel.to_array())
            {
                assert!(v.is_finite());
                out.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        for b in &car.beams {
            assert!(b.rest.is_finite() && b.rest >= 0.);
            let rest = if b.broken { -b.rest } else { b.rest };
            out.write_all(&rest.to_le_bytes()).unwrap();
        }
    }
    out.flush().unwrap();
}
