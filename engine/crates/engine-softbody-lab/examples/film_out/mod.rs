//! What a film of skinned cars is written as, for a renderer to draw (`vehicle_film`, `footage`).
use engine_softbody::explicit_contact::ExplicitBeamsWorld;
use engine_softbody::explicit_debris::{piece_labels, Pieces};
use engine_softbody_authoring::authoring::skin::{
    deform, deform_beams, unit_states, vertex_tears, BeamState, ShowcaseVisual,
};
use glam::Vec3;
use std::io::Write;
use std::path::Path;

/// Every car's drawn points now.
#[allow(dead_code)]
pub fn write_frame(
    dir: &Path,
    k: usize,
    w: &ExplicitBeamsWorld,
    vis: &[ShowcaseVisual],
) -> std::io::Result<()> {
    let mut buf: Vec<u8> = Vec::new();
    for (s, v) in w.vehicles.iter().zip(vis) {
        let now: Vec<Vec3> = s.nodes.iter().map(|n| n.pos).collect();
        let (p, _) = deform(v, &now);
        for q in p {
            let q = q + s.origin;
            for c in [q.x, q.y, q.z] {
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
    std::fs::write(dir.join(format!("frame_{k:04}.bin")), buf)
}

/// A vertex whose nodes are in different pieces of the car, and one that only its wheel moves.
const SPLIT: u8 = 255;
const ANY: u8 = 254;

/// Each drawn vertex's piece of the car, as the game's renderer has it (`showcase-car-render.mjs`, `vertexPiece`):
/// it draws no triangle whose corners are in different pieces, nor one with a corner that is [`SPLIT`].
fn vertex_pieces(v: &ShowcaseVisual, labels: &[u8]) -> Vec<u8> {
    let join = |p: u8, n: u32| {
        let q = labels[n as usize];
        if p == ANY || p == q {
            q
        } else {
            SPLIT
        }
    };
    let weighted = v.wt_start.len() == v.positions.len() + 1;
    (0..v.positions.len())
        .map(|i| {
            if v.rigid.get(i).is_some_and(|r| *r >= 2) {
                return ANY;
            }
            if weighted && v.wt_start[i + 1] > v.wt_start[i] {
                return (v.wt_start[i]..v.wt_start[i + 1])
                    .fold(ANY, |p, k| join(p, v.wt_node[k as usize]));
            }
            match v.bl_node.get(i).filter(|n| n[0] != u32::MAX) {
                Some(n) => labels[n[0] as usize],
                None => v.bind_nodes[i].into_iter().fold(ANY, join),
            }
        })
        .collect()
}

/// As [`write_frame`], parted and shattered where beams broke, with how it looks: normals and tears, broken units,
/// and each vertex's piece.
pub fn write_look(
    dir: &Path,
    k: usize,
    w: &ExplicitBeamsWorld,
    vis: &[ShowcaseVisual],
) -> std::io::Result<()> {
    let (mut at, mut look, mut broken, mut pieces) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (s, v) in w.vehicles.iter().zip(vis) {
        let now: Vec<Vec3> = s.nodes.iter().map(|n| n.pos).collect();
        let beams: Vec<BeamState> = s
            .beams
            .iter()
            .map(|b| BeamState {
                broken: b.broken,
                rest: b.rest,
            })
            .collect();
        let units = unit_states(v, &beams);
        let (p, n) = deform_beams(v, &now, Some(&units), Some(&beams));
        for q in &p {
            at.extend(
                (*q + s.origin)
                    .to_array()
                    .iter()
                    .flat_map(|c| c.to_le_bytes()),
            );
        }
        for (n, tear) in n.iter().zip(vertex_tears(v, &now, Some(&beams), &p)) {
            let all = n.extend(tear.clamp(0.0, 1.0)).to_array();
            look.extend(
                all.iter()
                    .flat_map(|c| ((c * 32767.0) as i16).to_le_bytes()),
            );
        }
        let dead: Vec<bool> = beams.iter().map(|b| b.broken).collect();
        pieces.extend(vertex_pieces(
            v,
            &piece_labels(s, &Pieces::held(s, &dead), &dead),
        ));
        broken.extend(units.iter().map(|u| u.broken as u8));
    }
    look.extend(broken);
    look.extend(pieces);
    std::fs::write(dir.join(format!("frame_{k:04}.bin")), at)?;
    std::fs::write(dir.join(format!("look_{k:04}.bin")), look)
}

/// Every vertex's material, and then the damage unit it is of among those of all cars.
pub fn write_looks(dir: &Path, vis: &[ShowcaseVisual]) -> std::io::Result<()> {
    let mut all: Vec<u8> = vis
        .iter()
        .flat_map(|v| v.material.iter().copied())
        .collect();
    let mut first = 0;
    for v in vis {
        for i in 0..v.positions.len() {
            let u = v.unit.get(i).copied().filter(|u| *u != u32::MAX);
            all.extend(u.map_or(u32::MAX, |u| u + first).to_le_bytes());
        }
        first += v.units.len() as u32;
    }
    std::fs::write(dir.join("look.bin"), all)
}

pub fn write_mesh(dir: &Path, vis: &[ShowcaseVisual]) -> std::io::Result<()> {
    let nv: usize = vis.iter().map(|v| v.positions.len()).sum();
    let nt: usize = vis.iter().map(|v| v.indices.len() / 3).sum();
    let mut f = std::fs::File::create(dir.join("mesh.bin"))?;
    f.write_all(&(nv as u32).to_le_bytes())?;
    f.write_all(&(nt as u32).to_le_bytes())?;
    for v in vis {
        for c in &v.colors {
            for x in c {
                f.write_all(&x.to_le_bytes())?;
            }
        }
    }
    let mut base = 0u32;
    for v in vis {
        for i in &v.indices {
            f.write_all(&(i + base).to_le_bytes())?;
        }
        base += v.positions.len() as u32;
    }
    Ok(())
}
