//! Export the Vehicle Kit midsize sedan's actual weighted paint for offline CPU
//! recordings. Match the JBeam + raycast branch in world-wasm/showcase.
use engine_softbody::{explicit_beams::ExplicitBeams, jbeam};
use engine_softbody_authoring::{authoring::skin, crash_templates, flexmesh, flexskin, glb};
use glam::Vec3;
use serde_json::json;
use std::io::Write;

#[path = "sedan_flex/roof.rs"]
mod roof;
mod stock_kit;

#[test]
#[ignore = "dense visual for inspected CPU recordings"]
fn export_kit_skin() {
    let dir = std::path::PathBuf::from(std::env::var_os("RUBBLE_LAB_OUT").unwrap());
    std::fs::create_dir_all(&dir).unwrap();
    let files = stock_kit::files();
    let file = |ext: &str| {
        let path = format!("kit_midsize/kit_midsize{ext}");
        files.iter().find(|(p, _)| p == &path).unwrap().1.as_slice()
    };
    let t = crash_templates::template_from_files("kit_midsize", &files).unwrap();
    let (body, _) =
        ExplicitBeams::from_desc_jbeam_raycast(&t.desc, Vec3::ZERO, Vec3::ZERO, t.settings)
            .unwrap();
    let refs: Vec<_> = files
        .iter()
        .filter(|(p, _)| p.ends_with(".jbeam"))
        .map(|(p, b)| (p.as_str(), std::str::from_utf8(b).unwrap()))
        .collect();
    let rows = |name| {
        jbeam::assembled_rows(&refs, Some(std::str::from_utf8(file(".pc")).unwrap()), name).unwrap()
    };
    let gl = glb::read(file(".glb")).unwrap();
    let meshes: Vec<_> = gl
        .meshes
        .iter()
        .map(|m| flexskin::glb_mesh(&gl, m))
        .collect();
    let wt = flexskin::SkinBytes::parse(file(".rskin")).unwrap();
    let mats = files
        .iter()
        .filter(|(p, _)| p.ends_with(".materials.json"))
        .flat_map(|(_, b)| flexmesh::read_materials(std::str::from_utf8(b).unwrap()))
        .collect();
    let (v, report) = flexmesh::jbeam_visual_skin(
        &rows("flexbodies"),
        &rows("props"),
        &t.desc,
        &body,
        &meshes,
        &mats,
        [0.016, 0.195, 0.46],
        Some(flexskin::SkinRef::Bytes(&wt)),
    )
    .unwrap();
    println!(
        "{} vertices, {} triangles, {} wheels, {} unbound, {} nodes, {} beams, missing {:?}",
        report.vertices,
        report.triangles,
        report.wheels_skinned,
        report.unbound,
        v.node_count,
        v.beam_rest0.len(),
        report.missing
    );
    assert_eq!(v.node_count as usize, body.nodes.len());
    assert!(report.missing.is_empty());
    assert_eq!(report.wheels_skinned, 4);
    assert_eq!(report.unbound, 0);
    assert_eq!(v.beam_rest0.len(), body.beams.len());
    assert!(!v.wt_node.is_empty() && v.bl_node.is_empty());
    let mut info = json!({"design":"kit_midsize","nodeCount":v.node_count,"vertexCount":v.positions.len(),"edgeLength":skin::median_edge(&v),
        "unitNames":v.units.iter().map(|u|&u.name).collect::<Vec<_>>(),"fields":[]});
    // Keep the exact assembled ordering, including zero-length constraints.
    info["edges"] = json!(body.beams.iter().map(|b| [b.a, b.b]).collect::<Vec<_>>());
    info["faces"] = json!(body.triangles.iter().map(|f| f.nodes).collect::<Vec<_>>());
    assert!(
        body.contact_offset.iter().all(|&x| x == 0.),
        "record offset transforms for this design before packaging"
    );
    let mut out = std::io::BufWriter::new(std::fs::File::create(dir.join("sedan.bin")).unwrap());
    macro_rules! table {
        ($key:literal,$type:literal,$values:expr) => {{
            let values = $values;
            info["fields"]
                .as_array_mut()
                .unwrap()
                .push(json!([$key, $type, values.len()]));
            for &word in values.iter() {
                out.write_all(&word.to_le_bytes()).unwrap();
            }
        }};
    }
    table!("positions", "f", v.positions.as_flattened());
    table!("normals", "f", v.normals.as_flattened());
    table!("colors", "f", v.colors.as_flattened());
    table!("uvs", "f", v.uvs.as_flattened());
    table!("indices", "u", v.indices.as_slice());
    table!("bindNodes", "u", v.bind_nodes.as_flattened());
    table!("bindCoords", "f", v.bind_coords.as_flattened());
    table!("bindNormal", "f", v.bind_normal.as_flattened());
    table!("bindRest", "f", v.bind_rest.as_flattened());
    table!("ao", "f", v.ao.as_slice());
    table!("alt", "u", v.alt.as_slice());
    table!("altNodes", "u", v.alt_nodes.as_flattened());
    table!("altCoords", "f", v.alt_coords.as_flattened());
    table!("altNormal", "f", v.alt_normal.as_flattened());
    table!("altRest", "f", v.alt_rest.as_flattened());
    table!("altTri", "u", v.alt_tri.as_slice());
    table!("skinDeath", "u", v.skin_death.as_flattened());
    let mut starts = vec![0u32];
    let mut links = Vec::new();
    for u in &v.units {
        links.extend_from_slice(&u.beams);
        starts.push(links.len() as u32);
    }
    table!("unitStart", "u", starts);
    table!("unitBeams", "u", links);
    table!(
        "unitStrain",
        "f",
        v.units
            .iter()
            .map(|u| u.strain.min(f32::MAX))
            .collect::<Vec<_>>()
    );
    table!(
        "unitShards",
        "u",
        v.units.iter().map(|u| u.shards).collect::<Vec<_>>()
    );
    table!("unit", "u", v.unit.as_slice());
    table!("beamRest0", "f", v.beam_rest0.as_slice());
    table!("nodeBeamStart", "u", v.node_beam_start.as_slice());
    table!("nodeBeamList", "u", v.node_beam_list.as_slice());
    table!("nodeRest", "f", v.node_rest.as_flattened());
    table!("normalTris", "u", v.normal_tris.as_flattened());
    table!("nodeTriStart", "u", v.node_tri_start.as_slice());
    table!("nodeTriList", "u", v.node_tri_list.as_slice());
    table!("nodeRestNormal", "f", v.node_rest_normal.as_flattened());
    table!("wtStart", "u", v.wt_start.as_slice());
    table!("wtOff", "f", v.wt_off.as_flattened());
    table!("wtNrm", "f", v.wt_nrm.as_flattened());
    let mut nodes = Vec::new();
    let mut coeffs = Vec::new();
    for (&node, &weight) in v.wt_node.iter().zip(&v.wt_w) {
        let (n, q) = flexskin::steps(node, weight).expect("lossless weighted entries");
        nodes.push(n);
        coeffs.extend(q);
    }
    info["wtGrid"] = json!([flexskin::Q_A, flexskin::Q_D]);
    table!("wtNode16", "s", nodes);
    table!("wtQ", "i", coeffs);
    table!("material", "b", v.material.as_slice());
    table!("smooth", "b", v.smooth.as_slice());
    table!("rigid", "b", v.rigid.as_slice());
    table!(
        "unitKind",
        "b",
        v.units.iter().map(|u| u.kind).collect::<Vec<_>>()
    );
    table!("shard", "b", v.shard.as_slice());
    table!("nodeMaterial", "b", v.node_material.as_slice());
    out.flush().unwrap();
    std::fs::write(dir.join("sedan.json"), info.to_string()).unwrap();
}
