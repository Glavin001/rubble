use super::*;

/// A unit cube of eight nodes in group `box` (JBeam frame), and a
/// Collada quad (a polylist, under a translated scene node) as its
/// flexbody: every vertex binds, and the rest pose reproduces the mesh.
#[test]
fn a_flexbody_binds_to_its_group_and_reproduces_its_rest_mesh() {
    let jbeam = r#"{ "toy": { "slotType": "main", "information": {"name": "toy"},
      "flexbodies": [ ["mesh", "[group]:", "nonFlexMaterials"], ["panel", ["box"]] ],
      "nodes": [ ["id", "posX", "posY", "posZ"], {"group": "box"},
        ["a", 0, 0, 0], ["b", 1, 0, 0], ["c", 0, 1, 0], ["d", 1, 1, 0],
        ["e", 0, 0, 1], ["f", 1, 0, 1], ["g", 0, 1, 1], ["h", 1, 1, 1] ],
      "beams": [ ["id1:", "id2:"],
        ["a","b"],["a","c"],["b","d"],["c","d"],["e","f"],["e","g"],["f","h"],["g","h"],
        ["a","e"],["b","f"],["c","g"],["d","h"],["a","d"],["e","h"],["a","f"],["c","h"],["a","g"],["b","h"] ] } }"#;
    let dae = r##"<?xml version="1.0"?><COLLADA><asset><up_axis>Z_UP</up_axis></asset>
      <library_geometries><geometry id="g" name="panel"><mesh>
        <source id="p"><float_array count="12">0 0 0 0.8 0 0 0.8 0.8 0 0 0.8 0</float_array>
          <technique_common><accessor source="#pa" count="4" stride="3"/></technique_common></source>
        <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
        <polylist material="m" count="1"><input semantic="VERTEX" source="#v" offset="0"/>
          <vcount>4</vcount><p>0 1 2 3</p></polylist>
      </mesh></geometry></library_geometries>
      <library_visual_scenes><visual_scene id="s"><node name="panel"><translate>0.1 0.1 0.5</translate>
        <instance_geometry url="#g"/></node></visual_scene></library_visual_scenes></COLLADA>"##;
    let meshes = read_collada(dae).unwrap();
    assert_eq!(meshes.len(), 1);
    assert_eq!(meshes[0].tris.len(), 2, "a quad fans into two triangles");
    assert!((meshes[0].pos[2] - Vec3::new(0.9, 0.9, 0.5)).length() < 1e-6, "the node's translation");
    let files = [("toy.jbeam", jbeam)];
    let desc = engine_softbody::jbeam::load_jbeam(&files, None).unwrap();
    let flex = engine_softbody::jbeam::assembled_rows(&files, None, "flexbodies").unwrap();
    let sim = engine_softbody::explicit_beams::ExplicitBeams::new(&desc, Vec3::ZERO, Vec3::ZERO, Default::default());
    let (v, rep) = jbeam_visual(&flex, &[], &desc, &sim, &meshes, &HashMap::new(), [0.5; 3]).unwrap();
    assert_eq!((rep.flexbodies, rep.unbound, rep.triangles), (1, 0, 2), "{rep:?}");
    let nodes: Vec<Vec3> = sim.nodes.iter().map(|n| n.pos).collect();
    let (p, _) = crate::authoring::skin::deform(&v, &nodes);
    for (a, b) in p.iter().zip(&v.positions) {
        assert!(a.distance(Vec3::from_array(*b)) < 1e-5);
    }
    // Rubble's frame: JBeam z up is Rubble's y.
    assert!((v.positions[0][1] - 0.5).abs() < 1e-6);
}

/// A vehicle with no flexbody or prop (a car converted from a finite-element model
/// before its painted mesh exists) draws its collision triangles: one vertex a corner,
/// each at its node, and the rest pose reproduces them.
#[test]
fn a_vehicle_with_no_mesh_draws_its_collision_triangles() {
    let jbeam = r#"{ "toy": { "slotType": "main", "information": {"name": "toy"},
      "nodes": [ ["id", "posX", "posY", "posZ"],
        ["a", 0, 0, 0], ["b", 1, 0, 0], ["c", 0, 1, 0], ["d", 0, 0, 1] ],
      "beams": [ ["id1:", "id2:"], ["a","b"],["a","c"],["a","d"],["b","c"],["b","d"],["c","d"] ],
      "triangles": [ ["id1:", "id2:", "id3:"], ["a","b","c"], ["a","b","d"] ] } }"#;
    let files = [("toy.jbeam", jbeam)];
    let desc = engine_softbody::jbeam::load_jbeam(&files, None).unwrap();
    let sim = engine_softbody::explicit_beams::ExplicitBeams::new(&desc, Vec3::ZERO, Vec3::ZERO, Default::default());
    assert_eq!(sim.triangles.len(), 2);
    let (v, rep) = jbeam_visual(&[], &[], &desc, &sim, &[], &HashMap::new(), [0.5; 3]).unwrap();
    assert_eq!((rep.vertices, rep.triangles), (6, 2), "{rep:?}");
    assert_eq!(v.pieces, vec![("collision skin".to_string(), 0, 6)]);
    let nodes: Vec<Vec3> = sim.nodes.iter().map(|n| n.pos).collect();
    for (k, t) in sim.triangles.iter().flat_map(|t| t.nodes).enumerate() {
        assert!(Vec3::from_array(v.positions[k]).distance(nodes[t as usize]) < 1e-6, "vertex {k} on its node");
    }
    let (p, _) = crate::authoring::skin::deform(&v, &nodes);
    for (a, b) in p.iter().zip(&v.positions) {
        assert!(a.distance(Vec3::from_array(*b)) < 1e-5);
    }
}

#[test]
fn lamps_fail_independently_and_only_lenses_supply_shards() {
    let jbeam = r#"{ "toy": { "slotType":"main", "information":{"name":"toy"},
        "flexbodies":[["mesh","[group]:","nonFlexMaterials"],
          ["lamp_l",["box"],[],{"deformGroup":"left"}],
          ["lamp_r",["box"],[],{"deformGroup":"right"}]],
        "nodes":[["id","posX","posY","posZ"],{"group":"box"},
          ["a",0,0,0],["b",1,0,0],["c",0,1,0],["d",0,0,1]],
        "beams":[["id1:","id2:"],
          ["a","b",{"deformGroup":"left","deformationTriggerRatio":0.03}],
          ["c","d",{"deformGroup":"right","deformationTriggerRatio":0.03}],
          ["a","c"],["b","c"],["a","d"],["b","d"]],
        "triangles":[["id1:","id2:","id3:"],["a","b","c"]] } }"#;
    let files = [("toy.jbeam", jbeam)];
    let desc = engine_softbody::jbeam::load_jbeam(&files, None).unwrap();
    let flex = engine_softbody::jbeam::assembled_rows(&files, None, "flexbodies").unwrap();
    let sim = engine_softbody::explicit_beams::ExplicitBeams::new(&desc, Vec3::ZERO, Vec3::ZERO, Default::default());
    let meshes = ["lamp_l", "lamp_r"].map(|name| DaeMesh {
        name: name.into(),
        pos: vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z, Vec3::X, Vec3::Y],
        nrm: vec![Vec3::Z; 6],
        tris: vec![[0, 1, 2], [3, 4, 5]],
        tri_mat: vec![0, 1],
        materials: vec!["lamp_lens".into(), "chrome".into()],
        ..Default::default()
    });
    let (v, _) = jbeam_visual(&flex, &[], &desc, &sim, &meshes, &HashMap::new(), [0.5; 3]).unwrap();
    use crate::authoring::skin::{self, BeamState};
    assert_eq!(v.units.len(), 2);
    for (i, u) in v.units.iter().enumerate() {
        assert_eq!(u.kind, skin::unit_kind::LAMP);
        assert_eq!(u.beams.len(), 1, "an aero triangle must not trigger a lamp");
        assert_eq!(u.strain, skin::LENS_BREAK_STRAIN);
        assert!(u.shards > 0);
        let start = i * 6 + 3;
        assert_eq!(&v.unit[start..start + 3], &[u32::MAX; 3]);
        assert_eq!(&v.shard[start..start + 3], &[0; 3]);
    }
    let mut states: Vec<_> = v.beam_rest0.iter().map(|&rest| BeamState { rest, broken: false }).collect();
    let left = v.units[0].beams[0] as usize;
    states[left].rest *= 0.98;
    assert!(skin::unit_states(&v, &states).iter().all(|s| !s.broken));
    states[left].rest *= 0.98;
    let units = skin::unit_states(&v, &states);
    assert!(units[0].broken && !units[1].broken);
    let nodes: Vec<_> = sim.nodes.iter().map(|n| n.pos).collect();
    let (p, _) = skin::deform_with(&v, &nodes, Some(&units));
    assert!(p[..3].iter().all(|p| p.is_nan()));
    assert!(p[3..].iter().all(|p| p.is_finite()));
}

#[test]
fn a_livery_keeps_its_own_colours_and_plain_paint_takes_the_callers() {
    use crate::glb::{Glb, Material, Mesh, Prim};
    let (cream, green, paint) = ([0.7, 0.7, 0.6], [0.0, 0.1, 0.05], [0.5, 0.0, 0.0]);
    let material = |name: &str| Material {
        name: name.into(),
        base: [1.0; 4],
        metallic: 0.0,
        roughness: 0.5,
        blend: false,
        emissive: [0.0; 3],
        clearcoat: 0.0,
        clearcoat_roughness: 0.0,
    };
    let glb = Glb { materials: vec![material("paint"), material("chrome")], ..Default::default() };
    let jbeam = r#"{ "toy": { "slotType":"main", "information":{"name":"toy"},
        "flexbodies":[["mesh","[group]:","nonFlexMaterials"], ["door",["box"],[]]],
        "nodes":[["id","posX","posY","posZ"],{"group":"box"},
          ["a",0,0,0],["b",1,0,0],["c",0,1,0],["d",0,0,1]],
        "beams":[["id1:","id2:"],["a","b"],["c","d"],["a","c"],["b","c"],["a","d"],["b","d"]],
        "triangles":[["id1:","id2:","id3:"],["a","b","c"]] } }"#;
    let files = [("toy.jbeam", jbeam)];
    let desc = engine_softbody::jbeam::load_jbeam(&files, None).unwrap();
    let flex = engine_softbody::jbeam::assembled_rows(&files, None, "flexbodies").unwrap();
    let sim = engine_softbody::explicit_beams::ExplicitBeams::new(&desc, Vec3::ZERO, Vec3::ZERO, Default::default());
    let colors = |col: Vec<[f32; 3]>| {
        let prim = |material, col| Prim {
            material,
            pos: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
            nrm: vec![[0.0, 1.0, 0.0]; 3],
            col,
            uv: vec![[0.0; 2]; 3],
            idx: vec![0, 1, 2],
        };
        let door = Mesh { name: "door".into(), prims: vec![prim(0, col.clone()), prim(1, col)], ..Default::default() };
        let mesh = crate::flexskin::glb_mesh(&glb, &door);
        jbeam_visual(&flex, &[], &desc, &sim, &[mesh], &HashMap::new(), paint).unwrap().0.colors
    };
    let plain = colors(Vec::new());
    let liveried = colors(vec![cream, green, cream]);
    assert_eq!(plain[..3], [paint; 3]);
    assert_eq!(liveried[..3], [cream, green, cream]);
    assert_eq!(liveried[3..], plain[3..], "chrome is chrome");
}
