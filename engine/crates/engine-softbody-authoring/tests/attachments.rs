//! An authored cover with clips and a second load path through a moving
//! backing plate. Synthetic ratings exercise JBeam import and breakage,
//! independently of any particular vehicle's corner design.
mod invariants_common;
use engine_softbody::{
    explicit_beams::{ExplicitBeams, NODE_IMMOVABLE, STEP},
    jbeam::load_jbeam,
};
use glam::Vec3;
use serde_json::{json, Value};

const END: usize = 4472; // last applied force, followed by a 120 ms coast
const COAST: usize = 240;
const PLATE: [usize; 4] = [2, 5, 8, 11];

fn import(side: f32) -> ExplicitBeams {
    let mut nodes = vec![json!(["id", "posX", "posY", "posZ"])];
    let mut links = vec![
        json!(["id1:", "id2:"]),
        json!({"beamDeform":"FLT_MAX","disableTriangleBreaking":true}),
    ];
    let mut faces = vec![json!(["id1:", "id2:", "id3:"])];
    // Uniform normal pull. Four repeated sites in parallel, each
    // with one direct clip and two serial springs of twice its stiffness.
    for (i, (x, y)) in [(-0.1, -0.05), (0.1, -0.05), (0.1, 0.05), (-0.1, 0.05)]
        .into_iter()
        .enumerate()
    {
        for (role, z) in [("body", -0.25), ("backup", -0.125), ("cover", 0.)] {
            nodes.push(json!([format!("{role}{i}"),x,-side*z,y,
                {"nodeWeight":0.25,"fixed":role=="body","selfCollision":true}]));
        }
        for (a, b, k, limit) in [
            ("body", "cover", 25000., 75.),
            ("backup", "cover", 50000., 300.),
            ("body", "backup", 50000., 10000.),
        ] {
            links.push(json!([format!("{a}{i}"),format!("{b}{i}"),
               {"beamSpring":k,"beamDamp":0.003*k,"beamStrength":limit}]));
        }
    }
    links.push(json!({"beamSpring":100000,"beamDamp":100,"beamStrength":"FLT_MAX","disableTriangleBreaking":false}));
    for role in ["cover", "backup"] {
        for (a, b) in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)] {
            links.push(json!([format!("{role}{a}"), format!("{role}{b}")]));
        }
        for [a, b, c] in [[0, 1, 2], [0, 2, 3]] {
            faces.push(json!([
                format!("{role}{a}"),
                format!("{role}{b}"),
                format!("{role}{c}")
            ]));
        }
    }
    let src = json!({"panel":{"slotType":"main","nodes":nodes,"beams":links,"triangles":faces}});
    let desc = load_jbeam(&[("panel.jbeam", &src.to_string())], None).unwrap();
    let (mut s, _) = ExplicitBeams::from_desc_jbeam(
        &desc,
        Default::default(),
        Vec3::ZERO,
        Vec3::ZERO,
        invariants_common::exact(),
    )
    .unwrap();
    s.ground = -1000.;
    assert_eq!(
        (s.nodes.len(), s.beams.len(), s.triangles.len()),
        (12, 22, 4)
    );
    for (i, n) in s.nodes.iter().enumerate() {
        assert_eq!(n.flags & NODE_IMMOVABLE != 0, i % 3 == 0);
        assert_eq!(n.mass, 0.25);
        assert_eq!(side * n.pos.z, -0.25 + 0.125 * (i % 3) as f32);
    }
    s
}

fn load(j: usize) -> f32 {
    if j == 0 || j > END {
        return 0.;
    }
    let goals = [0., 400., 800., 0., 1400.];
    let phase = (j - 1) / 1200;
    let u = (((j - 1) % 1200 + 1) as f32 / 1000.).min(1.);
    goals[phase] + (goals[phase + 1] - goals[phase]) * u
}

fn run(side: f32, save: bool) -> Value {
    let mut s = import(side);
    let rest: Vec<_> = s.nodes.iter().map(|n| n.pos).collect();
    let edges: Vec<_> = s.beams.iter().map(|b| [b.a, b.b]).collect();
    let faces: Vec<_> = s.triangles.iter().map(|t| t.nodes).collect();
    let mut first = [None; 2];
    let mut frames = vec![];
    let mut flight = None;
    for j in 0..=END + COAST {
        let f = load(j);
        if j > 0 {
            for i in PLATE {
                s.nodes[i].force.z += side * f / 4.;
            }
            s.step_nodes();
            // Zero-gravity rig. The next force accumulation is purely internal.
            for n in &mut s.nodes {
                n.force = Vec3::ZERO;
            }
            s.step_rest();
        }
        let broken: Vec<_> = s
            .beams
            .iter()
            .enumerate()
            .filter_map(|(i, b)| b.broken.then_some(i))
            .collect();
        for i in 0..2 {
            if s.beams[i].broken && first[i].is_none() {
                first[i] = Some(f);
                println!("side {side} mount {i} release at step {j}, {f} N");
            }
        }
        let live: Vec<_> = (0..4)
            .filter(|&i| {
                !s.tri_torn(i)
                    && !s.tri_anti_only(i)
                    && s.triangles[i]
                        .nodes
                        .iter()
                        .all(|&k| !s.is_retired(k as usize))
            })
            .collect();
        assert_eq!(live.len(), 4);
        assert!(broken.iter().all(|&i| i < 12 && i % 3 != 2));
        for i in 0..4 {
            assert_eq!(s.nodes[3 * i].pos, rest[3 * i]);
            for k in 0..2 {
                assert_eq!(s.beams[3 * i + k].broken, first[k].is_some());
            }
        }
        let n = &s.nodes[2];
        if [1200, 2400, 3600].contains(&j) {
            let stage = j / 1200 - 1;
            let expected = [0.002, 0.008, 0.][stage];
            assert!((side * n.pos.z - expected).abs() < 0.000005);
            for (slot, target) in [[200., 200.], [0., 800.], [0., 0.]][stage]
                .into_iter()
                .enumerate()
            {
                let b = &s.beams[slot];
                let reaction = if b.broken { 0. } else { 4. * b.force.abs() };
                assert!((reaction - target).abs() < 1.);
            }
        }
        if j == END {
            assert_eq!(broken.len(), 8);
            assert!(n.vel.z * side > 0.);
            flight = Some((n.pos, n.vel));
        }
        if let Some((origin, v)) = flight {
            let elapsed = (j - END) as f32;
            let travel = v * STEP * elapsed;
            let roundoff = (origin.length() + travel.length()) * (elapsed + 2.) * f32::EPSILON;
            assert!((n.pos - origin - travel).length() <= roundoff);
            for k in PLATE {
                assert!(s.nodes[k].force.length() < 0.01);
            }
        }
        if save {
            let z: Vec<_> = s.nodes.iter().map(|n| n.pos.z).collect();
            let vz: Vec<_> = s.nodes.iter().map(|n| n.vel.z).collect();
            let reaction: Vec<_> = s.beams[..12]
                .iter()
                .map(|b| if b.broken { 0. } else { -b.force })
                .collect();
            frames.push(json!({"step":j,"z":z,"vz":vz,"load":side*f,"reaction":reaction,"broken":broken,"live":live}));
        }
    }
    for (f, target) in first.into_iter().zip([600., 1200.]) {
        assert!((f.unwrap() - target).abs() <= 2.8);
    }
    json!({"side":side,"rest":rest.iter().map(|v|v.to_array()).collect::<Vec<_>>(),"edges":edges,"faces":faces,"frames":frames})
}

#[test]
fn attachment_release() {
    let path = std::env::var_os("RUBBLE_LAB_OUT").map(std::path::PathBuf::from);
    let trials = [1., -1.].map(|side| run(side, path.is_some()));
    if let Some(path) = path {
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(
            path.join("attachments.json"),
            serde_json::to_vec(&trials).unwrap(),
        )
        .unwrap();
    }
}
