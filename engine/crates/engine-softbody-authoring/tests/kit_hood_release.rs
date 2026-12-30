//! Replay the free-hood pull against the exported paint, one failure pose at
//! a time. Run from engine/ with tools/vehicle-kit/hood-trial.sh.
use engine_softbody_authoring::{
    flexskin,
    fragment_skin::{FragmentSkin, SurfacePatches},
    glb,
};
use glam::Vec3;
use serde::Deserialize;
use serde_json::json;
use std::{env, fs, path::PathBuf};

type Edge = [String; 2];

#[derive(Deserialize)]
struct Pull {
    nodes: Vec<String>,
    faces: Vec<[usize; 3]>,
    live: Vec<Edge>,
    broken: Vec<Edge>,
    before: Vec<[f32; 3]>,
    after: Vec<[f32; 3]>,
    failures: Vec<Failure>,
}

#[derive(Deserialize)]
struct Failure {
    positions: Vec<[f32; 3]>,
    broken: Vec<Edge>,
    dead: Vec<bool>,
    step: usize,
}

fn longest(p: [Vec3; 3]) -> f32 {
    (0..3)
        .map(|i| p[i].distance(p[(i + 1) % 3]))
        .fold(0., f32::max)
}

#[test]
#[ignore = "requires the generated rig and its matching free-hood pull"]
fn generated_hood_paint() {
    let rig = PathBuf::from(env::var_os("HOOD_RIG").unwrap()).join("kit_midsize/kit_midsize");
    let trace = PathBuf::from(env::var_os("HOOD_PULL_JSON").unwrap());
    let pull: Pull = serde_json::from_slice(&fs::read(&trace).unwrap()).unwrap();
    let g = glb::read(&fs::read(rig.with_extension("glb")).unwrap()).unwrap();
    let bytes = fs::read(rig.with_extension("rskin")).unwrap();
    let skin = flexskin::SkinBytes::parse(&bytes).unwrap();
    let index = |name: &String| skin.nodes.iter().position(|x| x == name).unwrap();
    let ids: Vec<_> = pull.nodes.iter().map(index).collect();
    // The component test lifts the panel 3 m and runs in Y-up world axes.
    let pose = |points: &[[f32; 3]]| {
        assert_eq!(ids.len(), points.len());
        let mut p = vec![Vec3::ZERO; skin.nodes.len()];
        for (&i, &[x, y, z]) in ids.iter().zip(points) {
            p[i] = Vec3::new(x, -z, y - 3.);
        }
        p
    };
    let rest = pose(&pull.before);
    let after = pose(&pull.after);
    let faces: Vec<_> = pull
        .faces
        .iter()
        .map(|t| t.map(|i| ids[i] as u32))
        .collect();
    let surface = SurfacePatches::new(&rest, faces.clone()).unwrap();
    let link = |[a, b]: &Edge| [index(a) as u32, index(b) as u32];
    let links: Vec<_> = pull.live.iter().chain(&pull.broken).map(link).collect();
    let mut report = vec![];
    for name in ["hood_outer_c", "hood_inner_c"] {
        let mesh = flexskin::glb_mesh(&g, g.meshes.iter().find(|m| m.name == name).unwrap());
        let verts: Vec<_> = skin.mesh(name).unwrap().verts().collect();
        assert_eq!(verts.len(), mesh.pos.len());
        assert!(verts
            .iter()
            .flat_map(|v| &v.w)
            .all(|e| ids.contains(&(e.0 as usize))));
        let mut panel = FragmentSkin::new(verts, mesh.tris.clone(), rest.len()).unwrap();
        let mut jump = 0f32;
        let mut events = vec![];
        let mut islands = vec![0; rest.len()];
        for event in &pull.failures {
            let positions = pose(&event.positions);
            let broken: Vec<_> = event.broken.iter().map(link).collect();
            let mut pieces: Vec<_> = (0..rest.len() as u32).collect();
            for &[a, b] in links.iter().filter(|edge| !broken.contains(edge)) {
                let (left, right) = (pieces[a as usize], pieces[b as usize]);
                for p in &mut pieces {
                    if *p == right {
                        *p = left;
                    }
                }
            }
            // A support can break one substep before the contact face retires.
            assert_eq!(event.dead.len(), faces.len());
            let dead: Vec<_> = faces
                .iter()
                .zip(&event.dead)
                .map(|(t, d)| *d || broken.iter().any(|[a, b]| t.contains(a) && t.contains(b)))
                .collect();
            islands = surface.labels_after(&pieces, &dead, &islands).unwrap();
            let before: Vec<_> = (0..mesh.pos.len())
                .map(|i| panel.eval(i, &positions).0)
                .collect();
            let cut = panel.split(&positions, &islands).unwrap();
            for (i, x) in before.iter().enumerate() {
                let change = x.distance(panel.eval(i, &positions).0);
                assert!(
                    change.is_finite() && change < 1e-5,
                    "{name} {} vertex {i} jumps {change} m",
                    event.step
                );
                jump = jump.max(change);
            }
            let (tris, owners) = panel.draw();
            assert!(tris.iter().all(|t| t
                .iter()
                .all(|&i| owners[i as usize] == owners[t[0] as usize])));
            events.push(json!({"step":event.step,"cut":cut,"retained":tris.len()}));
        }
        let (tris, owners) = panel.draw();
        assert!(!tris.is_empty() && tris.len() < mesh.tris.len());
        let paint: Vec<_> = (0..owners.len())
            .map(|i| {
                let (p, n) = panel.eval(i, &after);
                assert!(p.is_finite() && n.is_finite());
                p
            })
            .collect();
        // Report rather than discard elongated paint. The numbers describe
        // the change in longest side per triangle, not material strain.
        let stretch: Vec<_> = tris
            .iter()
            .filter_map(|t| {
                let d = longest(t.map(|i| mesh.pos[i as usize]));
                (d > 1e-6).then(|| longest(t.map(|i| paint[i as usize])) / d)
            })
            .collect();
        if env::var("HOOD_REQUIRE_PATCHES").as_deref() == Ok("1") {
            assert!(
                stretch.iter().all(|&ratio| ratio <= 3.),
                "{name} retains paint stretched beyond 3x after release"
            );
        }
        report.push(json!({"mesh":name,"events":events,"max_jump_m":jump,
            "total":mesh.tris.len(),"retained":tris.len(),"measured":stretch.len(),
            "over_1_6":stretch.iter().filter(|&&x|x>1.6).count(),
            "over_3":stretch.iter().filter(|&&x|x>3.).count()}));
    }
    fs::write(
        trace.with_file_name("paint.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
}
