//! Two floor panels and an infill panel under a common fixed header.
//! Only the removal event changes. The upper joint must fail dynamically.
use serde_json::{json, Value};
use stress_ref::{
    builders::*,
    math::Vec3,
    scene::{ChunkSelector, EventDesc, Support},
    snapshot::BondStatus,
    world::World,
};

const DT: f64 = 0.00002;

fn trial(cut: Option<usize>, depth: f64) -> Value {
    let mut scene = support_loss(0., "bays");
    scene.metrics.clear();
    scene.probes.clear();
    scene.benchmark = None;
    scene.sim.fracture = true;
    scene.sim.frame_dt = DT;
    scene.sim.duration = 0.2;
    let mat = scene.materials.get_mut("rock").unwrap();
    assert_eq!(mat.density, 2000.);
    // No damping gives an independent closed-form reference up to failure.
    // The peak after a sudden transfer from W/2 to W would be 1.5 W.
    mat.damping_ratio = 0.;
    let area = 0.4 * depth;
    let mass = 0.1 * area * mat.density;
    // The joint holds a static transfer but fails before the dynamic peak.
    mat.tensile_strength = 1.25 * mass * 9.81 / area;
    mat.fracture_energy.tension = 1e-5;
    let mut chunks = Vec::new();
    for x in [-0.8, 0., 0.8] {
        for z in [0.05, 0.15, 0.25] {
            let mut c = chunk(
                Vec3::new(x, 0., z),
                Vec3::new(0.2, depth / 2., 0.05),
                "rock",
            );
            if z != 0.15 {
                c.support = Support::Fixed;
            }
            c.groups.push(format!("block{}", chunks.len()));
            chunks.push(c);
        }
    }
    for x in [-0.4, 0.4] {
        let mut c = chunk(
            Vec3::new(x, 0., 0.25),
            Vec3::new(0.2, depth / 2., 0.05),
            "rock",
        );
        c.support = Support::Fixed;
        chunks.push(c);
    }
    let bonds = auto_bonds(&chunks, |_, _| "rock".into());
    assert_eq!(bonds.len(), 10);
    scene.bodies = vec![body("frame", chunks, bonds)];
    scene.events = cut
        .into_iter()
        .map(|i| EventDesc::RemoveChunks {
            time: 0.01,
            duration: 0.,
            body: "frame".into(),
            chunks: ChunkSelector::Group(format!("block{i}")),
        })
        .collect();
    let mut world = World::new(&scene);
    let mut frames = vec![];
    let mut loss = None;
    let mut sag = 0_f64;
    for j in 0..=10000 {
        if j > 0 {
            world.step_frame();
        }
        let s = world.snapshot();
        let drop = |id| {
            let c = s.chunks.iter().find(|c| c.chunk == id).unwrap();
            (0.15 - c.center[2], c.velocity[2], c.anchored)
        };
        let a = drop(1);
        let b = drop(7);
        for (i, (dz, v, held)) in [(0, a), (6, b)] {
            assert!(dz.is_finite() && v.is_finite());
            if cut != Some(i) || j <= 500 {
                assert!(held && (dz - 9.81e-8).abs() < 1e-12 && v.abs() < 1e-9);
            } else if held {
                sag = sag.max(dz - 9.81e-8);
            } else {
                assert!(sag > 1e-7, "immediate release");
                if j == 10000 {
                    assert!((0.175..0.178).contains(&dz));
                }
            }
        }
        if (!a.2 || !b.2) && loss.is_none() {
            loss = Some(j);
        }
        // Verify both floors at solver cadence. Thin only the display
        // once outside the complete support transfer interval.
        if !(495..=550).contains(&j) && j % 50 != 0 {
            continue;
        }
        let fixed: Vec<_> = s
            .chunks
            .iter()
            .filter(|c| c.supported)
            .map(|c| c.chunk)
            .collect();
        let removed: Vec<_> = (0..11)
            .filter(|i| !s.chunks.iter().any(|c| c.chunk == *i))
            .collect();
        let edges: Vec<_> = s
            .bonds
            .iter()
            .filter(|b| b.status != BondStatus::Broken)
            .map(|b| [b.a, b.b])
            .collect();
        let tension = |id| {
            s.bonds
                .iter()
                .find(|b| b.a == id && b.b == id + 1 && b.status != BondStatus::Broken)
                .map(|b| b.axial_stress * area)
        };
        frames.push(json!({"step":j,"fixed":fixed,"removed":removed,"edges":edges,"floor":[a,b],"force":[tension(1),tension(7)]}));
    }
    if matches!(cut, Some(0 | 6)) {
        assert!(loss.is_some());
    }
    println!("cut {cut:?} mass {mass} kg loss {loss:?} sag {sag} m");
    json!({"cut":cut,"depth":depth,"mass":mass,"frames":frames})
}

#[test]
fn floor_bays() {
    let trials =
        [0.4, 0.6].map(|depth| [None, Some(4), Some(0), Some(6)].map(|cut| trial(cut, depth)));
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            std::path::Path::new(&dir).join("bays.json"),
            serde_json::to_vec(&trials).unwrap(),
        )
        .unwrap();
    }
}
