//! Why `blast_gpu` breaks nothing on `stress_bench`'s `plate_weight`
//! (findings/blast-gpu-standing-loads.md), pinned on the CPU (no device): the stress
//! solver's graph for the plate as `ThresholdWorld` builds it (`apply_profile`), solved to
//! convergence in f64 with gravity and the 250 kg ball's weight on the tip chunk. Its root
//! moment is the statics' (the free part's and the ball's weight about the root, the ball's
//! force taken at the tip chunk's centre), but its section bending gain is capped at 3, so a
//! 0.1 m bond's bending stress is 3 M / A, 1/20 of the section's 6 M / a^3: the root bonds
//! reach 6 % of the tensile limit, where the same wrench over the bond's own section is past
//! it (as beam theory and the load path say).
//!
//!   cargo test --release -p stress-rubble --features gpu --test blast_standing_loads
#![cfg(feature = "gpu")]

use stress_ref::blast_bond::{bond_stress, AngLin, BlastSolver};
use stress_ref::capability::Profile;
use stress_ref::math::Vec3;
use stress_rubble::threshold::{apply_profile, FractureOptions, ProfileSetup};

#[test]
fn the_plates_root_carries_the_moment_but_the_capped_section_keeps_it_below_its_limit() {
    let (_, scene) = stress_rubble::bench_sets::shots(0.25).into_iter().find(|(n, _)| *n == "plate_weight").expect("plate_weight");
    let scene = stress_rubble::bench_sets::prepare(scene, "blast_gpu", &[], &[]).0;
    let m = stress_ref::world::World::new(&scene).solver;
    // ThresholdWorld's chunk and bond order (one structure).
    let chunk_of: Vec<(usize, usize)> = (0..m.structures[0].chunks.len()).map(|c| (0, c)).collect();
    let mut t = stress_gpu::fracture::FractureTables::default();
    t.chunks = vec![Default::default(); chunk_of.len()];
    let mut bond_source = Vec::new();
    for cl in &m.clusters {
        for &bi in &cl.bonds {
            let b = &m.bonds[cl.structure][bi];
            if b.connected() {
                t.bonds.push([b.geometry.a as u32, b.geometry.b as u32, 0, 0]);
                bond_source.push((cl.structure, bi));
            }
        }
    }
    let setup = ProfileSetup::new(Profile::BlastGpu, &FractureOptions::default()).unwrap();
    let inputs = apply_profile(&mut t, &setup, &scene, &m, &chunk_of, &bond_source, 1 << 16).unwrap().expect("blast inputs");
    let (mut graph, materials) = inputs.graph().unwrap();
    // A scene without authoring: rubble's concrete strengths as both limits.
    assert_eq!(materials.len(), 1);
    assert_eq!((materials[0].tension_elastic, materials[0].tension_fatal), (3e6, 3e6));
    graph.settings.max_iterations = 20_000;
    graph.settings.tolerance = 1e-10;
    let g = Vec3::from_array(scene.gravity);
    let ball = scene.impactors[0].position;
    let tip = (0..graph.node_count()).filter(|&i| graph.nodes[i].mass > 0.0).min_by(|&a, &b| {
        let d = |i: usize| (graph.nodes[i].position.x - ball[0]).abs() + (graph.nodes[i].position.y - ball[1]).abs();
        d(a).partial_cmp(&d(b)).unwrap()
    }).unwrap();
    let accel: Vec<AngLin> = (0..graph.node_count()).map(|i| AngLin { ang: Vec3::ZERO, lin: if i == tip { g * (1.0 + 250.0 / graph.nodes[i].mass) } else { g } }).collect();
    let mut solver = BlastSolver::new(graph.clone());
    let reports = solver.solve(&accel, false);
    assert!(reports.iter().all(|r| r.converged), "{reports:?}");
    let roots: Vec<usize> = (0..graph.bond_count()).filter(|&j| {
        let [a, b] = graph.bonds[j].nodes;
        (graph.nodes[a].mass > 0.0) != (graph.nodes[b].mass > 0.0)
    }).collect();
    assert_eq!(roots.len(), 3);
    // Statics: the root moment of the free chunks' weights and the ball's, its force at the
    // tip chunk's centre (the solver takes a contact's force, not its moment).
    let root_x = graph.bonds[roots[0]].centroid.x;
    let expected: f64 = graph.nodes.iter().filter(|n| n.mass > 0.0).map(|n| n.mass * g.norm() * (n.position.x - root_x)).sum::<f64>() + 250.0 * g.norm() * (graph.nodes[tip].position.x - root_x);
    let moment: f64 = roots.iter().map(|&j| solver.impulse(j).ang.y).sum();
    assert!((moment.abs() - expected).abs() <= 1e-6 * expected, "root moment {moment} against {expected}");
    for &j in &roots {
        let s = solver.stress(j);
        let capped = s.tension / materials[0].tension_fatal;
        let own = bond_stress(solver.impulse(j), graph.normal[j], solver.health[j], graph.node_distance[j], f64::INFINITY, true);
        let uncapped = own.tension / materials[0].tension_fatal;
        println!("root bond {j}: tension over its limit {capped:.4} (capped gain), {uncapped:.4} (the bond's square section)");
        assert!((uncapped / capped - 20.0).abs() < 0.05, "a 0.1 m bond's bending: {}", uncapped / capped);
        assert!(capped < 0.1 && uncapped > 1.0);
        assert!(!solver.damage(j, &materials[0], 1.0 / 60.0).command);
    }
}
