//! Same 2.2 s pulse and recovery as the source-only case. Fully back both
//! panels. Receiver facing must be shed through transfer alone. The first
//! landing can now have many donors. Keep both progression and loss gates.
use super::*;
use facing::Layout;

const TWO: Option<Layout> = Some(Layout {
    refinement: 1,
    both: true,
});

#[test]
#[ignore = "two fully faced panels, full CPU control"]
fn both_light() {
    let run = simulate("both_light", 0., 0.1, false, TWO);
    assert_eq!(run["peak"], 0);
    assert_eq!(run["simultaneous_facing"], json!([0, [0, 0]]));
    assert_eq!(run["hit"], json!([0, 0, 0, 0, 0, 0]));
    assert_eq!(run["energy_ok"], true);
}

#[test]
#[ignore = "two fully faced panels, full CPU scene"]
fn both_street() {
    let run = simulate("both_street", 0., 28., false, TWO);
    let hit = run["hit"][1].as_u64().unwrap();
    assert!(hit < run["receiver_facing"]["first_free"].as_u64().unwrap());
    // A single observation across both structures, never the sum of maxima.
    let counts = &run["simultaneous_facing"][1];
    assert_eq!(counts, &json!([70, 192]));
    assert_eq!(run["frames"][0]["boxes"].as_array().unwrap().len(), 314);
    assert!(run["receiver_facing"]["impulse_norm_sum"].as_f64().unwrap() > 0.);
    facing::check_facing(&run);
}

/// Split primitive only. Explicitly supply a partial partition as a GPU
/// connectivity pass would. This is *not* a load-driven 10k demonstration.
/// One intact column remains on the backing. In common free fall there
/// is no relative load, so every fragment keeps its horizontal velocity
/// and gains precisely g dt downward, with no exchange of momentum.
#[test]
fn ten_thousand_releases_preserve_the_uncut_column_and_free_fall() {
    const COLUMNS: usize = 101;
    const ROWS: usize = 100;
    let mut s = new_scene("partial", "Large simultaneous cut with surviving joints");
    s.sim.frame_dt = DT;
    s.materials.insert("pier".into(), Material::analytic_test());
    let slab = chunk(Vec3::ZERO, Vec3::new(0.2, 10.1, 5.), "pier");
    let mut panel = body("test", vec![slab], vec![]);
    panel.linear_velocity = [3., 0., 0.];
    s.bodies.push(panel);
    facing::install(&mut s, 0, 0);
    let mut w = World::new(&s);
    assert_eq!(w.solver.clusters.len(), 1);
    let mut parts = vec![vec![0]];
    for i in 1..=ROWS * COLUMNS {
        if (i - 1) % COLUMNS == 0 {
            parts[0].push(i);
        } else {
            parts.push(vec![i]);
        }
    }
    w.solver.split_cluster_into(0, parts);
    assert_eq!(w.solver.clusters.len(), 10001);
    assert_eq!(w.solver.handovers.len(), 10000);
    // Independent row-major oracle for membership AND order at both
    // endpoints. The middle of the bond list is interleaved with cuts.
    let kept: Vec<_> = (0..ROWS).map(|i| i * COLUMNS).collect();
    let adj = &w.solver.chunk_bonds[0];
    assert_eq!(adj[0], kept);
    for (edge, incident) in adj[1..].iter().enumerate() {
        if edge % COLUMNS == 0 {
            assert_eq!(incident, &[edge]);
        } else {
            assert!(incident.is_empty());
        }
    }
    let expected = Vec3::new(3., 0., -9.81 * DT);
    w.step_frame();
    assert_eq!(w.solver.substeps, 1);
    assert_eq!(w.solver.clusters.len(), 10001);
    for c in &w.solver.clusters {
        assert!(!c.anchored && !c.driven && c.activity == Activity::Active);
        assert!((c.velocity - expected).norm() < 1e-12, "{:?}", c.velocity);
    }
}

/// Equal simultaneous hits leave zero net impulse on the centre. A
/// single-donor check on the net would miss both. Start at exact touch.
#[test]
fn opposed_hits_preserve_both_donors_even_when_the_net_vanishes() {
    let mut s = new_scene("opposed", "Opposite simultaneous contacts");
    s.gravity = [0.; 3];
    s.sim.frame_dt = DT;
    s.materials.insert("pier".into(), Material::analytic_test());
    for (name, x, vx) in [("left", -1., 1.), ("centre", 0., 0.), ("right", 1., -1.)] {
        let block = chunk(Vec3::new(x, 0., 0.), Vec3::new(0.5, 0.5, 0.5), "pier");
        let mut moving = body(name, vec![block], vec![]);
        moving.linear_velocity = [vx, 0., 0.];
        s.bodies.push(moving);
    }
    let mut w = World::new(&s);
    w.step_frame();
    let mut bins = LearnedFrameBins::new(&w.solver, 1, w.solver.time, DT);
    bins.layer_pairs = Some(Vec::new());
    w.learned_bins = Some(bins);
    w.step_frame();
    assert_eq!(w.solver.substeps, 2);
    let bins = w.learned_bins.unwrap();
    let pairs = bins.layer_pairs.unwrap();
    assert_eq!(pairs.len(), 2);
    assert!(bins.contacted[1][0]);
    assert!(bins.impulse_force[0][1][0].norm() < 1e-10);
    for outer in [0, 2] {
        let expected = bins.impulse_force[0][outer][0];
        assert!(if outer == 0 {
            expected.x < 0.
        } else {
            expected.x > 0.
        });
        let &(ends, impulse) = pairs
            .iter()
            .find(|(ends, _)| ends.contains(&(outer, 0)))
            .unwrap();
        assert!(ends.contains(&(1, 0)));
        let measured = if ends[0].0 == outer {
            impulse
        } else {
            -impulse
        };
        assert!((measured - expected).norm() < 1e-12);
    }
}
