//! More than ten thousand awake bodies and buildings that break, live: the scene is built in
//! code, balls are shot in, rubble is taken away and more poured on while it runs, on every
//! platform. Each step's time is the whole of it as a host sees it (`World::step` to its
//! frame in hand, nothing pipelined): the worst and the median are printed (the first line names the device).
#![cfg(feature = "stress")]

use rubble::*;
use stress_ref::scene::ImpactorShape;

/// Loose bricks, and the fewest bodies that may be awake at any step.
const BRICKS: usize = 11_000;
const AWAKE: u32 = 10_000;
const WALLS: usize = 4;
const STEPS: usize = 180;

/// The `i`-th place in a heap being poured: 25 x 20 columns, a little off square.
fn place(i: usize) -> Transform {
    let (x, z, y) = (i % 25, i / 25 % 20, i / 500);
    let lean = 0.02 * ((i * 7919) % 11) as f32 - 0.1;
    Transform::new([-25.0 + 0.55 * x as f32 + lean, 0.3 + 0.35 * y as f32, 0.55 * z as f32 - lean], [0.0, (0.5 * lean).sin(), 0.0, (0.5 * lean).cos()])
}

fn brick(w: &mut World, i: usize) -> BodyId {
    let at = place(i);
    let b = w.create_body(&BodyDef { rotation: at.rotation, ..BodyDef::dynamic(at.position) }).unwrap();
    w.create_box_shape(b, &ShapeDef { density: 2000.0, ..ShapeDef::default() }, [0.2, 0.125, 0.125]).unwrap();
    b
}

#[test]
fn ten_thousand_bodies_and_walls_that_break() {
    // The scorecard's wall and the ball that goes through it (`wall_ball_ram`), so many times over.
    let scene = stress_rubble::scenes::impacts(0.5).into_iter().find(|(n, _)| *n == "wall_ball_ram").unwrap().1;
    let mut scene = scene.with_derived();
    scene.sim.methods = stress_ref::scene::Methods::established();
    stress_ref::capability::Profile::LoadPath.apply_scene(&mut scene);
    let shot = scene.impactors.remove(0);
    let ImpactorShape::Sphere { radius } = shot.shape else { panic!("a ball") };
    scene.probes.clear();
    let chunks = scene.bodies[0].chunks.len();
    let desc = DestructibleAssetDesc::from_stress_scene(&scene).unwrap();
    let solver = desc.solver_for(StrengthModel::LoadPath).unwrap();
    let base = stress_rubble::capacity_for(&scene);
    let capacity = WorldCapacity { max_bodies: 32_768, max_colliders: 65_536, max_contacts: 1 << 18, max_candidates: 1 << 19, max_commands: 4096, ..base };
    let def = WorldDef { capacity, gravity: [0.0, scene.gravity[2] as f32, 0.0], solver, enable_sleep: false, contacts: ContactStorage::Canonical, ..WorldDef::default() };
    let mut w = World::new(GpuContext::Default, &def).unwrap();
    w.set_motion_totals(true);
    // (Its own ground: the walls stand on theirs.)
    let ground = w.create_body(&BodyDef { position: [-18.0, -0.5, 5.0], ..BodyDef::default() }).unwrap();
    w.create_box_shape(ground, &ShapeDef::default(), [30.0, 0.5, 30.0]).unwrap();
    let mut bricks: Vec<BodyId> = (0..BRICKS).map(|i| brick(&mut w, i)).collect();
    let asset = w.create_destructible_asset(&desc).unwrap();
    let out = |p: [f64; 3], wall: usize| [(p[0] + 20.0 + 8.0 * wall as f64) as f32, p[2] as f32, -p[1] as f32];
    let walls: Vec<DestructibleId> = (0..WALLS)
        .map(|k| {
            w.create_destructible(&DestructibleDef {
                model: StrengthModel::LoadPath,
                fracture: FractureOptions { impact_response: Some(ImpactResponse { pulse: ImpactPulse::Window, scale_pct: 100 }), ..FractureOptions::default() },
                transform: Transform::new(out([0.0; 3], k), [0.0, 0.0, 0.0, 1.0]),
                asleep: false,
                ..DestructibleDef::new(asset)
            })
            .unwrap()
        })
        .collect();

    let (mut broken, mut ms, mut awake) = ([0usize; WALLS], Vec::new(), Vec::new());
    let mut hits = Vec::new();
    for k in 0..STEPS {
        // A ball at each wall but the last, forty steps apart.
        let struck = k / 40;
        if k % 40 == 20 && struck < WALLS - 1 {
            let v = shot.velocity;
            let ball = w.create_body(&BodyDef { linear_velocity: [v[0] as f32, v[2] as f32, -v[1] as f32], is_bullet: true, ..BodyDef::dynamic(out(shot.position, struck)) }).unwrap();
            let density = (shot.mass / (4.0 / 3.0 * std::f64::consts::PI * radius.powi(3))) as f32;
            w.create_sphere_shape(ball, &ShapeDef { density, ..ShapeDef::default() }, [0.0; 3], radius as f32).unwrap();
            w.body_set_projectile(ball, Some(Projectile::default())).unwrap();
            hits.push(k);
        }
        // Every tenth step a hundred bricks go and a hundred others are poured on top.
        if k % 10 == 5 {
            for b in bricks.drain(..100) {
                w.destroy_body(b).unwrap();
            }
            let top = BRICKS + 500 + k * 10;
            bricks.extend((0..100).map(|i| brick(&mut w, top + i)));
        }
        let t = std::time::Instant::now();
        w.step().unwrap();
        let frame = w.poll_blocking().unwrap().pop().unwrap();
        ms.push(t.elapsed().as_secs_f64() * 1e3);
        for e in &frame.destruction_events {
            if let DestructionEvent::BondsBroken { destructible, bonds, .. } = e {
                broken[walls.iter().position(|d| d == destructible).unwrap()] += bonds.len();
            }
        }
        let runs = w.stress_runs();
        assert!(runs.iter().all(|r| r.error == 0 && r.in_step), "step {k}: {runs:?}");
        let totals = frame.motion_totals.unwrap();
        assert!(totals.kinetic_energy.is_finite() && totals.fastest < 100.0, "step {k}: {totals:?}");
        awake.push(frame.counters.unwrap().awake_count);
    }
    let least = *awake.iter().min().unwrap();
    let mut sorted = ms.clone();
    sorted.sort_by(f64::total_cmp);
    let worst = ms.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
    println!(
        "live scale: {least} to {} awake bodies, {} pieces in {WALLS} walls, joints broken {broken:?}; a step {:.1} ms median, {:.1} p99, {:.1} worst (step {}; balls shot at {hits:?})",
        awake.iter().max().unwrap(),
        chunks * WALLS,
        sorted[STEPS / 2],
        sorted[STEPS * 99 / 100],
        worst.1,
        worst.0,
    );
    assert!(least >= AWAKE, "{least} bodies awake");
    assert!(broken[..WALLS - 1].iter().all(|&n| n > 50), "each struck wall breaks: {broken:?}");
    assert_eq!(broken[WALLS - 1], 0, "the wall nothing hits stands");
    let bodies = w.sim().download_bodies();
    assert!(bodies.iter().all(|b| b.position.iter().all(|x| x.is_finite())), "a body is nowhere");
}
