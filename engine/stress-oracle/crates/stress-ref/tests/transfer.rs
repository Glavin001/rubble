//! B2/B3/B8. Isolate the second impact. An already detached block from
//! A travels towards a row of independently supported tiles in B. There
//! are no loads, gravity or scripted events that could break B remotely.
use stress_ref::builders::*;
use stress_ref::math::Vec3;
use stress_ref::scene::Support;
use stress_ref::snapshot::BondStatus;
use stress_ref::world::World;

const HALF: f64 = 0.1;
const STEPS: usize = 600;
const DT: f64 = 0.0001;

#[derive(Clone, Copy, PartialEq)]
enum Outcome {
    Miss,
    Stop,
    Through,
}
use Outcome::*;

fn strike(lanes: &[i32], speed: f64, gap: f64, tough: bool, expected: Outcome) {
    let mut scene = new_scene("transfer", "free debris into two anchored bays");
    scene.gravity = [0.; 3];
    scene.sim.gravity_prestress = false;
    scene.sim.frame_dt = DT;
    scene.materials.insert("steel".into(), elastic_steel());
    // Strength only. Keep inertial mass, contact stiffness and geometry fixed.
    let tile = "target";
    let mut mat = oracle_concrete(None);
    if tough {
        mat.tensile_strength = 5e9;
        mat.compressive_strength = 5e9;
        mat.cohesion = 5e9;
        mat.shear_cap = None;
    }
    scene.materials.insert(tile.into(), mat);
    let cube = |lane: i32, y: f64, z: f64, mat| {
        chunk(Vec3::new(0.6 * lane as f64, y, z), Vec3::splat(HALF), mat)
    };
    // Independent columns in one target body, with an unstruck witness between them.
    let mut chunks = vec![];
    for lane in -1..=1 {
        let mut foot = cube(lane, 0., -2. * HALF, tile);
        foot.support = Support::Fixed;
        chunks.extend([foot, cube(lane, 0., 0., tile)]);
    }
    let bonds = auto_bonds(&chunks, |_, _| tile.into());
    assert_eq!(bonds.len(), 3);
    scene.bodies.push(body("target", chunks, bonds));
    for lane in lanes {
        let block = cube(*lane, -2. * HALF - gap, 0., "steel");
        let mut source = body(&format!("source{lane}"), vec![block], vec![]);
        source.linear_velocity = [0., speed, 0.];
        scene.bodies.push(source);
    }
    let mut world = World::new(&scene);
    let mut moved = [false; 3];
    assert_eq!(speed * STEPS as f64 * DT < gap, expected == Miss);
    for i in 1..=STEPS {
        world.step_frame();
        let frame = world.snapshot();
        assert_eq!(frame.bonds.len(), 3);
        assert_eq!(frame.chunks.len(), 6 + lanes.len());
        let mut seen = [false; 3];
        let before = i as f64 * DT < gap / speed - 1e-10;
        for b in &frame.bonds {
            let bay = b.a / 2;
            assert_eq!((b.body, b.b / 2), (0, bay));
            assert!(!seen[bay], "duplicated bond in bay {bay}");
            seen[bay] = true;
            let hit = lanes.contains(&(bay as i32 - 1));
            let tile = frame
                .chunks
                .iter()
                .find(|c| c.body == 0 && c.chunk == 2 * bay + 1)
                .unwrap();
            assert!(tile.center.iter().all(|v| v.is_finite()));
            moved[bay] |= tile.velocity[1] > 1e-6 * speed;
            if before || !hit {
                assert_eq!(tile.center[1], 0., "unforced motion in bay {bay}");
            }
            if before || !hit || expected != Through {
                assert_ne!(
                    b.status,
                    BondStatus::Broken,
                    "strong, distant or untouched bay {bay} broke at step {i}"
                );
                assert!(tile.anchored);
            } else if i == STEPS {
                assert_eq!(
                    b.status,
                    BondStatus::Broken,
                    "loaded bay {bay} stayed bonded"
                );
                assert!(
                    !tile.anchored && tile.center[1] > HALF * 3_f64.sqrt(),
                    "tile failed to leave its seat"
                );
            }
        }
    }
    // Record geometry for an independent route sweep. Never send a clearance
    // verdict from the simulator. The test harness owns the probe dimensions.
    if std::env::var_os("RUBBLE_ROUTE_TRACE").is_some() {
        let frame = world.snapshot();
        let boxes: Vec<_> = frame.chunks.iter().map(|c| serde_json::json!({
            "id": [c.body, c.chunk], "center": c.center, "half": c.half_extents,
            "rotation": c.rotation, "anchored": c.anchored,
        })).collect();
        println!("route {}", serde_json::json!({
            "lanes": lanes, "speed": speed, "gap": gap, "density": scene.materials[tile].density,
            "boxes": boxes, "steps": STEPS, "dt": DT,
        }));
    }
    // Score passage separately. The trailing surface clears the original
    // rear wall plane even allowing arbitrary orientation of the source.
    for c in world.snapshot().chunks.iter().filter(|c| c.body != 0) {
        match expected {
            Through => assert!(c.center[1] - HALF * 3_f64.sqrt() > HALF),
            Stop => assert!(c.center[1] < -HALF && c.velocity[1] <= 0.),
            Miss => {
                assert!((c.center[1] + 2. * HALF + gap - speed * STEPS as f64 * DT).abs() < 1e-9)
            }
        }
    }
    for bay in 0..3 {
        assert_eq!(
            moved[bay],
            lanes.contains(&(bay as i32 - 1)) && expected != Miss,
            "wrong impulse recipient in bay {bay}"
        );
    }
}

#[test]
fn moving_the_strike_moves_the_break() {
    for lane in [-1, 1] {
        strike(&[lane], 12., 0.06, false, Through);
    }
}

#[test]
fn both_simultaneous_strikes_transfer_load() {
    strike(&[-1, 1], 12., 0.06, false, Through);
}

#[test]
fn outside_reach_there_is_no_transfer() {
    strike(&[1], 12., 1.0, false, Miss);
}

#[test]
fn contact_alone_does_not_require_failure() {
    strike(&[-1], 0.1, 0.001, false, Stop);
    strike(&[1], 12., 0.06, true, Stop);
}

/// Same starting clearance and wall, changing only speed or lateral lane.
/// Both halves use the same clocks and material law.
#[test]
fn route_controls() {
    for lane in [-1, 1] {
        strike(&[lane], 0.1, 0.001, false, Stop);
        strike(&[lane], 12., 0.001, false, Through);
    }
}
