//! The rigid regression scenes through World, on every platform: the demo's piles, walls,
//! chains and grid (`engine_scenes`), a ball fired into each at step 100, held to the scene
//! gate every host of the engine is (`engine_scenes::invariants::gate`: finite, the colouring
//! valid, nothing through the ground, joints closed). The bodies are not compared bit for bit:
//! two platforms round differently, and `engine-world-lab`'s `rigid_gate` compares two builds
//! on one.
use engine_scenes::invariants::{gate, GateHost, JOINT_GAP_MAX};
use engine_schema::{BodyState, StepCounters};
use rubble::*;

struct Host {
    world: World,
    step: u32,
}

impl Host {
    fn drained(&mut self) -> anyhow::Result<StepCounters> {
        self.world.poll_blocking()?;
        self.world.counters().ok_or_else(|| anyhow::anyhow!("no counters"))
    }
}

impl GateHost for Host {
    fn step(&mut self) -> anyhow::Result<StepCounters> {
        self.step += 1;
        if self.step == 100 {
            ball(&mut self.world);
        }
        self.world.step()?;
        self.drained()
    }
    fn bodies(&mut self) -> Vec<BodyState> {
        self.world.sim().download_bodies()
    }
    fn validate_coloring(&mut self) -> Result<(), String> {
        self.world.sim().validate_contact_coloring()
    }
    fn submit(&mut self) -> anyhow::Result<()> {
        self.world.step()?;
        self.world.poll()?;
        Ok(())
    }
    fn drain(&mut self) -> anyhow::Result<StepCounters> {
        self.drained()
    }
}

/// Two tonnes at 30 m/s.
fn ball(w: &mut World) {
    let b = w.create_body(&BodyDef { linear_velocity: [30.0, -2.0, 0.0], is_bullet: true, ..BodyDef::dynamic([-40.0, 6.0, 0.0]) }).unwrap();
    let density = 2000.0 / (4.0 / 3.0 * std::f32::consts::PI);
    w.create_sphere_shape(b, &ShapeDef { density, ..ShapeDef::default() }, [0.0; 3], 1.0).unwrap();
}

fn run(name: &str) {
    let (scene, info) = engine_scenes::build_host(name).expect("scene");
    let snap = scene.snapshot();
    let c = info.capacity.clone();
    let def = WorldDef {
        capacity: WorldCapacity { max_bodies: c.max_bodies.max(snap.bodies.len() as u32 + 8), max_colliders: c.max_colliders + 8, ..c },
        ..WorldDef::default()
    };
    let mut world = World::new(GpuContext::Default, &def).unwrap();
    world.import_snapshot(&snap).unwrap();
    gate(name, &mut Host { world, step: 0 }, &scene.joints, 300, JOINT_GAP_MAX);
}

#[test]
fn brick_ring_110k() {
    run("Brick Ring (110k)");
}

#[test]
fn brick_walls_27k() {
    run("Brick Walls (27k)");
}

#[test]
fn wall_smash_2k() {
    run("Wall Smash (2k)");
}

#[test]
fn chain_mail_1600() {
    run("Chain Mail (1.6k)");
}

#[test]
fn pyramid_30() {
    run("Pyramid 30");
}

#[test]
fn box_pile_32k() {
    run("Box Pile (32k)");
}

#[test]
fn ragdoll_pile_10k() {
    run("Ragdoll Pile (10k)");
}

#[test]
fn hinge_chains_10k() {
    run("Hinge Chains (10k)");
}

#[test]
fn sphere_pile_10k() {
    run("Sphere Pile (10k)");
}

#[test]
fn grid_100k() {
    run("100k Grid");
}
