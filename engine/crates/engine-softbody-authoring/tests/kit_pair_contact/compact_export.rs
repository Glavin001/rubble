//! Input to vehicle-lab-offset-cpu.mjs. These are post-step CPU poses,
//! with the same signed-rest convention as explicit_lab.rs.
use super::*;
use serde::Serialize;
use std::{io::Write, path::PathBuf};

const TIMES: [usize; 10] = [0, 20, 42, 64, 94, 134, 145, 170, 250, 300];

#[derive(Serialize)]
struct Car {
    after: Vec<f32>,
    velocity: Vec<f32>,
    beams: Vec<f32>,
}

fn signed_rest(rest: f32, broken: bool) -> f32 {
    // Negative rest angles (e.g. other rigs' torsion bars) cannot
    // share this length encoding without being read as fractures.
    assert!(rest.is_finite() && rest >= 0., "invalid signed-rest input");
    if broken {
        -rest.max(1e-6)
    } else {
        rest
    }
}

fn car(s: &ExplicitBeams) -> Car {
    let mut after = Vec::with_capacity(3 * s.nodes.len());
    let mut velocity = Vec::with_capacity(after.capacity());
    for node in &s.nodes {
        let pos = s.origin + node.pos;
        assert!(pos.is_finite() && node.vel.is_finite());
        after.extend(pos.to_array());
        velocity.extend(node.vel.to_array());
    }
    // skin.rs takes sim.beams in order, then raycast_visual drains only
    // the tyre interval. Our from_desc_jbeam_raycast already omits it.
    // Keep all slots including inactive supports and passive group followers.
    let beams = s
        .beams
        .iter()
        .map(|b| signed_rest(b.rest, b.broken))
        .collect();
    Car {
        after,
        velocity,
        beams,
    }
}

#[derive(Serialize)]
struct Frame {
    ms: usize,
    cars: [Car; 2],
}

pub(super) struct Export {
    path: PathBuf,
    frames: Vec<Frame>,
}

impl Export {
    pub(super) fn new(path: PathBuf, modified: bool) -> Self {
        // film(true) audits the digest of KIT_CORNER_RIG. Trial models
        // and extra payloads cannot claim that identity.
        assert!(!modified, "pose export requires the audited launch rig");
        assert!(
            path.is_absolute() && !path.exists(),
            "use a new absolute pose path"
        );
        Self {
            path,
            frames: Vec::new(),
        }
    }

    pub(super) fn sample(&mut self, half_steps: usize, world: &ExplicitBeamsWorld) {
        if let Some(&ms) = TIMES.get(self.frames.len()) {
            if half_steps == ms * 2 {
                let [a, b] = world.vehicles.as_slice() else {
                    panic!("expected a pair")
                };
                self.frames.push(Frame {
                    ms,
                    cars: [car(a), car(b)],
                });
            }
        }
    }

    pub(super) fn finish(self, trace: &Value, world: &ExplicitBeamsWorld) {
        assert_eq!(self.frames.len(), TIMES.len(), "incomplete pose window");
        let rim = |s: &ExplicitBeams| s.drive.as_ref().unwrap().rim_ground.is_some();
        let rim_guard = rim(&world.vehicles[0]);
        assert_eq!(rim_guard, rim(&world.vehicles[1]));
        let bytes = serde_json::to_vec(&json!({
            "rigDigest": trace["rigDigest"],
            "query": trace["query"],
            "groundGuard": world.continuous.as_ref().unwrap().ground_guard,
            "rimGuard": rim_guard,
            "frames": self.frames,
        }))
        .unwrap();
        fs::File::create_new(self.path)
            .unwrap()
            .write_all(&bytes)
            .unwrap();
    }
}

#[test]
fn pose_keeps_world_coordinates_and_support_slots() {
    use engine_softbody::explicit_beams::{Beam, ExplicitKind, ExplicitType, Node};
    let mut s = ExplicitBeams::empty(settings());
    s.origin = Vec3::new(4., 5., 6.);
    s.nodes = vec![
        Node {
            pos: Vec3::X,
            vel: Vec3::Y,
            force: Vec3::ZERO,
            mass: 1.,
            friction: 0.,
            flags: 0,
        };
        2
    ];
    s.nodes[1].pos = Vec3::Z;
    let support = Beam::new(
        0,
        1,
        ExplicitKind::JbeamSupport,
        ExplicitType::Deformable,
        1.,
        0.,
        1.,
        2.,
        3.,
        0.,
    );
    s.beams = vec![support, support];
    s.beams[0].broken = true;
    s.beams[1].rest = 0.42;
    let pose = car(&s);
    assert_eq!(pose.after, [5., 5., 6., 4., 5., 7.]);
    assert_eq!(pose.velocity, [0., 1., 0., 0., 1., 0.]);
    assert_eq!(pose.beams, [-1., 0.42]);
    assert!(signed_rest(0., true) < 0.);
}

#[test]
#[should_panic(expected = "audited launch rig")]
fn reject_trial_pose() {
    Export::new("unused".into(), true);
}
