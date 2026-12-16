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

// Node, wheel and collision-face equality are already required by compact_hood.
pub(super) fn check_car(base: &SoftVehicleDesc, car: &SoftVehicleDesc, cargo: bool) {
    assert!(!cargo, "added cargo has no matching render rig");
    assert_eq!(base.parts, car.parts, "visual part ownership changed");
    assert_eq!(base.node_groups, car.node_groups, "node groups changed");
    assert_eq!(
        base.node_group_nodes, car.node_group_nodes,
        "group membership changed"
    );
}

fn check_art(base: &Path, candidate: &Path) {
    let files = |root: &Path| {
        let manifest = fs::read(root.join("files.json")).unwrap();
        let list: Vec<String> = serde_json::from_slice(&manifest).unwrap();
        assert_eq!(list.len(), list.iter().collect::<BTreeSet<_>>().len());
        list.into_iter()
            .filter(|p| p.ends_with(".rskin") || p.ends_with(".glb"))
            .collect::<Vec<_>>()
    };
    let assets = files(base);
    assert!(
        assets.iter().any(|n| n.ends_with(".rskin")) && assets.iter().any(|n| n.ends_with(".glb"))
    );
    assert_eq!(assets, files(candidate), "skin manifest changed");
    for name in assets {
        assert!(
            fs::read(base.join(&name)).unwrap() == fs::read(candidate.join(&name)).unwrap(),
            "visual asset changed: {name}"
        );
    }
}

// Share the exact served-file list, sort order and SHA-256 convention
// with film(true) and the Chrome recorder. Include changed beam files.
fn digest(root: &Path) -> String {
    let output = Command::new(env::var_os("PY").unwrap_or_else(|| "python3".into()))
        .args(["-I", "-c", concat!(
            "import json,runpy,sys,pathlib;root=pathlib.Path(sys.argv[2]);",
            "print(runpy.run_path(sys.argv[1])['rig_digest'](root,json.loads((root/'files.json').read_bytes())))"
        )])
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/vehicle-kit/impact/detail/prepare.py"))
        .arg(root)
        .output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap().trim().to_owned()
}

pub(super) struct Export {
    path: PathBuf,
    trial: Option<PathBuf>,
    rig_digest: String,
    frames: Vec<Frame>,
}

impl Export {
    pub(super) fn new(path: PathBuf, trial: Option<&Path>, trace: &Value) -> Self {
        assert!(
            path.is_absolute() && !path.exists(),
            "use a new absolute pose path"
        );
        let rig_digest = if let Some(root) = trial {
            let hash = digest(root);
            check_art(Path::new(&env::var_os("KIT_CORNER_RIG").unwrap()), root);
            hash
        } else {
            trace["rigDigest"].as_str().unwrap().to_owned()
        };
        Self {
            path,
            trial: trial.map(Path::to_owned),
            rig_digest,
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
        if let Some(root) = &self.trial {
            assert_eq!(self.rig_digest, digest(root), "trial changed during replay");
        }
        let rim = |s: &ExplicitBeams| s.drive.as_ref().unwrap().rim_ground.is_some();
        let rim_guard = rim(&world.vehicles[0]);
        assert_eq!(rim_guard, rim(&world.vehicles[1]));
        let bytes = serde_json::to_vec(&json!({
            "rigDigest": self.rig_digest,
            "launchRigDigest": trace["rigDigest"],
            "query": trace["query"],
            "contactConfig": contact::config(world.continuous.as_ref().unwrap()),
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
#[should_panic(expected = "added cargo")]
fn reject_cargo_pose() {
    let car = SoftVehicleDesc::default();
    check_car(&car, &car, true);
}

#[test]
fn trial_can_change_beams_but_not_visual_ownership() {
    let base = SoftVehicleDesc::default();
    let mut candidate = base.clone();
    candidate.beams.push(Default::default());
    check_car(&base, &candidate, false);
    candidate.parts.push(Default::default());
    assert!(std::panic::catch_unwind(|| check_car(&base, &candidate, false)).is_err());
}

#[test]
fn same_length_skin_edits_invalidate_trial() {
    let root = env::temp_dir().join(format!("pose-art-{}", std::process::id()));
    let trial = root.join("trial");
    fs::create_dir(&root).unwrap();
    fs::create_dir(&trial).unwrap();
    for dir in [&root, &trial] {
        fs::write(
            dir.join("files.json"),
            br#"["car.glb","car.rskin","car.jbeam"]"#,
        )
        .unwrap();
        fs::write(dir.join("car.glb"), b"mesh").unwrap();
        fs::write(dir.join("car.rskin"), b"skin").unwrap();
    }
    check_art(&root, &trial);
    fs::write(trial.join("car.rskin"), b"swap").unwrap();
    let changed = std::panic::catch_unwind(|| check_art(&root, &trial));
    fs::remove_dir_all(root).unwrap();
    assert!(changed.is_err());
}
