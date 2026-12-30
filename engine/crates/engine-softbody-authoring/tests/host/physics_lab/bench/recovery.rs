//! Each scene must choose a protocol. A Cycle builds an independent
//! release experiment from the pristine specimen before either run starts.
use super::*;

#[derive(Clone, Copy, Serialize)]
#[serde(tag = "kind")]
pub(super) enum Protocol {
    Cycle(Cycle),
    Springback {
        source: &'static str,
        expected: f32,
        carriage_kg: f32,
        drag_per_s: f32,
    },
    ForceCycle,
    Sudden,
    Stability,
    Indent,
    Crush,
    Fasteners,
    Rupture,
    Launch,
}

#[derive(Clone, Copy, Serialize)]
pub(super) struct Cycle {
    name: &'static str,
    source: &'static str,
    #[serde(skip)]
    axis: Vec3,
    peak: f32,
    elastic: f32,
    load: f32,
    corners: usize,
}

impl Cycle {
    pub fn axial(
        name: &'static str,
        source: &'static str,
        axis: Vec3,
        peak: f32,
        elastic: f32,
        load: f32,
    ) -> Self {
        Self {
            name,
            source,
            axis,
            peak,
            elastic,
            load,
            corners: 1,
        }
    }

    pub fn section(tube: bool, sign: f32, travel: f32, load: f32) -> Self {
        let (name, source, axis, corners) = if tube {
            ("Torsion tube · recovery", "Torsion tube", Vec3::X, 4)
        } else {
            ("Shear panel · recovery", "Shear panel", Vec3::Y, 2)
        };
        Self {
            name,
            source,
            axis: axis * sign,
            peak: 2. * travel,
            elastic: travel,
            load,
            corners,
        }
    }

    pub fn run(
        self,
        base: &ExplicitBeams,
        roles: &[&'static str],
        faces: &[[usize; 3]],
        record: bool,
    ) -> Report {
        let Self {
            axis,
            peak,
            elastic,
            load,
            corners,
            ..
        } = self;
        assert!(elastic > 0. && elastic <= peak * 1.00001 && load > 0.);
        let tube = corners == 4;
        let mut rig = Rig {
            points: base.nodes.iter().map(|n| (n.pos, true)).collect(),
            beams: base.beams.clone(),
            roles: roles.to_vec(),
            faces: faces.to_vec(),
        };
        // The prescribed patch has only shear diagonals. Free corners also
        // need edge members against axial and transverse mechanisms. Under
        // small pure shear these stretch only at second order.
        let len = rig.points.len();
        if corners > 1 {
            let k = rig.beams[0].k;
            for j in corners..len {
                rig.link(j - corners, j, k, 0., INF, INF, "Edge");
                if tube || j % corners == 0 {
                    let next = j / corners * corners + (j + 1) % corners;
                    rig.link(j, next, k, 0., INF, INF, "Edge");
                }
            }
        }
        // Passive fixture mass, distinct from the stock. Bound the fastest
        // mode with twice the largest incident stiffness (row sum bound).
        let mut incident = vec![0.; len];
        for b in &rig.beams {
            incident[b.a as usize] += b.k;
            incident[b.b as usize] += b.k;
        }
        let max_k = incident.into_iter().fold(0., f32::max);
        let carriage_kg = (4. * max_k * STEP * STEP).max(0.01);
        let drag_per_s = if corners == 1 { 1000. } else { 200. };
        let unit = if tube { "°" } else { "mm" };
        let scale = if tube { 1_f32.to_degrees() } else { 1000. };
        let expected = (peak - elastic).max(0.) * scale;
        let initial = rig.points;
        let nodes = base
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let mut node = *n;
                if i >= corners {
                    node.mass += carriage_kg;
                }
                node
            })
            .collect();
        let mut r = Run::new(Scene {
            protocol:Protocol::Springback{source:self.source,expected,carriage_kg,drag_per_s},
            group:"Free recovery",name:self.name,method:"Free nodes · damped test carriage",
            description:"Hold at peak, return partway under control, then disconnect the drive. The far end moves under internal forces and passive fixture drag. Measurements use the actual node positions.",
            signal:if tube {"End twist"} else if corners==2 {"Edge shift"} else {"Grip travel"},unit,
        },system(nodes,rig.beams),rig.roles,rig.faces,record);
        let end = len - corners;
        let read = |s: &ExplicitBeams| {
            let mut travel = 0.;
            let mut reaction = 0.;
            for (j, n) in s.nodes.iter().enumerate().skip(end) {
                let p = initial[j].0;
                if tube {
                    let v = p.with_x(0.);
                    travel += v.cross(n.pos).dot(axis).atan2(v.dot(n.pos));
                    reaction -= n.pos.cross(n.force).dot(axis);
                } else {
                    travel += (n.pos - p).dot(axis);
                    reaction -= n.force.dot(axis);
                }
            }
            (travel * scale / corners as f32, reaction)
        };
        let command = |x: f32, phase| {
            if tube {
                Input::new(Control::Twist, x.to_degrees(), phase)
            } else {
                Input::travel(x, phase).along(axis)
            }
        };
        // Even at high plastic strain resolve the elastic interval.
        let steps = (peak / elastic * 100.).ceil().max(400.) as usize;
        let mut hold_error = 0_f32;
        let mut return_error = 0_f32;
        let mut last = 0.;
        r.sample(command(0., Phase::Drive), 0., false);
        for i in 1..=steps + 300 {
            let (x, phase) = if i < steps {
                (peak * ramp(i, steps), Phase::Drive)
            } else if i <= steps + 100 {
                (peak, Phase::Hold)
            } else {
                (
                    peak - 0.5 * elastic * ramp(i - steps - 100, 200),
                    Phase::Return,
                )
            };
            for (j, &(p, _)) in initial.iter().enumerate().skip(corners) {
                let shift = if corners == 1 {
                    x
                } else {
                    x * p.x / initial[end].0.x
                };
                r.grip(
                    j,
                    if tube {
                        glam::Quat::from_axis_angle(axis, shift) * p
                    } else {
                        p + axis * shift
                    },
                );
            }
            r.advance(false);
            let (travel, reaction) = read(&r.s);
            if phase == Phase::Hold {
                hold_error = hold_error.max((reaction / load - 1.).abs());
            }
            if phase == Phase::Return {
                return_error =
                    return_error.max((reaction / load - (1. - (peak - x) / elastic)).abs());
            }
            let mut input = command(x, phase);
            if tube {
                input.reaction_nm = Some(reaction.abs());
            } else {
                input = input.with_reaction(reaction);
            }
            r.sample(input, travel, false);
            last = travel;
        }
        r.band("Held load error", hold_error * 100., 0., 2., "%");
        r.band("Unloading curve error", return_error * 100., 0., 2., "%");
        for n in &mut r.s.nodes[corners..] {
            n.flags &= !NODE_IMMOVABLE;
        }
        let mut residual = 0_f32;
        let mut speed = 0_f32;
        let mut free_steps = 0;
        let mut final_value = 0.;
        for i in 1..=600 {
            for n in &mut r.s.nodes[corners..] {
                n.force -= n.vel * (drag_per_s * n.mass);
            }
            r.advance(true);
            let (travel, _) = read(&r.s);
            if r.s.nodes[corners..].iter().all(|n| !n.has(NODE_IMMOVABLE)) {
                free_steps += 1;
            }
            if i > 500 {
                residual = residual.max((travel - expected).abs());
                for n in &r.s.nodes[corners..] {
                    speed = speed.max(n.vel.length());
                }
            }
            r.sample(command(0., Phase::Released), travel, i == 600);
            final_value = travel;
        }
        // Tolerance relative to elastic stroke, never the (often much
        // larger) plastic elongation. A frozen last grip fails by 50%.
        let stroke = elastic * scale;
        r.count("Unconstrained steps", free_steps, 600);
        r.band(
            "Free return",
            last - final_value,
            0.48 * stroke,
            0.52 * stroke,
            unit,
        );
        r.band("Settled position error", residual, 0., 0.02 * stroke, unit);
        r.band(
            "Residual deformation",
            final_value,
            expected - 0.02 * stroke,
            expected + 0.02 * stroke,
            unit,
        );
        r.band("Tail speed", speed, 0., 0.001, "m/s");
        r.count("Breaks", r.broken(), 0);
        r.report
    }
}

pub(super) fn validate(reports: &[Report]) {
    use Phase::*;
    for report in reports {
        let name = report.scene.name;
        let required: &[Phase] = match report.scene.protocol {
            Protocol::Cycle(c) => {
                assert!(reports.iter().any(|r| r.scene.name==c.name && matches!(r.scene.protocol, Protocol::Springback{source,..} if source==name)), "{name} missing recovery test");
                &[Drive]
            }
            Protocol::Springback { source, .. } => {
                assert!(reports.iter().any(|r| r.scene.name == source
                    && matches!(r.scene.protocol,Protocol::Cycle(c) if c.name==name)));
                for label in [
                    "Held load error",
                    "Unloading curve error",
                    "Free return",
                    "Settled position error",
                    "Residual deformation",
                    "Tail speed",
                ] {
                    assert!(
                        report.checks.iter().any(|c| c.label == label),
                        "{name} missing {label}"
                    );
                }
                &[Drive, Hold, Return, Released]
            }
            Protocol::ForceCycle | Protocol::Fasteners => &[Raise, Hold, Lower, Off],
            Protocol::Sudden => {
                assert_eq!(report.phases, [Raise, Hold, Off]);
                &[Raise, Hold, Off]
            }
            Protocol::Stability => &[Drive, Hold, Pulse, Hold, Return, Hold, Released],
            Protocol::Indent => &[Drive, Hold, Released],
            Protocol::Crush => &[Drive, Hold, Return, Hold, Drive, Hold, Released],
            Protocol::Launch => &[Launch, Free],
            Protocol::Rupture => {
                assert!(report.final_breaks > 0, "{name} must actually rupture");
                &[Drive]
            }
        };
        let mut phases = report.phases.iter();
        for phase in required {
            assert!(
                phases.any(|p| p == phase),
                "{name} missing {phase:?} in {:?}",
                report.phases
            );
        }
    }
}

#[test]
fn released_without_a_grip_or_position_command() {
    let mut source = structures::strip(true);
    let run = source.companion.take().unwrap();
    let first = run
        .frames
        .iter()
        .position(|f| f.input.phase == Phase::Released)
        .unwrap();
    let before = &run.frames[first - 1];
    let after = &run.frames[first];
    assert_eq!(before.step + 1, after.step);
    assert_eq!(before.grips, [0, 1]);
    assert!(before.input.reaction_n.unwrap() > 2000.);
    assert!(after.positions[1][0] < before.positions[1][0]);
    for f in &run.frames[first..] {
        assert_eq!(f.grips, [0]);
        assert_eq!(f.input.phase, Phase::Released);
        assert_eq!(f.input.reaction_n, None);
    }
    let silent = structures::strip(false).companion.unwrap();
    assert_eq!(
        serde_json::to_value(&silent.checks).unwrap(),
        serde_json::to_value(&run.checks).unwrap()
    );
}

#[test]
#[should_panic(expected = "missing recovery test")]
fn reject_unpaired_cycle() {
    validate(&[structures::strip(false)]);
}

#[test]
#[should_panic(expected = "missing Released")]
fn reject_controlled_return_as_springback() {
    let mut source = structures::strip(false);
    let mut run = *source.companion.take().unwrap();
    run.phases.pop();
    validate(&[source, run]);
}

#[test]
#[should_panic(expected = "release must remove a grip")]
fn reject_a_release_label_on_a_fixed_grip() {
    let mut rig = Rig::default();
    rig.point(Vec3::ZERO, true);
    rig.point(Vec3::X, true);
    rig.link(0, 1, 100., 0., INF, INF, "test");
    let mut r = rig.start(
        Scene {
            protocol: Protocol::Indent,
            group: "test",
            name: "false release",
            method: "test",
            description: "test",
            signal: "test",
            unit: "mm",
        },
        false,
    );
    r.sample(Input::travel(0., Phase::Hold), 0., false);
    r.sample(Input::travel(0., Phase::Released), 0., true);
}

#[test]
#[should_panic(expected = "missing Settled position error")]
fn reject_a_missing_measurement() {
    let mut source = structures::strip(false);
    let mut run = *source.companion.take().unwrap();
    run.checks.retain(|c| c.label != "Settled position error");
    validate(&[source, run]);
}
