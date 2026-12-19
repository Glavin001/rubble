//! Independent section solutions, loading paths and error budgets in docs/lab-sections.md.
use super::*;
mod punch;

pub(super) fn cases(record: bool) -> Vec<Report> {
    vec![
        warren(record, 4, Vec3::NEG_Y, 40.),
        warren_path(record, 4, Vec3::NEG_Y, 40., true),
        membrane(record, STEEL, 2, 200, false, 1.),
        membrane(record, ALUMINIUM, 2, 200, true, 1.),
        crush_box(record, 1, 0.),
        crush_box(record, 2, 1.),
        punch::dent(record, 0.002, false, 1.),
        punch::dent(record, 0.03, false, 1.),
        punch::dent(record, 0.03, true, -1.),
    ]
}

// The variants use the same checks as the recorded specimens, including
// material/geometry changes that require a different force prediction.
#[test]
fn section_controls() {
    for report in [
        warren(false, 8, Vec3::NEG_Y, 40.),
        warren(false, 8, Vec3::Z, 65.),
        membrane(false, STEEL, 2, 100, false, 1.),
        membrane(false, STEEL, 4, 200, false, 1.),
        membrane(false, ALUMINIUM, 1, 200, true, 1.),
        membrane(false, ALUMINIUM, 2, 400, true, 1.),
        membrane(false, ALUMINIUM, 4, 100, false, -1.),
        membrane(false, STEEL, 1, 400, true, -1.),
        crush_box(false, 2, 0.),
        crush_box(false, 2, -1.),
    ] {
        for c in report
            .checks
            .iter()
            .chain(report.companion.iter().flat_map(|run| &run.checks))
        {
            assert!(
                c.pass,
                "{} / {} = {} [{}, {}]",
                report.scene.name, c.label, c.value, c.min, c.max
            );
        }
    }
}

// Midpoint load on a pin-jointed parallel-chord truss. The vertical hanger
// allows horizontal motion to first order. Subtract its settlement.
fn warren(record: bool, n: usize, down: Vec3, load: f32) -> Report {
    warren_path(record, n, down, load, false)
}

fn warren_path(record: bool, n: usize, down: Vec3, load: f32, sudden: bool) -> Report {
    const EA: f32 = 100_000.;
    const H: f32 = 0.16;
    const L: f32 = 1.;
    let pitch = L / n as f32;
    let diagonal = H.hypot(pitch * 0.5);
    let mut rig = Rig::default();
    let top: Vec<_> = (0..=n)
        .map(|i| rig.point(Vec3::X * (i as f32 * pitch - L / 2.), i == 0))
        .collect();
    let bottom: Vec<_> = (0..n)
        .map(|i| {
            rig.point(
                Vec3::X * ((i as f32 + 0.5) * pitch - L / 2.) + down * H,
                false,
            )
        })
        .collect();
    let hanger = rig.point(Vec3::X * (L / 2.) - down * 0.2, true);
    let mut bar = |a: usize, b: usize, role| {
        let k = EA / rig.points[a].0.distance(rig.points[b].0);
        rig.link(a, b, k, k * 0.00015, INF, INF, role);
    };
    for i in 0..n {
        bar(top[i], top[i + 1], "top chord");
        bar(top[i], bottom[i], "web");
        bar(bottom[i], top[i + 1], "web");
        if i > 0 {
            bar(bottom[i - 1], bottom[i], "bottom chord");
        }
    }
    bar(top[n], hanger, "hanger");
    let mut r = rig.start(Scene {
        protocol: if sudden { Protocol::Sudden } else { Protocol::ForceCycle },
        group: "Sections",
        name: if sudden {"Warren truss · sudden release"} else {"Warren truss"},
        method: "Free nodes · unit load method",
        description:"A central load bends the truss. Measure sag relative to its supports, check both reactions and unload.",
        signal:"Midspan sag",unit:"mm",
    }, record);
    // Sum of N² l/(EA) for a unit midpoint load. The first term
    // includes the finite chord pitch. The second is web shear.
    let sag = load
        * (L.powi(3) * (1. + 0.5 / (n * n) as f32) / 24. + n as f32 * diagonal.powi(3) / 2.)
        / (EA * H * H);
    let mut error = [0_f32; 3];
    let steps = 4400_usize;
    r.sample(Input::force(down, 0., Phase::Raise), 0., false);
    let end = if sudden { 18800 } else { 2 * steps };
    let mut rebound = 0_f32;
    for i in 1..=end {
        let t = if sudden && i > 4800 {
            0.
        } else {
            (i.min(2 * steps - i) as f32 / 4000.).min(1.)
        };
        let fraction = t * t * t * (10. + t * (6. * t - 15.));
        r.s.nodes[top[n / 2]].force += down * (load * fraction);
        r.advance(true);
        let nodes = &r.s.nodes;
        let deflection = down.dot(nodes[top[n / 2]].pos - nodes[top[n]].pos * 0.5);
        if i.abs_diff(steps) <= 200 {
            error[0] = error[0].max((deflection / sag - 1.).abs());
            for id in [0, hanger] {
                error[1] = error[1].max((down.dot(nodes[id].force) * 2. / load - 1.).abs());
            }
        }
        if sudden && i > 4800 {
            rebound = rebound.max(-deflection / sag);
        }
        if i > end - 200 {
            error[2] = error[2].max((deflection / sag).abs());
        }
        let phase = if i == end || (sudden && i > 4800) {
            Phase::Off
        } else if t >= 1. {
            Phase::Hold
        } else if i < steps {
            Phase::Raise
        } else {
            Phase::Lower
        };
        r.sample(
            Input::force(down, load * fraction, phase),
            deflection * 1000.,
            i == end,
        );
    }
    if sudden {
        // A supported elastic truss should reverse after a step removal.
        // Passive damping and energy conservation bound its excursion.
        r.band("Opposite excursion", rebound, 0.5, 1.01, "× loaded sag");
    }
    r.band("Loaded sag error", 100. * error[0], 0., 2., "%");
    r.band("Worst support reaction error", 100. * error[1], 0., 2., "%");
    r.band(
        "Residual sag relative to load",
        100. * error[2],
        0.,
        2.,
        "%",
    );
    r.count("Breaks", r.broken(), 0);
    r.report
}

#[derive(Clone, Copy)]
struct Sheet {
    g: f32,
    yield_stress: f32,
    gauge: f32,
}
const STEEL: Sheet = Sheet {
    g: 80e9,
    yield_stress: 120e6,
    gauge: 0.001,
};
const ALUMINIUM: Sheet = Sheet {
    g: 26e9,
    yield_stress: 75e6,
    gauge: 0.0016,
};

// Constant-shear patch test. A square tube has four such patches per
// bay. All positions are prescribed, all reactions come from the beam pass.
fn membrane(
    record: bool,
    material: Sheet,
    n: usize,
    steps: usize,
    tube: bool,
    sign: f32,
) -> Report {
    let Sheet {
        g,
        yield_stress,
        gauge,
    } = material;
    let (b, l) = (0.12_f32, 0.24_f32);
    let h = l / n as f32;
    let s = h.hypot(b);
    let k = g * gauge * s * s / (2. * h * b);
    let proof = yield_stress * gauge * s / 2.;
    let gamma = yield_stress / g;
    let (yield_load, travel, unit) = if tube {
        (2. * b * b * gauge * yield_stress, 2. * l * gamma / b, "N·m")
    } else {
        (b * gauge * yield_stress, l * gamma, "N")
    };
    let mut rig = Rig::default();
    let corners = if tube { 4 } else { 2 };
    let sides = if tube { 4 } else { 1 };
    for i in 0..=n {
        for j in 0..corners {
            let y = if j == 0 || j == 3 { -b / 2. } else { b / 2. };
            let z = if !tube {
                0.
            } else if j < 2 {
                -b / 2.
            } else {
                b / 2.
            };
            rig.point(Vec3::new(h * i as f32, y, z), true);
        }
    }
    for i in 0..n {
        for j in 0..sides {
            let a = i * corners + j;
            let c = i * corners + (j + 1) % corners;
            rig.link(a, c + corners, k, 0., proof, INF, "shear");
            rig.link(c, a + corners, k, 0., proof, INF, "shear");
            rig.faces
                .extend([[a, c, c + corners], [a, c + corners, a + corners]]);
        }
    }
    let initial = rig.points.clone();
    let mut r = rig.start(Scene {
        protocol: Protocol::Cycle(Cycle::section(tube, sign, travel, yield_load)),
        group: "Sections",
        name: if tube {"Torsion tube"} else {"Shear panel"},
        method:"Prescribed strain · membrane",
        description:if tube{"Twist a thin square tube to twice first yield, then drive it back to the predicted residual angle with all positions prescribed. Aluminium-like ideal plastic law."}else{"Shear a steel-like sheet to twice first yield, then unload to the predicted permanent set."},
        signal:if tube{"End torque"}else{"End shear"},unit,
    },record);
    let mut first = None;
    let mut work = 0.;
    let mut prev = 0.;
    let mut prior_positions = Vec::with_capacity(initial.len());
    let command = |fraction: f32, phase| {
        if tube {
            Input::new(Control::Twist, (travel * fraction).to_degrees(), phase)
        } else {
            Input::travel(travel * fraction, phase)
        }
    };
    r.sample(command(0., Phase::Drive), 0., false);
    for i in 1..=3 * steps {
        let fraction = i.min(4 * steps - i) as f32 / steps as f32;
        prior_positions.clear();
        prior_positions.extend(r.s.nodes.iter().map(|n| (n.pos, n.force)));
        for (id, &(p, _)) in initial.iter().enumerate() {
            let shift = sign * travel * fraction * p.x / l;
            r.grip(
                id,
                if tube {
                    glam::Quat::from_rotation_x(shift) * p
                } else {
                    p + Vec3::Y * shift
                },
            );
        }
        r.advance(false);
        let reaction = -sign
            * r.s.nodes[n * corners..]
                .iter()
                .map(|p| {
                    if tube {
                        p.pos.cross(p.force).x
                    } else {
                        p.force.y
                    }
                })
                .sum::<f32>();
        if first.is_none() && r.s.beams.iter().any(|b| b.rest != b.rest0) {
            first = Some(fraction);
        }
        if i == steps / 2 {
            r.band(
                "Half-yield reaction",
                reaction,
                0.495 * yield_load,
                0.505 * yield_load,
                unit,
            );
        }
        if i == 2 * steps {
            r.band(
                "Plastic reaction",
                reaction,
                0.99 * yield_load,
                1.01 * yield_load,
                unit,
            );
        }
        // Sum all prescribed reactions, including any finite-strain
        // contribution at interior stations.
        for (node, &(pos, force)) in r.s.nodes.iter().zip(&prior_positions) {
            work -= 0.5 * (node.pos - pos).dot(force + node.force);
        }
        prev = reaction;
        r.sample(
            command(
                fraction,
                if i <= 2 * steps {
                    Phase::Drive
                } else {
                    Phase::Return
                },
            ),
            reaction,
            i == 3 * steps,
        );
    }
    r.band(
        "First yield strain / prediction",
        first.unwrap_or(0.),
        0.99,
        1.01,
        "",
    );
    r.band(
        "Reaction at predicted set",
        prev.abs(),
        0.,
        0.01 * yield_load,
        unit,
    );
    let expected = yield_load * travel;
    r.band(
        "Net input work",
        work,
        expected * 0.99,
        expected * 1.01,
        "J",
    );
    r.report
}

// Load a four-chord crush cell in series with a stronger elastic section.
// Each chord has a free 1 kg junction. Subdivide only the elastic section
// (same aggregate k and c). A tilted platen adds a known elastic couple.
fn crush_box(record: bool, parts: usize, tilt: f32) -> Report {
    use engine_softbody::desc::{BeamKind, JbeamBeam, SoftBeam, SoftNode, SoftVehicleDesc};
    use engine_softbody::explicit_beams::JbeamWheels;
    use engine_softbody::explicit_crush::{cell_id, CrushLaw};
    let mut desc = SoftVehicleDesc {
        name: "Crush box".into(),
        ..Default::default()
    };
    let mut roles = Vec::new();
    let end = parts + 1;
    let side = |j: usize| if j < 2 { 1. } else { -1. };
    for i in 0..=end {
        let z = if i == 0 {
            0.
        } else {
            0.2 + 0.2 * (i - 1) as f32 / parts as f32
        };
        for j in 0..4 {
            desc.nodes.push(SoftNode {
                name: format!("n{i}-{j}"),
                position: [0.06 * side(j), if j % 2 == 0 { 0.04 } else { -0.04 }, z],
                mass: 1.,
                collision: false,
                fixed: i == 0 || i == end,
                ..Default::default()
            });
            if i == end {
                continue;
            }
            let (spring, damp, peak, crush, role) = if i == 0 {
                (
                    100_000.,
                    0.,
                    1200.,
                    Some(CrushLaw {
                        plateau: 600.,
                        drop: 0.03,
                        min_rest: 0.04,
                        tension: 4000.,
                        cell: cell_id("front"),
                        moment: [500., 500.],
                    }),
                    "crush chord",
                )
            } else {
                (
                    400_000. * parts as f32,
                    80. * parts as f32,
                    4000.,
                    None,
                    "support",
                )
            };
            let a = (4 * i + j) as u32;
            desc.beams.push(SoftBeam {
                a,
                b: a + 4,
                kind: BeamKind::Normal,
                spring,
                damp,
                deform: peak,
                strength: INF,
                jbeam: Some(JbeamBeam {
                    deform: peak,
                    deform_limit: 0.73,
                    crush,
                    ..Default::default()
                }),
                ..Default::default()
            });
            roles.push(role);
        }
    }
    let s = ExplicitBeams::from_desc_jbeam_with(
        &desc,
        JbeamWheels::Raycast,
        Vec3::ZERO,
        Vec3::ZERO,
        crate::invariants_common::exact(),
    )
    .unwrap()
    .0;
    let mut r = Run::new(Scene {
        protocol: Protocol::Crush,
        group:"Sections",
        name:if tilt==0.{"Crush box · axial"}else{"Crush box · tilted platen"},
        method:"Free junctions · CPU crush cell",
        description:"Compress four coupled chords against a stronger support. Pass peak load, soften, unload from the plateau and reload.",
        signal:"Platen reaction",unit:"N"
    },s,roles,vec![],record);
    let mut work = 0_f32;
    let mut peak = 0_f32;
    let mut force_error = 0_f32;
    let mut set_error = 0_f32;
    let mut moment_error = 0_f32;
    r.sample(Input::new(Control::Stroke, 0., Phase::Drive), 0., false);
    // Stroke (mm), expected mean chord load (N), permanent set (mm),
    // relative platen tilt. No junction is prescribed.
    let path = [
        (11.25, 900., 0., 1.),
        (26.25, 900., 15., 1.),
        (67.5, 600., 60., 1.),
        (60., 0., 60., 0.),
        (67.5, 600., 60., 1.),
        (60., 0., 60., 0.),
    ];
    for (phase, (stroke, target, set, bias)) in path.into_iter().enumerate() {
        let start = std::array::from_fn::<_, 4, _>(|j| r.s.nodes[j].pos);
        for i in 1..=900 {
            let mut travel = [0.; 4];
            for j in 0..4 {
                let mut p = start[j];
                p.z += ramp(i, 500) * ((stroke + tilt * side(j) * 1.25 * bias) * 0.001 - p.z);
                travel[j] = p.z - r.s.nodes[j].pos.z;
                work -= 0.5 * travel[j] * r.s.nodes[j].force.z;
                r.grip(j, p);
            }
            r.advance(true);
            let mut reaction = 0.;
            let mut moment = 0.;
            for (j, dz) in travel.iter().enumerate() {
                let f = -r.s.nodes[j].force.z;
                work += 0.5 * dz * f;
                reaction += f;
                moment += r.s.nodes[j].pos.x * f;
                if i > 800 {
                    let expected = target + tilt * side(j) * 100. * bias;
                    force_error = force_error
                        .max((f - expected).abs())
                        .max((r.s.nodes[4 * end + j].force.z - expected).abs());
                    let b = &r.s.beams[j];
                    set_error = set_error.max(((b.rest0 - b.rest) * 1000. - set).abs());
                }
            }
            if i > 800 {
                moment_error = moment_error.max((moment - tilt * 24. * bias).abs());
            }
            peak = peak.max(reaction);
            let mean = r.s.nodes[..4].iter().map(|n| n.pos.z).sum::<f32>() * 250.;
            let stage = if i >= 500 {
                Phase::Hold
            } else if phase > 0 && stroke < path[phase - 1].0 {
                Phase::Return
            } else {
                Phase::Drive
            };
            r.sample(Input::new(Control::Stroke, mean, stage), reaction, false);
        }
        if phase == 3 {
            r.band("First-cycle work", work, 178.2, 181.8, "J");
            work = 0.;
        }
    }
    r.band("Peak reaction", peak, 4752., 4848., "N");
    r.band("Worst chord or support error", force_error, 0., 6., "N");
    r.band("Platen moment error", moment_error, 0., 0.24, "N·m");
    r.band("Permanent set error", set_error, 0., 0.075, "mm");
    r.band("Reload cycle work", work, -0.01, 0.09, "J");
    r.count(
        "Yielded supports",
        r.s.beams[4..].iter().filter(|b| b.rest != b.rest0).count(),
        0,
    );
    release_crush_box(r)
}

fn release_crush_box(mut r: Run) -> Report {
    // Reload inside the elastic range. Disconnect all four drivers
    // under load. Each chord must find its own permanent stroke.
    for i in 1..=900 {
        let stroke = 0.060 + 0.00375 * ramp(i, 500);
        for j in 0..4 {
            r.grip(j, r.s.nodes[j].pos.with_z(stroke));
        }
        r.advance(true);
        let reaction = -r.s.nodes[..4].iter().map(|n| n.force.z).sum::<f32>();
        r.sample(
            Input::new(
                Control::Stroke,
                stroke * 1000.,
                if i < 500 { Phase::Drive } else { Phase::Hold },
            ),
            reaction,
            false,
        );
    }
    r.band(
        "Load before release",
        -r.s.nodes[..4].iter().map(|n| n.force.z).sum::<f32>(),
        1188.,
        1212.,
        "N",
    );
    for node in &mut r.s.nodes[..4] {
        node.flags &= !NODE_IMMOVABLE;
    }
    let mut error = 0_f32;
    let mut speed = 0_f32;
    for i in 1..=2000 {
        for node in &mut r.s.nodes[..4] {
            // Passive linear dashpot on each unloaded platen corner.
            node.force.z -= 100. * node.vel.z;
        }
        r.advance(true);
        if i > 1800 {
            for node in &r.s.nodes[..4] {
                error = error.max((node.pos.z * 1000. - 60.).abs());
                speed = speed.max(node.vel.length());
            }
        }
        let reaction = -r.s.nodes[..4].iter().map(|n| n.force.z).sum::<f32>();
        r.sample(
            Input::new(Control::Stroke, 0., Phase::Released),
            reaction,
            i == 2000,
        );
    }
    r.band("Free stroke error", error, 0., 0.075, "mm");
    r.band("Tail speed", speed, 0., 0.001, "m/s");
    r.count("Breaks", r.broken(), 0);
    r.report
}

#[test]
fn applied_force_reduces_without_reversing() {
    let run = warren(true, 4, Vec3::NEG_Y, 40.);
    let at = |step| run.frames.iter().find(|f| f.step == step).unwrap().input;
    for (step, phase, amount) in [
        (2000, Phase::Raise, 20.),
        (4000, Phase::Hold, 40.),
        (4800, Phase::Hold, 40.),
        (6800, Phase::Lower, 20.),
        (8800, Phase::Off, 0.),
    ] {
        let input = at(step);
        assert_eq!(
            (input.kind, input.phase, input.amount),
            (Control::Force, phase, amount)
        );
        assert_eq!(input.axis, Some(Vec3::NEG_Y.to_array()));
    }
}

#[test]
fn prescribed_twist_returns_under_control() {
    let run = membrane(true, ALUMINIUM, 2, 200, true, 1.);
    let max = run.frames.iter().find(|f| f.step == 400).unwrap();
    let end = run.frames.last().unwrap();
    assert_eq!(max.input.phase, Phase::Drive);
    assert_eq!(end.input.phase, Phase::Return);
    assert_eq!(max.input.amount, 2. * end.input.amount);
    assert!(end.value.abs() < 0.01 * max.value.abs());
    let corner = |f: &Frame| Vec3::from_array(f.positions[9]).with_x(0.);
    for f in &run.frames {
        assert_eq!(f.input.kind, Control::Twist);
        assert_eq!(f.grips.len(), f.positions.len());
        let a = corner(&run.frames[0]);
        let b = corner(f);
        let angle = a.cross(b).x.atan2(a.dot(b)).to_degrees();
        assert!((angle - f.input.amount).abs() < 0.00001);
    }
}
