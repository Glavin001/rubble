//! Small structural tests. The optional viewer consumes snapshots from this
//! very run. With no RUBBLE_LAB_OUT the test writes no files and keeps no frames.
mod assemblies;
mod guides;
mod input;
use input::{Control, Input, Phase};
mod joints;
mod materials;
mod recovery;
use recovery::{Cycle, Protocol};
mod rupture;
mod sections;
mod structures;

use crate::invariants_common::{jplain, node, system};
use engine_softbody::explicit_beams::{Beam, ExplicitBeams, NODE_IMMOVABLE, STEP};
use glam::Vec3;
use serde::Serialize;

const INF: f32 = f32::INFINITY;

#[derive(Default)]
struct Rig {
    points: Vec<(Vec3, bool)>,
    beams: Vec<Beam>,
    roles: Vec<&'static str>,
    faces: Vec<[usize; 3]>,
}

impl Rig {
    fn point(&mut self, pos: Vec3, fixed: bool) -> usize {
        self.points.push((pos, fixed));
        self.points.len() - 1
    }

    // The perfect-plastic cap makes the reference plateau independent of
    // hardening. A brittle link has infinite yield and finite breaking load.
    fn link(
        &mut self,
        a: usize,
        b: usize,
        k: f32,
        c: f32,
        proof: f32,
        limit: f32,
        role: &'static str,
    ) {
        let rest = self.points[a].0.distance(self.points[b].0);
        assert!(rest > 0. && a != b);
        let mut beam = jplain(a as u32, b as u32, k, c, rest, proof, limit);
        beam.limit_k = proof;
        self.beams.push(beam);
        self.roles.push(role);
    }

    fn start(self, scene: Scene, record: bool) -> Run {
        let nodes = self
            .points
            .into_iter()
            .map(|(p, fixed)| node(p, 1., if fixed { NODE_IMMOVABLE } else { 0 }))
            .collect();
        let solver = system(nodes, self.beams);
        Run::new(scene, solver, self.roles, self.faces, record)
    }
}

#[derive(Serialize)]
struct Scene {
    protocol: Protocol,
    group: &'static str,
    name: &'static str,
    method: &'static str,
    description: &'static str,
    signal: &'static str,
    unit: &'static str,
}

// Cumulative work across the whole world. Differencing adjacent samples
// gives a single step only when both steps were actually recorded.
#[derive(Serialize)]
struct ContactSample {
    #[serde(skip_serializing_if = "Option::is_none")]
    loss: Option<serde_json::Value>,
    work_j: f64,
    zones: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    intersections: Option<usize>,
}

#[derive(Serialize)]
struct Frame {
    #[serde(skip_serializing_if = "Option::is_none")]
    contact: Option<ContactSample>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sheet: Option<rupture::Skin>,
    input: Input,
    step: usize,
    value: f32,
    positions: Vec<[f32; 3]>,
    grips: Vec<usize>,
    // Stored as indices. No thresholding of pixels to infer a rupture.
    yielded: Vec<usize>,
    broken: Vec<usize>,
    // Open compression stops carry no load. Drawing a link across the
    // gap would suggest a tether, especially after the latch has failed.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    slack: Vec<usize>,
}

#[derive(Serialize)]
struct Check {
    label: &'static str,
    value: f32,
    min: f32,
    max: f32,
    unit: &'static str,
    pass: bool,
}

#[derive(Serialize)]
struct Report {
    #[serde(skip)]
    companion: Option<Box<Report>>,
    #[serde(skip)]
    phases: Vec<Phase>,
    #[serde(skip)]
    final_breaks: usize,
    scene: Scene,
    #[serde(skip)]
    node_count: usize,
    links: Vec<(usize, usize, &'static str)>,
    faces: Vec<[usize; 3]>,
    frames: Vec<Frame>,
    checks: Vec<Check>,
}

struct Run {
    contact: Option<ContactSample>,
    sheet: Option<rupture::Skin>,
    s: ExplicitBeams,
    report: Report,
    record: bool,
    tick: usize,
    // A brittle break can drop the reaction in a single step. Save both
    // sides of a state change as well as the highest absolute signal.
    last_grips: Option<usize>,
    pending: Option<Frame>,
    peak: Option<Frame>,
}

impl Run {
    fn new(
        scene: Scene,
        s: ExplicitBeams,
        roles: Vec<&'static str>,
        faces: Vec<[usize; 3]>,
        record: bool,
    ) -> Self {
        assert_eq!(s.beams.len(), roles.len());
        let links = s
            .beams
            .iter()
            .zip(roles.iter().copied())
            .map(|(b, role)| (b.a as usize, b.b as usize, role))
            .collect();
        let companion = match scene.protocol {
            Protocol::Cycle(c) => Some(Box::new(c.run(&s, &roles, &faces, record))),
            _ => None,
        };
        let report = Report {
            companion,
            phases: vec![],
            final_breaks: 0,
            scene,
            node_count: s.nodes.len(),
            links,
            faces,
            frames: vec![],
            checks: vec![],
        };
        Self {
            s,
            report,
            record,
            tick: 0,
            sheet: None,
            contact: None,
            last_grips: None,
            pending: None,
            peak: None,
        }
    }

    // Weightless bench. For free DOFs the node pass consumes the last
    // reaction before the gravity term is cleared for the next force pass.
    // For a prescribed test all nodes are grips, so only evaluate the law.
    fn advance(&mut self, dynamic: bool) {
        if dynamic {
            self.s.step_nodes();
        }
        for n in &mut self.s.nodes {
            n.force = Vec3::ZERO;
        }
        self.s.step_rest();
        self.tick += 1;
    }

    fn grip(&mut self, i: usize, pos: Vec3) {
        let n = &mut self.s.nodes[i];
        assert!(n.has(NODE_IMMOVABLE));
        n.vel = (pos - n.pos) / STEP;
        n.pos = pos;
    }

    fn sample(&mut self, input: Input, value: f32, last_frame: bool) {
        assert!(
            value.is_finite()
                && self
                    .s
                    .nodes
                    .iter()
                    .all(|n| n.pos.is_finite() && n.vel.is_finite() && n.force.is_finite())
                && self
                    .s
                    .beams
                    .iter()
                    .all(|b| b.rest.is_finite() && b.force.is_finite()),
            "{} non-finite step {}",
            self.report.scene.name,
            self.tick
        );
        if last_frame {
            self.report.final_breaks = self.broken();
        }
        let held = self
            .s
            .nodes
            .iter()
            .filter(|n| n.has(NODE_IMMOVABLE))
            .count();
        if input.phase == Phase::Released {
            let previous = self
                .last_grips
                .expect("a release needs a loaded predecessor");
            if self.report.phases.last() != Some(&Phase::Released) {
                assert!(held < previous, "release must remove a grip");
            } else {
                assert_eq!(held, previous, "the specimen was regripped");
            }
            assert!(
                input.amount == 0. && input.reaction_n.is_none() && input.reaction_nm.is_none()
            );
        }
        self.last_grips = Some(held);
        if self.report.phases.last() != Some(&input.phase) {
            self.report.phases.push(input.phase);
        }
        if !self.record {
            return;
        }
        let grips = self
            .s
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.has(NODE_IMMOVABLE))
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        let ids = |f: fn(&Beam) -> bool| -> Vec<usize> {
            self.s
                .beams
                .iter()
                .enumerate()
                .filter(|(_, b)| f(b))
                .map(|(i, _)| i)
                .collect()
        };
        let frame = Frame {
            sheet: self.sheet.take(),
            contact: self.contact.take(),
            input,
            step: self.tick,
            value,
            grips,
            positions: self.s.nodes.iter().map(|n| n.pos.to_array()).collect(),
            yielded: ids(|b| b.rest != b.rest0),
            broken: ids(|b| b.broken),
            slack: self
                .s
                .beams
                .iter()
                .enumerate()
                .filter_map(|(i, b)| {
                    if b.kind != engine_softbody::explicit_beams::ExplicitKind::JbeamSupport
                        || b.broken
                    {
                        return None;
                    }
                    let length = self.s.nodes[b.a as usize]
                        .pos
                        .distance(self.s.nodes[b.b as usize].pos);
                    (length > b.rest).then_some(i)
                })
                .collect(),
        };
        let saved = &mut self.report.frames;
        let changed = saved.last().is_some_and(|prev| {
            prev.input.phase != frame.input.phase
                || (frame.input.phase == Phase::Hold
                    && frame.input.amount != prev.input.amount
                    && frame.input.kind == Control::Force)
                || prev.grips != frame.grips
                || prev.slack != frame.slack
                || prev.broken != frame.broken
                || prev.yielded != frame.yielded
        });
        if let Some(prev) = self.pending.take() {
            if changed {
                saved.push(prev);
            } else if self
                .peak
                .as_ref()
                .map_or(true, |p| prev.value.abs() > p.value.abs())
            {
                self.peak = Some(prev);
            }
        }
        if changed
            || frame.sheet.is_some()
            || frame.contact.is_some()
            || last_frame
            || self.tick % 20 == 0
            || (matches!(self.report.scene.protocol, Protocol::Springback { .. })
                && input.phase == Phase::Released
                && self.tick % 2 == 0)
        {
            saved.push(frame);
        } else {
            self.pending = Some(frame);
        }
        if last_frame {
            if let Some(peak) = self.peak.take() {
                if saved.iter().all(|f| f.value.abs() < peak.value.abs()) {
                    saved.insert(saved.partition_point(|f| f.step < peak.step), peak);
                }
            }
        }
    }

    fn broken(&self) -> usize {
        self.s.beams.iter().filter(|b| b.broken).count()
    }

    fn band(&mut self, label: &'static str, value: f32, min: f32, max: f32, unit: &'static str) {
        assert!(value.is_finite() && min.is_finite() && max.is_finite() && min <= max);
        let pass = (min..=max).contains(&value);
        self.report.checks.push(Check {
            label,
            value,
            min,
            max,
            unit,
            pass,
        });
    }

    fn count(&mut self, label: &'static str, value: usize, target: usize) {
        self.band(label, value as f32, target as f32, target as f32, "");
    }
}

fn ramp(i: usize, steps: usize) -> f32 {
    let t = i.min(steps) as f32 / steps as f32;
    t * t * (3. - 2. * t)
}

#[test]
fn recording_preserves_the_step_before_rupture() {
    // The five ties release together around step 75, between regular frames.
    let recorded = structures::pane(true, true);
    let silent = structures::pane(false, true);
    assert!(silent.frames.is_empty());
    assert_eq!(
        serde_json::to_value(&recorded.checks).unwrap(),
        serde_json::to_value(&silent.checks).unwrap()
    );
    let frames = recorded.frames;
    assert_eq!(frames[0].step, 0);
    assert_eq!(frames.last().unwrap().step, 1000);
    assert!(frames.windows(2).all(|w| w[0].step < w[1].step));
    let rupture = frames.windows(2).find(|w| !w[1].broken.is_empty()).unwrap();
    assert_eq!(rupture[0].step + 1, rupture[1].step);
    assert!(rupture[0].broken.is_empty());
    assert!(rupture[0].value > rupture[1].value);
}

#[test]
fn specimen_matrix() {
    let out = std::env::var_os("RUBBLE_LAB_OUT").map(std::path::PathBuf::from);
    let record = out.is_some();
    let mut reports = vec![
        structures::strip(record),
        structures::pane(record, false),
        structures::pane(record, true),
        structures::support(record),
        structures::column(record, false),
        structures::column(record, true),
        structures::wall(record, false),
        structures::wall(record, true),
        joints::bolt(record),
        joints::peel(record, 4),
        joints::peel(record, 7),
        joints::hinge(record),
        joints::latch(record),
    ];
    reports.extend(assemblies::cases(record));
    reports.extend(materials::cases(record));
    reports.extend(sections::cases(record));
    reports.extend(rupture::cases(record));
    let recovery = reports
        .iter_mut()
        .filter_map(|r| r.companion.take().map(|c| *c))
        .collect::<Vec<_>>();
    reports.extend(recovery);
    recovery::validate(&reports);
    let guides = guides::checked(&reports);
    let mut failures = Vec::new();
    for report in &reports {
        assert!(!report.checks.is_empty());
        for c in &report.checks {
            let line = format!(
                "{} / {} = {:.5} {} [{}, {}]",
                report.scene.name, c.label, c.value, c.unit, c.min, c.max
            );
            if !c.pass {
                failures.push(line.clone());
            }
            println!("{} {line}", if c.pass { "PASS" } else { "FAIL" });
        }
    }
    let backend = "Rubble CPU reference";
    let data = record.then(|| serde_json::json!({
        "previousSeam":rupture::previous_seam(), "schema": 1, "step_s": STEP,
        "backend":backend, "cases": reports, "guides": guides
    }));
    use crate::invariants_common::{chain, cpu, lab};
    lab::run_with(&cpu, backend, data, chain::cases(&cpu, record));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
