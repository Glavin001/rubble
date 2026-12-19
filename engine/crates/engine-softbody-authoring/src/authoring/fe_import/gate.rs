//! The gate: the written folder reloaded as the solver loads it (`jbeam::load_jbeam`) and
//! linted (`authoring::lint::lint` with no render mesh: its hard rules, the energy bombs, rest
//! penetration and the collision skin's rules, as `vehicle_gen_rig` runs them and more).
//! A coarse car has no render mesh or markers here, so `skin_coverage` and `hardware` are
//! not judged (`-`).

use super::coarse::CoarseCar;
use crate::authoring::lint::{self, Finding, Level};
use engine_softbody::desc::SoftVehicleDesc;

/// The hard rules that need a render mesh or the art's markers, and so are not judged on a
/// coarse car.
pub const NEEDS_RENDER: &[&str] = &["skin_coverage", "hardware"];

/// What the reloaded folder is.
pub struct Gate {
    pub desc: SoftVehicleDesc,
    pub findings: Vec<Finding>,
    /// Hard rules that failed.
    pub hard: usize,
    /// The nodes' mass and the raycast wheels' (kg).
    pub node_kg: f64,
    pub wheel_kg: f64,
    /// ω·h of the loaded springs (`lint::omega_h`).
    pub omega_h: f64,
}

/// Reload `files` (paths and bytes, as [`super::emit::files`] gives them) and lint them.
pub fn gate(cc: &CoarseCar, files: &[(String, Vec<u8>)]) -> Result<Gate, String> {
    let txt: Vec<(String, String)> = files
        .iter()
        .filter(|(p, _)| p.ends_with(".jbeam"))
        .map(|(p, b)| (p.clone(), String::from_utf8_lossy(b).into_owned()))
        .collect();
    let pc = files
        .iter()
        .find(|(p, _)| p.ends_with(".pc"))
        .map(|(_, b)| String::from_utf8_lossy(b).into_owned());
    let refs: Vec<(&str, &str)> = txt.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    let desc = engine_softbody::jbeam::load_jbeam(&refs, pc.as_deref())?;
    let wheel_kg: f64 = desc.wheels.iter().map(|w| w.mass as f64).sum();
    let node_kg: f64 = desc.nodes.iter().map(|n| n.mass as f64).sum();
    // (the lint's mass is the nodes': the expected total less the wheels)
    let ex = lint::Expect {
        mass: Some((cc.expect.total_mass - wheel_kg) as f32),
        markers: Vec::new(),
    };
    let findings = lint::lint(&desc, None, &ex);
    let hard = findings
        .iter()
        .filter(|f| f.hard && f.level == Level::Fail)
        .count();
    let omega_h = lint::omega_h(&desc);
    Ok(Gate {
        desc,
        findings,
        hard,
        node_kg,
        wheel_kg,
        omega_h,
    })
}

impl Gate {
    /// Include node IDs and measured values while the offending intermediate
    /// files are still available. A failed export has no output to inspect.
    pub fn failure_detail(&self) -> String {
        describe(&self.findings)
    }

    /// The counts, mass and step against the coarse car, as text.
    pub fn summary(&self, cc: &CoarseCar) -> String {
        let d = &self.desc;
        let total = self.node_kg + self.wheel_kg;
        format!(
            "loaded: {} nodes ({} in the coarse car), {} beams ({}), {} triangles ({}), {} wheels ({})\n\
             mass: {total:.1} kg ({:.1} on nodes, {:.1} on wheels) against expect {:.1} kg ({:+.2} %); coarse car {:.1} kg\n\
             omega_max*h of the loaded springs {:.3} (lint pass <= {})\n\
             not judged (need a render mesh or markers): {}\n\
             lint: {} hard failures\n",
            d.nodes.len(),
            cc.nodes.len(),
            d.beams.len(),
            cc.beams.len(),
            d.triangles.len(),
            cc.triangles.len(),
            d.wheels.len(),
            cc.wheels.len(),
            self.node_kg,
            self.wheel_kg,
            cc.expect.total_mass,
            100.0 * (total / cc.expect.total_mass - 1.0),
            cc.total_mass(),
            self.omega_h,
            lint::OMEGA_H_PASS,
            NEEDS_RENDER.join(", "),
            self.hard
        )
    }
}

fn describe(findings: &[Finding]) -> String {
    findings
        .iter()
        .filter(|f| f.hard && f.level == Level::Fail)
        .map(|f| {
            let mut message = format!(
                "{} on {} measured {} (expected {})",
                f.rule, f.part, f.value, f.band
            );
            if !f.offenders.is_empty() {
                message.push_str(&format!(" [{}]", f.offenders.join(", ")));
            }
            message
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn rejection_names_only_blocking_findings() {
    let bad = Finding {
        rule: "skin_holes",
        hard: true,
        level: Level::Fail,
        part: "shell".into(),
        value: "one opening".into(),
        band: "zero".into(),
        offenders: vec!["corner".into(), "arch".into()],
    };
    let warning = Finding {
        level: Level::Warn,
        ..bad.clone()
    };
    let soft = Finding {
        hard: false,
        ..bad.clone()
    };
    assert_eq!(
        describe(&[warning, bad, soft]),
        "skin_holes on shell measured one opening (expected zero) [corner, arch]"
    );
}
