//! A fitted coarse car as a vehicle folder, the generated cars' layout: `<name>/<name>.jbeam`
//! (slots and reference nodes), one `.jbeam` per part, `<name>/<name>.pc`, `<name>/crash.json`
//! (zones and gauges) and `files.json` (every path, for the page and `local:` templates).
//!
//! The JBeam is the generator's exporter's (`gen2::export::jbeam_files` on the fitted
//! `gen2::build::Car`), renamed from `gen2` to the car's name as the vehicle-gen designs are.
//! Two things it cannot say are added to its output here, each to its `pressureWheels` or as
//! a section of the body part: each wheel's own raycast mass (a row option, `raycastWheelMass`;
//! the exporter writes one for every wheel) and the driven wheels (a `powertrain` section:
//! an engine and a shaft to each driven wheel, the only thing the loader reads from it).
//! Deterministic: the same coarse car gives the same bytes.

use super::coarse::*;
use super::fit::Fitted;
use crate::authoring::gen2::{crash_zones, export};
use engine_softbody::crash_reference::{Gauge, ZoneMap};
use serde_json::{json, Value};

/// The authors string the exporter writes into the main part.
const AUTHORS: &str = "\"Rubble (generated: engine_softbody_authoring::authoring::gen2)\"";

/// `gen2` names as the car's: paths, part names, the main part and the `.pc`.
fn rename(text: &str, cc: &CoarseCar) -> String {
    let authors = serde_json::to_string(&format!(
        "Rubble fe_import (coarse car format {FORMAT}): {}",
        cc.source
    ))
    .unwrap();
    text.replace(AUTHORS, &authors)
        .replace("gen2_", &format!("{}_", cc.name))
        .replace("\"gen2\"", &format!("\"{}\"", cc.name))
        .replace(
            "Rubble gen2 sedan",
            &format!("Rubble {} (converted)", cc.name),
        )
}

/// Each wheel's row with its own `raycastWheelMass` (a row option overrides the section's).
fn wheel_masses(text: &str, cc: &CoarseCar) -> String {
    let mut out = String::with_capacity(text.len() + 64 * cc.wheels.len());
    for line in text.split_inclusive('\n') {
        let body = line.trim_end_matches('\n');
        let (row, comma) = match body.strip_suffix(',') {
            Some(r) => (r, ","),
            None => (body, ""),
        };
        let wheel = serde_json::from_str::<Value>(row.trim())
            .ok()
            .and_then(|v| {
                let a = v.as_array()?;
                let name = a.first()?.as_str()?;
                if a.get(1)?.as_str()? != format!("wheel_{name}") {
                    return None;
                }
                let w = cc.wheels.iter().find(|w| w.name == name)?;
                Some((a.clone(), w))
            });
        match wheel {
            Some((mut a, w)) => {
                a.push(json!({"raycastWheelMass": export_num(w.mass)}));
                let indent = &row[..row.len() - row.trim_start().len()];
                out += &format!("{indent}{}{comma}\n", Value::Array(a));
            }
            None => out += line,
        }
    }
    out
}

/// Four significant digits, as the exporter writes numbers.
fn export_num(x: f64) -> Value {
    let mag = x.abs().max(1e-9).log10().floor() as i32;
    let q = 10f64.powi(3 - mag);
    json!((x * q).round() / q)
}

/// The body part with a `powertrain` section naming the driven wheels (none: unchanged, and
/// the solver drives the rear axle).
fn powertrain(text: &str, cc: &CoarseCar) -> String {
    let driven: Vec<&CoarseWheel> = cc.wheels.iter().filter(|w| w.driven).collect();
    let Some(cut) = text.rfind("\n}\n}") else {
        return text.to_string();
    };
    if driven.is_empty() {
        return text.to_string();
    }
    let mut rows = vec![
        json!(["type", "name", "inputName", "inputIndex"]),
        json!(["combustionEngine", "mainEngine", "dummy", 0]),
    ];
    for w in &driven {
        rows.push(json!(["shaft", format!("shaft_{}", w.name), "mainEngine", 1, {"connectedWheel": w.name}]));
    }
    let list: Vec<String> = rows.iter().map(|r| format!("      {r}")).collect();
    format!(
        "{},\n    \"powertrain\": [\n{}\n    ]{}",
        &text[..cut],
        list.join(",\n"),
        &text[cut..]
    )
}

/// `crash.json`: each node's zone (its own, else its part's) as the fewest name prefixes
/// (`crash_zones::prefixes`, the generator's rule), and the gauges as given.
pub fn zone_map(cc: &CoarseCar) -> ZoneMap {
    let zone_of = |n: &CoarseNode| {
        n.zone.unwrap_or_else(|| {
            cc.parts
                .iter()
                .find(|p| p.name == n.part)
                .map(|p| p.zone)
                .unwrap()
        })
    };
    let named: Vec<(String, engine_vehiclegen::crash::Zone)> = cc
        .nodes
        .iter()
        .map(|n| (n.name.clone(), zone_of(n)))
        .collect();
    ZoneMap {
        parts: crash_zones::prefixes(&named)
            .into_iter()
            .map(|(p, z)| (p, crash_zones::section(z)))
            .collect(),
        gauges: cc
            .gauges
            .iter()
            .map(|g| Gauge {
                name: g.name.clone(),
                a: g.a.clone(),
                b: g.b.clone(),
            })
            .collect(),
    }
}

/// The folder's files (path relative to the output directory, bytes), `files.json` last.
pub fn files(cc: &CoarseCar, f: &Fitted) -> Vec<(String, Vec<u8>)> {
    files_with(cc, f, None)
}

/// [`files`] with a bound visual mesh ([`super::bind`]): its flexbody rows in each part, the
/// render model `<name>/<name>.glb` and its skins `<name>/<name>.rskin`, as the generated
/// cars' folders have them (what the lab page and the native tools load).
pub fn files_with(cc: &CoarseCar, f: &Fitted, visual: Option<&super::bind::Bound>) -> Vec<(String, Vec<u8>)> {
    files_with_contact(cc, f, visual, export::ContactProfile::Default)
}

pub(super) fn files_with_contact(
    cc: &CoarseCar,
    f: &Fitted,
    visual: Option<&super::bind::Bound>,
    profile: export::ContactProfile,
) -> Vec<(String, Vec<u8>)> {
    let body = format!("{}/{}_body.jbeam", cc.name, cc.name);
    let flex = visual.map_or(&[][..], |v| &v.flex[..]);
    let mut out: Vec<(String, Vec<u8>)> = export::jbeam_files_with_contact(&f.rig.car, flex, &[], profile)
        .into_iter()
        .map(|(p, t)| {
            let p = p.replace("gen2", &cc.name);
            let mut t = rename(&t, cc);
            if p == body {
                t = powertrain(&wheel_masses(&t, cc), cc);
            }
            (p, t.into_bytes())
        })
        .collect();
    let zones = serde_json::to_vec_pretty(&zone_map(cc)).expect("a zone map serialises");
    out.push((format!("{}/{}", cc.name, crash_zones::FILE), zones));
    if let Some(v) = visual {
        out.push((format!("{}/{}", cc.name, super::bind::glb_file(cc)), crate::glb::write(&v.glb)));
        out.push((format!("{}/{}", cc.name, super::bind::skin_file(cc)), v.skin.encode()));
    }
    let list: Vec<&str> = out.iter().map(|(p, _)| p.as_str()).collect();
    let index = serde_json::to_string(&list).unwrap();
    out.push(("files.json".into(), index.into_bytes()));
    out
}

/// The `.pc` path inside the folder (for `local:<folder>/<pc>`).
pub fn pc_path(cc: &CoarseCar) -> String {
    format!("{}/{}.pc", cc.name, cc.name)
}
