//! JBeam triangles and quads (`jbeam-semantics-spec.md` §18, §18.5, §31): the collision and
//! aero triangles of a placed vehicle, with their options. Part of [`crate::jbeam`]'s load.

use crate::desc::{SoftTriangle, SoftVehicleDesc};
use crate::jbeam::{as_f32, expand, JbeamDb, Placed};
use serde_json::{Map, Value};
use std::collections::HashMap;

/// The `triangles` and `quads` rows of `parts` into `desc` (a quad as two triangles).
pub(crate) fn read(
    db: &JbeamDb,
    parts: &[Placed],
    vars: &HashMap<String, f64>,
    ids: &HashMap<String, u32>,
    groups: &HashMap<String, u32>,
    desc: &mut SoftVehicleDesc,
) -> Result<(), String> {
    let node = |f: &Map<String, Value>, k: &str| {
        f.get(k)
            .and_then(Value::as_str)
            .and_then(|n| ids.get(n).copied())
    };
    for (_, f) in expand(db, parts, "triangles", vars) {
        let (Some(a), Some(b), Some(c)) = (node(&f, "id1"), node(&f, "id2"), node(&f, "id3"))
        else {
            continue;
        };
        let collision = f
            .get("triangleType")
            .and_then(Value::as_str)
            .is_none_or(|t| !t.contains("NONCOLLIDABLE"));
        let detach = crate::explicit_tri_detach::parse(
            &f,
            groups,
            &desc.nodes,
            &desc.beams,
            &mut desc.tri_detach_sets,
        )?;
        desc.triangles.push(SoftTriangle {
            nodes: [a, b, c],
            collision,
            bias: tri_bias(&f),
            break_group: tri_group(&f, groups),
            break_sides: 7,
            aero: tri_aero(&f),
            detach,
        });
    }
    for (_, f) in expand(db, parts, "quads", vars) {
        let (Some(a), Some(b), Some(c), Some(d)) = (
            node(&f, "id1"),
            node(&f, "id2"),
            node(&f, "id3"),
            node(&f, "id4"),
        ) else {
            continue;
        };
        let collision = f
            .get("triangleType")
            .and_then(Value::as_str)
            .is_none_or(|t| !t.contains("NONCOLLIDABLE"));
        let (bias, break_group) = (tri_bias(&f), tri_group(&f, groups));
        let detach = crate::explicit_tri_detach::parse(
            &f,
            groups,
            &desc.nodes,
            &desc.beams,
            &mut desc.tri_detach_sets,
        )?;
        for nodes in [[a, b, c], [a, c, d]] {
            desc.triangles.push(SoftTriangle {
                nodes,
                collision,
                bias,
                break_group,
                break_sides: 7,
                aero: tri_aero(&f),
                detach,
            });
        }
    }

    Ok(())
}

/// A triangle row's aerodynamic fields [T]: `dragCoef` (default 100), `liftCoef`
/// (default `dragCoef`), `stallAngle` (default 0.58 rad), `skinDragCoef` (default 0).
fn tri_aero(f: &Map<String, Value>) -> [f32; 4] {
    let g = |k: &str| f.get(k).and_then(as_f32);
    let drag = g("dragCoef").unwrap_or(100.0).max(0.0);
    [
        drag,
        // Negative: the lift reversed (spoilers' downforce).
        g("liftCoef").unwrap_or(drag),
        g("stallAngle")
            .unwrap_or(0.58)
            .clamp(0.0, std::f32::consts::FRAC_PI_2),
        g("skinDragCoef").unwrap_or(0.0).max(0.0),
    ]
}

/// A triangle's `externalCollisionBias` (m, ≥ 0).
fn tri_bias(f: &Map<String, Value>) -> f32 {
    f.get("externalCollisionBias")
        .and_then(as_f32)
        .filter(|b| b.is_finite())
        .unwrap_or(0.0)
        .max(0.0)
}

/// A triangle's `breakGroup` (a string, or a table of them: the first) as the
/// beams' group index; 0 when no beam has that group.
fn tri_group(f: &Map<String, Value>, groups: &HashMap<String, u32>) -> u32 {
    let name = match f.get("breakGroup") {
        Some(Value::String(s)) => Some(s.as_str()),
        Some(Value::Array(a)) => a.first().and_then(Value::as_str),
        _ => None,
    };
    name.and_then(|n| groups.get(n).copied()).unwrap_or(0)
}
