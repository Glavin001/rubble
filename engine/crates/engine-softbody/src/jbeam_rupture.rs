//! Opt-in JBeam spelling for the native plastic expansion tear law.
//! The plain deformation limits retain their existing meanings.
use crate::desc::JbeamBeam;
use serde_json::{Map, Value};

pub(super) fn read_keys(
    jb: &mut JbeamBeam,
    fields: &Map<String, Value>,
    ty: &str,
    spring: f32,
    rest: f32,
) -> Result<(), String> {
    crate::explicit_crush::read_keys(jb, fields);
    let Some(value) = fields.get("rubbleBreakAtExpansion") else {
        return Ok(());
    };
    if value == &Value::Bool(false) {
        return Ok(());
    }
    let limit = jb.expansion_bound(rest);
    if value != &Value::Bool(true)
        || !matches!(ty, "NORMAL" | "")
        || fields
            .get("deformLimitExpansion")
            .and_then(Value::as_f64)
            .is_none()
        || jb.crush.is_some()
        || !spring.is_finite()
        || spring <= 0.0
        || !jb.deform.is_finite()
        || jb.deform <= 0.0
        || !limit.is_finite()
        || rest <= 0.0
        || limit <= rest
    {
        return Err(format!(
            "rubbleBreakAtExpansion on {:?}–{:?} requires a yielding NORMAL beam without a crush law and a positive deformLimitExpansion",
            fields.get("id1"), fields.get("id2")
        ));
    }
    jb.break_at_expansion = true;
    Ok(())
}

/// Active beams use the original three-slot cascade. Passive ties can follow
/// any number of independent sites without setting off a second group.
pub(super) fn groups(
    beam: &mut crate::desc::SoftBeam,
    names: &[Value],
    groups: &mut std::collections::HashMap<String, u32>,
    unsupported: &mut std::collections::BTreeMap<&'static str, u32>,
) {
    let jb = beam.jbeam.as_mut().unwrap();
    let names = names.iter().filter_map(Value::as_str).filter(|s| !s.is_empty());
    for (k, name) in names.skip(1).enumerate() {
        if k >= 2 && (!beam.break_group_passive || beam.break_group == 0) {
            *unsupported.entry("breakGroup with more than three groups (first three used)").or_default() += 1;
            break;
        }
        let n = groups.len() as u32 + 1;
        let id = *groups.entry(name.to_string()).or_insert(n);
        if id == beam.break_group { continue; }
        if k < 2 {
            jb.extra_break_groups[k] = id;
        } else if !jb.extra_break_groups.contains(&id) && !beam.passive_break_groups.contains(&id) {
            if let Some(slot) = jb.extra_break_groups.iter_mut().find(|g| **g == 0) {
                *slot = id;
            } else {
                beam.passive_break_groups.push(id);
            }
        }
    }
}
