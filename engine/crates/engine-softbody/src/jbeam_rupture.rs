//! Opt-in JBeam keys for tensile yield and plastic expansion tears.
//! The plain deformation limits retain their existing meanings.
use crate::desc::JbeamBeam;
use serde_json::{Map, Value};

/// Validate before dispatch, including rows like LBEAM that bypass beam spawn.
pub(super) fn tension_only(fields: &Map<String, Value>, ty: &str) -> Result<bool, String> {
    let normal = matches!(ty, "NORMAL" | "");
    let tie = match fields.get("rubbleTensionOnly") {
        None | Some(Value::Bool(false)) => false,
        Some(Value::Bool(true)) if normal => true,
        _ => return Err("rubbleTensionOnly needs a boolean on a NORMAL beam".into()),
    };
    if (tie || !normal) && fields.contains_key("rubbleTensionYield") {
        return Err("rubbleTensionYield requires a two-way NORMAL beam".into());
    }
    Ok(tie)
}

pub(super) fn read_keys(
    jb: &mut JbeamBeam,
    fields: &Map<String, Value>,
    ty: &str,
    spring: f32,
    rest: f32,
) -> Result<(), String> {
    crate::explicit_crush::read_keys(jb, fields);
    // The crush law has its own conventions (including zero for symmetric
    // yield). A standalone threshold uses ordinary JBeam plasticity.
    if jb.crush.is_none() {
        if let Some(value) = fields.get("rubbleTensionYield") {
            let tt = value.as_f64().map(|n| n as f32).unwrap_or(f32::NAN);
            if !tt.is_finite() || tt <= 0.0 || !spring.is_finite() || spring <= 0.0
                || fields.contains_key("rubbleCrushPlateau")
            {
                return Err(format!(
                    "standalone rubbleTensionYield on {:?}–{:?} needs positive finite N and beamSpring, without a crush law",
                    fields.get("id1"), fields.get("id2")
                ));
            }
            jb.tension_yield = Some(tt);
        }
    }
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
