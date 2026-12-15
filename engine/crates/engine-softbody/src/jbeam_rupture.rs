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
