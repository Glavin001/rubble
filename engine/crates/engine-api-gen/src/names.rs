//! One rule turns a Rust name into each language's (engine/docs/unified-bindings.md,
//! "Same names everywhere"): `body_set_transform` is `bodySetTransform` in TypeScript and
//! C++ and `rbBody_SetTransform` in C.

/// `body_set_transform` → `bodySetTransform`.
pub fn camel(snake: &str) -> String {
    let mut out = String::new();
    let mut up = false;
    for c in snake.chars() {
        if c == '_' {
            up = true;
        } else if up {
            out.extend(c.to_uppercase());
            up = false;
        } else {
            out.push(c);
        }
    }
    out
}

/// `body_set_transform` → `BodySetTransform`.
pub fn pascal(snake: &str) -> String {
    let c = camel(snake);
    let mut it = c.chars();
    match it.next() {
        Some(f) => f.to_uppercase().chain(it).collect(),
        None => c,
    }
}

/// `bodySetTransform` → `body_set_transform`.
pub fn snake(camel: &str) -> String {
    let mut out = String::new();
    for c in camel.chars() {
        if c.is_ascii_uppercase() {
            if !out.is_empty() {
                out.push('_');
            }
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}

/// The C function of a World method, after Box3D: `create_*` and `destroy_*` are free
/// functions (`rbCreateBody`), a method on a body, shape or joint carries its object
/// (`rbBody_SetTransform`), everything else is the world's (`rbWorld_Step`). Where the C
/// ABI names an operation otherwise, `repo::C_RENAMED` says so.
pub fn c_function(method: &str) -> String {
    if method.starts_with("create_") || method.starts_with("destroy_") {
        return format!("rb{}", pascal(method));
    }
    for (prefix, object) in [("body_", "Body"), ("shape_", "Shape"), ("joint_", "Joint")] {
        if let Some(rest) = method.strip_prefix(prefix) {
            return format!("rb{object}_{}", getter(rest));
        }
    }
    format!("rb{}_{}", "World", getter(method))
}

/// Box3D spells a read `Get...` (`rbBody_GetTransform`); Rust leaves the verb out
/// (`body_transform`). A name that already starts with a verb keeps it.
fn getter(rest: &str) -> String {
    const VERBS: &[&str] = &[
        "set", "get", "apply", "is", "enable", "disable", "create", "destroy", "cast", "read",
        "step", "poll", "overlap", "explode", "save", "restore", "add", "can", "prewarm",
        "settle", "spawn", "detonate", "import", "export", "measure", "take", "draw", "begin",
        "has", "wake", "place", "act", "request",
    ];
    let first = rest.split('_').next().unwrap_or("");
    if VERBS.contains(&first) {
        pascal(rest)
    } else {
        format!("Get{}", pascal(rest))
    }
}

/// The method a C function becomes in the C++ wrapper and what it is a method of:
/// `rbBody_SetTransform` → `bodySetTransform`, `rbCreateBody` → `createBody`,
/// `rbWorld_Step` → `step`. `None` for a name outside the `rb` convention.
pub fn cxx_method(c: &str) -> Option<String> {
    let rest = c.strip_prefix("rb")?;
    let lower_first = |s: &str| {
        let mut it = s.chars();
        match it.next() {
            Some(f) => f.to_lowercase().chain(it).collect::<String>(),
            None => String::new(),
        }
    };
    match rest.split_once('_') {
        Some(("World", name)) => Some(lower_first(name)),
        Some((object, name)) => Some(format!("{}{}", lower_first(object), name)),
        None => Some(lower_first(rest)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_rule_per_language() {
        assert_eq!(camel("body_set_transform"), "bodySetTransform");
        assert_eq!(snake("bodySetTransform"), "body_set_transform");
        assert_eq!(c_function("body_set_transform"), "rbBody_SetTransform");
        assert_eq!(c_function("body_transform"), "rbBody_GetTransform");
        assert_eq!(c_function("body_is_valid"), "rbBody_IsValid");
        assert_eq!(c_function("create_body"), "rbCreateBody");
        assert_eq!(c_function("destroy_joint"), "rbDestroyJoint");
        assert_eq!(c_function("cast_rays"), "rbWorld_CastRays");
        assert_eq!(c_function("set_gravity"), "rbWorld_SetGravity");
        assert_eq!(c_function("step_count"), "rbWorld_StepCount");
        assert_eq!(c_function("render_version"), "rbWorld_GetRenderVersion");
        assert_eq!(cxx_method("rbBody_SetTransform").unwrap(), "bodySetTransform");
        assert_eq!(cxx_method("rbCreateBody").unwrap(), "createBody");
        assert_eq!(cxx_method("rbWorld_Step").unwrap(), "step");
    }
}
