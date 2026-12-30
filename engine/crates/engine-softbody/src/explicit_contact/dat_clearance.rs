use super::{close_pairs, surface, ExplicitBeams, Vec3};

/// A surface's own pairs sharing no node closer than `eps` at positions `x` (keys as the
/// passes list them: the point then its triangle; the two edges).
pub fn close_pairs_at(x: &[Vec3], v: &ExplicitBeams, eps: f32) -> Vec<([u32; 4], f32)> {
    close_pairs(x, &surface(v), eps)
}

/// Continuous contact's own clearance at positions `x`: a car's own surfaces are held `gap`
/// apart and no pair is left out, so one built with own pairs (sharing no node) closer than
/// that cannot run; the error lists them (fix the authoring: the lint's `skin_clearance`).
pub fn own_clearance(x: &[Vec3], v: &ExplicitBeams, gap: f32) -> Result<(), String> {
    clearance(close_pairs_at(x, v, gap), gap)
}

pub(super) fn clearance(mut near: Vec<([u32; 4], f32)>, gap: f32) -> Result<(), String> {
    if near.is_empty() {
        return Ok(());
    }
    near.sort_by(|a, b| a.1.total_cmp(&b.1));
    let list: Vec<String> = near
        .iter()
        .take(8)
        .map(|(k, g)| format!("nodes {k:?} {:.2} mm", g * 1e3))
        .collect();
    Err(format!(
        "continuous contact: {} own pairs of the vehicle's collision surface sharing no node are closer than {:.1} mm at spawn ({}); the authoring must keep them apart (lint skin_clearance)",
        near.len(),
        gap * 1e3,
        list.join(", ")
    ))
}
