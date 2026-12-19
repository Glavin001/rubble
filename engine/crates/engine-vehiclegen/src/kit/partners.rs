//! A skin part is held only where the measured object holds it.
//!
//! The kit holds a bolted piece to what it touches, and a piece that touches nothing by
//! brackets to everything within a bracket's length. A bumper cover then hung on the bumper
//! beam behind it, which the measured car never fastens it to (a foam block sits between):
//! as the beam crushed it dragged the cover, which hung off in two flaps. `fit.py` writes
//! each skin part's measured partners (`fastened_to`, the catalog parts its sheets are
//! joined to); a fastening of that part to any other catalog part is dropped here.

use super::asm::Assembly;
use serde_json::{Map, Value};
use std::collections::HashMap;

/// Drops every fastening of a piece whose fit part lists `fastened_to` to a piece of a
/// catalog part not in that list; returns how many.
pub fn keep_measured(a: &mut Assembly, parts: &Map<String, Value>, cats: &HashMap<String, String>) -> usize {
    let allowed = |n: &str| -> Option<Vec<String>> {
        let part = parts.get(super::wall_runs::member_of(n))?;
        Some(part["fastened_to"].as_array()?.iter().filter_map(|v| v.as_str().map(String::from)).collect())
    };
    let cat = |n: &str| cats.get(n).cloned().unwrap_or_default();
    let ok = |x: &str, y: &str| allowed(x).is_none_or(|list| list.contains(&cat(y)));
    let before = a.fastens.len();
    a.fastens.retain(|f| ok(&f.a, &f.b) && ok(&f.b, &f.a));
    before - a.fastens.len()
}
