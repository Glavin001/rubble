//! A fitted panel's drawn surface, apart from its physics.
//!
//! A panel's physics is a grid of 5 cm cells (its steel, its nodes' share, the collision
//! skin), and where its outline runs across the grid the grid's edge is a 5 cm staircase: drawn
//! from it, a grille, a lamp's opening and a door frame's top are jagged before any crash. A
//! fit made with `FIT_DRAW_CELL` (`tools/vehicle-kit/fit.py`) records each outer panel's
//! surface on a finer grid too (`draw_grid`); the drawing is that, bound to the same nodes. The
//! physics does not change: a fit without `draw_grid` draws its pieces' own meshes.

use serde_json::Value;

use super::shape::Tri;

/// The drawn surface of piece `k` of a fitted part: every panel's `draw_grid` in one mesh for
/// the part's first piece, nothing for its others (the first draws them all); `None` when the
/// fit has no drawn grids (the piece is drawn as its mesh).
pub fn of(part: &Value, k: usize) -> Option<Tri> {
    let panels: Vec<&Value> = match part["form"].as_str() {
        Some("panel") => vec![&part["panel"]],
        Some("panels") => part["panels"]["panels"].as_array()?.iter().collect(),
        _ => return None,
    };
    let grids: Vec<&Value> = panels.iter().filter_map(|p| p.get("draw_grid")).collect();
    if grids.is_empty() {
        return None;
    }
    let mut out: Tri = (Vec::new(), Vec::new());
    if k > 0 {
        return Some(out);
    }
    let mut meshes = Vec::new();
    for g in grids {
        let rows: Vec<Vec<Option<glam::DVec3>>> = g.as_array()?.iter().map(|r| r.as_array().map_or_else(Vec::new, |r| r.iter().map(|q| Some(glam::DVec3::new(q.get(0)?.as_f64()?, q.get(1)?.as_f64()?, q.get(2)?.as_f64()?))).collect())).collect();
        // (on by default, KIT_DRAW_SMOOTH=0 turns it off: a pinhole, one missing point with all four
        // neighbours drawn, is a ray of the fit that missed, not an opening (149 of them on the
        // mid-size twin, most along the body sides): filled with its neighbours' mean; then the
        // grid's trimmed outline smoothed along itself, `kit::drawn_stitch::smooth_outline`; as
        // fitted it is an 8 mm sawtooth)
        let smooth = std::env::var("KIT_DRAW_SMOOTH").as_deref() != Ok("0");
        let rows = if smooth { fill_pinholes(&rows) } else { rows };
        let Ok(mut m) = super::prim::grid_trimmed(&rows) else { continue };
        if smooth {
            super::drawn_stitch::smooth_outline(&mut m, 6);
        }
        meshes.push(m);
    }
    // (the patches of a bent panel meet along its bends: `kit::drawn_stitch`; KIT_DRAW_STITCH=0
    // draws each patch's grid as fitted, with the dashed cracks along the bends)
    if std::env::var("KIT_DRAW_STITCH").as_deref() != Ok("0") {
        super::drawn_stitch::stitch(&mut meshes);
    }
    for (v, t) in meshes {
        let base = out.0.len() as u32;
        out.0.extend(v);
        out.1.extend(t.into_iter().map(|t| t.map(|i| i + base)));
    }
    Some(out)
}

/// Each missing point of a grid whose four neighbours are all drawn, as their mean.
fn fill_pinholes(rows: &[Vec<Option<glam::DVec3>>]) -> Vec<Vec<Option<glam::DVec3>>> {
    let at = |i: usize, j: usize| rows.get(i).and_then(|r| r.get(j)).copied().flatten();
    let mut out = rows.to_vec();
    for i in 1..rows.len().saturating_sub(1) {
        for j in 1..rows[i].len().saturating_sub(1) {
            if rows[i][j].is_none() {
                if let (Some(a), Some(b), Some(c), Some(d)) = (at(i - 1, j), at(i + 1, j), at(i, j - 1), at(i, j + 1)) {
                    out[i][j] = Some(0.25 * (a + b + c + d));
                }
            }
        }
    }
    out
}

/// The dark inserts drawn in a bumper cover's openings (`kit::drawn_insert`), found on its drawn
/// surface `drawn` (the stitched patches) seen from ahead for a front cover and from behind for a
/// rear one; `None` for any other part, or with KIT_DRAW_INSERTS=0 (the openings drawn empty, the
/// radiator support standing in them).
pub fn inserts_of(part: &Value, drawn: Option<&Tri>) -> Option<Tri> {
    let cat = part["catalog"].as_str()?;
    if !cat.starts_with("bumper_cover") || std::env::var("KIT_DRAW_INSERTS").as_deref() == Ok("0") {
        return None;
    }
    let n = if cat.contains("rear") { -glam::DVec3::Z } else { glam::DVec3::Z };
    let rows = super::drawn_insert::seen(drawn.filter(|d| !d.1.is_empty())?, n);
    let mut out = super::drawn_insert::inserts(&rows, n);
    // (its outline, a staircase on the projection grid, smoothed along itself as the cover's is)
    super::drawn_stitch::smooth_outline(&mut out, 6);
    (!out.1.is_empty()).then_some(out)
}
