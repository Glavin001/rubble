//! A fitted panel's drawn surface, apart from its physics.
//!
//! A panel's physics is a grid of 5 cm cells (its steel, its nodes' share, the collision
//! skin), and where its outline runs across the grid the grid's edge is a 5 cm staircase: drawn
//! from it, a grille, a lamp's opening and a door frame's top are jagged before any crash. A
//! fit made with `FIT_DRAW_CELL` (`tools/vehicle-kit/fit.py`) records each outer panel's
//! surface on a finer grid too (`draw_grid`); the drawing is that, bound to the same nodes. The
//! physics does not change: a fit without `draw_grid` draws its pieces' own meshes, the inner panels of
//! doors, hood and trunk with their outlines smoothed.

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
        return inner(part, &panels, k);
    }
    let mut out: Tri = (Vec::new(), Vec::new());
    if k > 0 {
        return Some(out);
    }
    let mut meshes = Vec::new();
    for g in grids {
        let rows = rows(g)?;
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

/// How often a closure's inner panel's outline is smoothed: its cells are 2.5 and 5 cm, so its
/// steps are up to a hand apart, six times an outer panel's.
const INNER_PASSES: usize = 60;
/// A piece of fewer triangles is drawn as it is: smoothed, a scrap a few cells long closes up.
const INNER_LEAST: usize = 24;

/// A closure's inner panel is seen as soon as its door bends open: the frame round a window is
/// a strip two or three cells wide, whose staircase looked like a torn ribbon before any crash.
/// It has no drawn grid, so it is drawn as its physics grid with the outline smoothed. `None` for
/// any other part (its edges lie on its neighbours', which would show a gap).
fn inner(part: &Value, panels: &[&Value], k: usize) -> Option<Tri> {
    let cat = part["catalog"].as_str()?;
    let closure = ["door", "hood", "trunk"].iter().any(|c| cat.starts_with(c)) && cat.ends_with("_inner");
    if k > 0 || panels.len() != 1 || !closure || std::env::var("KIT_DRAW_SMOOTH").as_deref() == Ok("0") {
        return None;
    }
    let mut out: Tri = (Vec::new(), Vec::new());
    let all = pieces(&super::prim::grid_trimmed(&rows(&panels[0]["grid"])?).ok()?);
    let shared = shared(&all);
    for mut m in all {
        if m.1.len() >= INNER_LEAST {
            // (where another piece hangs on, it stays, or a gap would open)
            let stay: Vec<usize> = (0..m.0.len()).filter(|&i| shared.contains(&m.0[i].to_array().map(f64::to_bits))).collect();
            for _ in 0..INNER_PASSES {
                let was: Vec<glam::DVec3> = stay.iter().map(|&i| m.0[i]).collect();
                super::drawn_stitch::smooth_outline(&mut m, 1);
                stay.iter().zip(was).for_each(|(&i, p)| m.0[i] = p);
            }
        }
        let base = out.0.len() as u32;
        out.0.extend(m.0);
        out.1.extend(m.1.into_iter().map(|t| t.map(|i| i + base)));
    }
    Some(out)
}

/// The points that more than one of these pieces has.
fn shared(all: &[Tri]) -> std::collections::HashSet<[u64; 3]> {
    let mut seen = std::collections::HashSet::new();
    all.iter().flat_map(|m| &m.0).map(|p| p.to_array().map(f64::to_bits)).filter(|p| !seen.insert(*p)).collect()
}

/// A mesh's pieces: triangles that hang together by their edges. Two that meet in one point are
/// two pieces, each with that point.
fn pieces(m: &Tri) -> Vec<Tri> {
    let mut by: std::collections::HashMap<(u32, u32), Vec<usize>> = std::collections::HashMap::new();
    for (i, t) in m.1.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            by.entry((a.min(b), a.max(b))).or_default().push(i);
        }
    }
    let mut seen = vec![false; m.1.len()];
    let mut out = Vec::new();
    for from in 0..m.1.len() {
        if std::mem::replace(&mut seen[from], true) {
            continue;
        }
        let (mut todo, mut own) = (vec![from], vec![from]);
        while let Some(i) = todo.pop() {
            for k in 0..3 {
                let (a, b) = (m.1[i][k], m.1[i][(k + 1) % 3]);
                for &j in &by[&(a.min(b), a.max(b))] {
                    if !std::mem::replace(&mut seen[j], true) {
                        todo.push(j);
                        own.push(j);
                    }
                }
            }
        }
        own.sort_unstable();
        let mut piece: Tri = (Vec::new(), Vec::new());
        let mut at = std::collections::HashMap::new();
        for i in own {
            piece.1.push(m.1[i].map(|v| {
                *at.entry(v).or_insert_with(|| {
                    piece.0.push(m.0[v as usize]);
                    piece.0.len() as u32 - 1
                })
            }));
        }
        out.push(piece);
    }
    out
}

/// A grid's points, none where the fit has none.
fn rows(g: &Value) -> Option<Vec<Vec<Option<glam::DVec3>>>> {
    let point = |q: &Value| Some(glam::DVec3::new(q.get(0)?.as_f64()?, q.get(1)?.as_f64()?, q.get(2)?.as_f64()?));
    Some(g.as_array()?.iter().map(|r| r.as_array().map_or_else(Vec::new, |r| r.iter().map(point).collect())).collect())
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A sheet's area, and how much its outline turns to and fro (radians a point).
    fn area_and_turn(m: &Tri) -> (f64, f64) {
        let p = |i: u32| m.0[i as usize];
        let area = m.1.iter().map(|t| 0.5 * (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).length()).sum();
        let mut open: std::collections::BTreeMap<(u32, u32), (u32, u32, usize)> = std::collections::BTreeMap::new();
        for t in &m.1 {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                open.entry((a.min(b), a.max(b))).or_insert((a, b, 0)).2 += 1;
            }
        }
        let next: std::collections::BTreeMap<u32, u32> = open.values().filter(|e| e.2 == 1).map(|e| (e.0, e.1)).collect();
        let turns: Vec<f64> = next.iter().filter_map(|(&a, &b)| Some((p(b) - p(a)).angle_between(p(*next.get(&b)?) - p(b)))).collect();
        (area, turns.iter().sum::<f64>() / turns.len() as f64)
    }

    /// The Kit's own window frames: their outlines turn far less, and no part closes up.
    #[test]
    fn a_window_frame_is_smooth_and_keeps_its_width() {
        let kit: Value = serde_json::from_str(include_str!("../../data/kit_midsize.json")).unwrap();
        let mut seen = 0;
        for (name, part) in kit["fit"]["parts"].as_object().unwrap() {
            let Some(drawn) = part["panel"]["draw_grid"].is_null().then(|| of(part, 0)).flatten() else { continue };
            let grid = super::super::prim::grid_trimmed(&rows(&part["panel"]["grid"]).unwrap()).unwrap();
            let frame = name.starts_with("door_rear_inner_l_2") || name.starts_with("door_front_inner_l_3");
            assert_eq!(shared(&pieces(&grid)), shared(&pieces(&drawn)), "{name}: pieces came apart");
            for (p, q) in pieces(&grid).iter().zip(pieces(&drawn)) {
                let ((a, was), (b, now)) = (area_and_turn(p), area_and_turn(&q));
                assert!((b / a - 1.0).abs() < 0.12, "{name}: a piece of {a:.4} m² drawn as {b:.4}");
                // (what turning is left goes round the frame's real corners)
                if frame && p.1.len() >= INNER_LEAST {
                    assert!(now < 0.65 * was, "{name}: the outline turned {was:.2} a point, drawn {now:.2}");
                    seen += 1;
                }
            }
        }
        assert_eq!(seen, 2);
    }
}
