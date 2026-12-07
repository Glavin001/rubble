//! A bumper cover's lower lip in the collision skin (`cover_lip`, a fit parameter, off by
//! default).
//!
//! The reduction places a cover's nodes by its shape and its joins, and a cover that carries
//! parts (foam, lamps, brackets: `lumps::cover_parts`) gets them at those parts' corners.
//! The mid-size twin's front cover, whose lower lip matches the measured cover station by
//! station (down to 0.20 m, the same crease), then had its lowest node 0.41 m up where the
//! measured car's is 0.27 m: the skin stopped above the lip that the paint shows, and in the
//! frontal walls the subframe's front met the wall itself where the measured car's presses on
//! the cover's lip. Each cover gets a hard point at its lowest, outermost-forward vertex in
//! line with each crash box (the load path behind it), so the skin follows the paint there.

use super::asm::Assembly;
use glam::DVec3;
use std::collections::HashMap;

/// How far across the car (m) a lip point may lie from the crash box's line.
const LINE: f64 = 0.06;

/// Hard points on each bumper cover's lower lip in line with the crash boxes, when the fit
/// parameter `cover_lip` is on; returns how many.
pub fn add_if(a: &mut Assembly, p: &serde_json::Value, cats: &HashMap<String, String>) -> usize {
    if !p["cover_lip"].as_bool().unwrap_or(false) {
        return 0;
    }
    let n = add(a, cats);
    if n > 0 {
        a.notes.push(format!("{n} cover lip points in line with the crash boxes"));
    }
    n
}

fn add(a: &mut Assembly, cats: &HashMap<String, String>) -> usize {
    // each crash box's line across the car: the mean x of its mesh
    let lines: Vec<(f64, f64)> = a
        .pieces
        .iter()
        .filter(|q| cats.get(&q.name).is_some_and(|c| c.starts_with("crash_box")))
        .filter(|q| !q.mesh.0.is_empty())
        .map(|q| {
            let n = q.mesh.0.len() as f64;
            (q.mesh.0.iter().map(|v| v.x).sum::<f64>() / n, q.mesh.0.iter().map(|v| v.z).sum::<f64>() / n)
        })
        .collect();
    let mut pts: Vec<(String, String, DVec3)> = Vec::new();
    for q in a.pieces.iter().filter(|q| q.name.starts_with("bumper_cover") && !q.name.contains("_part_")) {
        let n = q.mesh.0.len().max(1) as f64;
        let fwd = if q.mesh.0.iter().map(|v| v.z).sum::<f64>() / n > 0.0 { 1.0 } else { -1.0 };
        for &(x, _) in lines.iter().filter(|l| l.1 * fwd > 0.0) {
            // the cover's vertex in line with the box farthest out along the car and down
            // (out weighted as down: the lip's outer bottom edge)
            let best = q.mesh.0.iter().filter(|v| (v.x - x).abs() <= LINE).max_by(|u, v| (fwd * u.z - u.y).total_cmp(&(fwd * v.z - v.y)));
            if let Some(v) = best {
                pts.push((format!("cover_lip_{}_{}", q.name, pts.len()), q.name.clone(), *v));
            }
        }
    }
    let n = pts.len();
    for (name, sheet, at) in pts {
        a.point(&name, &sheet, at);
    }
    n
}
