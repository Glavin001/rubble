//! The sill's outer bottom corner at each station where a member joins the sill
//! (`sill_corners`, a fit parameter, off by default).
//!
//! A member joint on the sill (a floor or seat cross member, a heel kick, a pillar foot) is a
//! hard point on the sill's inner wall. The reduction then gave the twin's sill one node line
//! there and its outer line at mid height (0.32-0.46 m up), where the measured car has a
//! line along the sill's bottom (0.24 m): a side load at the floor's height bent the floor
//! about the sill instead of carrying across the box's bottom (the floor's axial stiffness
//! across a plane 0.75 m out half the measured car's, its bending a third to a half). Each
//! joint on the sill also gets the sill's own outermost, lowest point at the joint's station.

use super::asm::Assembly;
use glam::DVec3;

/// How far along the car (m) a sill point may lie from the joint's station.
const STATION: f64 = 0.06;

/// Hard points at the sill's outer bottom corner at every member joint on the sill; returns
/// how many.
pub fn add(a: &mut Assembly) -> usize {
    let sill = |n: &str| n.starts_with("sill_");
    let joints: Vec<DVec3> = a.points.iter().filter(|h| h.name.starts_with("joint_") && h.name.contains("_sill_")).map(|h| h.pos).collect();
    let mut pts = Vec::new();
    for (k, j) in joints.iter().enumerate() {
        // the sill vertex at this station on the joint's side farthest out and down (out
        // weighted as down: the box's outer bottom corner)
        let best = a
            .pieces
            .iter()
            .filter(|p| sill(&p.name))
            .flat_map(|p| p.mesh.0.iter().map(move |v| (v, p)))
            .filter(|(v, _)| (v.z - j.z).abs() <= STATION && v.x * j.x > 0.0)
            .max_by(|(u, _), (v, _)| (u.x.abs() - u.y).total_cmp(&(v.x.abs() - v.y)));
        if let Some((v, p)) = best {
            if v.distance(*j) > 0.05 {
                pts.push((format!("sill_corner_{k}"), p.name.clone(), *v));
            }
        }
    }
    let n = pts.len();
    for (name, sheet, at) in pts {
        a.point(&name, &sheet, at);
    }
    n
}
