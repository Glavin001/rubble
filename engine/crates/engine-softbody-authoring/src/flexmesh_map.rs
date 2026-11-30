//! A loaded vehicle's nodes on a solver's: the map the flexbody visual binds through
//! (`flexmesh::jbeam_visual_skin`).

use engine_softbody::desc::SoftVehicleDesc;
use glam::Vec3;
use std::collections::HashMap;

/// Per desc node the solver node at its rest position (`sim_nodes`, a spawn at the origin):
/// the same index when that one is there, else the first within a 2 mm cell of it (a solver
/// that reorders or adds nodes); None when there is none.
pub fn sim_of(desc: &SoftVehicleDesc, sim_nodes: &[Vec3]) -> Vec<Option<u32>> {
    let key = |p: Vec3| ((p.x * 500.0).round() as i32, (p.y * 500.0).round() as i32, (p.z * 500.0).round() as i32);
    let mut at: HashMap<(i32, i32, i32), u32> = HashMap::new();
    for (i, p) in sim_nodes.iter().enumerate() {
        at.entry(key(*p)).or_insert(i as u32);
    }
    desc
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| {
            let p = Vec3::from_array(n.position);
            // The solver node of the same index when it is at this node's rest position (a
            // spawn from the desc keeps its order): two nodes a few millimetres apart (an FE
            // car's hinge node beside its pillar's) share a key cell, and the first found
            // would take the other's vertices.
            if sim_nodes.get(i).is_some_and(|q| q.distance(p) < 1e-5) {
                return Some(i as u32);
            }
            let k = key(p);
            (-1..=1)
                .flat_map(|dx| (-1..=1).flat_map(move |dy| (-1..=1).map(move |dz| (k.0 + dx, k.1 + dy, k.2 + dz))))
                .find_map(|k| at.get(&k).copied())
        })
        .collect()
}
