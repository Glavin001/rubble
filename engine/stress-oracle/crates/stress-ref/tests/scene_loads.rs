//! `World::scene_loads_at`: the scene's scripted loads as a step applies them, for a host that
//! applies the same loads to another solver (stress_bench's fracture world).

use stress_ref::math::Vec3;
use stress_ref::world::World;

/// b8's floor load: 1.5 kN per metre on every beam and joint chunk, down, at its centre.
#[test]
fn b8_s_floor_load_is_its_point_forces() {
    let scene = stress_ref::builders::catalog().into_iter().find(|s| s.name == "b8_frame_sudden").expect("b8");
    let mut w = World::new(&scene);
    let l = w.scene_loads_at(0.0);
    let per_chunk = scene.loads.iter().filter_map(|d| match d {
        stress_ref::scene::LoadDesc::PointForce { magnitude, .. } => Some(magnitude.eval(0.0)),
        _ => None,
    });
    let count = per_chunk.clone().count();
    let total: f64 = per_chunk.sum();
    let applied: Vec3 = l.force.iter().flatten().fold(Vec3::ZERO, |a, &f| a + f);
    assert!(count > 0);
    assert!((applied.z + total).abs() <= 1e-9 * total && applied.x.abs() < 1e-9 && applied.y.abs() < 1e-9, "{applied:?} against {total}");
    // At the centre: no torque.
    assert!(l.torque.iter().flatten().all(|t| t.norm() < 1e-9));
    // The world's own loads are untouched: asking again gives the same.
    let again = w.scene_loads_at(0.0);
    assert_eq!(format!("{:?}", again.force), format!("{:?}", l.force));
}

/// The house's 30 kPa roof load on its top course: the pressure over each bearing face's
/// exposed (top) area, 30 kPa x (0.15 m x its length), down.
#[test]
fn the_house_roof_load_is_its_pressure_over_the_top_faces() {
    let scene = stress_ref::showcases::catalog().into_iter().find(|s| s.name == "s_house_car").expect("house");
    let mut w = World::new(&scene);
    let l = w.scene_loads_at(0.0);
    let s = 0;
    let top: f64 = scene.bodies[s].chunks.iter().enumerate().filter(|(_, c)| c.groups.iter().any(|g| g == "roof_bearing")).map(|(_, c)| 4.0 * c.half_extents[0] * c.half_extents[1]).sum();
    let applied: f64 = l.force[s].iter().map(|f| f.z).sum();
    assert!((applied + 30e3 * top).abs() <= 1e-6 * 30e3 * top, "{applied} N against {}", -30e3 * top);
}
