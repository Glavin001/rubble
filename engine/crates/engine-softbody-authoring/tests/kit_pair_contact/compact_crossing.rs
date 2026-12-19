//! Witnesses for the strict inter-car crossing counter. Coordinates bracket
//! a single completed step, not the internal tentative paths of its solver.
use super::*;

pub(super) fn positions(world: &ExplicitBeamsWorld) -> Vec<Vec<Vec3>> {
    world
        .vehicles
        .iter()
        .map(|s| s.nodes.iter().map(|n| s.origin + n.pos).collect())
        .collect()
}

fn geometry(edge: [Vec3; 2], face: [Vec3; 3]) -> Value {
    let [a, b, c] = face.map(|v| v.as_dvec3());
    let [p, q] = edge.map(|v| v.as_dvec3());
    let normal = (b - a).cross(c - a).try_normalize();
    let distances = normal.map(|n| [(p - a).dot(n), (q - a).dot(n)]);
    let fraction = distances.and_then(|[u, v]| (u * v < 0.).then(|| u / (u - v)));
    json!({
        "edge_m":edge.map(|v|v.to_array()), "face_m":face.map(|v|v.to_array()),
        "signed_plane_mm":distances.map(|ds|ds.map(|d|d*1000.)),
        "edge_plane_fraction":fraction,
        "edge_plane_point_m":fraction.map(|t| p.lerp(q,t).to_array()),
    })
}

pub(super) fn report(
    world: &ExplicitBeamsWorld,
    car: &SoftVehicleDesc,
    before: Vec<Vec<Vec3>>,
    step: usize,
    kick: Option<usize>,
    count: usize,
) {
    let after = positions(world);
    let name = |i: u32| &car.nodes[i as usize].name;
    let mut hits = Vec::new();
    world.visit_mesh_crossings(|a, e, b, t| {
        let sample =
            |x: &[Vec<Vec3>]| geometry(e.map(|i| x[a][i as usize]), t.map(|i| x[b][i as usize]));
        hits.push(json!({
            "edge_car":a, "edge":e, "edge_names":e.map(name),
            "face_car":b, "face":t, "face_names":t.map(name),
            "before":sample(&before), "after":sample(&after),
        }));
    });
    // Keep existing JSON-lines parsers unambiguous even on a failed screen.
    println!(
        "mesh_witness {}",
        json!({"step":step,"ms":kick.map(|k|(step-k) as f64/2.),
        "count":count,"hits":hits})
    );
}

#[test]
fn witnesses_match_live_crossings_and_exclude_touch() {
    use engine_softbody::explicit_beams::{Node, Triangle};
    let make = |points: [Vec3; 3]| {
        let mut s = ExplicitBeams::empty(settings());
        s.nodes = points
            .into_iter()
            .map(|pos| Node {
                pos,
                vel: Vec3::ZERO,
                force: Vec3::ZERO,
                mass: 1.,
                friction: 0.,
                flags: 0,
            })
            .collect();
        s.triangles.push(Triangle {
            nodes: [0, 1, 2],
            wait: 0,
            idle: 0,
        });
        s
    };
    let plate = make([
        Vec3::new(-0.04, -0.04, 0.),
        Vec3::new(0.04, -0.04, 0.),
        Vec3::new(0., 0.04, 0.),
    ]);
    let edge = make([
        Vec3::new(0., 0., -0.01),
        Vec3::new(0., 0., 0.01),
        Vec3::new(0.01, 0., 0.01),
    ]);
    let mut world = ExplicitBeamsWorld::new(vec![plate, edge]);
    let mut hits = vec![];
    let count = world.visit_mesh_crossings(|a, e, b, t| hits.push((a, e, b, t)));
    assert_eq!(count, world.mesh_crossings());
    assert_eq!(hits, [(1, [0, 1], 0, [0, 1, 2]), (1, [0, 2], 0, [0, 1, 2])]);
    let x = positions(&world);
    let g = geometry([x[1][0], x[1][1]], [x[0][0], x[0][1], x[0][2]]);
    assert_eq!(g["edge_plane_fraction"], 0.5);
    world.vehicles[1].origin.z = 0.01;
    assert_eq!(world.mesh_crossings(), 0);
    world.vehicles[1].origin.z = 0.;
    world.vehicles[0].triangles.clear();
    assert_eq!(world.mesh_crossings(), 0);
}
