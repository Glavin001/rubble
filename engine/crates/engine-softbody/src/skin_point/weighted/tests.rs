use super::*;

fn plane(offset: DVec3, reverse: bool) -> WeightedContact {
    // p interpolates each of the three corners; u and v are the two edges.
    let vertices = (0..3)
        .map(|i| {
            let weights = (0..3)
                .map(|j| {
                    (
                        j,
                        DVec3::new((i == j) as u8 as f64, [-1., 1., 0.][j], [-1., 0., 1.][j]),
                    )
                })
                .collect();
            WeightedVertex::new(weights, offset).unwrap()
        })
        .collect();
    WeightedContact::new(
        vertices,
        vec![if reverse { [1, 0, 2] } else { [0, 1, 2] }],
        vec![0],
    )
    .unwrap()
}

#[test]
fn rotating_offset_crosses_twice_between_clear_endpoints() {
    // Frame x=(1,0,t), y=(0,1,0). Offset by one along the unit
    // normal. The plane crosses (0,1/4,z+0.4t) at sqrt(1+t²)=z+0.4t.
    // Both endpoint samples miss it. A chord through the two vertex
    // poses also misses it. Moving the point down to z=.90 misses for real.
    for reverse in [false, true] {
        let pane = plane(DVec3::Z, reverse);
        for z in [0.90, 0.99] {
            let x = [DVec3::ZERO, DVec3::X, DVec3::Y].map(|p| p - DVec3::new(0., 0.25, z));
            let v = [DVec3::ZERO, DVec3::Z, DVec3::ZERO].map(|q| q - 0.4 * DVec3::Z);
            let result = pane.first(&x, &v, 1.);
            if z < 0.91 {
                assert!(result.is_none());
                continue;
            }
            let t = (0.4 * z - (z * z - 0.84).sqrt()) / 0.84;
            let hit = result.unwrap();
            assert!((hit.time - t).abs() < 1e-13);
            assert!(hit.normal.distance(DVec3::new(t, 0., -1.).normalize()) < 1e-13);
            assert!(hit.bary.iter().all(|&w| w > 0.));
        }
    }
}

#[test]
fn eccentric_load_preserves_force_couple_and_work() {
    let x = [DVec3::ZERO, DVec3::X, DVec3::Y];
    let f = DVec3::new(3., 5., -7.);
    for z in [-0.25, 0., 0.25] {
        let offset = DVec3::new(0.12, -0.17, z);
        let pane = plane(offset, false);
        let vertex = &pane.vertices[0];
        let mut row = [DVec3::ZERO; 3];
        vertex.scatter(vertex.basis(&x), f, &mut row);
        let torque = x
            .into_iter()
            .zip(row)
            .map(|(p, r)| p.cross(r))
            .sum::<DVec3>();
        assert!(row.into_iter().sum::<DVec3>().distance(f) < 1e-14);
        assert!(torque.distance(offset.cross(f)) < 1e-14);
        // Lift the x edge. At zero tilt, rotation about -Y takes the
        // offset point at speed (−z,0,x). Stretch alone does no work.
        assert!((row[1].z - f.dot(DVec3::new(-z, 0., offset.x))).abs() < 1e-14);
        assert_eq!(row[1].x, 0.);
    }
}

#[test]
fn finite_face_and_first_arrival() {
    let mut pane = plane(DVec3::ZERO, false);
    pane.vertices.extend(plane(DVec3::Z, false).vertices);
    pane.faces.push([3, 4, 5]);
    for px in [0.25, 0.8] {
        let x = [DVec3::ZERO, DVec3::X, DVec3::Y].map(|p| p - DVec3::new(px, 0.25, 2.));
        let v = [3. * DVec3::Z; 3];
        let hit = pane.first(&x, &v, 1.);
        if px == 0.25 {
            let hit = hit.unwrap();
            assert_eq!(hit.face, 1);
            assert!((hit.time - 1. / 3.).abs() < 1e-14);
        } else {
            assert!(hit.is_none());
        }
        assert!(pane.first(&x, &[-v[0]; 3], 1.).is_none());
    }
}
