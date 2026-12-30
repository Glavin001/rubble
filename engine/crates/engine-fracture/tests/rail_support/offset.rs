//! Same free panel as X1-2. A displaced strike must leave a local dent
//! and rotate the panel's momentum distribution without friction.
use super::*;

#[test]
fn mirrored_dents_follow_the_point_of_contact() {
    let mut runs = Vec::new();
    for sign in [-1., 1.] {
        for tangent in [0., 2., -2.] {
            for fraction in [0.25, 0.5] {
                // The sphere reaches z = -R at the chosen fraction of the drift. Choose
                // x at launch so the point at impact stays fixed as vx changes.
                let speed = 4.25;
                let x = sign * 0.025;
                let mut w = setup(
                    speed,
                    x - tangent * STEP * fraction,
                    PANEL,
                    speed * STEP * fraction,
                );
                w.continuous.as_mut().unwrap().surface_impacts = true;
                let proxy = w.vehicles[0].rigid.as_mut().unwrap();
                proxy.bodies[0].vel.x = tangent;
                let initial = frame(&w);
                w.step();
                let p = &w.vehicles[0];
                let set = p.rigid.as_ref().unwrap();
                let ball = &set.bodies[0];
                let shape = &set.shapes[1];
                let stats = &w.continuous.as_ref().unwrap().total;
                // Right hit weights (1,3,4)/8, left swaps the first two.
                // Inverse mass = 1/16 + 10/(64*4) + 16/(64*8) = 17/128.
                // J = 2*4.25*128/17 = 64 N s. Spring yield travel is 1.5 mm.
                let expected = [4. - 2. * sign, 4. + 2. * sign, 4.];
                let predicted = expected.map(|v: f32| (v * 0.5 * (1. - fraction) - 1.5).max(0.));
                let mut momentum = Vec3::ZERO;
                let mut angular = Vec3::ZERO;
                let mut energy = 0f64;
                let input = 8. * f64::from(tangent * tangent + speed * speed);
                eprintln!(
                    "offset {x} vx {tangent} ball {:?} nodes {:?} work {}",
                    ball.vel,
                    p.nodes.iter().map(|n| n.vel).collect::<Vec<_>>(),
                    stats.contact_work
                );
                for (i, n) in p.nodes.iter().enumerate() {
                    let v = if i < 3 { expected[i] } else { 0. };
                    assert!(n.vel.distance(v * Vec3::Z) < 1e-5);
                    let z = if i < 3 {
                        v * STEP * (1. - fraction)
                    } else {
                        LENGTH
                    };
                    assert!(((n.pos + p.origin).z - z).abs() < 1e-7);
                    momentum += n.mass * n.vel;
                    angular += (n.pos + p.origin).cross(n.mass * n.vel);
                    energy += 0.5 * f64::from(n.mass) * n.vel.as_dvec3().length_squared();
                }
                for (b, mm) in p.beams.iter().zip(predicted) {
                    assert!(!b.broken && ((LENGTH - b.rest) * 1000. - mm).abs() < 0.001);
                }
                assert!(momentum.distance(64. * Vec3::Z) < 1e-4);
                assert!(angular.distance(-64. * x * Vec3::Y) < 1e-5);
                assert!(ball.vel.distance(Vec3::new(tangent, 0., 0.25)) < 1e-5);
                assert_eq!(ball.ang_vel, Vec3::ZERO);
                assert_eq!(stats.ccd.unresolved, 0);
                assert!(stats.contact_work.abs() < 1e-4);
                assert_eq!(set.shapes[0].impulse, Vec3::ZERO);
                assert!(shape.impulse.distance(-momentum) < 1e-4);
                let incoming = Vec3::new(tangent, 0., speed);
                let arm = incoming * (fraction * STEP);
                assert!(shape.moment.distance(arm.cross(-momentum)) < 1e-6);
                let initial_p = Vec3::new(x, 0., -R) - arm;
                assert!(
                    ball.pos
                        .distance(initial_p + arm + ball.vel * ((1. - fraction) * STEP))
                        < 1e-7
                );
                assert!(
                    (angular + ball.pos.cross(16. * ball.vel) - initial_p.cross(16. * incoming))
                        .length()
                        < 1e-5
                );
                assert!((energy + 8. * ball.vel.as_dvec3().length_squared() - input).abs() < 1e-4);
                assert!((w.ledger.as_ref().unwrap().w_continuous - energy).abs() < 1e-4);
                runs.push(serde_json::json!({"fraction":fraction,"x":x,"vx":tangent,"predicted":predicted,"initial":initial,
                "end":frame(&w),"moment":angular.y,"speeds":p.nodes[..3].iter().map(|q|q.vel.z).collect::<Vec<_>>() }));
            }
        }
    }
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let raw = serde_json::to_string_pretty(&runs).unwrap();
        std::fs::write(dir.join("offset.json"), &raw).unwrap();
        std::fs::write(
            dir.join("index.html"),
            include_str!("offset.html").replace("__OFFSETS__", &raw),
        )
        .unwrap();
    }
}
