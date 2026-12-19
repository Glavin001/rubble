//! Saint-Venant rod. An axial bundle has zero Poisson coupling, unlike
//! the fully diagonally braced 3D lattice retained in the parent tests.
//! The quadrature at either boundary owns only half an interval.
use super::*;

fn rod(n: usize, mass: f32, axis: usize, sign: f32, speed: f32) -> ExplicitBeams {
    let mut d = prism(n + 1, 1. / n as f32);
    let rotate = |p: [f32; 3]| [p[axis], p[(axis + 1) % 3], p[(axis + 2) % 3]];
    for (i, node) in d.nodes.iter_mut().enumerate() {
        node.mass = mass / (4. * n as f32) * if i / 4 == 0 || i / 4 == n { 0.5 } else { 1. };
        node.position = rotate(node.position);
    }
    // Preserve end faces, lateral ties and all collision triangles.
    d.beams.retain(|b| b.a / 4 == b.b / 4 || b.a % 4 == b.b % 4);
    for b in &mut d.beams {
        // k=EA/dx, EA = linear density times c². Four parallel fibres.
        b.spring = mass * 20f32.powi(2) * n as f32 / 4.;
    }
    let mut settings = engine_softbody_authoring::vehicle_compare::settings();
    settings.drag = false; // the analytical problem is in vacuum
    let at = Vec3::Y * 5. + Vec3::from_array(rotate([sign * 0.505 - 0.5, 0., 0.]));
    let mut body = ExplicitBeams::from_desc_jbeam_raycast(
        &d,
        at,
        Vec3::from_array(rotate([-sign * speed, 0., 0.])),
        settings,
    )
    .unwrap()
    .0;
    body.edge_contact = true;
    body.surface_contact = true;
    body.finish();
    body
}

fn impact(n: usize, axis: usize, v: f32, ratio: f32) {
    let mass = 20.;
    let mut w = ExplicitBeamsWorld::new(vec![
        rod(n, mass, axis, -1., v),
        rod(n, mass * ratio, axis, 1., v),
    ]);
    let mut dat = Dat::new(0.08, 0.85);
    dat.measure_energy = true;
    w.continuous = Some(dat);
    let e0 = shadow(&w);
    let ke0: f64 = w.vehicles.iter().map(|s| motion(s).0).sum();
    let mut hits = vec![];
    let u = Vec3::AXES[(3 - axis) % 3];
    let mut min = f32::MAX;
    for i in 0..260 {
        w.step();
        let d = w.continuous.as_ref().unwrap();
        if d.last.elastic_impulses > 0 {
            hits.push(i)
        }
        let end = |s: &ExplicitBeams, sign: f32| {
            s.nodes
                .iter()
                .map(|p| sign * u.dot(s.origin + p.pos))
                .fold(f32::NEG_INFINITY, f32::max)
        };
        min = min.min(-end(&w.vehicles[0], 1.) - end(&w.vehicles[1], -1.));
    }
    let velocity = |s: &ExplicitBeams| {
        s.nodes.iter().map(|p| p.vel.dot(u) * p.mass).sum::<f32>()
            / s.nodes.iter().map(|p| p.mass).sum::<f32>()
    };
    let a = velocity(&w.vehicles[0]);
    let b = velocity(&w.vehicles[1]);
    let stats = w.continuous.as_ref().unwrap().total;
    let energy = (shadow(&w) - e0) / ke0;
    let rebound = (b - a) / (2. * v);
    let duration = (hits.last().unwrap() - hits.first().unwrap() + 1) as f32 * STEP;
    println!("n={n} axis={axis} speed={v} mass ratio={ratio} gap={min} duration={duration} retained={} work={} rebound={rebound} p={} hits={}",1.+energy,stats.contact_work,a+b*ratio-v*(1.-ratio),hits.len());
    assert!(min > 0.);
    assert!(stats.contact_work.abs() < ke0 * 0.001);
    assert_eq!(stats.ccd.zones, 0);
    assert_eq!(stats.ccd.unresolved, 0);
    assert!((-0.01..0.001).contains(&energy));
    assert!((rebound - 1.).abs() <= 0.05);
    assert!((a + b * ratio - v * (1. - ratio)).abs() < 0.001);
    assert!((duration - 0.1).abs() <= 0.01);
}

#[test]
fn axial_impact_and_wave_return() {
    for n in [20, 40] {
        for (axis, v, ratio) in [(0, 5., 1.), (1, 2., 1.), (0, 5., 2.)] {
            impact(n, axis, v, ratio);
        }
    }
}
