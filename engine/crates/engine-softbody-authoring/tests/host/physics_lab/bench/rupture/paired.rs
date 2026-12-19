//! Two independent shots on the exported windscreen within one drift.
//! Use the draw path to locate the second hit after the first recoil.
use super::*;
use engine_softbody::skin_point::WeightedContact;

pub(super) fn measure(
    car: &ExplicitBeams,
    vis: &ShowcaseVisual,
    pane: &WeightedContact,
    faces: &[[usize; 3]],
    rest: &[Vec3],
    centre: Vec3,
) -> Vec<serde_json::Value> {
    let mut records = Vec::new();
    for sign in [-1., 1.] {
        let lanes = [0.075, 0.100].map(|d| d * sign);
        let [(a, ia), (b, ib)] = lanes.map(|d| intersections(centre + d * Vec3::X, faces, rest)[1]);
        let starts = [
            centre + lanes[0] * Vec3::X + (a.t + 0.0005) * Vec3::Z,
            centre + lanes[1] * Vec3::X + (b.t + 0.002) * Vec3::Z,
        ];
        let mass = f64::from(0.005f32);
        let (j1, r1) = prediction(car, vis, a, ia, mass, None);
        let (alone, _) = prediction(car, vis, b, ib, mass, None);
        let recoil = r1
            .iter()
            .zip(&car.nodes)
            .map(|(j, q)| *j / f64::from(q.mass))
            .collect::<Vec<_>>();
        // Uniform gravity cancels in the two point frames. Intersect the
        // redrawn outer surface at successive estimates of flight time.
        let mut moving = car.clone();
        let t1 = 0.0001;
        let mut t2 = 0.0004;
        let mut second = (b, ib);
        for iteration in 0..4 {
            let nodes = moving
                .nodes
                .iter_mut()
                .zip(&car.nodes)
                .zip(&recoil)
                .map(|((p, q), dv)| {
                    p.pos = q.pos + (*dv * (t2 - t1)).as_vec3();
                    p.pos + car.origin
                })
                .collect::<Vec<_>>();
            let (pose, _) = skin::deform(vis, &nodes);
            second = intersections(starts[1], faces, &pose)[1];
            let next = -f64::from(second.0.t) / 5.;
            if (next - t2).abs() < 1e-8 {
                break;
            }
            assert!(iteration < 3, "second arrival did not converge");
            t2 = next;
        }
        assert!((t2 + f64::from(second.0.t) / 5.).abs() < 1e-8 && t2 > t1 && t2 < f64::from(STEP));
        let (j2, r2) = prediction(&moving, vis, second.0, second.1, mass, Some(&recoil));
        println!(
            "pair {lanes:?} expected {j1:?} {j2:?} t={t2} change={}",
            alone.distance(j2)
        );
        // A frozen second solve must be distinguishable from the prediction.
        assert!(alone.distance(j2) > 5e-6);
        let mut solo = launch_points(car, &[(starts[1], -5. * Vec3::Z)]);
        solo.continuous.as_mut().unwrap().weighted_contact = Some(pane.clone());
        solo.step();
        let single = solo
            .continuous
            .as_ref()
            .unwrap()
            .weighted_contact
            .as_ref()
            .unwrap();
        assert_eq!(single.impacts().len(), 1);
        let isolated = single.last_tap().unwrap();
        assert!(isolated.impulse.distance(alone) < 1e-6);
        for reverse in [false, true] {
            let order = if reverse { [1, 0] } else { [0, 1] };
            let launch = |speed: f32| {
                let mut w = launch_points(car, &order.map(|i| (starts[i], speed * Vec3::Z)));
                w.continuous.as_mut().unwrap().weighted_contact = Some(pane.clone());
                w.step();
                w
            };
            let actual = launch(-5.);
            let control = launch(5.);
            let events = |w: &ExplicitBeamsWorld| {
                w.continuous
                    .as_ref()
                    .unwrap()
                    .weighted_contact
                    .as_ref()
                    .unwrap()
                    .impacts()
                    .to_vec()
            };
            assert!(events(&control).is_empty());
            let hits = events(&actual);

            assert_eq!(hits.len(), 2);
            assert!(hits[1].1.time > isolated.time);
            assert!(hits[1].1.impulse.distance(isolated.impulse) > 3e-6);
            assert!(total_contact_work(&actual).abs() < 1e-4);
            assert!(actual.vehicles[0]
                .beams
                .iter()
                .zip(&car.beams)
                .all(|(q, p)| q.broken == p.broken));
            assert_eq!(actual.continuous.as_ref().unwrap().total.ccd.unresolved, 0);
            let mut residual = DVec3::ZERO;
            let mut work = 0.;
            let mut error = 0f64;
            let mut torque = DVec3::ZERO;
            let nodes = actual.vehicles[0]
                .nodes
                .iter()
                .map(|q| q.pos + actual.vehicles[0].origin)
                .collect::<Vec<_>>();
            let (pose, _) = skin::deform(vis, &nodes);
            let mut samples = Vec::new();
            for (i, (body, tap)) in hits.iter().enumerate() {
                assert_eq!(*body, 1 + order[i]);
                assert!((tap.time - [t1, t2][i]).abs() < 1e-6);
                let q = actual.vehicles[*body].nodes[0];
                let probe = q.pos + actual.vehicles[*body].origin;
                let [(inside, _), (outer, _)] = intersections(probe, faces, &pose);
                let gap = -outer.t * outer.n.z;
                assert!(gap > 0. && inside.t < outer.t);
                let free = control.vehicles[*body].nodes[0].vel;
                assert!((free.z - 5.).abs() < 1e-5);
                let j = (q.vel - free + 10. * Vec3::Z).as_dvec3() * mass;
                assert!(j.distance(tap.impulse) < 1e-7);
                let expected = [j1, j2][i];
                error = error.max(j.distance(expected));
                residual += j;
                let arm = (starts[i] - centre).as_dvec3() - 5. * [t1, t2][i] * DVec3::Z;
                torque += arm.cross(j);
                work += 0.5
                    * mass
                    * (q.vel.as_dvec3().length_squared() - free.as_dvec3().length_squared());
                samples.push(
                    json!({"lane":lanes[i],"time":tap.time,"expectedTime":([t1,t2][i]),
                    "gap":gap,"impulse":j.length(),"expected":expected.length()}),
                );
            }
            for (i, q) in actual.vehicles[0].nodes.iter().enumerate() {
                let free = control.vehicles[0].nodes[i].vel.as_dvec3();
                let j = (q.vel.as_dvec3() - free) * f64::from(q.mass);
                error = error.max(j.distance(r1[i] + r2[i]));
                work += 0.5
                    * f64::from(q.mass)
                    * (q.vel.as_dvec3().length_squared() - free.length_squared());
                residual += j;
                // Each force acts at the position at its own event.
                torque += (car.nodes[i].pos + car.origin - centre).as_dvec3().cross(j)
                    + ((t2 - t1) * recoil[i]).cross(j - r1[i]);
            }
            println!("error={error} work={work} residual={residual} torque={torque}");
            assert!(error < 1e-6 && work.abs() < 1e-6);
            assert!(residual.length() < 1e-6 && torque.length() < 1e-6);
            records.push(json!({"reverse":reverse,"hits":samples,"alone":isolated.impulse.length(),"soloTime":isolated.time,"error":error,"work":work}));
        }
    }
    records
}
