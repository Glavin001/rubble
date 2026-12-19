//! Strike the exported laminate without selecting a patch or a carrier face.
use super::*;
#[path = "paired.rs"]
mod paired;
use engine_softbody_authoring::pane_contact::intact_laminate;

pub(super) fn intersections(
    p: Vec3,
    faces: &[[usize; 3]],
    pose: &[Vec3],
) -> [(Ray, [usize; 3]); 2] {
    let mut crossings = Vec::new();
    for &f in faces {
        if let Some(hit) = ray(p, Vec3::Z, f.map(|j| pose[j])) {
            crossings.push((hit, f));
        }
    }
    crossings.sort_by(|a, b| a.0.t.total_cmp(&b.0.t));
    crossings.try_into().unwrap()
}

// Differentiate just the position of the hit material point. Use the
// original export, absolute coordinates and no solver contact data.
fn prediction(
    car: &ExplicitBeams,
    vis: &ShowcaseVisual,
    hit: Ray,
    ids: [usize; 3],
    mass: f64,
    recoil: Option<&[DVec3]>,
) -> (DVec3, Vec<DVec3>) {
    directed_prediction(car, vis, hit, ids, mass, recoil, DVec3::Z)
}

pub(super) fn directed_prediction(
    car: &ExplicitBeams,
    vis: &ShowcaseVisual,
    hit: Ray,
    ids: [usize; 3],
    mass: f64,
    recoil: Option<&[DVec3]>,
    axis: DVec3,
) -> (DVec3, Vec<DVec3>) {
    let n = hit.n.as_dvec3().normalize();
    let mut x = car
        .nodes
        .iter()
        .map(|q| (q.pos + car.origin).as_dvec3())
        .collect::<Vec<_>>();
    let sample = |x: &[DVec3]| {
        ids.into_iter()
            .zip(hit.w)
            .map(|(j, w)| {
                let [mut p, mut u, mut v] = [DVec3::ZERO; 3];
                for k in vis.wt_start[j]..vis.wt_start[j + 1] {
                    let k = k as usize;
                    let q = x[vis.wt_node[k] as usize];
                    let [a, b, c] = vis.wt_w[k].map(f64::from);
                    p += a * q;
                    u += b * q;
                    v += c * q;
                }
                let [a, b, c] = vis.wt_off[j].map(f64::from);
                let t = u.normalize();
                let z = u.cross(v).normalize();
                (w as f64) * n.dot(p + a * t + b * z.cross(t) + c * z)
            })
            .sum::<f64>()
    };
    let mut inv = 1. / mass;
    let mut forces = vec![DVec3::ZERO; x.len()];
    for i in 0..x.len() {
        for k in 0..3 {
            let orig = x[i][k];
            let h = 1e-6;
            x[i][k] = orig - h;
            let minus = sample(&x);
            x[i][k] = orig + h;
            forces[i][k] = (minus - sample(&x)) / (2. * h);
            x[i][k] = orig;
        }
        inv += forces[i].length_squared() / car.nodes[i].mass as f64;
    }
    let mut closing = 5. * n.dot(axis);
    if let Some(v) = recoil {
        closing -= forces.iter().zip(v).map(|(r, u)| r.dot(*u)).sum::<f64>();
    }
    let j = 2. * closing / inv;
    (j * n, forces.into_iter().map(|r| j * r).collect())
}

#[test]
#[ignore = "builds the stock kit midsize"]
fn exported_skin() {
    let (car, vis) = load();
    let unit = vis
        .units
        .iter()
        .position(|u| u.name == "glass_windshield_c")
        .unwrap();
    let pane = intact_laminate(&vis, unit).unwrap();
    let faces = vis
        .indices
        .chunks_exact(3)
        .filter(|f| f.iter().all(|&i| vis.unit[i as usize] == unit as u32))
        .map(|f| [0, 1, 2].map(|k| f[k] as usize))
        .collect::<Vec<_>>();
    let cloud = vis
        .positions
        .iter()
        .zip(&vis.unit)
        .filter(|(_, u)| **u == unit as u32)
        .map(|(p, _)| Vec3::from(*p))
        .collect::<Vec<_>>();
    let centre = cloud.iter().copied().sum::<Vec3>() / cloud.len() as f32;
    let rest = vis
        .positions
        .iter()
        .map(|p| Vec3::from(*p))
        .collect::<Vec<_>>();
    let mut records = vec![];
    for lane in [-0.075, 0.075, -0.24, 0.24] {
        let p = centre + Vec3::X * lane;
        let [(inside, _), (glass, ids)] = intersections(p, &faces, &rest);
        let start = p + Vec3::Z * glass.t;
        let mut actual = launch(&car, start, Vec3::Z, -5.);
        let mut control = launch(&car, start, Vec3::Z, 5.);
        let mut stock = launch(&car, start, Vec3::Z, -5.);
        stock.vehicles[0].laminates.clear();
        // Cross-check the independent visual binding against the importer.
        let mut manual = launch(&car, start, Vec3::Z, -5.);
        manual.continuous.as_mut().unwrap().weighted_contact = Some(pane.clone());
        manual.step();
        let reference = manual
            .continuous
            .as_ref()
            .unwrap()
            .weighted_contact
            .as_ref()
            .unwrap()
            .last_tap()
            .unwrap();
        let tap = |w: &ExplicitBeamsWorld| {
            let hits = &w.continuous.as_ref().unwrap().laminate_hits;
            assert!(hits.len() <= 1);
            hits.first().map(|&(body, t)| {
                assert_eq!(body, 1);
                t
            })
        };
        let tip = |w: &ExplicitBeamsWorld| w.vehicles[1].nodes[0];
        let mass = tip(&actual).mass as f64;
        let (expected, reactions) = prediction(&car, &vis, glass, ids, mass, None);
        let measure = |w: &ExplicitBeamsWorld| {
            let nodes = w.vehicles[0]
                .nodes
                .iter()
                .map(|q| q.pos + w.vehicles[0].origin)
                .collect::<Vec<_>>();
            let probe = tip(w).pos + w.vehicles[1].origin;
            // Query the actual draw path, independently of the contact model.
            let (pose, _) = skin::deform(&vis, &nodes);
            let [(a, _), (b, _)] = intersections(probe, &faces, &pose);
            let section = (-6..=12)
                .map(|mm| {
                    let p = Vec3::new(probe.x, start.y + mm as f32 * 0.001, start.z);
                    let [(inset, _), (outer, _)] = intersections(p, &faces, &pose);
                    [mm as f32, outer.t * 1000., inset.t * 1000.]
                })
                .collect::<Vec<_>>();
            let gap = [-b.t * b.n.z, -a.t * a.n.z];
            let q = (probe - start) * 1000.;
            (gap, json!({"gap":gap,"section":section,"point":[q.y,q.z]}))
        };
        let mut path = vec![];
        let mut error = 0f64;
        let mut time = 0.;
        let mut work = 0.;
        let mut supports = 0;
        for tick in 0..=6 {
            if tick > 0 {
                control.step();
                actual.step();
                stock.step();
                assert!(tap(&control).is_none());
                assert!((tip(&control).vel.z - 5.).abs() < 1e-5);
                assert!(vis.units[unit]
                    .beams
                    .iter()
                    .all(|&j| !actual.vehicles[0].beams[j as usize].broken));
                assert_eq!(actual.continuous.as_ref().unwrap().total.ccd.unresolved, 0);
                assert!(total_contact_work(&actual).abs() < 1e-4);
                if tick == 1 {
                    let impact = tap(&actual).unwrap();
                    time = impact.time;
                    assert!(impact.impulse.distance(reference.impulse) < 1e-7);
                    assert!((time - reference.time).abs() < 1e-8);
                    let observed =
                        (tip(&actual).vel - tip(&control).vel + Vec3::Z * 10.).as_dvec3() * mass;
                    error = expected.distance(observed);
                    let mut residual = observed;
                    let mut torque = DVec3::ZERO;
                    let speed = tip(&actual).vel.as_dvec3();
                    work = 0.5
                        * mass
                        * (speed.length_squared() - tip(&control).vel.as_dvec3().length_squared());
                    for (i, expected) in reactions.iter().enumerate() {
                        let q = actual.vehicles[0].nodes[i];
                        let free = control.vehicles[0].nodes[i].vel.as_dvec3();
                        let j = (q.vel.as_dvec3() - free) * q.mass as f64;
                        work += 0.5
                            * q.mass as f64
                            * (q.vel.as_dvec3().length_squared() - free.length_squared());
                        error = error.max(j.distance(*expected));
                        residual += j;
                        torque += (car.nodes[i].pos + car.origin - start).as_dvec3().cross(j);
                        if j.length() > 1e-7 {
                            supports += 1;
                        }
                    }
                    println!("lane {lane}: {impact:?} observed={observed} expected={expected} err={error} work={work} residual={residual} torque={torque} supports={supports}");
                    assert!(residual.length() < 1e-6 && torque.length() < 1e-6);
                    assert!(observed.distance(impact.impulse) < 1e-7);
                    assert!(error < 1e-6 && work.abs() < 1e-6 && (time - 0.0002).abs() < 1e-6);
                } else {
                    assert!(tap(&actual).is_none());
                }
            }
            let (gap, weighted) = measure(&actual);
            let (old, stock_frame) = measure(&stock);
            println!("{tick} test {gap:?} stock {old:?}");
            assert!(gap[0] > 0. && gap[1] > gap[0]);
            assert!(old[0].is_finite() && old[1] > old[0]);
            path.push(json!({"ms":tick as f32*STEP*1000.,"weighted":weighted,"stock":stock_frame}));
        }
        records.push(json!({"lane":lane,"path":path,"time":time,"error":error,"work":work,"supports":supports,"thickness":(glass.t-inside.t)*glass.n.z}));
    }
    let pairs = paired::measure(&car, &vis, &faces, &rest, centre);
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT").map(std::path::PathBuf::from) {
        std::fs::create_dir_all(&dir).unwrap();
        let raw = serde_json::to_string_pretty(&records).unwrap();
        std::fs::write(dir.join("weighted.json"), &raw).unwrap();
        let data = serde_json::to_string_pretty(&pairs).unwrap();
        std::fs::write(dir.join("paired.json"), &data).unwrap();
        std::fs::write(
            dir.join("index.html"),
            include_str!("skin_load.html")
                .replace("__DATA__", &raw)
                .replace("__PAIRED__", &data),
        )
        .unwrap();
    }
}

#[path = "damaged_laminate.rs"]
mod damaged;
