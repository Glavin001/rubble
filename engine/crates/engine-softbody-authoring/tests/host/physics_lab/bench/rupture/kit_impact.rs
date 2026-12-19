//! Impact-driven failure of the kit's authored damage groups. This is a
//! threshold-crossing test, not a calibration of real glass fracture energy.
//! A 5 kg point at 50 and 100 km/h delivers 482 and 1929 J at launch. Test
//! surface-normal and original axis strikes. The oblique case matters:
//! the door can reverse yield before the second point reaches it.
use super::*;
use serde_json::Value;
use std::sync::OnceLock;

#[test]
#[ignore = "stock kit impact and aperture probe"]
fn live_release() {
    for r in runs() {
        assert!(
            r["errors"].as_array().unwrap().is_empty(),
            "{} {} {} {:?}",
            r["pane"],
            r["kmh"],
            r["normal"],
            r["errors"]
        );
    }
}

// Never hide the energy shortfall behind a successful shatter. The
// independent release test reports the very same trace and losses.
#[test]
#[ignore = "stock kit heavy strike energy, including same-car edge contact"]
fn strike_energy() {
    let bad: Vec<_> = runs()
        .iter()
        .filter(|r| !r["energy_ok"].as_bool().unwrap())
        .map(|r| {
            format!(
                "{} {} normal={} work={} J gain={} J",
                r["pane"], r["kmh"], r["normal"], r["work"], r["gain"]
            )
        })
        .collect();
    assert!(bad.is_empty(), "{bad:?}");
}

fn runs() -> &'static [Value] {
    static TRIALS: OnceLock<Vec<Value>> = OnceLock::new();
    TRIALS.get_or_init(|| {
        let (car, vis) = load();
        let mut runs = vec![];
        for (i, u) in vis.units.iter().enumerate() {
            let screen = u.name.contains("windshield");
            if !screen && !u.name.contains("glass_door_front") {
                continue;
            }
            assert_eq!(
                u.kind,
                if screen {
                    unit_kind::LAMINATED
                } else {
                    unit_kind::TEMPERED
                }
            );
            assert_eq!(u.strain, 0.02);
            for (kmh, normal) in [(50., true), (100., true), (100., false)] {
                runs.push(shot(&car, &vis, i, screen, kmh, normal));
            }
        }
        assert_eq!(runs.len(), 9);
        if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT").map(std::path::PathBuf::from) {
            std::fs::create_dir_all(&dir).unwrap();
            let raw = serde_json::to_string(&runs).unwrap();
            std::fs::write(dir.join("impact.json"), &raw).unwrap();
            std::fs::write(
                dir.join("index.html"),
                include_str!("kit_impact.html").replace("__DATA__", &raw),
            )
            .unwrap();
        }
        runs
    })
}

struct Pane {
    faces: Vec<[usize; 3]>,
    dir: Vec3,
    center: Vec3,
}

impl Pane {
    fn surface(&self, p: Vec3, vertices: &[Vec3]) -> Option<Ray> {
        self.faces
            .iter()
            .filter_map(|f| ray(p, self.dir, f.map(|k| vertices[k])))
            .max_by(|a, b| a.t.total_cmp(&b.t))
    }

    // Slice the current mesh along the second shot. Use the undeleted
    // material coordinates as a dashed aperture witness after shattering.
    fn slice(&self, p: Vec3, pose: &[Vec3]) -> Vec<Option<f32>> {
        (-14..=14)
            .map(|j| {
                self.surface(p + Vec3::Y * (j as f32 * 0.02), pose)
                    .map(|h| h.t)
            })
            .collect()
    }
}

fn geometry(vis: &ShowcaseVisual, i: usize, screen: bool, rest: &[Vec3]) -> (Pane, Vec3) {
    let points: Vec<_> = rest
        .iter()
        .zip(&vis.unit)
        .filter(|(_, j)| **j == i as u32)
        .map(|(p, _)| *p)
        .collect();
    let center = points.iter().copied().sum::<Vec3>() / points.len() as f32;
    let (dir, lane) = if screen {
        (Vec3::Z, Vec3::X)
    } else {
        (Vec3::X * center.x.signum(), Vec3::Z)
    };
    let faces = vis
        .indices
        .chunks_exact(3)
        .filter(|t| t.iter().all(|&j| vis.unit[j as usize] == i as u32))
        .map(|t| [t[0] as usize, t[1] as usize, t[2] as usize])
        .collect();
    let pane = Pane { faces, dir, center };
    (pane, lane)
}

fn launch(
    car: &ExplicitBeams,
    p: Vec3,
    aim: Vec3,
    speed: f32,
    target: Vec3,
    dir: Vec3,
) -> ExplicitBeamsWorld {
    let free = |p, m, v| {
        let mut n = node(p, m, NODE_CONTACTER);
        n.vel = v;
        system(vec![n], vec![])
    };
    let mut w = world(
        vec![
            car.clone(),
            free(p + 0.05 * aim, 5., -aim * speed),
            free(target + 0.2 * dir, 0.005, -dir * 5.),
        ],
        Quat::IDENTITY,
    );
    let dat = w.continuous.as_mut().unwrap();
    dat.surface_impacts = true;
    dat.paint = true;
    dat.velocity_restitution = 1.;
    w
}

fn shot(
    car: &ExplicitBeams,
    vis: &ShowcaseVisual,
    i: usize,
    screen: bool,
    kmh: f32,
    normal: bool,
) -> Value {
    let u = &vis.units[i];
    let rest: Vec<_> = vis.positions.iter().copied().map(Vec3::from).collect();
    let (pane, lane) = geometry(vis, i, screen, &rest);
    let dir = pane.dir;
    let start = |x: f32| {
        let p = pane.center + lane * x;
        let h = pane.surface(p, &rest).unwrap();
        (p + dir * h.t, h.n)
    };
    let (p, n) = start(0.075);
    let target = start(0.1).0;
    let aim = if normal { n } else { dir };
    let speed = kmh / 3.6;
    let mut w = launch(car, p, aim, speed, target, dir);
    let mut peak = 0f32;
    let mut gain = 0f64;
    let mut hit = [None; 2];
    let mut release = None;
    let mut frames = vec![];
    let mut errors = std::collections::BTreeSet::new();
    let mut worst = 0f64;
    let mut edge = None;
    let mut dropped = false;
    let mut last_gap = 0.;
    // Evaluate the exact draw path only for this unit at 2 kHz.
    // Compare against full vehicle deformation at both ends and release.
    let indices: Vec<_> = vis
        .unit
        .iter()
        .enumerate()
        .filter_map(|(k, &u)| (u == i as u32).then_some(k))
        .collect();
    let mut pose = rest;
    let mut weights = vec![];
    for tick in 0..=180 {
        let work = total_contact_work(&w);
        if tick > 0 {
            w.step();
        }
        let dat = w.continuous.as_ref().unwrap();
        gain = gain.max(total_contact_work(&w) - work);
        if let Some(row) = &dat.last.ccd.largest_loss {
            if row.work < worst {
                worst = row.work;
                edge =
                    Some(json!({"tick":tick,"work":row.work,"nodes":row.nodes,"split":row.split}));
            }
        }
        let body = &w.vehicles[0];
        let states = engine_softbody_authoring::pane_contact::live_units(vis, body);
        // Independent first-passage rule, using only original material
        // lengths, live solver lengths and the visual unit's membership.
        let (mut strain, mut witness) = (0f32, None);
        for &j in &u.beams {
            let b = &body.beams[j as usize];
            let r = vis.beam_rest0[j as usize];
            let e = (b.rest - r).abs() / r;
            if b.broken || e > strain {
                witness = Some(j);
            }
            strain = strain.max(e);
            if !screen && (b.broken || e > u.strain) {
                release.get_or_insert(tick);
            }
        }
        peak = peak.max(strain);
        let open = release.is_some();
        dropped |= open && strain <= u.strain;
        if !screen && states[i].broken != open {
            errors.insert("release and material history disagree");
        }
        let nodes = body
            .nodes
            .iter()
            .map(|n| n.pos + body.origin)
            .collect::<Vec<_>>();
        for &k in &indices {
            weights.clear();
            weights.extend(
                (vis.wt_start[k] as usize..vis.wt_start[k + 1] as usize).map(|j| {
                    let [a, b, c] = vis.wt_w[j];
                    (vis.wt_node[j], a, b, c)
                }),
            );
            assert!(!weights.is_empty());
            pose[k] = flexskin::eval(&weights, vis.wt_off[k], vis.wt_nrm[k], &nodes).0;
        }
        if tick == 0 || release == Some(tick) || tick == 180 {
            let drawn = skin::deform_with(vis, &nodes, Some(&states)).0;
            if !open {
                assert!(indices.iter().all(|&k| drawn[k] == pose[k]));
            }
            if pane
                .faces
                .iter()
                .flatten()
                .any(|&k| drawn[k].is_finite() == open)
            {
                errors.insert("drawn coverage contradicts release");
            }
        }
        for &(b, tap) in &dat.laminate_hits {
            assert!(tap.impulse.length() > 0.);
            hit[b - 1].get_or_insert(tick);
            if release.is_some_and(|t| t < tick) {
                errors.insert("glass reacted after release");
            }
        }
        let mut probes = vec![];
        for b in [1, 2] {
            let v = &w.vehicles[b];
            let q = v.nodes[0].pos + v.origin;
            let gap = pane.surface(q, &pose).map(|h| -h.t * h.n.dot(dir));
            if !open && gap.is_some_and(|g| g < -1e-5) {
                errors.insert("crossed live pane");
            }
            if b == 2 {
                if hit[1].is_none()
                    && ((q - target).dot(dir) - (0.2 - 0.0025 * tick as f32)).abs() > 5e-5
                {
                    errors.insert("second point left free-flight path before contact");
                }
                if hit[1].is_none()
                    && (v.nodes[0].vel.dot(dir) != -5. || v.nodes[0].vel.dot(lane) != 0.)
                {
                    errors.insert("unexpected second-point impulse");
                }
                if hit[1].is_some_and(|h| tick == h + 1) && !gap.is_some_and(|g| g > 0.) {
                    errors.insert("no local separation after tap");
                }
                if tick == 180 {
                    // A rebounding point can clear the upper rim. If no ray
                    // hits, require a separating plane beyond *all* vertices.
                    last_gap = gap.unwrap_or_else(|| {
                        if open {
                            0.
                        } else {
                            indices
                                .iter()
                                .map(|&k| (q - pose[k]).dot(dir))
                                .reduce(f32::min)
                                .unwrap()
                        }
                    });
                }
            }
            probes.push(json!({"x":(q-target).dot(dir),"y":q.y-target.y,"gap":gap,"v":v.nodes[0].vel.dot(dir)}));
        }
        frames.push(json!({"slice":pane.slice(target,&pose),"strain":strain,"beam":witness,"open":open,"work":total_contact_work(&w),"probes":probes}));
    }
    let expect_open = !screen && kmh == 100.;
    if hit[0] != Some(if kmh == 100. { 4 } else { 8 }) || release.is_some_and(|t| Some(t) <= hit[0])
    {
        errors.insert("first impact chronology");
    }
    if release.is_some() != expect_open {
        errors.insert("wrong transition across matched loads");
    }
    if expect_open && !normal && !dropped {
        errors.insert("no reverse yield challenge");
    }
    if expect_open {
        if hit[1].is_some() || last_gap >= -0.01 {
            errors.insert("did not clear open pane by 10 mm");
        }
    } else if hit[1].is_none_or(|t| Some(t) <= hit[0])
        || last_gap <= 0.
        || w.vehicles[2].nodes[0].vel.dot(dir) <= -5.
    {
        errors.insert("missing second reaction or clearance");
    }
    if screen && normal && kmh == 100. && peak <= skin::LAMINATED_CRACK_STRAIN {
        errors.insert("laminated crack onset not exercised");
    }
    if w.continuous.as_ref().unwrap().total.ccd.unresolved != 0 {
        errors.insert("unresolved CCD");
    }
    let work = total_contact_work(&w);
    let incident = 2.5 * (speed as f64).powi(2);
    let energy_ok = gain <= 0.0001 && work >= -0.05 * incident;
    println!("{} {kmh} normal={normal} release={release:?} fell_back={dropped} hit={hit:?} peak={peak} last={last_gap} work={work} gain={gain} errors={errors:?}",u.name);
    json!({"pane":u.name,"screen":screen,"normal":normal,"kmh":kmh,"work":work,"gain":gain,"energy_ok":energy_ok,"incident":incident,"worst":edge,"peak":peak,"threshold":if screen {skin::LAMINATED_CRACK_STRAIN}else{u.strain},"release":release,"hit":hit,"frames":frames,"errors":errors})
}

// The striker and carrier both fall freely until impact. The moving
// supports receive a beam kick. An identical non-impacting clone gives
// their free velocities. Compare against an independent centered ledger.
#[test]
#[ignore = "stock kit windscreen impact at the launch-end step"]
fn windscreen_work() {
    let (car, vis) = load();
    let i = vis
        .units
        .iter()
        .position(|u| u.name.contains("windshield"))
        .unwrap();
    let rest: Vec<_> = vis.positions.iter().copied().map(Vec3::from).collect();
    let (pane, lane) = geometry(&vis, i, true, &rest);
    let dir = pane.dir;
    let p = pane.center + lane * 0.075;
    let hit = pane.surface(p, &rest).unwrap();
    for (kmh, t) in [(100., 4), (50., 8)] {
        for aim in [hit.n, dir] {
            let start = p + dir * hit.t;
            let mut w = launch(&car, start, aim, kmh / 3.6, start + Vec3::Y, dir);
            let mut miss = launch(&car, start + Vec3::Y, aim, kmh / 3.6, start + Vec3::Y, dir);
            for _ in 1..t {
                w.step();
                miss.step();
                assert!(w.continuous.as_ref().unwrap().laminate_hits.is_empty());
            }
            let saved = w.vehicles.clone();
            let work = total_contact_work(&w);
            w.step();
            miss.step();
            let dat = w.continuous.as_ref().unwrap();
            assert_eq!(dat.laminate_hits.len(), 1);
            assert_eq!(dat.last.ccd.hits, 0);
            assert!(miss.continuous.as_ref().unwrap().laminate_hits.is_empty());
            let mut centered = 0.;
            let mut kinetic = 0.;
            let mut momentum = DVec3::ZERO;
            for b in 0..2 {
                for (i, q) in w.vehicles[b].nodes.iter().enumerate() {
                    let v0 = saved[b].nodes[i].vel.as_dvec3();
                    let free = miss.vehicles[b].nodes[i].vel.as_dvec3();
                    let end = q.vel.as_dvec3();
                    let j = (end - free) * q.mass as f64;
                    momentum += j;
                    centered += j.dot((v0 + end) * 0.5);
                    kinetic += j.dot((free + end) * 0.5);
                }
            }
            let work = total_contact_work(&w) - work;
            println!("kmh={kmh} aim={aim} centered={centered} kinetic={kinetic} ledger={work} dp={momentum}");
            // Bound both momentum and contact losses. A solver that
            // absorbs the incoming load would also show no positive gain.
            let p = 5. * kmh as f64 / 3.6;
            let limit = 0.05 * p * p / 10.;
            assert!(momentum.length() < 2. * f32::EPSILON as f64 * p);
            for energy in [work, centered, kinetic] {
                assert!((-limit..=0.0001).contains(&energy), "{energy}");
            }
        }
    }
}
