//! Low-energy contact on exported glazing before any damage.
//! The tap targets each *actual offset triangle*. It cannot certify
//! alignment with the glass. The separate free point starts outside the
//! visible pane and must meet an obstacle before traversing its thickness.
//! This is the elastic limit, not a measured restitution for glass.
use super::*;
use engine_softbody_authoring::{
    authoring::{
        fe_import::kit_car,
        skin::{self, unit_kind, ShowcaseVisual},
    },
    crash_templates, flexmesh, flexskin, glb,
};

#[path = "../../../../kit_corner_fixture/mod.rs"]
mod kit_corner_fixture;

#[path = "curvature.rs"]
mod curvature;

#[path = "curved.rs"]
mod curved;

fn load() -> (ExplicitBeams, ShowcaseVisual) {
    let name = "kit_midsize";
    let files = if std::env::var_os("KIT_CORNER_RIG").is_some() {
        kit_corner_fixture::files()
    } else {
        let work = std::env::temp_dir().join(format!("kit-glazing-{}", std::process::id()));
        let built = kit_car::build(name, "{}", &work);
        let _ = std::fs::remove_dir_all(&work);
        built.unwrap().files
    };
    let file = |ext: &str| {
        files
            .iter()
            .find(|(p, _)| p.ends_with(ext))
            .unwrap()
            .1
            .as_slice()
    };
    let t = crash_templates::template_from_files(name, &files).unwrap();
    let (car, _) =
        ExplicitBeams::from_desc_jbeam_raycast(&t.desc, Vec3::ZERO, Vec3::ZERO, t.settings)
            .unwrap();
    let refs: Vec<_> = files
        .iter()
        .filter(|(p, _)| p.ends_with(".jbeam"))
        .map(|(p, b)| (p.as_str(), std::str::from_utf8(b).unwrap()))
        .collect();
    let pc = std::str::from_utf8(file(".pc")).unwrap();
    let flex = engine_softbody::jbeam::assembled_rows(&refs, Some(pc), "flexbodies").unwrap();
    let g = glb::read(file(".glb")).unwrap();
    let meshes: Vec<_> = g.meshes.iter().map(|m| flexskin::glb_mesh(&g, m)).collect();
    let sk = flexskin::SkinBytes::parse(file(".rskin")).unwrap();
    let (vis, _) = flexmesh::jbeam_visual_skin(
        &flex,
        &[],
        &t.desc,
        &car,
        &meshes,
        &Default::default(),
        [0.5, 0.1, 0.1],
        Some(flexskin::SkinRef::Bytes(&sk)),
    )
    .unwrap();
    (car, vis)
}

#[test]
#[ignore = "builds the stock kit midsize"]
fn intact_openings() {
    let (car, vis) = load();
    let mut panes = 0;
    let mut measurements = vec![];
    let mut failures = vec![];
    let surface = engine_softbody::explicit_contact::contact_surface_positions(&car);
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
        assert!(!u.beams.is_empty());
        panes += 1;
        let samples: Vec<_> = vis
            .positions
            .iter()
            .zip(&vis.unit)
            .filter(|(_, j)| **j == i as u32)
            .map(|(p, _)| Vec3::from(*p))
            .collect();
        let center = samples.iter().copied().sum::<Vec3>() / samples.len() as f32;
        let (dir, across) = if screen {
            (Vec3::Z, Vec3::X)
        } else {
            (Vec3::X * center.x.signum(), Vec3::Z)
        };
        for lane in [-0.075, 0.075] {
            let p = center + across * lane;
            let mut intersections: Vec<_> = vis
                .indices
                .chunks_exact(3)
                .filter(|t| t.iter().all(|&j| vis.unit[j as usize] == i as u32))
                .filter_map(|t| {
                    ray(
                        p,
                        dir,
                        [0, 1, 2].map(|k| vis.positions[t[k] as usize].into()),
                    )
                })
                .collect();
            intersections.sort_by(|a, b| a.t.total_cmp(&b.t));
            let glass = *intersections.last().unwrap();
            let inside = intersections[0];
            assert_eq!(intersections.len(), 2, "expected two glass surfaces");
            let thickness = (glass.t - inside.t) * glass.n.dot(dir);
            assert!(thickness > 0.);
            let (r, ids) = car
                .triangles
                .iter()
                .enumerate()
                .filter(|(j, t)| {
                    !car.tri_torn(*j)
                        && !car.tri_anti_only(*j)
                        && t.nodes.iter().all(|&v| !car.is_retired(v as usize))
                })
                .filter_map(|(_, t)| {
                    let ids = t.nodes.map(|j| j as usize);
                    ray(p, dir, ids.map(|j| car.origin + surface[j])).map(|h| (h, ids))
                })
                .max_by(|a, b| a.0.t.total_cmp(&b.0.t))
                .unwrap();
            let pos = p + dir * r.t;
            let delta = (r.t - glass.t) * glass.n.dot(dir);
            println!(
                "{} x={lane} depth={delta} ids={ids:?} ray={r:?} glass={glass:?}",
                u.name
            );
            // Isolate the coarse triangle oracle. The complete vehicle
            // below must contact its actual glass before this proxy.
            let mut frame = car.clone();
            frame.laminates.clear();
            let control = hit(&frame, pos, r.n, 5.);
            let actual = hit(&frame, pos, r.n, -5.);
            let probe = |w: &ExplicitBeamsWorld| w.vehicles[1].nodes[0];
            let mass = probe(&control).mass;
            // A point moving normally into the triangle changes its relative
            // velocity by J (1/m + sum w_i²/m_i). Reflection adds 10 m/s.
            // The outward run subtracts the gravitational kick and verifies
            // there is no adhesive impulse on withdrawal.
            let mut inv = 1. / mass;
            for (j, weight) in ids.into_iter().zip(r.w) {
                inv += weight * weight / car.nodes[j].mass;
            }
            let expected = 10. / inv;
            let observed = (probe(&actual).vel - probe(&control).vel + 10. * r.n) * mass;
            println!(
                "expected {} observed {:?} err={} work={} control={} unresolved={}",
                expected,
                observed,
                (observed - expected * r.n).length(),
                total_contact_work(&actual),
                total_contact_work(&control),
                actual.continuous.as_ref().unwrap().total.ccd.unresolved
            );
            let mut reactions = vec![];
            let mut err = (observed - expected * r.n).length();
            for (j, weight) in ids.into_iter().zip(r.w) {
                let impulse = (actual.vehicles[0].nodes[j].vel - control.vehicles[0].nodes[j].vel)
                    * car.nodes[j].mass;
                err = err.max((impulse + expected * weight * r.n).length());
                let on_ring = u.beams.iter().any(|&k| {
                    let b = &car.beams[k as usize];
                    b.a as usize == j || b.b as usize == j
                });
                reactions.push(json!({"node":j,"mass":car.nodes[j].mass,"position":surface[j].to_array(),"weight":weight,"impulse":impulse.to_array(),"frame":on_ring}));
                println!(
                    "reaction {j} impulse={impulse} err={}",
                    (impulse + expected * weight * r.n).length()
                );
            }
            let work = total_contact_work(&actual);
            let states: Vec<_> = actual.vehicles[0]
                .beams
                .iter()
                .map(|b| skin::BeamState {
                    broken: b.broken,
                    rest: b.rest,
                })
                .collect();
            let held = !skin::unit_states(&vis, &states)[i].broken;
            let outward = (probe(&control).vel - 5. * r.n).length();
            let valid = held
                && outward < 1e-5
                && err < 1e-5
                && work.abs() < 1e-4
                && total_contact_work(&control).abs() < 1e-4
                && actual.continuous.as_ref().unwrap().total.ccd.unresolved == 0
                && reactions.iter().any(|r| r["frame"] == true);
            if !valid {
                failures.push(format!(
                    "{} lane={lane} error={err} work={work} held={held} outward={outward}",
                    u.name
                ));
            }
            let mut record = json!({
                "name":u.name,"lane":lane,"position":pos.to_array(),"glass":(p+dir*glass.t).to_array(),
                "normal":r.n.to_array(),"depth":delta,"reactions":reactions,"expected":expected,
                "observed":observed.to_array(),"error":err,"work":work,"held":held,"valid":valid,
            });
            let shot = PaneShot {
                unit: i,
                lane,
                p,
                dir,
                glass,
                inside,
                frame: r,
                ids,
            };
            record
                .as_object_mut()
                .unwrap()
                .extend(shot.measure(&car, &vis, &mut failures));
            measurements.push(record);
        }
    }
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT").map(std::path::PathBuf::from) {
        std::fs::create_dir_all(&dir).unwrap();
        let raw = serde_json::to_string_pretty(&measurements).unwrap();
        std::fs::write(dir.join("panes.json"), &raw).unwrap();
        curvature::measure(&car, &vis, Some(&dir));
        curved::measure(&car, &vis, Some(&dir));
        std::fs::write(
            dir.join("index.html"),
            include_str!("kit_glazing.html").replace("__PANES__", &raw),
        )
        .unwrap();
    }
    for failure in &failures {
        println!("FAIL {failure}");
    }
    assert_eq!(panes, 3);
    assert!(failures.is_empty(), "{failures:?}");
}
#[derive(Clone, Copy, Debug)]
struct Ray {
    t: f32,
    n: Vec3,
    w: [f32; 3],
}

fn ray(p: Vec3, dir: Vec3, [a, b, c]: [Vec3; 3]) -> Option<Ray> {
    let cross = (b - a).cross(c - a);
    let det = cross.dot(dir);
    if det.abs() < 1e-10 {
        return None;
    }
    let t = (a - p).dot(cross) / det;
    let w = [
        (b - p).cross(c - p),
        (c - p).cross(a - p),
        (a - p).cross(b - p),
    ]
    .map(|v| v.dot(dir) / det);
    (w.iter().all(|&x| x >= 0.)).then_some(Ray {
        t,
        n: det.signum() * cross.normalize(),
        w,
    })
}

fn hit(car: &ExplicitBeams, point: Vec3, normal: Vec3, speed: f32) -> ExplicitBeamsWorld {
    let mut w = launch(car, point, normal, speed);
    w.step();
    w
}

fn launch(car: &ExplicitBeams, point: Vec3, normal: Vec3, speed: f32) -> ExplicitBeamsWorld {
    launch_points(car, &[(point + 0.001 * normal, normal * speed)])
}

fn launch_points(car: &ExplicitBeams, particles: &[(Vec3, Vec3)]) -> ExplicitBeamsWorld {
    let mut bodies = vec![car.clone()];
    for &(pos, vel) in particles {
        let mut tip = node(pos, 0.005, NODE_CONTACTER);
        tip.vel = vel;
        bodies.push(system(vec![tip], vec![]));
    }
    let mut w = world(bodies, Quat::IDENTITY);
    let d = w.continuous.as_mut().unwrap();
    d.surface_impacts = true;
    // Resolve the actual offset vertices used by the ray oracle.
    d.paint = true;
    d.velocity_restitution = 1.;
    w
}

#[path = "kit_side.rs"]
mod kit_side;

#[path = "skin_load.rs"]
mod skin_load;

struct PaneShot {
    unit: usize,
    lane: f32,
    p: Vec3,
    dir: Vec3,
    glass: Ray,
    inside: Ray,
    frame: Ray,
    ids: [usize; 3],
}

impl PaneShot {
    fn measure(
        self,
        car: &ExplicitBeams,
        vis: &ShowcaseVisual,
        failures: &mut Vec<String>,
    ) -> serde_json::Map<String, serde_json::Value> {
        let Self {
            unit: i,
            lane,
            p,
            dir,
            glass,
            inside,
            frame: r,
            ids,
        } = self;
        let name = &vis.units[i].name;
        let screen = vis.units[i].kind == unit_kind::LAMINATED;
        let delta = (r.t - glass.t) * glass.n.dot(dir);
        let thickness = (glass.t - inside.t) * glass.n.dot(dir);
        let probe = |w: &ExplicitBeamsWorld| w.vehicles[1].nodes[0];
        // The first physical obstacle must lie within the pane.
        // 10 µm accounts for f32 intersection roundoff. Cast a real
        // point too. Gravity has no component along either test axis.
        let frame_aligned = delta >= -thickness - 1e-5 && delta <= 1e-5;
        let start = p + dir * glass.t;
        let mut free = hit(car, start, dir, -5.);
        // The flat frame and curved pane are distinct obstacles. For a
        // laminate, reconstruct the actual strike depth from the kink in
        // the point trajectory, independently of the solver's hit time.
        let contact_depth;
        let mut gaps = vec![];
        let tap_ms;
        let mut timing_ok = true;
        let faces: Vec<_> = vis
            .indices
            .chunks_exact(3)
            .filter(|f| f.iter().all(|&k| vis.unit[k as usize] == i as u32))
            .map(|f| [0, 1, 2].map(|k| f[k] as usize))
            .collect();
        if !screen {
            kit_side::check(car, vis, i, p, dir, &faces);
        }
        {
            let away = hit(car, start, dir, 5.);
            let q = probe(&free);
            let a = probe(&away);
            let dv = q.vel - a.vel + 10. * dir;
            let dx = (q.pos + free.vehicles[1].origin) - (a.pos + away.vehicles[1].origin)
                + 10. * STEP * dir;
            let time = STEP - dx.dot(dv) / dv.length_squared();
            let hits = &free.continuous.as_ref().unwrap().laminate_hits;
            let consistent = matches!(hits.as_slice(), [(1,t)] if (t.time-time as f64).abs() < 1e-6
                    && t.impulse.distance((dv*q.mass).as_dvec3()) < 1e-7);
            if !consistent
                || !time.is_finite()
                || (time - 0.0002).abs() >= 1e-6
                || !away.continuous.as_ref().unwrap().laminate_hits.is_empty()
                || (a.vel.dot(dir) - 5.).abs() > 1e-5
            {
                timing_ok = false;
                failures.push(format!(
                    "{} lane {lane} strike time {time} vs 0.0002 s, events {hits:?}",
                    name
                ));
            }
            tap_ms = time.is_finite().then_some(time * 1000.);
            contact_depth = (0.001 - time * 5.) * glass.n.dot(dir);
        }
        let aligned = timing_ok && contact_depth >= -thickness - 1e-5 && contact_depth <= 1e-5;
        let mut travel = vec![];
        for tick in 1..=(((glass.t - inside.t) + 0.002) / (STEP * 5.)).ceil() as usize {
            if tick > 1 {
                free.step();
            }
            let n = probe(&free);
            if screen {
                let car = &free.vehicles[0];
                let nodes = car
                    .nodes
                    .iter()
                    .map(|q| q.pos + car.origin)
                    .collect::<Vec<_>>();
                let (pose, _) = skin::deform(vis, &nodes);
                let [(inner, _), (outer, _)] =
                    skin_load::intersections(n.pos + free.vehicles[1].origin, &faces, &pose);
                let gap = -outer.t * outer.n.z;
                if !(gap > 0. && inner.t < outer.t) {
                    failures.push(format!(
                        "{} lane {lane} entered visible glass on step {tick}",
                        name
                    ));
                }
                gaps.push(gap);
            }
            travel.push([
                (n.pos + free.vehicles[1].origin - p).dot(dir) - inside.t,
                n.vel.dot(dir),
            ]);
        }
        // An oblique reflection may still advance along the shot
        // axis. Require separation from the *moving* triangle.
        let v_face: Vec3 = ids
            .into_iter()
            .zip(r.w)
            .map(|(j, w)| free.vehicles[0].nodes[j].vel * w)
            .sum();
        let leaving = if screen {
            let n = gaps.len();
            (gaps[n - 1] - gaps[n - 2]) / STEP
        } else {
            (probe(&free).vel - v_face).dot(r.n)
        };
        let contacted = leaving > 0. && travel.iter().any(|q| q[1] > -5. + 1e-5);
        let energy_ok = total_contact_work(&free).abs() < 1e-4
            && free.continuous.as_ref().unwrap().total.ccd.unresolved == 0;
        println!(
            "{} aligned={aligned} contacted={contacted} path={travel:?} work={}",
            name,
            total_contact_work(&free)
        );
        if !aligned || !contacted || !energy_ok {
            failures.push(format!("{} lane {lane} m, contact offset {contact_depth}, frame offset {delta} m vs glass thickness {thickness} m, contacted={contacted} energy_ok={energy_ok}",name));
        }

        serde_json::Map::from_iter([
            ("aligned".into(), json!(aligned)),
            ("frame_aligned".into(), json!(frame_aligned)),
            ("contact_depth".into(), json!(contact_depth)),
            ("tap_ms".into(), json!(tap_ms)),
            ("outer_gaps".into(), json!(gaps)),
            ("thickness".into(), json!(thickness)),
            ("contacted".into(), json!(contacted)),
            ("travel".into(), json!(travel)),
            ("separation_speed".into(), json!(leaving)),
            ("energy_ok".into(), json!(energy_ok)),
            ("free_work".into(), json!(total_contact_work(&free))),
        ])
    }
}

#[path = "kit_second.rs"]
mod kit_second;

#[path = "kit_impact.rs"]
mod kit_impact;
