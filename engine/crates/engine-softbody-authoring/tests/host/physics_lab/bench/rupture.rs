//! Follow a free tensile coupon through rupture, then probe the new boundary.
//! Only launch conditions vary. No grips, force overrides or resets.
use super::*;
mod glazing_impact;
mod glazing_reference;
mod glazing_second;
mod kit_glazing;
mod pressure;
mod puncture;
mod recording;
use recording::{capture, recorder, sample};
mod skin;
mod uniform;
pub(super) use skin::Skin;

fn axial(b: &Beam) -> bool {
    use engine_softbody::explicit_beams::ExplicitKind::*;
    !matches!(b.kind, JbeamTorsion | JbeamTorsionPair)
}
use crate::invariants_common::exact;
use engine_softbody::{
    explicit_beams::{Triangle, GRAVITY, NODE_CONTACTER},
    explicit_contact::{Dat, ExplicitBeamsWorld},
    jbeam::load_jbeam,
};
use glam::{DVec3, Quat};
use serde_json::json;

// Same three-cell layout as engine-softbody/tests/hood_rupture. Exercise
// import, plastic travel and the link -> triangle ownership map together.
fn sheet(coarse: bool) -> ExplicitBeams {
    spawn(&sheet_source(coarse))
}

fn sheet_source(coarse: bool) -> serde_json::Value {
    let mut nodes = vec![
        json!(["id", "posX", "posY", "posZ"]),
        json!({"nodeWeight":1,"selfCollision":true}),
    ];
    let mut beams = vec![
        json!(["id1:", "id2:"]),
        json!({
            "beamSpring":10000, "beamDamp":0, "beamDeform":100, "beamStrength":"FLT_MAX",
            "deformLimitExpansion":0.32, "rubbleBreakAtExpansion":true
        }),
    ];
    let mut triangles = vec![json!(["id1:", "id2:", "id3:"])];
    for i in 0..4 {
        let x = if coarse {
            i as f32 * 0.2 - 0.3
        } else {
            [-0.3, -0.002, 0.002, 0.3][i]
        };
        let (a, b) = (format!("a{i}"), format!("b{i}"));
        nodes.extend([json!([a, x, 0, -0.1]), json!([b, x, 0, 0.1])]);
        beams.push(json!([a, b]));
        if i > 0 {
            let (c, d) = (format!("a{}", i - 1), format!("b{}", i - 1));
            beams.extend([json!([c, a]), json!([d, b]), json!([c, b])]);
            triangles.extend([json!([c, a, b]), json!([c, b, d])]);
        }
    }
    let mut source =
        json!({"sheet":{"slotType":"main","nodes":nodes,"beams":beams,"triangles":triangles}});
    if !coarse {
        // A narrow strip with axial springs alone folds edge-on under
        // an off-centre impact. Resist rotation about each lip while
        // joined. The engine watches the corresponding tensile edge and
        // drops each restraint automatically on rupture. At a 4 mm arm,
        // 4 Nm/rad corresponds to 250 kN/m, dt sqrt(2k/m) = 0.354.
        source["sheet"]["torsionbars"] = json!([["id1:", "id2:", "id3:", "id4:"], {"spring":4,"damp":0.001},["b0","b1","a1","a2"],["a3","a2","b2","b1"]]);
    }
    source
}

fn spawn(source: &serde_json::Value) -> ExplicitBeams {
    let desc = load_jbeam(&[("sheet.jbeam", &source.to_string())], None).unwrap();
    ExplicitBeams::from_desc_jbeam(&desc, Default::default(), Vec3::ZERO, Vec3::ZERO, exact())
        .unwrap()
        .0
}

// A free elastic probe. Its spring compresses and unloads so the probe
// can physically withdraw even with perfectly inelastic point contact.
fn probe(p: Vec3) -> ExplicitBeams {
    let span = 0.05;
    // For tip stops at v and 2v, the inelastic share of initial energy
    // scales as (1 + 4) m_tip / M. Resolve the contact mass to 1% of M.
    let tip_mass = std::env::var("RUBBLE_LAB_PROBE_TIP_G")
        .map(|g| g.parse::<f32>().expect("probe tip mass in grams"))
        .unwrap_or(5.)
        / 1000.;
    assert!((5e-3..=1e-2).contains(&tip_mass));
    let mut nodes = vec![node(p, tip_mass, NODE_CONTACTER)];
    let mut links = vec![];
    for (x, y) in [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)] {
        let pos = p + Vec3::new(x * span, y * span, 0.1);
        for (i, n) in nodes.iter().enumerate() {
            let k = if i == 0 { 3750. } else { 100000. };
            links.push(jplain(
                i as u32,
                nodes.len() as u32,
                k,
                0.,
                pos.distance(n.pos),
                INF,
                INF,
            ));
        }
        nodes.push(node(pos, (0.5 - tip_mass) / 4., NODE_CONTACTER));
    }
    let mut s = system(nodes, links);
    for n in &mut s.nodes {
        n.vel = -Vec3::Z * 5.;
    }
    s
}

fn world(mut bodies: Vec<ExplicitBeams>, turn: Quat) -> ExplicitBeamsWorld {
    for s in &mut bodies {
        s.ground = -1000.;
        s.surface_contact = true;
        s.edge_contact = true;
        s.dissipative_contact = true;
        s.two_body_contact = true;
        s.vehicle_contact_range = Some(0.0005);
        for n in &mut s.nodes {
            n.pos = turn * n.pos;
            n.vel = turn * n.vel;
        }
        s.finish();
    }
    let mut w = ExplicitBeamsWorld::new(bodies);
    let mut d = Dat::new(0.08, 0.85);
    d.measure_energy = true;
    d.velocity = true;
    w.continuous = Some(d);
    w.enable_ledger();
    w
}

// Independent totals, including spin of the fragments, about the system
// mass centre. Uniform gravity contributes no torque about this point.
fn totals(w: &ExplicitBeamsWorld) -> (f64, DVec3, DVec3) {
    let all = w.vehicles.iter().flat_map(|s| s.nodes.iter());
    let m = all.clone().map(|n| n.mass as f64).sum::<f64>();
    let com = all
        .clone()
        .map(|n| n.pos.as_dvec3() * n.mass as f64)
        .sum::<DVec3>()
        / m;
    let p = all.clone().map(|n| n.vel.as_dvec3() * n.mass as f64).sum();
    let l = all
        .map(|n| (n.pos.as_dvec3() - com).cross(n.vel.as_dvec3()) * n.mass as f64)
        .sum();
    (m, p, l)
}

// Independent geometry oracle at every 0.5 ms endpoint. These faces are
// initially +Z. The projected triangle must remain consistently wound.
// Evaluate where the ray through each probe node pierces a live face.
fn z_gap(w: &ExplicitBeamsWorld) -> f32 {
    projected_gap(w, false)
}
fn projected_gap(w: &ExplicitBeamsWorld, incoming: bool) -> f32 {
    let position = |n: &engine_softbody::explicit_beams::Node| {
        if !incoming || n.has(NODE_IMMOVABLE) {
            n.pos
        } else {
            n.pos + (n.vel + n.force * (STEP / n.mass)) * STEP
        }
    };
    let s = &w.vehicles[0];
    let mut gap = f32::INFINITY;
    for (i, t) in s.triangles.iter().enumerate() {
        if s.tri_torn(i) {
            continue;
        }
        let [a, b, c] = t.nodes.map(|j| position(&s.nodes[j as usize]));
        let normal = (b - a).cross(c - a);
        assert!(
            normal.z > 1e-6,
            "face {i} normal {normal:?} coords {a:?} {b:?} {c:?}"
        );
        for n in &w.vehicles[1].nodes {
            let p = position(n);
            if [(a, b), (b, c), (c, a)]
                .iter()
                .all(|&(u, v)| (v - u).cross(p - u).z >= -1e-7)
            {
                gap = gap.min((p - a).dot(normal) / normal.z);
            }
        }
    }
    gap
}

fn total_contact_work(w: &ExplicitBeamsWorld) -> f64 {
    let ledger = w.ledger.as_ref().unwrap();
    ledger.w_continuous
        + ledger.w_contact_normal
        + ledger.w_contact_friction
        + ledger.w_contact_shift
        + ledger.w_self_contact
}

fn check_contact(r: &mut Run, w: &ExplicitBeamsWorld, open: bool, incident: f32) {
    let stats = &w.continuous.as_ref().unwrap().total;
    let ledger = w.ledger.as_ref().unwrap();
    r.count("Unresolved CCD", stats.ccd.unresolved as usize, 0);
    let work = total_contact_work(w);
    r.band(
        "Tip mass",
        w.vehicles.last().unwrap().nodes[0].mass * 1000.,
        5.,
        10.,
        "g",
    );
    // Open path predicts zero. For a closed launch the entire available
    // input is only a conservation bound. Loss remains unverified.
    let allowance = if open { 0.0001 } else { incident };
    r.band("Total contact work", work as f32, -allowance, 0.0001, "J");
    r.band(
        "Work meter disagreement",
        (stats.contact_work - ledger.w_continuous).abs() as f32,
        0.,
        0.0001,
        "J",
    );
}

fn check_probe(r: &mut Run, w: &ExplicitBeamsWorld, open: bool) {
    check_contact(r, w, open, 6.25);
    let ledger = w.ledger.as_ref().unwrap();
    r.band(
        "Energy change",
        (ledger.mechanical() - ledger.start) as f32,
        -ledger.start as f32,
        0.001,
        "J",
    );
}

#[derive(Clone, Copy, PartialEq)]
enum Shot {
    Intact,
    Corner,
    Opening,
    Survivor,
    Left,
    Right,
}

fn tear(record: bool, shot: Shot, angle: f32, phase: f32, pull: f32) -> Report {
    coupon(record, shot, angle, phase, pull, false)
}

fn coupon(record: bool, shot: Shot, angle: f32, phase: f32, pull: f32, coarse: bool) -> Report {
    let mut s = sheet(coarse);
    let rest: Vec<_> = s.nodes.iter().map(|n| n.pos).collect();
    let mut audit = skin::Audit::new(&s);
    let mut lip_x = None;
    assert_eq!(s.triangles.len(), 6);
    let positive: Vec<_> = s.nodes.iter().map(|n| n.pos.x > 0.).collect();
    let tear = matches!(
        shot,
        Shot::Survivor | Shot::Opening | Shot::Left | Shot::Right
    );
    if tear {
        for (n, right) in s.nodes.iter_mut().zip(&positive) {
            n.vel.x = if *right { pull } else { -pull };
        }
    }
    let tip = coupon_tip(shot, phase);
    let mut striker = probe(tip);
    if matches!(shot, Shot::Left | Shot::Right) {
        for n in &mut striker.nodes {
            n.vel.x = tip.x.signum() * pull;
        }
    }
    if shot == Shot::Corner {
        for n in &mut striker.nodes {
            n.vel.x = 5.;
        }
    }
    let mut w = world(vec![s, striker], Quat::from_rotation_z(angle));
    let mut r = recording::strip(&w, shot, record);
    let (m0, p0, l0) = totals(&w);
    let (mut dp, mut dl) = (0_f64, 0_f64);
    let (mut broken, mut events) = (0, 0);
    let mut min_gap = f32::INFINITY;
    let mut first_hit = None;
    let mut torn = None;
    let mut other_impulse = 0_f32;
    let mut spin = 0_f32;
    r.sheet = Some(audit.observe(&w.vehicles[0]));
    sample(&mut r, &w, 0, false);
    for tick in 1..=180 {
        w.step();
        let s = &w.vehicles[0];
        let tip = &w.vehicles[1].nodes[0];
        let (m, p, l) = totals(&w);
        assert_eq!(m, m0);
        let fall = DVec3::Y * m * GRAVITY as f64 * STEP as f64 * (tick - 1) as f64;
        dp = dp.max((p - p0 - fall).length());
        dl = dl.max((l - l0).length());
        r.sheet = Some(audit.observe(s));
        let now = s.beams.iter().filter(|b| axial(b) && b.broken).count();
        if now > broken {
            events += 1;
            broken = now;
        }
        if now == 3 && s.tri_torn(2) && s.tri_torn(3) {
            torn.get_or_insert(tick);
        }
        min_gap = min_gap.min(z_gap(&w));
        if (tip.vel.z + 5.).abs() > 0.01 {
            if !coarse && first_hit.is_none() && matches!(shot, Shot::Left | Shot::Right) {
                lip_x = Some(
                    skin::lip_x(s, tip.pos, &rest) * if shot == Shot::Left { -1. } else { 1. },
                );
            }
            first_hit.get_or_insert(tick);
        }
        let other = s
            .nodes
            .iter()
            .zip(&positive)
            .filter(|(_, right)| **right == (shot == Shot::Left))
            .map(|(n, _)| n.mass * n.vel.z)
            .sum::<f32>();
        other_impulse = other_impulse.max(other.abs());
        if shot == Shot::Survivor {
            let hit = s
                .nodes
                .iter()
                .zip(&positive)
                .filter(|(_, right)| **right)
                .map(|(n, _)| n);
            let com = hit.clone().map(|n| n.pos).sum::<Vec3>() / 4.;
            let momentum = hit
                .map(|n| (n.pos - com).cross(n.vel) * n.mass)
                .sum::<Vec3>();
            spin = spin.max(momentum.truncate().length());
        }
        sample(&mut r, &w, tick, tick == 180);
    }
    let s = &w.vehicles[0];
    let ledger = w.ledger.as_ref().unwrap();
    let point = &w.vehicles[1].nodes[0];
    if !coarse {
        audit.check(&mut r, tear);
        r.count(
            "Released bend restraints",
            s.beams
                .iter()
                .filter(|b| {
                    b.kind == engine_softbody::explicit_beams::ExplicitKind::JbeamTorsion
                        && b.broken
                })
                .count(),
            if tear { 2 } else { 0 },
        );
        if matches!(shot, Shot::Left | Shot::Right) {
            r.band("Hit inside former hole", lip_x.unwrap_or(0.), 2., 99., "mm");
        }
    }
    r.count("Broken links", broken, if tear { 3 } else { 0 });
    r.count(
        "Wrong link owners",
        s.beams
            .iter()
            .filter(|b| axial(b))
            .filter(|b| b.broken != (tear && positive[b.a as usize] != positive[b.b as usize]))
            .count(),
        0,
    );
    r.count(
        "Wrong live faces",
        (0..6)
            .filter(|&i| s.tri_torn(i) != (tear && (i == 2 || i == 3)))
            .count(),
        0,
    );
    if tear {
        r.band("Distinct releases", events as f32, 2., 3., "");
        r.band("Opening", torn.unwrap_or(0) as f32, 1., 57., "steps");
        r.band("Unstruck normal impulse", other_impulse, 0., 0.0001, "N s");
        r.band(
            "Beam dissipation",
            ledger.beam_dissipation() as f32,
            1.,
            4. * pull * pull,
            "J",
        );
        if shot == Shot::Survivor {
            r.band("Fragment angular impulse", spin, 0.001, 1., "N m s");
        }
    }
    if shot == Shot::Opening {
        r.count("False impacts", first_hit.is_some() as usize, 0);
        r.count(
            "CCD contacts",
            w.continuous.as_ref().unwrap().total.ccd.hits as usize,
            0,
        );
        r.count(
            "Probe nodes still in front",
            w.vehicles[1].nodes.iter().filter(|n| n.pos.z >= 0.).count(),
            0,
        );
        r.band(
            "Ballistic error",
            1000. * (point.pos.z - tip.z + 180. * STEP * 5.).abs(),
            0.,
            0.01,
            "mm",
        );
    } else if shot == Shot::Corner {
        r.band("Impact", first_hit.unwrap_or(0) as f32, 57., 60., "steps");
        r.band("Live face clearance", min_gap * 1000., 0., 3., "mm");
        let axis = Quat::from_rotation_z(angle) * Vec3::X;
        let clearance = w.vehicles[1]
            .nodes
            .iter()
            .map(|n| n.pos.dot(axis))
            .fold(INF, f32::min)
            - s.nodes.iter().map(|n| n.pos.dot(axis)).fold(-INF, f32::max);
        r.band("Lateral clearance", clearance * 1000., 10., 650., "mm");
        let pz = s.nodes.iter().map(|n| -n.mass * n.vel.z).sum();
        r.band("Normal impulse to sheet", pz, 0.001, 2.5, "N s");
    } else {
        r.band("Impact", first_hit.unwrap_or(0) as f32, 57., 60., "steps");
        r.band("Live face clearance", min_gap * 1000., 0., 3., "mm");
        let clearance = w.vehicles[1]
            .nodes
            .iter()
            .map(|n| n.pos.z)
            .fold(INF, f32::min)
            - s.nodes.iter().map(|n| n.pos.z).fold(-INF, f32::max);
        r.band("Withdrawal", clearance * 1000., 10., 450., "mm");
        let pz = s.nodes.iter().map(|n| -n.mass * n.vel.z).sum();
        r.band("Normal impulse to sheet", pz, 2.5, 5., "N s");
    }
    check_probe(&mut r, &w, shot == Shot::Opening);
    r.band("Momentum drift", dp as f32, 0., 0.0001, "N s");
    r.band("Angular drift", dl as f32, 0., 0.001, "N m s");

    r.report
}

pub(super) fn previous_seam() -> Report {
    coupon(true, Shot::Opening, 0., 0., 5., true)
}

#[test]
fn original_three_cell_controls() {
    for shot in [Shot::Intact, Shot::Opening, Shot::Survivor, Shot::Corner] {
        for (angle, phase, pull) in [(0., 0., 5.), (0.73, 0.25, 4.5), (-1.3, 0.75, 5.5)] {
            for c in coupon(false, shot, angle, phase, pull, true).checks {
                assert!(c.pass, "original control {} {}", c.label, c.value);
            }
        }
    }
}

pub(super) fn cases(record: bool) -> Vec<Report> {
    [
        Shot::Intact,
        Shot::Opening,
        Shot::Survivor,
        Shot::Corner,
        Shot::Left,
        Shot::Right,
    ]
    .into_iter()
    .map(|shot| tear(record, shot, 0., 0., 5.))
    .chain([false, true].map(|hard| puncture::run(record, hard, 0.)))
    .chain([pressure::squeeze(record, 0.)])
    .chain(puncture::diagnostics(record))
    .chain(uniform::cases(record))
    .chain([false, true].map(|film| glazing(record, film, 0., 0.)))
    .chain(
        [(false, false), (true, false), (false, true)]
            .map(|(same, miss)| edges(record, same, miss, 0., 0.)),
    )
    .collect()
}

// Negative control. With the same moving probe, the old cell drops
// out from under the tip. Check before the spring base can arrive.
#[test]
fn original_gap_misses_both_lip_tips() {
    for shot in [Shot::Left, Shot::Right] {
        let r = coupon(true, shot, 0., 0., 5., true);
        let tip = &r.frames[60].positions[8];
        assert!(tip[2] < -0.0049);
        assert!(r.frames[60].broken.len() == 3);
    }
}

#[test]
fn tear_rotated_and_between_steps() {
    for shot in [
        Shot::Intact,
        Shot::Opening,
        Shot::Survivor,
        Shot::Corner,
        Shot::Left,
        Shot::Right,
    ] {
        for (angle, phase, pull) in [(0.73, 0.25, 4.5), (-1.3, 0.75, 5.5)] {
            let r = tear(false, shot, angle, phase, pull);
            for c in r.checks {
                assert!(
                    c.pass,
                    "{} at {angle} rad +{phase} step: {} {}",
                    r.scene.name, c.label, c.value
                );
            }
        }
    }
}

// A finite central glass fragment on six brittle edge links. Film retains
// that fragment with three separate elastic ties after the glass cracks.
fn glazing_pane(film: bool) -> (ExplicitBeams, Vec<&'static str>) {
    let mut nodes = vec![json!(["id", "posX", "posY", "posZ"])];
    let mut beams = vec![json!(["id1:", "id2:"])];
    let mut triangles = vec![json!(["id1:", "id2:", "id3:"]), json!(["g0", "g1", "g2"])];
    let mut roles = vec![];
    for (layer, (prefix, radius, offset)) in [("g", 0.12, 0.), ("a", 0.3, 0.5), ("f", 0.24, 0.)]
        .into_iter()
        .enumerate()
    {
        if !film && layer == 2 {
            continue;
        }
        for i in 0..3 {
            let a = std::f32::consts::TAU * (i as f32 + offset) / 3.;
            nodes.push(json!([format!("{prefix}{i}"),radius*a.cos(),0,radius*a.sin(),{"nodeWeight":0.1,"fixed":layer!=0,"selfCollision":true}]));
        }
    }
    beams.push(
        json!({"beamSpring":200000,"beamDamp":0,"beamDeform":"FLT_MAX","beamStrength":"FLT_MAX"}),
    );
    for i in 0..3 {
        beams.push(json!([format!("g{i}"), format!("g{}", (i + 1) % 3)]));
        roles.push("Shard");
    }
    beams.push(json!({"beamStrength":300}));
    for i in 0..3 {
        let g = format!("g{i}");
        let a = format!("a{i}");
        let b = format!("a{}", (i + 2) % 3);
        beams.extend([json!([g, a]), json!([g, b])]);
        triangles.extend([json!([g, b, a]), json!([g, a, format!("g{}", (i + 1) % 3)])]);
        roles.extend(["Glass", "Glass"]);
    }
    if film {
        beams.push(json!({"beamSpring":5000,"beamStrength":250}));
        for i in 0..3 {
            beams.push(json!([format!("g{i}"), format!("f{i}")]));
            roles.push("Film");
        }
    }
    let s = spawn(
        &json!({"pane":{"slotType":"main","nodes":nodes,"beams":beams,"triangles":triangles}}),
    );
    (s, roles)
}

fn glazing(record: bool, film: bool, angle: f32, phase: f32) -> Report {
    let (s, roles) = glazing_pane(film);
    let mut w = world(
        vec![s, probe(Vec3::new(0., 0., 0.05 + phase * STEP * 5.))],
        Quat::from_rotation_z(angle),
    );
    let integrate = glazing_impact::configure(&mut w, &roles);
    let mut peak_gain = 0.0_f64;
    let mut r = recorder(
        &w,
        Scene {
            protocol: Protocol::Launch,
            group: "Interactions",
            name: if film {
                "Glazing · retained"
            } else {
                "Glazing · bare"
            },
            description: if film {
                "After the glass ties break three film straps must retain the central fragment."
            } else {
                "A spring probe strikes a mounted pane. Six brittle ties let the central fragment escape."
            },
            method: "Mounted · impact",
            signal: "Probe tip Z",
            unit: "mm",
        },
        roles,
        record,
    );
    let mut min_gap = INF;
    let mut release = None;
    let mut drift = 0_f32;
    let mut film_load = 0_f32;
    let mut centre = 0_f32;
    let mut exit_gap = 0_f32;
    let mut separated = false;
    let probe_pz = |world: &ExplicitBeamsWorld| {
        world.vehicles[1]
            .nodes
            .iter()
            .map(|n| n.mass * n.vel.z)
            .sum::<f32>()
    };
    let mut return_impulse = 0_f32;
    let mut first_failure = 0_f32;
    let mut expected_broken = [false; 6];
    let mut broken_at = [None; 6];
    let mut previous = [0.; 6];
    let mut forecast = [false; 6];
    let mut peak_load = [0_f32; 6];
    let mut separation_at = None;
    let mut last_impulse = None;
    let mut first_over = None;
    let mut mismatches = 0;
    let original = w.vehicles[0].nodes.clone();
    sample(&mut r, &w, 0, false);
    for tick in 1..=180 {
        // With fast restitution the post-impact position can already be
        // outside the band. Check the incoming unconstrained segment and
        // require a fresh positive impulse on the whole free probe.
        let incoming = if separated {
            projected_gap(&w, true)
        } else {
            INF
        };
        let live_before = glazing_impact::live_mask(&w.vehicles[0]);
        let before = probe_pz(&w);
        let prior_work = total_contact_work(&w);
        w.step();
        peak_gain = peak_gain.max(total_contact_work(&w) - prior_work);
        let s = &w.vehicles[0];
        // After the first tie opens the fragment can rotate, so hub
        // displacement no longer determines the load on a surviving tie.
        for (i, (broken, b)) in expected_broken.iter_mut().zip(&s.beams[3..9]).enumerate() {
            let extension = s.nodes[b.a as usize]
                .pos
                .distance(s.nodes[b.b as usize].pos)
                - b.rest0;
            if integrate {
                // Check extrapolation against the actual next sample.
                // A clipped kick followed by unloading invalidates the trial.
                assert!(!forecast[i] || b.broken, "tie {i} still live at {tick}");
                let load = 200000. * extension;
                let delta = load - previous[i];
                forecast[i] = false;
                if !b.broken && delta > 0. && load + 0.5 * delta > 300. {
                    // Integrated trapezoid. A 100 g node on a fixed mount
                    // may receive up to twice its axial momentum passively.
                    let duration = 0.5 + (300. - load) / delta;
                    let impulse = STEP * duration * 0.5 * (load - 0.5 * delta + 300.);
                    let a = s.nodes[b.a as usize];
                    let z = s.nodes[b.b as usize];
                    let speed = (a.vel - z.vel).dot((a.pos - z.pos).normalize());
                    forecast[i] = impulse <= 0.2 * speed;
                }
                previous[i] = load;
            }
            if !*broken {
                peak_load[i] = peak_load[i].max(200000. * extension.abs());
            }
            if b.broken {
                broken_at[i].get_or_insert(tick);
            }
            *broken |= extension.abs() > 300. / 200000.;
            mismatches += usize::from(*broken != b.broken);
        }
        if probe_pz(&w) - before >= 0.001 {
            last_impulse = Some(tick);
        }
        if first_over.is_none() && total_contact_work(&w) < -0.05 * 6.25 {
            first_over = Some(tick);
            glazing_impact::report_loss(&w, live_before, tick);
        }
        let gap = z_gap(&w);
        min_gap = min_gap.min(gap);
        let travel = -s.nodes[..3].iter().map(|n| n.pos.z).sum::<f32>() / 3.;
        if first_failure == 0. && s.beams[3..9].iter().any(|b| b.broken) {
            first_failure = travel;
        }
        for (a, b) in original.iter().zip(&s.nodes).skip(3) {
            drift = drift.max(a.pos.distance(b.pos));
        }
        if s.beams[3..9].iter().all(|b| b.broken) {
            release.get_or_insert(tick);
            if gap.is_finite() {
                exit_gap = exit_gap.max(gap);
            }
            if exit_gap > 0.003 {
                separation_at.get_or_insert(tick);
                separated = true;
            }
            if separated
                && gap.min(incoming) < 0.001
                && w.continuous.as_ref().unwrap().last.ccd.hits > 0
            {
                return_impulse = return_impulse.max(probe_pz(&w) - before);
            }
            for b in &s.beams[9..] {
                film_load = film_load.max(b.force.abs());
            }
        }
        centre = centre.max(travel);
        sample(&mut r, &w, tick, tick == 180);
    }
    let s = &w.vehicles[0];
    let point = w.vehicles[1].nodes[0].pos.z;
    r.band("Release", release.unwrap_or(0) as f32, 20., 180., "steps");
    r.count(
        "Broken ties",
        s.beams.iter().filter(|b| b.broken).count(),
        6,
    );
    let rest = (0.12_f32.powi(2) + 0.3_f32.powi(2) - 0.12 * 0.3).sqrt();
    let axial = 300. / 200000.;
    let expected = (2. * rest * axial + axial * axial).sqrt();
    r.band(
        "Crack onset",
        first_failure * 1000.,
        (expected - 0.006) * 1000.,
        (expected + 0.006) * 1000.,
        "mm",
    );
    r.count("Incorrect tie states", mismatches, 0);
    r.band(
        "Peak travel",
        centre * 1000.,
        expected * 1000.,
        if film { 121. } else { 550. },
        "mm",
    );
    r.band("Live face clearance", min_gap * 1000., 0., 3., "mm");
    r.count(
        "Surviving faces",
        (0..7).filter(|&i| !s.tri_torn(i)).count(),
        1,
    );
    r.count("Central fragment collidable", (!s.tri_torn(0)) as usize, 1);
    r.band("Release gap", exit_gap * 1000., 3., 550., "mm");
    if film {
        r.band("Return impulse", return_impulse, 0.001, 5., "N s");
        r.band("Film load", film_load, 1., 250., "N");
        r.band("Rebound", point * 1000., 1., 450., "mm");
    } else {
        r.band("Passage", -point * 1000., 10., 450., "mm");
    }
    check_probe(&mut r, &w, false);
    r.band("Peak contact gain", peak_gain as f32, 0., 0.0001, "J");
    if r.report.checks.iter().any(|c| !c.pass) {
        let held: Vec<_> = (0..6)
            .filter(|&i| broken_at[i].is_none())
            .map(|i| (i, peak_load[i]))
            .collect();
        eprintln!("V6 {} phase={phase} broken_at={broken_at:?} held_peak_N={held:?} first_3mm_gap={separation_at:?} last_impulse={last_impulse:?} historical_5pct_step={first_over:?}", r.report.scene.name);
    }
    r.report
}

#[test]
fn glazing_rotated_and_between_steps() {
    let mut failed = vec![];
    for film in [false, true] {
        for i in 0..8 {
            let angle = 0.73 * i as f32;
            let phase = i as f32 / 8.;
            let r = glazing(false, film, angle, phase);
            for c in r.checks {
                if !c.pass {
                    failed.push(format!(
                        "FAIL {} at {angle} rad +{phase} step: {} {}",
                        r.scene.name, c.label, c.value
                    ));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

// Orthogonal free triangles. No vertex projects onto the opposing
// triangle at the encounter. Only interior edge-edge contact can stop it.
fn wings(same: bool, miss: bool, phase: f32) -> Vec<ExplicitBeams> {
    let mut bodies = vec![];
    let mut s = ExplicitBeams::empty(exact());
    s.collision_range = 0.002;
    for (up, axis) in [(1., Vec3::X), (-1., Vec3::Y)] {
        let centre = Vec3::Z * up * (0.05 + 5. * STEP * phase)
            + if miss && up < 0. {
                0.065 * Vec3::X
            } else {
                Vec3::ZERO
            };
        let id = s.nodes.len() as u32;
        for (pos, m) in [
            (centre - axis * 0.06, 0.005),
            (centre + axis * 0.06, 0.005),
            (centre + up * Vec3::Z * 0.1, 0.49),
        ] {
            let mut n = node(pos, m, NODE_CONTACTER);
            n.vel.z = -up * 5.;
            s.nodes.push(n);
        }
        for (a, b, k) in [
            (id, id + 1, 20000.),
            (id, id + 2, 6800.),
            (id + 1, id + 2, 6800.),
        ] {
            let l = s.nodes[a as usize].pos.distance(s.nodes[b as usize].pos);
            s.beams.push(jplain(a, b, k, 0., l, INF, INF));
        }
        s.triangles.push(Triangle {
            nodes: [id, id + 1, id + 2],
            wait: 0,
            idle: 0,
        });
        if !same && up > 0. {
            bodies.push(s);
            s = ExplicitBeams::empty(exact());
            s.collision_range = 0.002;
        }
    }
    bodies.push(s);
    bodies
}

fn edges(record: bool, same: bool, miss: bool, angle: f32, phase: f32) -> Report {
    let mut w = world(wings(same, miss, phase), Quat::from_rotation_z(angle));
    let mut r = recorder(
        &w,
        Scene {
            protocol: Protocol::Launch,
            name: if miss {
                "Edges · near miss"
            } else if same {
                "Edges · self contact"
            } else {
                "Edges · two bodies"
            },
            method: "Free flight · edge sweep",
            group: "Interactions",
            description: if miss {
                "Move one edge five millimetres past the other. The triangles should pass without contact."
            } else {
                "Two spring-backed edges approach one another at right angles. The impact is between the endpoints, so vertex checks alone cannot prevent crossing."
            },
            signal: "Normal impulse",
            unit: "N s",
        },
        vec!["Wing"; w.vehicles[0].beams.len()],
        record,
    );
    let mut closest = INF;
    let mut crossings = 0;
    let mut gap = 0.;
    let mut impulse = 0.;
    let mut error = 0_f32;
    let mut first = None;
    let (m, p, l) = totals(&w);
    let mut dp = 0_f64;
    let mut dl = 0_f64;
    for tick in 0usize..=140 {
        if tick > 0 {
            w.step();
        }
        let all = w.vehicles.iter().flat_map(|s| &s.nodes);
        let a = all.clone().take(3);
        let b = all.skip(3);
        gap = a.clone().map(|n| n.pos.z).fold(INF, f32::min)
            - b.map(|n| n.pos.z).fold(-INF, f32::max);
        // Compare Z at the same projected point. Using the extremal
        // endpoints would report a false penetration as the wings tilt.
        let nodes: [Vec3; 6] = std::array::from_fn(|i| {
            if same {
                w.vehicles[0].nodes[i].pos
            } else {
                w.vehicles[i / 3].nodes[i % 3].pos
            }
        });
        for i in 0..3 {
            let u = nodes[(i + 1) % 3] - nodes[i];
            for j in 3..6 {
                let v = nodes[3 + (j + 1) % 3] - nodes[j];
                let delta = nodes[j] - nodes[i];
                let det = u.cross(v).z;
                if det.abs() < 1e-10 {
                    continue;
                }
                let t = delta.cross(v).z / det;
                let q = delta.cross(u).z / det;
                if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&q) {
                    closest = closest.min((u * t - v * q - delta).z);
                }
            }
        }
        crossings += if same {
            w.own_crossings_at(0).len()
        } else {
            w.mesh_crossings()
        };
        impulse = a.map(|n| n.mass * (n.vel.z + 5.)).sum::<f32>();
        if impulse.abs() > 1e-4 {
            first.get_or_insert(tick);
        }
        if miss {
            let expected = 0.1 + (phase - tick as f32) * 10. * STEP;
            error = error.max((nodes[0].z - nodes[3].z - expected).abs());
        }
        let (mass, p1, l1) = totals(&w);
        assert_eq!(m, mass);
        let fall = DVec3::Y * m * GRAVITY as f64 * STEP as f64 * tick.saturating_sub(1) as f64;
        dp = dp.max((p1 - p - fall).length());
        dl = dl.max((l1 - l).length());
        capture(&mut r, &w, 0, tick, tick == 140, impulse);
    }
    let stats = &w.continuous.as_ref().unwrap().total;
    r.count("Triangle crossings", crossings, 0);
    if miss {
        r.count("False impacts", first.is_some() as usize, 0);
        r.band("Ballistic error", 1000. * error, 0., 0.01, "mm");
        r.count("CCD contacts", stats.ccd.hits as usize, 0);
    } else {
        r.band(
            "First contact",
            first.unwrap_or(0) as f32,
            19.,
            22.,
            "steps",
        );
        r.band("Minimum axial clearance", 1000. * closest, 0., 7., "mm");
        r.band("Separation", 1000. * gap, 10., 650., "mm");
        r.band("Normal impulse", impulse, 2.5, 5., "N s");
    }
    r.band("Momentum drift", dp as f32, 0., 0.0001, "N s");
    r.band("Angular drift", dl as f32, 0., 0.001, "N m s");
    let ledger = w.ledger.as_ref().unwrap();
    let shift = 0.5
        * STEP as f64
        * w.vehicles
            .iter()
            .flat_map(|s| &s.nodes)
            .map(|n| n.vel.as_dvec3().dot(n.force.as_dvec3()))
            .sum::<f64>();
    // As in contact_known_solutions::shadow, position and velocity are
    // staggered. For undamped elastic wings include the half-step work.
    r.band(
        "Integrator energy change",
        (ledger.mechanical() - ledger.start + shift) as f32,
        -0.05 * 12.5,
        0.001,
        "J",
    );
    check_contact(&mut r, &w, miss, 12.5);
    r.report
}

#[test]
fn orthogonal_edges_between_steps() {
    for same in [false, true] {
        for miss in [false, true] {
            for i in 0..8 {
                let angle = 0.73 * i as f32;
                let phase = i as f32 / 8.;
                let r = edges(false, same, miss, angle, phase);
                for c in r.checks {
                    assert!(
                        c.pass,
                        "{} same={same} at {angle} rad +{phase} step: {} {}",
                        r.scene.name, c.label, c.value
                    );
                }
            }
        }
    }
}

fn coupon_tip(shot: Shot, phase: f32) -> Vec3 {
    Vec3::new(
        match shot {
            Shot::Left => -0.045,
            Shot::Right => 0.045,
            Shot::Survivor => 0.31,
            Shot::Corner => 0.295 - (0.145 + phase * 5. * STEP),
            _ => 0.,
        },
        if shot == Shot::Corner { 0.095 } else { 0.04 },
        0.145 + phase * 5. * STEP,
    )
}
