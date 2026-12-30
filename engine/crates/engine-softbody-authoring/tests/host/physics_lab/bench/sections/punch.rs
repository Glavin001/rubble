//! A free punch collides with one valley of a corrugated strip.
//! Force-depth and unloading follow from two inclined bars and energy.
use super::*;
use engine_softbody::explicit_beams::{Triangle, GRAVITY, NODE_CONTACTER};
use engine_softbody::explicit_contact::{Dat, ExplicitBeamsWorld};

const SPAN: f32 = 0.12;
const DEPTH: f32 = 0.05;
const L: f32 = 0.13;
const K: f32 = 500.;
const PROOF: f32 = 1.5;
const MASS: f32 = 48.;

fn setup(x: f32, sign: f32, speed: f32) -> ExplicitBeamsWorld {
    let mut strip = Rig::default();
    for i in 0..7 {
        let fixed = i % 2 == 0;
        let p = Vec3::new(
            (i as f32 - 3.) * SPAN,
            0.,
            if fixed { 0. } else { -sign * DEPTH },
        );
        strip.point(p, fixed);
        if i != 0 {
            strip.link(i - 1, i, K, 0., PROOF, INF, "Fold");
        }
    }
    let mut strip = system(
        strip
            .points
            .into_iter()
            .map(|(p, fixed)| {
                node(
                    p,
                    1.,
                    if fixed {
                        NODE_IMMOVABLE
                    } else {
                        NODE_CONTACTER
                    },
                )
            })
            .collect(),
        strip.beams,
    );
    // The centroid is directly above the target so the normal impulse
    // splits equally across the three corners of the free tool face.
    let corners = [(-0.03, -0.02), (0.03, -0.02), (0., 0.04)];
    let points: Vec<_> = corners
        .map(|(dx, dy)| {
            let mut p = node(Vec3::new(x + dx, dy, -sign * (DEPTH - 0.002)), MASS / 3., 0);
            p.vel.z = -sign * speed;
            p
        })
        .into();
    let links = (0..3)
        .map(|i| {
            let j = (i + 1) % 3;
            jplain(
                i as u32,
                j as u32,
                100_000.,
                0.,
                points[i].pos.distance(points[j].pos),
                INF,
                INF,
            )
        })
        .collect();
    let mut tool = system(points, links);
    tool.triangles.push(Triangle {
        nodes: [0, 1, 2],
        wait: 0,
        idle: 0,
    });
    for body in [&mut tool, &mut strip] {
        body.surface_contact = true;
        body.edge_contact = true;
        body.dissipative_contact = true;
        body.two_body_contact = true;
        body.vehicle_contact_range = Some(0.0005);
        body.finish();
    }
    let mut world = ExplicitBeamsWorld::new(vec![strip, tool]);
    let mut dat = Dat::new(0.08, 0.85);
    dat.velocity = true;
    // The contact that velocity contact replaced: bare sheets touch, not 0.5 mm apart.
    dat.velocity_laws = false;
    dat.measure_energy = true;
    world.continuous = Some(dat);
    world.enable_ledger();
    world
}

fn recorder(world: &ExplicitBeamsWorld, name: &'static str, record: bool) -> Run {
    let mut view = world.vehicles[0].clone();
    let mut roles = vec!["Fold"; view.beams.len()];
    let tool = &world.vehicles[1];
    let shift = view.nodes.len();
    view.nodes.extend_from_slice(&tool.nodes);
    for mut b in tool.beams.iter().cloned() {
        b.a += shift as u32;
        b.b += shift as u32;
        view.beams.push(b);
        roles.push("Tool");
    }
    Run::new(Scene{
        protocol: Protocol::Launch,
        group:"Sections",name,method:"Free punch · continuous contact",
        description:"A triangular tool strikes one supported fold. Track the force and permanent change in depth as the free tool rebounds.",
        signal:"Added depth",unit:"mm",
    },view,roles,vec![[shift,shift+1,shift+2]],record)
}

// Solve W=2∫F dl, accounting for both arms of the V.
fn prediction(energy: f32) -> (f32, f32) {
    let yield_energy = PROOF * PROOF / K;
    let plastic = (energy - yield_energy).max(0.) / (2. * PROOF);
    let elastic = (energy.min(yield_energy) / K).sqrt();
    let depth = |extension: f32| ((L + extension).powi(2) - SPAN * SPAN).sqrt() - DEPTH;
    (depth(plastic + elastic), depth(plastic))
}

pub(super) fn dent(record: bool, energy: f32, offset: bool, sign: f32) -> Report {
    let heavy = energy > PROOF * PROOF / K;
    let x = if offset { 2. * SPAN } else { 0. };
    let mut world = setup(x, sign, (2. * energy / MASS).sqrt());
    let name = if !heavy {
        "Punch · elastic"
    } else if sign < 0. {
        "Punch · offset reverse"
    } else {
        "Punch · permanent"
    };
    let mut r = recorder(&world, name, record);
    let hit = if offset { 5 } else { 3 };
    let mut max_depth = 0_f32;
    let mut force_error = 0_f32;
    let mut min_gap = INF;
    let mut gap = 0.;
    let mut set = None;
    let mut untouched = 0_f32;
    r.sample(Input::launch(world.vehicles[1].nodes[0].vel), 0., false);
    for tick in 1..=6000 {
        world.step();
        // As on the single-body bench, take out only the next
        // step's gravity load. The tool and fold are free throughout.
        for v in &mut world.vehicles {
            for n in &mut v.nodes {
                n.force.y -= n.mass * GRAVITY;
            }
        }
        let strip = &world.vehicles[0];
        let tool = &world.vehicles[1];
        let valley = &strip.nodes[hit];
        let depth = -sign * valley.pos.z;
        max_depth = max_depth.max(depth - DEPTH);
        let length = SPAN.hypot(depth);
        let plastic = (SPAN.hypot(max_depth + DEPTH) - L - PROOF / K).max(0.);
        let expected = 2. * K * (length - L - plastic) * depth / length;
        let actual = sign * valley.force.z;
        if set.is_none() {
            force_error = force_error.max((actual - expected).abs());
            if max_depth > 0.001 && actual <= 0. {
                set = Some(depth - DEPTH);
            }
        }
        for i in [1, 3, 5] {
            if i != hit {
                untouched = untouched.max((strip.nodes[i].pos.z + sign * DEPTH).abs());
            }
        }
        gap = tool
            .nodes
            .iter()
            .map(|n| sign * (n.pos.z - valley.pos.z))
            .fold(INF, f32::min);
        min_gap = min_gap.min(gap);
        let done = gap > 0.003 && set.is_some();
        r.s.nodes[..7].copy_from_slice(&strip.nodes);
        r.s.nodes[7..].copy_from_slice(&tool.nodes);
        r.s.beams[..6].clone_from_slice(&strip.beams);
        r.tick = tick;
        r.sample(Input::free(), 1000. * (depth - DEPTH), done || tick == 6000);
        if done {
            break;
        }
    }
    // A 1 kg valley and the centred tool share normal speed at capture.
    // Momentum gives v' = M v / (M + 1), hence loss E / (M + 1).
    // Resolve the interval with the same integration allowance used by
    // the independent kinetic + elastic + plastic balance below.
    let capture = energy / (MASS + 1.);
    let resolution = energy * 0.01;
    let (lo, lo_set) = prediction(energy - capture - resolution);
    let (hi, hi_set) = prediction(energy - capture + resolution);
    let ledger = world.ledger.as_ref().unwrap();
    let contact = ledger.w_continuous
        + ledger.w_contact_normal
        + ledger.w_contact_friction
        + ledger.w_contact_shift
        + ledger.w_self_contact;
    r.band(
        "Contact work",
        contact as f32 * 1000.,
        -(capture + resolution) * 1000.,
        -(capture - resolution) * 1000.,
        "mJ",
    );
    let plastic_work = 2. * PROOF * (SPAN.hypot(max_depth + DEPTH) - L - PROOF / K).max(0.);
    let final_energy = (ledger.kinetic + ledger.elastic) as f32 + plastic_work;
    r.band(
        "Energy balance error",
        100. * ((final_energy - contact as f32) / energy - 1.).abs(),
        0.,
        1.,
        "%",
    );
    r.band(
        "Kinetic, stored and plastic work fraction",
        final_energy / energy,
        0.94,
        1.001,
        "",
    );
    r.count(
        "Unresolved contacts",
        world.continuous.as_ref().unwrap().total.ccd.unresolved as usize,
        0,
    );
    r.band(
        "Peak dent",
        1000. * max_depth,
        1000. * lo - 0.05,
        1000. * hi + 0.05,
        "mm",
    );
    r.band(
        "Dent at first zero load",
        set.unwrap_or(-1.) * 1000.,
        lo_set * 1000. - 0.05,
        hi_set * 1000. + 0.05,
        "mm",
    );
    r.band("Force-depth error", force_error, 0., 0.015, "N");
    r.band("Adjacent fold movement", untouched * 1000., 0., 0.01, "mm");
    r.band("Minimum gap", min_gap * 1000., 0., 0.01, "mm");
    r.band("Withdrawal", gap * 1000., 3., 5., "mm");
    r.count(
        "Yielded arms",
        world.vehicles[0]
            .beams
            .iter()
            .filter(|b| b.rest != b.rest0)
            .count(),
        if heavy { 2 } else { 0 },
    );
    r.count("Breaks", r.broken(), 0);
    r.report
}

#[test]
fn straddle_fold_yield() {
    // Two arms at first yield store 4.5 mJ. Even with the full
    // contact allowance, 5 mJ crosses the threshold and 4 mJ cannot.
    for energy in [0.004, 0.005] {
        let report = dent(false, energy, true, 1.);
        for c in report.checks {
            assert!(
                c.pass,
                "{} J / {} = {} [{}, {}]",
                energy, c.label, c.value, c.min, c.max
            );
        }
    }
}
