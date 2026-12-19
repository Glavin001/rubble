//! Display copies and labels for the rupture fixtures.
use super::*;

// The recorder sees both bodies, but they are integrated by the actual
// multi-body world. The display copy is never returned to the solver.
pub(super) fn recorder(
    w: &ExplicitBeamsWorld,
    scene: Scene,
    roles: Vec<&'static str>,
    record: bool,
) -> Run {
    let mut view = w.vehicles[0].clone();
    view.beams.retain(axial);
    assert_eq!(roles.len(), view.beams.len());
    let mut roles = roles;
    let mut faces = Vec::new();
    let mut start = 0;
    for (body_id, body) in w.vehicles.iter().enumerate() {
        faces.extend(
            body.triangles
                .iter()
                .map(|t| t.nodes.map(|i| start + i as usize)),
        );
        if start > 0 {
            view.nodes.extend_from_slice(&body.nodes);
            for mut b in body.beams.iter().cloned() {
                b.a += start as u32;
                b.b += start as u32;
                view.beams.push(b);
                roles.push(if body_id == 2 { "Witness" } else { "Probe" });
            }
        }
        start += body.nodes.len();
    }
    Run::new(scene, view, roles, faces, record)
}
pub(super) fn sample(r: &mut Run, w: &ExplicitBeamsWorld, tick: usize, last: bool) {
    capture(r, w, 1, tick, last, 1000. * w.vehicles[1].nodes[0].pos.z);
}
pub(super) fn capture(
    r: &mut Run,
    w: &ExplicitBeamsWorld,
    driver: usize,
    tick: usize,
    last: bool,
    value: f32,
) {
    let input = if tick == 0 {
        Input::launch(w.vehicles[driver].nodes[0].vel)
    } else {
        Input::free()
    };
    loaded_sample(r, w, input, tick, last, value);
}

pub(super) fn loaded_sample(
    r: &mut Run,
    w: &ExplicitBeamsWorld,
    input: Input,
    tick: usize,
    last: bool,
    value: f32,
) {
    for (display, actual) in
        r.s.nodes
            .iter_mut()
            .zip(w.vehicles.iter().flat_map(|s| &s.nodes))
    {
        *display = *actual;
    }
    for (display, actual) in r.s.beams.iter_mut().zip(
        w.vehicles
            .iter()
            .flat_map(|s| &s.beams)
            .filter(|b| axial(b)),
    ) {
        display.force = actual.force;
        display.rest = actual.rest;
        display.broken = actual.broken;
    }
    if r.record {
        let loss = w.continuous.as_ref().unwrap().last.ccd.largest_loss.map(|hit| {
            // Same concatenation as the display copy above. Keep both
            // the body-local indices and the four projected vertices.
            let ids = hit.nodes.map(|(body, i)| {
                w.vehicles[..body].iter().map(|v| v.nodes.len()).sum::<usize>() + i as usize
            });
            json!({"ids":ids, "nodes":hit.nodes, "split":hit.split, "weights":hit.weights,
                "normal":hit.normal, "prior":hit.prior,
                "pre":hit.pre, "post":hit.post, "impulse":hit.impulse, "work":hit.work})
        });
        r.contact = Some(ContactSample {
            loss,
            work_j: total_contact_work(w),
            zones: w.continuous.as_ref().unwrap().last.ccd.zones,
            intersections: r.sheet.as_ref().map(|skin| puncture::tool_crossings(w, skin)),
        });
    }
    r.tick = tick;

    r.sample(input, value, last);
}

pub(super) fn strip(w: &ExplicitBeamsWorld, shot: Shot, record: bool) -> Run {
    let (name,description)=match shot{
        Shot::Left=>("Tear · left lip","Aim inside the left edge of the opening. The released sheet must stop the probe."),
        Shot::Right=>("Tear · right lip","Aim inside the right edge of the opening. The released sheet must stop the probe."),
        Shot::Corner=>("Tear · corner control","A glancing blow 5 mm inside the corner. The probe must transfer momentum and clear the edge laterally."),
        Shot::Intact=>("Tear · intact control","The spring probe hits the undamaged middle cell. Its tip should remain on the near side and the spring should drive withdrawal."),
        Shot::Opening=>("Tear · open seam","Opposing velocities pull a free strip apart. The same probe now passes through the gap between the moving edges without an impulse."),
        Shot::Survivor=>("Tear · detached face","Offset the probe onto a moving fragment after rupture. The fragment takes the impulse, its neighbour stays clear and the probe withdraws."),
    };
    recorder(
        w,
        Scene {
            protocol: Protocol::Launch,
            group: "Interactions",
            name,
            description,
            method: "Free flight · topology",
            signal: "Probe tip Z",
            unit: "mm",
        },
        vec!["Sheet"; w.vehicles[0].beams.iter().filter(|b| axial(b)).count()],
        record,
    )
}

pub(super) fn plug(hard: bool, rim: f32, show_work: bool) -> Scene {
    let mut scene = Scene {
        protocol: Protocol::Launch,
        group: "Interactions",
        name: if hard { "Wall punch · opening" } else { "Wall punch · dent" },
        method: "Designed plug · release and recontact",
        description: "A spring punch hits a clamped 600 mm square single skin. A narrow square band defines the possible release path. All links share the same tensile law. Steel behaviour is illustrative and has no grade calibration.",
        signal: "Punch tip Z",
        unit: "mm",
    };
    if show_work {
        scene.name = if rim < 0. {
            "Wall punch · left rim"
        } else if rim > 0. {
            "Wall punch · right rim"
        } else {
            "Wall punch · punch alone"
        };
        scene.signal = "World contact work since 40 ms";
        scene.unit = "J";
    }
    scene
}
