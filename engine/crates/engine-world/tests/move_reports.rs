//! `MoveReports::None` (what the brick ring page sets on its 110k bricks, which it draws from the
//! GPU's bodies): the body's moves are left out of frames, and the host's record of where it is
//! stays current, so queries and kill bounds see it as before.

use rubble::*;

#[test]
fn a_silent_body_is_left_out_of_frames_but_still_tracked() {
    let mut w = World::new(GpuContext::Default, &WorldDef::default()).unwrap();
    let ground = w.create_body(&BodyDef::default()).unwrap();
    w.create_box_shape(ground, &ShapeDef::default(), [10.0, 0.5, 10.0])
        .unwrap();
    let mut boxes = Vec::new();
    for k in 0..4 {
        let b = w
            .create_body(&BodyDef::dynamic([k as f32, 3.0 + k as f32, 0.0]))
            .unwrap();
        w.create_box_shape(b, &ShapeDef::default(), [0.4, 0.4, 0.4])
            .unwrap();
        boxes.push(b);
    }
    // Two of the four fall silently.
    let silent = [boxes[1], boxes[3]];
    for b in silent {
        w.set_body_move_reports(b, MoveReports::None).unwrap();
    }
    let mut reported = std::collections::BTreeSet::new();
    for _ in 0..90 {
        w.step().unwrap();
        for f in w.poll_blocking().unwrap() {
            reported.extend(f.body_events.moves.iter().map(|m| m.body));
        }
    }
    assert!(
        reported.contains(&boxes[0]) && reported.contains(&boxes[2]),
        "{reported:?}"
    );
    assert!(
        !silent.iter().any(|b| reported.contains(b)),
        "{reported:?}"
    );
    // The host's record of a silent body is the GPU's pose, as for a reporting one.
    let gpu: std::collections::BTreeMap<_, _> = w.read_transforms().unwrap().into_iter().collect();
    for b in boxes {
        let host = w.body_transform(b).unwrap().expect("a transform");
        assert_eq!(host.position, gpu[&b].position, "{b:?}");
        assert!(host.position[1] < 3.0, "{b:?} fell: {:?}", host.position);
    }
}
