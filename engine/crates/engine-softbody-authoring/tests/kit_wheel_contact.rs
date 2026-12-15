//! Independent S11 check for the tyre silhouette implied by live axle nodes.
//! Run with KIT_CORNER_RIG=/path/to/export cargo test --profile fast
//! -p engine-softbody-authoring --test kit_wheel_contact -- --ignored --nocapture.
//! This is a geometric envelope, not an assertion that a pressure tyre is
//! simulated. The drive presently casts a suspension ray downwards. It
//! can miss a wall even when no contact-enabled chassis node enters it.
mod kit_corner_fixture;
use engine_softbody::crash_reference::{self as cr, Contact, CpuRunner, Jitter, Runner};
use engine_softbody_authoring::crash_templates;
use glam::Vec3;

/// Forwardmost point of a cylindrical tyre. The radial direction is
/// the wall normal projected perpendicular to the live axle.
fn support(axis: Vec3, radius: f32, width: f32) -> Vec3 {
    let radial = Vec3::Z - axis.z * axis;
    let side = if axis.z == 0. { 0. } else { axis.z.signum() };
    radial.normalize_or_zero() * radius + axis * (0.5 * width * side)
}

#[test]
fn wheel_support_uses_radius_and_axial_extent() {
    assert_eq!(support(Vec3::X, 0.3, 0.2), Vec3::Z * 0.3);
    assert_eq!(support(Vec3::Z, 0.3, 0.2), Vec3::Z * 0.1);
    let axis = Vec3::new(0.8, 0., -0.6);
    let p = support(axis, 0.3, 0.2);
    assert_eq!(p, support(-axis, 0.3, 0.2));
    assert!((p.z - (0.8 * 0.3 + 0.6 * 0.1)).abs() < 1e-6);
}

#[test]
#[ignore = "requires exported midsize and upright obstacle contact for raycast tyres"]
fn half_wall_tyre_envelope() {
    let name = "kit_midsize";
    let car = crash_templates::template_from_files(name, &kit_corner_fixture::files()).unwrap();
    let s = cr::get("S11").unwrap();
    let (family, base) = s.family().unwrap();
    let v = family
        .parse_onto(
            base,
            &[
                ("car".into(), name.into()),
                ("speed".into(), "108".into()),
                ("overlap".into(), "0.5".into()),
            ],
        )
        .unwrap();
    let templates = cr::Templates::from([(name.to_string(), car)]);
    let mut built = s
        .with_values(&v)
        .unwrap()
        .build(&templates, Jitter::run(0), Contact::Edge)
        .unwrap();
    built.fleet[0].series_bar = true;
    let (centre, half) = built.layout.boxes[0];
    let depth = |p: Vec3| (half - (p - centre).abs()).min_element();
    let body = &built.fleet[0];
    let wheels = &body.drive.as_ref().unwrap().config.wheels;
    assert_eq!(wheels.len(), 4);
    let mut runner = CpuRunner::new(&built);
    let mut peak = vec![[(f32::NEG_INFINITY, 0); 2]; wheels.len()];
    // As in kit_bumper, sample every 4 ms. At a box edge the support
    // point can miss the finite face, so this is a lower bound.
    for ms in (-100..=400).step_by(4) {
        let frame = runner.sample().unwrap();
        for (w, best) in wheels.iter().zip(&mut peak) {
            let [i, j] = [w.node1 as usize, w.node2 as usize];
            let [a, b] = [i, j].map(|k| frame.pos[0][k]);
            let [ma, mb] = [i, j].map(|k| body.nodes[k].mass);
            let offset = support((b - a).normalize(), w.radius, w.width);
            // The stamped wheel is centred between the axle nodes. Drive
            // casts from their mass-weighted hub (explicit_drive::hub).
            for (record, hub) in best
                .iter_mut()
                .zip([(a + b) * 0.5, (a * ma + b * mb) / (ma + mb)])
            {
                let d = depth(hub + offset);
                assert!(d.is_finite());
                if d > record.0 {
                    *record = (d, ms);
                }
            }
        }
        if ms < 400 {
            runner.frame(cr::SAMPLE_STEPS).unwrap();
        }
    }
    println!(
        "S11 Edge contact loss {:?} J (None = unavailable)",
        runner.contact_removed()
    );
    for (w, [mid, drive]) in wheels.iter().zip(&peak) {
        let id = &templates[name].desc.nodes[w.node1 as usize].name;
        println!(
            "{id} geometric {:.1} mm at {} ms, drive hub {:.1} mm at {} ms",
            mid.0 * 1000.,
            mid.1,
            drive.0 * 1000.,
            drive.1
        );
    }
    // Same peak ceiling as the independent whole-paint test.
    assert!(
        peak.iter().flatten().all(|p| p.0 <= 0.07),
        "wheel envelope entered the half-wall by more than 70 mm"
    );
}
