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

fn half_wall(templates: &cr::Templates, run: usize) -> cr::Built {
    let name = "kit_midsize";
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
    let mut built = s
        .with_values(&v)
        .unwrap()
        .build(templates, Jitter::run(run), Contact::Edge)
        .unwrap();
    built.fleet[0].series_bar = true;
    built
}

#[test]
#[ignore = "requires exported midsize and upright obstacle contact for raycast tyres"]
fn half_wall_tyre_envelope() {
    let name = "kit_midsize";
    let car = crash_templates::template_from_files(name, &kit_corner_fixture::files()).unwrap();
    let templates = cr::Templates::from([(name.to_string(), car)]);
    let built = half_wall(&templates, 0);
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

/// Compare the two real support radii independently, at every 0.5 ms step.
/// RUBBLE_RIM_WALL=1 tests only the metal stop. This cannot clear the
/// separate whole-tyre test, which includes the entire rubber envelope.
#[test]
#[ignore = "requires exported midsize with physical wheel dimensions"]
fn half_wall_rim_sweep() {
    let name = "kit_midsize";
    let car = crash_templates::template_from_files(name, &kit_corner_fixture::files()).unwrap();
    let templates = cr::Templates::from([(name.to_string(), car)]);
    let mut failures = vec![];
    for run in 0..8 {
        let built = half_wall(&templates, run);
        let (centre, half) = built.layout.boxes[0];
        let wheels = &built.fleet[0].drive.as_ref().unwrap().config.wheels;
        assert_eq!(wheels.len(), 4);
        let mut runner = CpuRunner::new(&built);
        assert!(runner.0.sleep.is_none());
        let mut peak = [f32::NEG_INFINITY; 2];
        for step in 0..=1000 {
            if step > 0 {
                // Keep the original sample cadence for wing updates and rebasing.
                if (step - 1) % cr::SAMPLE_STEPS == 0 {
                    runner.frame(0).unwrap();
                }
                runner.0.step();
            }
            let vehicle = &runner.0.vehicles[0];
            for wheel in wheels {
                let rim = wheel.rim.expect("need authored hub radius and width");
                let [a, b] = [wheel.node1, wheel.node2].map(|k| vehicle.nodes[k as usize].pos);
                let axis = (b - a).normalize();
                let hub = vehicle.origin + (a + b) * 0.5;
                for (best, (r, w)) in peak
                    .iter_mut()
                    .zip([(rim.radius, 2. * rim.half), (wheel.radius, wheel.width)])
                {
                    let point = hub + support(axis, r, w);
                    assert!(point.is_finite());
                    *best = best.max((half - (point - centre).abs()).min_element());
                }
            }
        }
        let total = runner.contact_removed();
        let drive = runner.0.vehicles[0].drive.as_ref().unwrap();
        let rim = drive.rim_wall.as_ref();
        let tyre = drive.tyre_wall.as_ref();
        println!(
            "run {run} rim {:.4} mm tread {:.4} mm rim work {:?} J tyre work {:?} J total {:?} J",
            peak[0] * 1000.,
            peak[1] * 1000.,
            rim.map(|w| w.removed_j),
            tyre.map(|w| w.removed_j),
            total
        );
        if let Some(air) = &drive.pressure_wall {
            assert!(rim.is_some() && tyre.is_none());
            println!(
                "air {run} peak {:.3} N stored {:.3} J end {:.3} J in {:.3} J out {:.3} J sampled work {:.3} J",
                air.peak_n, air.peak_j, air.stored_j, air.charged_j, air.released_j, air.sampled_work_j
            );
            assert!(air.peak_n.is_finite() && air.peak_n > 0.);
            assert!(air.peak_j.is_finite() && air.peak_j > 0.);
            assert!(air.released_j > 0. && air.sampled_work_j.is_finite());
            assert!((air.charged_j - air.released_j - air.stored_j).abs() < 1e-8);
        }
        for wall in [rim, tyre].into_iter().flatten() {
            assert!(wall.removed_j.is_finite() && wall.removed_j >= 0.);
        }
        // Allow only float rounding in world-space support and box coordinates.
        let precision = 8. * f32::EPSILON * (centre.abs() + half).max_element();
        if peak[0] > precision {
            failures.push((run, peak[0]));
        }
    }
    assert!(
        failures.is_empty(),
        "rim penetrated half wall (run, m): {failures:?}"
    );
}
