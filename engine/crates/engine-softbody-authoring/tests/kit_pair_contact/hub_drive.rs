//! A straight-line control for the 7371 paired wheel trials.
//! Preserve the matched vehicle's actual ride height and contact settings.
//! The caller supplies KIT_PAIR_TRACE and KIT_CORNER_RIG as in kit_pair_contact.rs.
use super::*;

#[test]
#[ignore = "requires the paired launch recording and midsize export"]
fn aligned_wheels_under_power() {
    let trace = recording();
    let car = desc(&kit_corner_fixture::files());
    let first = trace["data"][0]["cars"][0].clone();
    for hub_axles in [false, true] {
        let mut world = spawn(std::slice::from_ref(&first), &car);
        let s = &mut world.vehicles[0];
        for n in &mut s.nodes {
            n.vel = Vec3::ZERO;
        }
        let d = s.drive.as_mut().unwrap();
        d.config.hub_axles = hub_axles;
        d.roll(0.);
        let [centre, back, _] = d.config.refs.map(|i| i as usize);
        let start = s.origin + s.nodes[centre].pos;
        let forward = (s.nodes[centre].pos - s.nodes[back].pos).normalize();
        let lateral = Vec3::Y.cross(forward).normalize();
        let mut max_deviation = 0_f32;
        let mut max_turn = 0_f32;
        let mut max_speed = 0_f32;
        let mut max_drift = 0_f32;
        let mut distance = 0_f32;
        let steps = 8000;
        for step in 0..steps {
            let mut input = DriveInput::default();
            if (1000..5000).contains(&step) {
                input.forward = 1.;
            } else if step >= 5000 {
                input.brake = 1.;
            }
            world.vehicles[0].set_drive_input(input);
            world.step();
            let s = &world.vehicles[0];
            let d = s.drive.as_ref().unwrap();
            let [c, b, l] = d.config.refs.map(|i| s.nodes[i as usize].pos);
            let fw = (c - b).normalize();
            let left = fw.cross(l - c).normalize().cross(fw);
            let delta = s.origin + c - start;
            distance = delta.dot(forward);
            max_drift = max_drift.max(delta.dot(lateral).abs());
            max_speed = max_speed.max(d.speed);
            for (state, cfg) in d.wheels.iter().zip(&d.config.wheels) {
                let axis = s.nodes[cfg.node1 as usize].pos - s.nodes[cfg.node2 as usize].pos;
                assert!(axis.length() > 0. && state.axle.is_normalized());
                let error = axis.normalize().dot(state.axle).abs().min(1.).acos();
                max_deviation = max_deviation.max(error.to_degrees());
                max_turn = max_turn.max(state.axle.dot(left).clamp(-1., 1.).acos().to_degrees());
            }
        }
        let dat = &world.continuous.as_ref().unwrap().total;
        println!(
            "{}",
            json!({
                "hub_axles":hub_axles,"steps":dat.steps,"max_speed_mps":max_speed,
                "max_turn_deg":max_turn,"max_axis_error_deg":max_deviation,
                "distance_m":distance,"max_drift_m":max_drift,"impulse_work_j":dat.contact_work,
                "unresolved":dat.ccd.unresolved,
            })
        );
        assert_eq!(dat.steps as usize, steps);
        assert_eq!(dat.ccd.unresolved, 0);
        assert!(distance > 1. && max_speed > 1., "no powered travel");
        // Regression screen for gross wheel twist under throttle. This does
        // not certify production tyre alignment or steering response.
        assert!(max_turn < 5., "wheel twist during zero-steer control");
        if hub_axles {
            assert!(max_deviation < 1., "wheel lost alignment with its hub");
        }
    }
}
