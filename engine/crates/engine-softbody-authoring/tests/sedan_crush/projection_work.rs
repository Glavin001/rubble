//! Attribute work without inferring the forces from the final energy.
//! In a relist the projection entry speed already includes earlier impulses.
use engine_softbody::explicit_contact::ZoneWork;
use serde_json::{json, Value};

pub(super) fn audit(zones: &[ZoneWork]) -> Value {
    let mut positive = 0.;
    let mut negative = 0.;
    let mut peak = 0.;
    let mut culprit = Value::Null;
    for z in zones {
        let (mut kinetic, mut kick, mut scale) = (0., 0., 0.);
        for node in &z.members {
            let [start, free, entry, exit] = node.velocities.map(|v| v.as_dvec3());
            let m = f64::from(node.mass);
            kinetic += 0.5 * m * (exit.length_squared() - entry.length_squared());
            kick -= 0.5 * m * (exit - entry).dot(free - start);
            scale += m
                * (start.length_squared()
                    + free.length_squared()
                    + entry.length_squared()
                    + exit.length_squared());
        }
        let w = z.increment();
        // Both evaluations use f64 on the same f32 samples. Bound dot
        // products, differences and the member sums before cancellation.
        let bound = (32 + 4 * z.members.len()) as f64 * f64::EPSILON * scale;
        assert!(
            (kinetic + kick - w).abs() <= bound,
            "projection round {}: kinetic {kinetic} + kick {kick} vs {w} J",
            z.round
        );
        positive += w.max(0.);
        negative += w.min(0.);
        if w > peak {
            peak = w;
            culprit = json!({"round":z.round, "work_j":w, "kinetic_delta_j":kinetic,
                "kick_term_j":kick,
                "nodes":z.members.iter().map(|m|(m.body,m.node)).collect::<Vec<_>>()});
        }
    }
    json!({"positive_j":positive,"negative_j":negative,"largest_gain":culprit,"latest_exits":latest_exits(zones)})
}

#[test]
fn hidden_recoil_survives_cancellation_and_relisting() {
    use engine_softbody::explicit_contact::ZoneMember;
    use glam::Vec3;
    let zone = |round, speeds: [f32; 4]| ZoneWork {
        round,
        members: vec![ZoneMember {
            body: 1,
            node: 7,
            mass: 2.,
            fixed: false,
            velocities: speeds.map(|v| v * Vec3::Z),
        }],
    };
    // A 2 kg member reverses under force, -4 to 4. An earlier impulse
    // already reduced its speed to 2. Stopping it costs 4 J of kinetic
    // energy and adds 12 J of centred work. A second loss hides the gain.
    let a = audit(&[zone(1, [-4., 4., 2., 0.]), zone(2, [4., 4., 4., 0.])]);
    assert_eq!(a["positive_j"], 12.);
    assert_eq!(a["negative_j"], -16.);
    assert_eq!(a["largest_gain"]["kinetic_delta_j"], -4.);
    assert_eq!(a["largest_gain"]["kick_term_j"], 16.);
    assert_eq!(a["largest_gain"]["nodes"], json!([[1, 7]]));
    assert_eq!(audit(&[])["largest_gain"], Value::Null);
}

// A node may participate in several projections as zones grow and
// contacts are relisted. Attribute its free-to-last-exit work once,
// to its last appearance. A later non-rigid impulse is outside this
// window. This is a diagnostic, never a substitute for the step ledger.
fn latest_exits(zones: &[ZoneWork]) -> Vec<Value> {
    let mut seen = std::collections::BTreeSet::new();
    let mut groups = Vec::new();
    for (index, z) in zones.iter().enumerate().rev() {
        let mut nodes = Vec::new();
        let mut work = 0.;
        for m in &z.members {
            let key = (m.body, m.node);
            if !seen.insert(key) {
                continue;
            }
            nodes.push(key);
            let [start, free, _, exit] = m.velocities.map(|v| v.as_dvec3());
            work += 0.5 * f64::from(m.mass) * (exit - free).dot(exit + start);
        }
        if !nodes.is_empty() {
            assert!(work.is_finite());
            groups.push(json!({"projection_index":index,"round":z.round,"nodes":nodes,"free_to_exit_j":work}));
        }
    }
    groups.reverse();
    groups
}

#[test]
fn latest_exit_counts_each_body_node_once_even_if_a_zone_splits() {
    use engine_softbody::explicit_contact::ZoneMember;
    use glam::Vec3;
    let member = |body, entry, exit| ZoneMember {
        body,
        node: 7,
        mass: 2.,
        fixed: false,
        velocities: [-4., 4., entry, exit].map(|v| v * Vec3::Z),
    };
    // Free speed +4 after a kick from -4. The first projection
    // stops both nodes (+16 J each since free). Only body 1 returns
    // to +3 m/s, leaving +1 J on that node at its last exit.
    let a = audit(&[
        ZoneWork {
            round: 0,
            members: vec![member(0, 2., 0.), member(1, 2., 0.)],
        },
        ZoneWork {
            round: 1,
            members: vec![member(1, 0., 3.)],
        },
    ]);
    assert_eq!(
        a["latest_exits"],
        json!([
            {"projection_index":0,"round":0,"nodes":[[0,7]],"free_to_exit_j":16.},
            {"projection_index":1,"round":1,"nodes":[[1,7]],"free_to_exit_j":1.}
        ])
    );
    assert_eq!(a["positive_j"], 24.);
    assert_eq!(a["negative_j"], -15.);
}
