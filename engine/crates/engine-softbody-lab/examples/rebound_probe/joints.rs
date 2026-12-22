//! Complement the recorder's connected-part metric. A push-only stop can
//! transfer compression without tethering a part once its mounts give way.
use super::Snapshot;
use engine_softbody::{
    crash_reference::{metrics::beams::is_link, Template},
    explicit_beams::{ExplicitBeams, ExplicitKind},
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn report(
    t: &Template,
    v: &ExplicitBeams,
    snapshots: &[Snapshot],
    times_ms: &[f64],
) -> Value {
    let mut members = BTreeMap::<&str, Vec<usize>>::new();
    for i in 0..t.desc.beams.len() {
        for name in t.desc.beam_group_names(i).1 {
            members.entry(name).or_default().push(i);
        }
    }
    let last = snapshots.last().unwrap();
    let mut opened = Vec::new();
    for (name, beams) in members {
        if let Some(k) = snapshots
            .iter()
            .position(|s| beams.iter().any(|&i| s.broken[i]))
        {
            let live = beams.iter().filter(|&&i| !last.broken[i]).count();
            opened.push(json!({
                "group": name, "first_seen_ms": times_ms[k], "beams": beams.len(), "live_at_end": live
            }));
        }
    }
    let before = outside_main(v, &snapshots[0]);
    let after = outside_main(v, last);
    let mut groups = BTreeMap::<&str, f64>::new();
    for &i in after.difference(&before) {
        let owner = t
            .desc
            .nodes
            .get(i)
            .and_then(|n| n.self_group.checked_sub(1))
            .and_then(|g| t.desc.node_groups.get(g as usize))
            .map_or("unassigned", String::as_str);
        *groups.entry(owner).or_default() += f64::from(v.nodes[i].mass);
    }
    json!({"opened": opened, "newly_outside_main_without_stops_kg": groups})
}

// A structural path is necessary, not sufficient, for support. This diagnostic
// ignores push-only stops but counts surviving tension links even when slack.
fn outside_main(v: &ExplicitBeams, s: &Snapshot) -> BTreeSet<usize> {
    let links = v.beams.iter().enumerate().filter_map(|(i, b)| {
        (!s.broken[i]
            && is_link(b.kind)
            && !matches!(b.kind, ExplicitKind::Support | ExplicitKind::JbeamSupport))
        .then_some((b.a, b.b))
    });
    let (labels, count) =
        engine_softbody::crash_reference::metrics::graph::components(v.nodes.len(), links);
    let mut mass = vec![0.0; count];
    for (n, &label) in v.nodes.iter().zip(&labels) {
        mass[label] += f64::from(n.mass);
    }
    let main = (0..count).max_by(|&i, &j| mass[i].total_cmp(&mass[j]));
    (0..labels.len())
        .filter(|&i| Some(labels[i]) != main)
        .collect()
}
