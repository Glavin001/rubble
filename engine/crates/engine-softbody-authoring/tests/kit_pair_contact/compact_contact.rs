//! CPU only. Dat.last accumulates solver calls within one 0.5 ms step,
//! including relists. Impulse work is updated on Dat.total alone.
use super::*;
use engine_softbody::explicit_contact::zone_why;
use serde::Serialize;

pub(super) fn config(d: &Dat) -> Value {
    let requested: serde_json::Map<_, _> = [
        "DAT_RESPONSE",
        "DAT_CCD",
        "DAT_SOFT",
        "DAT_SLIDE",
        "DAT_TURN",
        "DAT_ZONES",
        "DAT_ROW_ITERS",
        "DAT_SOFT_SWEEPS",
        "DAT_ZONE_WHY",
        "DAT_XI",
        "DAT_ITERS",
        "DAT_E",
    ]
    .into_iter()
    .filter_map(|key| {
        env::var(key)
            .ok()
            .map(|v| (key.to_owned(), Value::String(v)))
    })
    .collect();
    let rows = requested.get("DAT_RESPONSE").and_then(Value::as_str) == Some("rows");
    json!({
        "response": if d.velocity { "vel" } else if rows { "rows" } else { "impulses" },
        "ccd_rounds":d.ccd_rounds, "soft_zones":d.soft_zones, "zone_rounds":d.zone_rounds,
        "soft_enabled":d.ccd_rounds > 0 && d.soft_zones > 0 && !d.velocity,
        "spec_iters":d.iters, "self_contact":d.self_contact, "ground_guard":d.ground_guard,
        "relist":d.relist, "penalty":d.penalty, "restitution":if d.velocity { d.velocity_restitution } else { d.restitution },
        "requested":requested,
    })
}

// Dat counts every application of a rigid zone (including repeated
// applications to the same nodes). It does not record individual sizes.
// Bound the largest by the rounded-up mean and all but one visit per
// remaining zone. A single zone is exact.
fn bounds(zones: u64, visits: u64) -> [u64; 2] {
    if zones == 0 {
        return [0, 0];
    }
    assert!(visits >= zones);
    [visits.div_ceil(zones), visits - zones + 1]
}

#[derive(Default, Serialize)]
pub(super) struct Summary {
    steps: u64,
    rigid_steps: u64,
    rigid_zones: u64,
    relisted_zones: u64,
    zone_node_visits: u64,
    max_zone_nodes_bounds: [u64; 2],
    unresolved: u64,
}

impl Summary {
    pub(super) fn add(&mut self, d: &Dat) {
        assert_eq!(d.last.steps, 1);
        let c = d.last.ccd;
        self.steps += 1;
        self.rigid_steps += u64::from(c.zones > 0);
        self.rigid_zones += c.zones;
        self.relisted_zones += c.zones_relist;
        self.zone_node_visits += c.zone_nodes;
        self.unresolved += c.unresolved;
        for (peak, size) in self
            .max_zone_nodes_bounds
            .iter_mut()
            .zip(bounds(c.zones, c.zone_nodes))
        {
            *peak = (*peak).max(size);
        }
    }
}

pub(super) struct Before {
    work: f64,
    why: Option<[u64; 16]>,
}

impl Before {
    pub(super) fn read(d: &Dat) -> Self {
        Self {
            work: d.total.contact_work,
            why: env::var("DAT_ZONE_WHY").is_ok().then(zone_why),
        }
    }

    pub(super) fn step(&self, d: &Dat, config: &Value) -> Value {
        let s = &d.last;
        let c = s.ccd;
        // zone_why counts positive local KE loss, truncated to mJ per
        // application. It includes any coupled road impulse. It cannot
        // be subtracted from the signed work of the whole step.
        let local = self.why.map(|start| {
            let end = zone_why();
            let diff = |i: usize| end[i] - start[i];
            json!({"first_round_zones":diff(0),"one_pair":diff(1),"with_self":diff(3),
                "opposed":diff(2),"loss_le4_mj":diff(14),"loss_gt4_mj":diff(15)})
        });
        json!({
            "config":config, "pairs":s.pairs_ccd, "rounds":c.rounds, "hits":c.hits,
            "soft_rounds":c.soft_rounds, "soft_rows":c.soft_rows, "soft_left":c.soft_left,
            "rigid_zones":c.zones,"zone_node_visits":c.zone_nodes,
            "max_zone_nodes_bounds":bounds(c.zones,c.zone_nodes),
            "relists":s.relisted,"relisted_zones":c.zones_relist,
            "unresolved":c.unresolved, "zone_spin":c.zone_spin, "reach_over":s.reach_over,
            "ccd_local_ke_j":c.ke, "road_local_ke_j":s.road_ke, "zone_why":local,
            "signed_work_j":d.total.contact_work-self.work,
            "velocity_split":d.velocity.then(|| json!({
                "rows_j":c.work_rows, "zones_j":c.work_zones, "row_iters":c.row_iters
            })),
        })
    }
}

#[test]
fn counts_fallback_steps_once_and_bounds_zone_sizes() {
    let mut d = Dat::new(0.08, 0.85);
    let mut s = Summary::default();
    d.last.steps = 1;
    s.add(&d);
    d.last.ccd.zones = 2;
    d.last.ccd.zone_nodes = 11;
    d.last.ccd.zones_relist = 1;
    s.add(&d);
    assert_eq!(s.max_zone_nodes_bounds, [6, 10]);
    d.last.ccd.zones = 1;
    d.last.ccd.zone_nodes = 8;
    s.add(&d);
    assert_eq!(s.max_zone_nodes_bounds, [8, 10]);
    assert_eq!((s.steps, s.rigid_steps, s.rigid_zones), (3, 2, 3));
}

#[test]
fn signed_work_is_one_step_and_split_only_on_velocity_path() {
    let mut d = Dat::new(0.08, 0.85);
    d.total.contact_work = -40.;
    let before = Before::read(&d);
    d.total.contact_work = -57.;
    d.velocity = false;
    d.ccd_rounds = 31;
    d.zone_rounds = 9;
    d.soft_zones = 4;
    let step = before.step(&d, &config(&d));
    assert_eq!(step["signed_work_j"], -17.);
    assert!(step["velocity_split"].is_null());
    assert_eq!(step["config"]["ccd_rounds"], 31);
    assert_eq!(step["config"]["zone_rounds"], 9);
    assert_eq!(step["config"]["soft_zones"], 4);
    d.velocity = true;
    d.last.ccd.work_zones = -4.;
    let vel = before.step(&d, &config(&d));
    assert_eq!(vel["velocity_split"]["zones_j"], -4.);
    assert_eq!(vel["config"]["soft_enabled"], false);
}
