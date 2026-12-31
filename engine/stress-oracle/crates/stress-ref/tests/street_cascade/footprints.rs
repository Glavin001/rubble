//! Diagnostic only. Does the unadjusted energy gate fail because the
//! same material is billed again each time a deck rebounds?
use serde_json::{json, Value};
use std::collections::BTreeMap;
use stress_ref::world::{CrushFront, World};

type Pair = [[usize; 2]; 2];
type Episode = (Pair, CrushFront);

#[derive(Default)]
pub(super) struct Footprints(BTreeMap<(u64, Pair), Episode>);

fn separate((p, a): &Episode, (q, b): &Episode) -> bool {
    for (i, key) in p.iter().enumerate() {
        for (j, other) in q.iter().enumerate() {
            if key != other {
                continue;
            }
            let (Some([l, h]), Some([u, v])) = (a.bounds[i], b.bounds[j]) else {
                continue;
            };
            // A strictly positive gap certifies disjointness. Touching or
            // overlapping boxes say nothing about the polygons inside.
            if !(0..3).any(|k| l[k] - v[k] > 1e-9 || u[k] - h[k] > 1e-9) {
                return false;
            }
        }
    }
    true
}

impl Footprints {
    pub(super) fn record(&mut self, w: &World) {
        for (pair, front) in w.crush_fronts() {
            if front.work > 0. {
                assert!(front.bounds.iter().any(Option::is_some));
                self.0.insert((front.first, pair), (pair, front.clone()));
            }
        }
    }
    pub(super) fn report(&self, name: &str, w: &World) -> Value {
        if !w.scene.sim.methods.crush_front {
            return Value::Null;
        }
        let mut unique = 0.;
        let mut total = 0.;
        let mut episodes = vec![];
        for (key, event) in &self.0 {
            let disjoint = self.0.iter().all(|(k, e)| key == k || separate(event, e));
            total += event.1.work;
            if disjoint {
                unique += event.1.work;
            }
            episodes.push(json!({"pair":event.0,"front":event.1,"disjoint":disjoint}));
        }
        // Every charge in this fixture is from a fresh brittle pair. The
        // global ledger sums steps in time order, the report by episode.
        assert!((total - w.contact.crush).abs() < 1e-9);
        println!(
            "{name}: {} crush episodes, {unique} J in disjoint footprints of {total} J",
            episodes.len()
        );
        json!({"total":total,"disjoint":unique,"episodes":episodes})
    }
}

#[test]
fn same_material_may_meet_a_different_partner() {
    let patch = |x: f64| Some([[x, 0., 0.], [x + 1., 1., 0.]]);
    let event = |left, right, bounds| {
        (
            [left, right],
            CrushFront {
                bounds,
                ..Default::default()
            },
        )
    };
    let a = [0, 3];
    let b = [1, 8];
    let c = [2, 1];
    let first = event(a, b, [None, patch(0.)]);
    for x in [0., 0.5, 1.] {
        assert!(!separate(&first, &event(b, c, [patch(x), None])));
    }
    assert!(separate(&first, &event(b, c, [patch(1.1), None])));
    assert!(separate(&first, &event(a, b, [None, patch(-1.1)])));
}
