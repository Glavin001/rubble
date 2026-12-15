//! Observation only. A compression stop can still push a loose cover but
//! cannot retain it. Keep that distinction out of collision/debris routing.
use engine_softbody::{
    explicit_beams::{ExplicitBeams, ExplicitKind},
    explicit_debris::Pieces,
};
use serde_json::{json, Value};

struct Site {
    name: String,
    links: Vec<usize>,
    first_open: Option<f64>,
}

/// Primary break groups and tensile connectivity of the first car. Times are
/// readback observations, not claims about an exact solver substep.
pub struct ReleaseMonitor {
    sites: Vec<Site>,
    masses: Vec<f32>,
    links: Vec<(usize, u32, u32)>,
    broken: Vec<bool>,
    last: Option<f64>,
    report: Value,
}

impl ReleaseMonitor {
    pub fn new(sim: &ExplicitBeams, names: Vec<String>) -> Self {
        let mut sites: Vec<_> = names
            .into_iter()
            .map(|name| Site {
                name,
                links: vec![],
                first_open: None,
            })
            .collect();
        let mut links = vec![];
        for (j, b) in sim.beams.iter().enumerate() {
            if b.kind == ExplicitKind::JbeamSupport || b.broken {
                continue;
            }
            links.push((j, b.a, b.b));
            if let Some(site) = b
                .group
                .unsigned_abs()
                .checked_sub(1)
                .and_then(|i| sites.get_mut(i as usize))
            {
                site.links.push(j);
            }
        }
        sites.retain(|s| !s.links.is_empty());
        Self {
            sites,
            links,
            masses: sim.nodes.iter().map(|n| n.mass).collect(),
            broken: vec![false; sim.beams.len()],
            last: None,
            report: Value::Null,
        }
    }

    pub fn reset(&mut self) {
        self.last = None;
        self.report = Value::Null;
        for site in &mut self.sites {
            site.first_open = None;
        }
    }

    /// The same first-car beam words read by Lab::ingest_at. No new GPU copy.
    pub fn ingest(&mut self, words: &[u32], t: f64) {
        if words.len() < self.broken.len() * 8
            || !t.is_finite()
            || self.last.is_some_and(|prev| prev > t)
        {
            return;
        }
        let mut changed = self.last.is_none();
        self.last = Some(t);
        for (j, b) in self.broken.iter_mut().enumerate() {
            let now = f32::from_bits(words[j * 8 + 6]) != 0.0;
            changed |= now != *b;
            *b = now;
        }
        if !changed {
            return;
        }
        let pieces = Pieces::from_beams(
            &self.masses,
            self.links.iter().map(|&(i, a, b)| (a, b, self.broken[i])),
        );
        let loose: f32 = self
            .masses
            .iter()
            .enumerate()
            .filter(|(i, _)| !pieces.attached(*i))
            .map(|(_, m)| *m)
            .sum();
        let mut damaged = vec![];
        let mut released = 0;
        for site in &mut self.sites {
            let broken = site.links.iter().filter(|&&j| self.broken[j]).count();
            if broken == 0 {
                continue;
            }
            if broken == site.links.len() {
                site.first_open.get_or_insert(t);
                released += 1;
            }
            damaged.push(
                json!({"name":site.name, "broken":broken, "total":site.links.len(),
                "firstReleasedS":site.first_open}),
            );
        }
        self.report = json!({"sites":self.sites.len(), "released":released, "damaged":damaged,
            "outsideMainKg":loose, "changedAtS":t});
    }

    pub fn report(&self) -> &Value {
        &self.report
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_push_stop_does_not_retain_the_panel_or_trigger_a_release() {
        let mut m = ReleaseMonitor {
            sites: vec![Site {
                name: "clip".into(),
                links: vec![0, 1],
                first_open: None,
            }],
            masses: vec![400., 300., 6.],
            links: vec![(0, 0, 2), (1, 1, 2), (2, 0, 1)],
            broken: vec![false; 4],
            last: None,
            report: Value::Null,
        };
        let mut words = [0; 32]; // 4th link is the unbroken compression stop.
        m.ingest(&words, 0.);
        assert_eq!(m.report()["released"], 0);
        words[6] = 1f32.to_bits();
        m.ingest(&words, 0.1);
        assert_eq!(m.report()["damaged"][0]["broken"], 1);
        assert_eq!(m.report()["outsideMainKg"], 0.);
        words[14] = 1f32.to_bits();
        m.ingest(&words, 0.2);
        m.ingest(&words, 0.3);
        assert_eq!(m.report()["released"], 1);
        assert_eq!(m.report()["outsideMainKg"], 6.);
        assert_eq!(m.report()["damaged"][0]["firstReleasedS"], 0.2);
        m.ingest(&[0; 32], 0.1);
        assert_eq!(m.report()["released"], 1);
        m.reset();
        assert!(m.report().is_null());
        m.ingest(&[0; 32], 0.);
        assert_eq!(m.report()["damaged"], json!([]));
    }
}
