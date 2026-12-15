//! Observation only. A compression stop can still push a loose cover but
//! cannot retain it. Keep that distinction out of collision/debris routing.
use engine_softbody::{
    crash_reference::metrics::beams::is_link,
    explicit_beams::{ExplicitBeams, ExplicitKind, NODE_NO_GROUND},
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
    ground_contact: Vec<bool>,
    links: Vec<(usize, u32, u32)>,
    broken: Vec<bool>,
    torn: Vec<bool>,
    surfaces: Vec<([u32; 3], [u32; 4])>,
    loose: Vec<Fragment>,
    last: Option<f64>,
    report: Value,
}

#[derive(Default)]
struct Fragment {
    nodes: Vec<usize>,
    triangles: usize,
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
            // Drag and pressure records share the beam buffer. Their endpoints
            // distribute loads, so they cannot retain a released panel.
            if b.broken
                || !is_link(b.kind)
                || matches!(b.kind, ExplicitKind::Support | ExplicitKind::JbeamSupport)
            {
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
            ground_contact: sim.nodes.iter().map(|n| !n.has(NODE_NO_GROUND)).collect(),
            masses: sim.nodes.iter().map(|n| n.mass).collect(),
            broken: vec![false; sim.beams.len()],
            torn: vec![false; sim.beams.len()],
            surfaces: sim
                .triangles
                .iter()
                .enumerate()
                .filter(|(i, _)| !sim.tri_anti_only(*i))
                .map(|(i, tri)| {
                    (
                        tri.nodes,
                        sim.tri_breaks.get(i).copied().unwrap_or([u32::MAX; 4]),
                    )
                })
                .collect(),
            loose: vec![],
            last: None,
            report: Value::Null,
        }
    }

    pub fn reset(&mut self) {
        self.last = None;
        self.loose.clear();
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
            // triangleDead in explicit_beams_triangles.slang reads both words.
            // A new break can still be pending for the current contact pass.
            let torn = now && f32::from_bits(words[j * 8 + 7]) != 1.0;
            changed |= now != *b || torn != self.torn[j];
            self.torn[j] = torn;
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
        // Infer the surviving collision skin from the same break dependencies
        // as piece_labels. This is topology, not proof a contact was resolved.
        self.loose.clear();
        let mut bridges = 0;
        if pieces.mass.len() > 1 {
            self.loose.resize_with(pieces.mass.len(), Fragment::default);
            for (i, &k) in pieces.piece.iter().enumerate() {
                if k != pieces.main {
                    self.loose[k as usize].nodes.push(i);
                }
            }
            for tri in surviving(&self.surfaces, &self.torn) {
                let k = pieces.piece[tri[0] as usize];
                if tri.iter().all(|&v| pieces.piece[v as usize] == k) {
                    self.loose[k as usize].triangles += 1;
                } else {
                    bridges += 1;
                }
            }
            self.loose.remove(pieces.main as usize);
        }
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
            "outsideMainKg":loose, "changedAtS":t, "bridgingTriangles": bridges});
    }

    /// Sample the separated components even when no more attachments open.
    /// The lowest node id identifies the piece across changes in graph order.
    pub fn ingest_frame(&mut self, words: &[u32], t: f64, nodes: &[u32], origin: &[u32]) {
        if nodes.len() < 12 * self.masses.len()
            || origin.len() < 3
            || words.len() < 8 * self.broken.len()
        {
            return;
        }
        self.ingest(words, t);
        if self.last != Some(t) || self.loose.is_empty() {
            return;
        }
        let f = |w| f64::from(f32::from_bits(w));
        let mut fragments = vec![];
        for piece in &self.loose {
            let mut kg = 0.;
            let mut centre = [0.; 3];
            let mut velocity = [0.; 3];
            let mut low = f64::INFINITY;
            let mut contact_low = f64::INFINITY;
            for &i in &piece.nodes {
                let mass = f64::from(self.masses[i]);
                kg += mass;
                let y = f(nodes[12 * i + 1]) + f(origin[1]);
                low = low.min(y);
                if self.ground_contact[i] {
                    contact_low = contact_low.min(y);
                }
                for k in 0..3 {
                    centre[k] += mass * (f(nodes[12 * i + k]) + f(origin[k]));
                    velocity[k] += mass * f(nodes[12 * i + 4 + k]);
                }
            }
            if kg > 0. {
                // An island can contain nonconsecutive nodes. Keep the actual
                // membership for the recorder, even after a second split.
                fragments.push(json!({"firstNode":piece.nodes[0],"nodes":piece.nodes.len(),
                    "nodeIds":piece.nodes,
                    "kg":kg,"triangles":piece.triangles,"minY":low,
                    "minContactY":contact_low.is_finite().then_some(contact_low),
                    "centre":centre.map(|v| v/kg), "velocity":velocity.map(|v| v/kg)}));
            }
        }
        self.report["fragments"] = json!(fragments);
        self.report["sampledAtS"] = json!(t);
    }

    /// First-car contact triangles at this beam sample, as flat node triples.
    /// Excludes anti-clip-only faces. No inference about pair eligibility.
    pub fn collision_faces(&self, taken: f64) -> Option<Vec<u32>> {
        (self.last == Some(taken)).then(|| {
            surviving(&self.surfaces, &self.torn).flatten().collect()
        })
    }

    pub fn report(&self) -> &Value {
        &self.report
    }
}

fn surviving<'a>(
    surfaces: &'a [([u32; 3], [u32; 4])],
    torn: &'a [bool],
) -> impl Iterator<Item = [u32; 3]> + 'a {
    surfaces.iter().filter_map(|&(tri, breaks)| {
        let dead = breaks.iter().any(|&j| torn.get(j as usize) == Some(&true));
        (!dead).then_some(tri)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aerodynamic_records_do_not_hold_a_broken_panel_together() {
        let panel = json!({"panel": {
            "slotType": "main",
            "nodes": [["id", "posX", "posY", "posZ"],
                      ["a", 0, 0, 0, {"nodeWeight": 5}],
                      ["b", 1, 0, 0, {"nodeWeight": 2}],
                      ["c", 0, 1, 0, {"nodeWeight": 5}]],
            "beams": [["id1:", "id2:"], ["a", "c"], ["a", "b", {"breakGroup": "clip"}],
                      ["b", "c", {"breakGroup": "clip"}]],
            "triangles": [["id1:", "id2:", "id3:"], {"dragCoef": 10}, ["a", "b", "c"]]
        }});
        let desc = engine_softbody::jbeam::load_jbeam(&[("panel.jbeam", &panel.to_string())], None)
            .unwrap();
        for drag in [false, true] {
            let (sim, _) = ExplicitBeams::from_desc_jbeam(
                &desc,
                Default::default(),
                glam::Vec3::ZERO,
                glam::Vec3::ZERO,
                engine_softbody::explicit_beams::ExplicitBeamsSettings {
                    drag,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(
                sim.beams
                    .iter()
                    .any(|b| b.kind == ExplicitKind::JbeamAeroTri),
                drag
            );
            let mut monitor = ReleaseMonitor::new(&sim, desc.break_groups.clone());
            let mut words = vec![0; sim.beams.len() * 8];
            monitor.ingest(&words, 0.);
            assert_eq!(monitor.report()["outsideMainKg"], 0.);
            for (i, b) in sim.beams.iter().enumerate() {
                if b.group != 0 {
                    words[i * 8 + 6] = 1f32.to_bits();
                    words[i * 8 + 7] = 1f32.to_bits(); // Face still live until the break commits.
                }
            }
            monitor.ingest(&words, 0.1);
            assert_eq!(monitor.report()["released"], 1);
            assert_eq!(monitor.report()["outsideMainKg"], 2., "drag={drag}");
            assert_eq!(monitor.report()["bridgingTriangles"], 1, "drag={drag}");
        }
    }

    #[test]
    fn a_push_stop_does_not_retain_the_panel_or_trigger_a_release() {
        let mut m = ReleaseMonitor {
            sites: vec![Site {
                name: "clip".into(),
                links: vec![0, 1],
                first_open: None,
            }],
            masses: vec![400., 300., 6.],
            ground_contact: vec![true, true, false],
            links: vec![(0, 0, 2), (1, 1, 2), (2, 0, 1)],
            broken: vec![false; 4],
            torn: vec![false; 4],
            loose: vec![],
            surfaces: vec![([0, 1, 2], [0; 4]), ([0, 1, 2], [u32::MAX; 4])],
            last: None,
            report: Value::Null,
        };
        let mut words = [0; 32]; // 4th link is the unbroken compression stop.
        m.ingest(&words, 0.);
        assert_eq!(m.report()["released"], 0);
        words[6] = 1f32.to_bits();
        words[7] = 1f32.to_bits();
        m.ingest(&words, 0.05);
        assert_eq!(m.collision_faces(0.05).unwrap().len(), 6);
        assert_eq!(m.report()["damaged"][0]["broken"], 1);
        words[7] = 0;
        m.ingest(&words, 0.1);
        assert_eq!(m.collision_faces(0.1).unwrap(), [0, 1, 2]);
        assert!(m.collision_faces(0.05).is_none());
        assert_eq!(m.report()["damaged"][0]["broken"], 1);
        assert_eq!(m.report()["outsideMainKg"], 0.);
        words[14] = 1f32.to_bits();
        m.ingest(&words, 0.2);
        let mut nodes = [0; 36];
        nodes[25] = 0.25f32.to_bits();
        nodes[28] = 2f32.to_bits();
        m.ingest_frame(&words, 0.3, &nodes, &[0, 0, 9f32.to_bits()]);
        let p = &m.report()["fragments"][0];
        assert_eq!(p["centre"], json!([0.0, 0.25, 9.0]));
        assert_eq!(p["velocity"], json!([2.0, 0.0, 0.0]));
        assert_eq!(p["nodeIds"], json!([2]));
        assert_eq!(p["triangles"], 0);
        assert!(p["minContactY"].is_null());
        assert_eq!(m.report()["bridgingTriangles"], 1);
        nodes[25] = 0.125f32.to_bits();
        m.ingest_frame(&words, 0.4, &nodes, &[0; 3]);
        m.ingest_frame(&words, 0.2, &[0; 36], &[0; 3]);
        assert_eq!(m.report()["fragments"][0]["minY"], 0.125);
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
