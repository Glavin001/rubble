//! Track sheet area in the undeformed configuration. A stretched triangle
//! cannot make up for deleted material. The visual and CCD clocks differ.
use super::*;

#[derive(Clone, Serialize)]
pub(in super::super) struct Skin {
    paint: Vec<usize>,
    pub(super) contact: Vec<usize>,
    pub(super) owners: Vec<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    sectors: Vec<Released>,
    kept_mm2: f32,
    contact_mm2: f32,
}

#[derive(Clone, Serialize)]
struct Released {
    face: usize,
    triangles: [[[f64; 3]; 3]; 6],
    supports: [Vec<u32>; 6],
}

pub(super) struct Audit {
    total: f32,
    areas: Vec<f32>,
    min_area: f32,
    min_contact: f32,
    bridges: usize,
    missing: usize,
    lag: usize,
    previous: Vec<usize>,
}

impl Audit {
    pub fn new(s: &ExplicitBeams) -> Self {
        Self::with_area(s, 120_000.)
    }
    pub fn with_area(s: &ExplicitBeams, expected: f32) -> Self {
        let areas: Vec<_> = s
            .triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.nodes.map(|i| s.nodes[i as usize].pos);
                (b - a).cross(c - a).length() * 500_000.
            })
            .collect();
        let total = areas.iter().sum::<f32>();
        assert!((total - expected).abs() < 0.1);
        Self {
            total,
            previous: (0..areas.len()).collect(),
            areas,
            min_area: total,
            min_contact: total,
            bridges: 0,
            missing: 0,
            lag: 0,
        }
    }

    pub fn observe(&mut self, s: &ExplicitBeams) -> Skin {
        self.with_patches(s, &[])
    }

    pub(super) fn with_patches(
        &mut self,
        s: &ExplicitBeams,
        patches: &[engine_softbody::torn_patch::TornPatch],
    ) -> Skin {
        // Full axial connectivity. Torsion pair records are four-node
        // constraints, never two independent load paths across a cut.
        let mut owners: Vec<_> = (0..s.nodes.len()).collect();
        for b in s.beams.iter().filter(|b| axial(b) && !b.broken) {
            let (a, b) = (owners[b.a as usize], owners[b.b as usize]);
            for id in &mut owners {
                if *id == a.max(b) {
                    *id = a.min(b);
                }
            }
        }
        let mut skin = Skin {
            paint: vec![],
            sectors: vec![],
            contact: vec![],
            owners,
            kept_mm2: 0.,
            contact_mm2: 0.,
        };
        for (i, t) in s.triangles.iter().enumerate() {
            // Read actual imported supports. Releasing a fitting with
            // disableTriangleBreaking must not remove the underlying sheet.
            let visible = !s.tri_breaks.get(i).is_some_and(|edges| {
                edges
                    .iter()
                    .any(|&j| j != u32::MAX && s.beams[j as usize].broken)
            });
            let collidable = !s.tri_torn(i)
                && !s.tri_anti_only(i)
                && !t.nodes.iter().any(|&j| s.is_retired(j as usize));
            if !visible && !patches.is_empty() {
                let p = &patches[i];
                let triangles = p.triangles(s).unwrap();
                let supports = p.supports();
                for (j, ids) in supports.iter().enumerate() {
                    let corner = skin.owners[t.nodes[j / 2] as usize];
                    if ids.iter().any(|&k| skin.owners[k as usize] != corner) {
                        self.bridges += 1;
                    }
                    let [a, b, c] = triangles[j];
                    assert!((b - a).cross(c - a).length() > 1e-12);
                    assert!(ids.iter().all(|&k| !s.is_retired(k as usize)));
                }
                assert!(!s.tri_anti_only(i));
                skin.sectors.push(Released {
                    face: i,
                    triangles: triangles.map(|t| t.map(|x| x.to_array())),
                    supports,
                });
                skin.kept_mm2 += self.areas[i];
                // During the one-step retirement lag, the original is
                // still present. Never count both it and its children.
                if !collidable {
                    skin.contact_mm2 += self.areas[i];
                }
            }
            if visible {
                skin.paint.push(i);
                skin.kept_mm2 += self.areas[i];
                if !collidable {
                    self.missing += 1;
                }
                let [a, b, c] = t.nodes.map(|j| skin.owners[j as usize]);
                if a != b || b != c {
                    self.bridges += 1;
                }
            }
            if collidable {
                skin.contact.push(i);
                skin.contact_mm2 += self.areas[i];
                if !visible {
                    assert!(
                        self.previous.contains(&i),
                        "stale contact persisted beyond one step"
                    );
                    self.lag += 1;
                }
            }
        }
        self.min_area = self.min_area.min(skin.kept_mm2);
        self.min_contact = self.min_contact.min(skin.contact_mm2);
        self.previous.clone_from(&skin.paint);
        skin
    }

    pub fn check(&self, r: &mut Run, tear: bool) {
        self.check_retention(r, tear, 2)
    }
    pub fn check_retention(&self, r: &mut Run, tear: bool, retired: usize) {
        let target = if tear { 99. } else { 99.999 };
        r.band(
            "Retained sheet area",
            self.min_area * 100. / self.total,
            target,
            100.001,
            "%",
        );
        r.band(
            "Retained collision area",
            self.min_contact * 100. / self.total,
            target,
            100.001,
            "%",
        );
        r.count("Faces spanning separate fragments", self.bridges, 0);
        r.count("Painted faces without contact", self.missing, 0);
        r.band(
            "Pending face steps",
            self.lag as f32,
            0.,
            retired as f32,
            "",
        );
    }
}

// At initial contact a material point under the tip must be on the
// recovered portion of a lip, outside the original intact outer cells.
pub(super) fn lip_x(s: &ExplicitBeams, tip: Vec3, rest: &[Vec3]) -> f32 {
    for (i, t) in s.triangles.iter().enumerate() {
        if s.tri_torn(i) || s.tri_anti_only(i) {
            continue;
        }
        let [a, b, c] = t.nodes.map(|j| s.nodes[j as usize].pos);
        let det = (b - a).cross(c - a).z;
        let u = (tip - a).cross(c - a).z / det;
        let v = (b - a).cross(tip - a).z / det;
        if u >= 0. && v >= 0. && u + v <= 1. {
            let [x, y, z] = t.nodes.map(|j| rest[j as usize].x);
            return 1000. * (x + u * (y - x) + v * (z - x));
        }
    }
    panic!("no live sheet face under lip probe")
}

#[test]
fn partial_crack_keeps_a_load_path() {
    let mut s = sheet(false);
    let mut audit = Audit::new(&s);
    for n in &mut s.nodes {
        if n.pos.y > 0. {
            n.vel.x = 5. * n.pos.x.signum();
        }
    }
    let mut w = world(vec![s], Quat::IDENTITY);
    let mut partial = 0;
    for _ in 0..12 {
        w.step();
        let s = &w.vehicles[0];
        let skin = audit.observe(s);
        if skin.contact.len() == 5 {
            assert_eq!(skin.paint.len(), 5);
            assert!(skin.owners.iter().all(|&id| id == 0));
            assert!((skin.kept_mm2 - 119_600.).abs() < 0.1);
            partial += 1;
        }
    }
    assert!(
        partial >= 2,
        "need a partial crack lasting multiple contact steps"
    );
}

#[test]
fn a_failed_fitting_does_not_own_sheet_area() {
    // A mounting tie between two corners in parallel with their sheet
    // member. Breaking the weaker fitting must not tear either triangle.
    let mut source = sheet_source(false);
    source["sheet"]["beams"].as_array_mut().unwrap().insert(
        2,
        json!(["a1","a2",{
            "beamStrength":1,"rubbleBreakAtExpansion":false,"disableTriangleBreaking":true
        }]),
    );
    let mut s = spawn(&source);
    let mut audit = Audit::new(&s);
    for n in &mut s.nodes {
        n.vel.x = 0.2 * n.pos.x.signum();
    }
    let mut w = world(vec![s], Quat::IDENTITY);
    for _ in 0..8 {
        w.step();
        let skin = audit.observe(&w.vehicles[0]);
        assert_eq!((skin.paint.len(), skin.contact.len()), (6, 6));
        assert!((skin.kept_mm2 - 120_000.).abs() < 0.1);
    }
    let s = &w.vehicles[0];
    assert!(s.beams[0].broken);
    assert_eq!(s.beams.iter().filter(|b| axial(b) && b.broken).count(), 1);
}
