//! X1 visual contact diagnostic. Check the raw weighted roof before
//! fragment and shader detail, independently of the collision ledger.
use super::{crash_templates, flexskin, stock_kit, ExplicitBeams, Vec3};
use glam::DVec3;
use serde_json::{json, Value};

struct Panel {
    a: DVec3,
    u: DVec3,
    v: DVec3,
    normal: DVec3,
}

impl Panel {
    fn new([a, b, c]: [DVec3; 3]) -> Self {
        let (u, v) = (b - a, c - a);
        let normal = u.cross(v);
        assert!(
            normal.is_finite() && normal.y != 0.,
            "expected an overhead panel"
        );
        Self { a, u, v, normal }
    }

    // Positive means through the roof-facing side of the canopy. Count
    // only perpendicular projections inside the finite triangle.
    fn depth(&self, p: DVec3) -> Option<f64> {
        assert!(p.is_finite());
        let r = p - self.a;
        let s = r.cross(self.v).dot(self.normal);
        let t = self.u.cross(r).dot(self.normal);
        (s >= 0. && t >= 0. && s + t <= self.normal.length_squared())
            .then(|| r.dot(self.normal.normalize()) * self.normal.y.signum())
    }
}

#[test]
fn finite_panel_side_and_edges() {
    for tri in [
        [DVec3::ZERO, DVec3::X, DVec3::Z],
        [DVec3::ZERO, DVec3::Z, DVec3::X],
    ] {
        let panel = Panel::new(tri);
        for y in [-0.25, 0., 0.25] {
            assert_eq!(panel.depth(DVec3::new(0.5, y, 0.5)), Some(y));
            assert_eq!(panel.depth(DVec3::new(0.6, y, 0.5)), None);
        }
    }
    let ramp = Panel::new([DVec3::ZERO, DVec3::X + DVec3::Y, DVec3::Z]);
    let above = DVec3::new(0., 0.5, 0.25);
    assert!((ramp.depth(above).unwrap() - 0.5 / 2f64.sqrt()).abs() < 1e-15);
}

#[test]
#[ignore = "requires X1 weak and strong CPU recordings in RUBBLE_LAB_OUT"]
fn canopy_clearance() {
    let dir = std::path::PathBuf::from(std::env::var_os("RUBBLE_LAB_OUT").unwrap());
    let files = stock_kit::files();
    let t = crash_templates::template_from_files("kit_midsize", &files).unwrap();
    let (body, _) =
        ExplicitBeams::from_desc_jbeam_raycast(&t.desc, Vec3::ZERO, Vec3::ZERO, t.settings)
            .unwrap();
    // mesh.xyz contains contact surface positions. They are valid skin
    // drivers only for this zero-offset export.
    assert!(body.contact_offset.iter().all(|&x| x == 0.));
    let skin =
        flexskin::SkinBytes::parse(&files.iter().find(|(p, _)| p.ends_with(".rskin")).unwrap().1)
            .unwrap();
    let ids: Vec<_> = skin
        .nodes
        .iter()
        .map(|n| {
            t.desc
                .nodes
                .iter()
                .position(|node| &node.name == n)
                .unwrap()
        })
        .collect();
    let mesh = skin.mesh("roof_panel_c").unwrap();
    let verts: Vec<_> = mesh.verts().collect();
    assert!(!verts.is_empty());
    let mut peaks = Vec::new();
    for name in ["weak", "strong"] {
        let raw = std::fs::read_to_string(dir.join(name).join("chain.jsonl")).unwrap();
        let mut lines = raw.lines();
        let head: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
        assert_eq!(head["design"], "kit_midsize");
        assert_eq!(head["hz"], 2000);
        assert_eq!(head["end"], 1200);
        assert_eq!(head["speed"], 28.8);
        // Bracket tension from the 250 kg hanging load and strut angle.
        let service = 250. * 9.807 * Vec3::new(0.70, 0.38, 0.30).length() / 0.38;
        let factor = if name == "weak" { 3. } else { 30. };
        assert_eq!(head["strength"].as_f64().unwrap() as f32, factor * service);
        assert_eq!(
            head["faces"],
            json!(body.triangles.iter().map(|f| f.nodes).collect::<Vec<_>>())
        );
        assert_eq!(
            head["edges"],
            json!(body.beams.iter().map(|b| [b.a, b.b]).collect::<Vec<_>>())
        );
        let faces: Vec<[usize; 3]> = serde_json::from_value(head["bayFaces"].clone()).unwrap();
        let canopy = &faces[faces.len() - 2..];
        assert_eq!(canopy, [[12, 13, 15], [12, 15, 14]]);
        let mut worst = (f64::NEG_INFINITY, 0, 0);
        let mut node_peak = f64::NEG_INFINITY;
        let mut samples = 0;
        for step in 0..=1200 {
            let r: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
            assert_eq!(r["step"], step);
            if step == 1200 {
                let broken = name == "weak";
                assert_eq!(r["bracketBroken"], json!([broken, broken]));
            }
            let car = &r["cars"][0]["mesh"];
            assert_eq!(car.is_null(), r["bay"].is_null(), "unpaired pose at {step}");
            if car.is_null() {
                assert!(r["delta"].as_f64().unwrap() <= 0.0001, "missing gain pose");
                assert_ne!(step % 4, 0, "missing regular pose");
                continue;
            }
            let xyz = |p: &Value| Vec3::from_array(serde_json::from_value(p.clone()).unwrap());
            let points: Vec<_> = car["xyz"].as_array().unwrap().iter().map(xyz).collect();
            assert_eq!(points.len(), t.desc.nodes.len());
            let nodes: Vec<_> = ids.iter().map(|&i| points[i]).collect();
            let panels: Vec<_> = canopy
                .iter()
                .map(|tri| Panel::new(tri.map(|i| xyz(&r["bay"][i]).as_dvec3())))
                .collect();
            for panel in &panels {
                for p in &points {
                    if let Some(d) = panel.depth(p.as_dvec3()) {
                        node_peak = node_peak.max(d);
                    }
                }
            }
            let mut covered = false;
            for (i, z) in verts.iter().enumerate() {
                let p = flexskin::eval(&z.w, z.off, z.nrm, &nodes).0.as_dvec3();
                for panel in &panels {
                    if let Some(d) = panel.depth(p) {
                        covered = true;
                        if d > worst.0 {
                            worst = (d, step, i);
                        }
                    }
                }
            }
            assert!(covered, "roof outside canopy at {step}");
            samples += 1;
        }
        assert!(lines.next().is_none() && samples >= 301 && node_peak.is_finite());
        println!(
            "{name} {samples} poses, peak node {:.3} mm, peak roof {:.3} mm at step {} vertex {}",
            node_peak * 1000.,
            worst.0 * 1000.,
            worst.1,
            worst.2
        );
        peaks.push(worst.0);
    }
    // One-sided intersection screen, not a physical penetration allowance.
    // Require a clear sign outside 32 f32 roundoffs on a 5 m scene.
    assert!(
        peaks
            .iter()
            .all(|&x| x <= 32. * f64::from(f32::EPSILON) * 5.),
        "paint crosses canopy (m): {peaks:?}"
    );
}
