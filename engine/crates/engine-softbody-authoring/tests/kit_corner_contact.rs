//! Is the offset corner striking again or staying pressed between substeps?
//! KIT_CORNER_RIG=out/hood/rig KIT_CORNER_LOG=out/corner.json cargo test --profile fast \
//!   -p engine-softbody-authoring --test kit_corner_contact -- --include-ignored --nocapture
//!
//! Compare full S01 totals to front_check.py on the same export. Each step's
//! CCD counter covers *all* surface pairs and is never assigned to this edge
//! pair. Relative normal speeds sample both ends of a step at the same two
//! material coordinates. That distinguishes repeated pressure on a loaded
//! seam from two panels bouncing apart and striking each other again.
mod kit_corner_fixture;
use engine_softbody::{
    crash_reference::{self as cr, Contact, CpuRunner, Jitter},
    explicit_beams::{ExplicitBeams, STEP},
    explicit_contact::{closest_on_triangle, closest_segments, contact_surface_positions},
};
use engine_softbody_authoring::{crash_templates, flexmesh::DaeMesh, flexskin, glb};
use glam::Vec3;
use serde_json::json;

const EDGES: [&str; 4] = ["fender_L_1", "fender_L_7", "bpf2l", "bpfs3l"];

struct Pair {
    points: [Vec3; 2],
    normal: Vec3,
    weights: [f32; 4],
}

impl Pair {
    fn at([a, b, c, d]: [Vec3; 4]) -> Self {
        let (x, y) = closest_segments(a, b, c, d);
        let t = a.distance(x) / a.distance(b);
        let u = c.distance(y) / c.distance(d);
        assert!(t.is_finite() && u.is_finite(), "collapsed corner edge");
        Self {
            points: [x, y],
            normal: (y - x).normalize_or_zero(),
            weights: [t - 1., -t, 1. - u, u],
        }
    }

    /// Positive when separating. At coincidence no unique normal exists.
    fn speed(&self, velocities: [Vec3; 4]) -> Option<f32> {
        (self.normal != Vec3::ZERO).then(|| {
            velocities
                .into_iter()
                .zip(self.weights)
                .map(|(v, w)| self.normal.dot(v) * w)
                .sum()
        })
    }

    /// Follow these exact material coordinates back to the initial pose.
    /// Recomputing closest points at rest would sample different locations.
    fn points_on(&self, [a, b, c, d]: [Vec3; 4]) -> [Vec3; 2] {
        [a.lerp(b, -self.weights[1]), c.lerp(d, self.weights[3])]
    }

    fn gap(&self) -> f32 {
        self.points[0].distance(self.points[1])
    }
}

fn face(v: &ExplicitBeams, a: usize, b: usize) -> usize {
    let mut matches = v.triangles.iter().enumerate().filter(|(t, f)| {
        !v.tri_anti_only(*t) && [a, b].iter().all(|&i| f.nodes.contains(&(i as u32)))
    });
    let (t, _) = matches.next().expect("missing corner collision face");
    assert!(matches.next().is_none(), "expected a panel boundary edge");
    t
}

fn paint_distance(mesh: &DaeMesh, verts: &[flexskin::Vert], nodes: &[Vec3], p: Vec3) -> f32 {
    paint_distances(mesh, verts, nodes, [p])[0]
}

fn paint_distances<const N: usize>(
    mesh: &DaeMesh,
    verts: &[flexskin::Vert],
    nodes: &[Vec3],
    samples: [Vec3; N],
) -> [f32; N] {
    assert_eq!(mesh.pos.len(), verts.len());
    let points: Vec<_> = verts
        .iter()
        .map(|v| flexskin::eval(&v.w, v.off, v.nrm, nodes).0)
        .collect();
    samples.map(|p| {
        mesh.tris
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| points[i as usize]);
                p.distance(closest_on_triangle(p, a, b, c))
            })
            .reduce(f32::min)
            .unwrap()
    })
}

// Equal fractions make meshes comparable even when the peak impulse moves
// to a different pair, or disappears. These are unsigned distances.
fn fender_profile(
    (mesh, verts): &(DaeMesh, Vec<flexskin::Vert>),
    nodes: &[Vec3],
    [a, b, _, _]: [Vec3; 4],
) -> [f32; 11] {
    let samples = std::array::from_fn(|i| a.lerp(b, i as f32 / 10.));
    let mm = paint_distances(mesh, verts, nodes, samples).map(|x| x * 1000.);
    assert!(mm.iter().all(|x| x.is_finite()));
    mm
}

#[test]
fn sampled_velocity_follows_the_contact_points() {
    let p = Pair::at([-Vec3::X, 3. * Vec3::X, Vec3::Y - Vec3::Z, Vec3::Y + Vec3::Z]);
    assert_eq!(p.gap(), 1.);
    assert_eq!(
        p.points_on([Vec3::ZERO, Vec3::X * 4., Vec3::ZERO, Vec3::Y * 4.]),
        [Vec3::X, Vec3::Y * 2.]
    );
    assert_eq!(p.speed([Vec3::Y; 4]), Some(0.));
    assert_eq!(
        p.speed([Vec3::ZERO, Vec3::Y * 4., Vec3::ZERO, Vec3::ZERO]),
        Some(-1.)
    );
    assert_eq!(
        p.speed([Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::Y * 2.]),
        Some(1.)
    );
    let p = Pair::at([-Vec3::X, Vec3::X, -Vec3::Z, Vec3::Z]);
    assert_eq!(p.speed([Vec3::Y; 4]), None);
}

#[derive(Default)]
struct Depth {
    mm: f32,
    event: Option<serde_json::Value>,
}

impl Depth {
    fn observe(&mut self, mm: f32, step: usize, name: &str, collidable: bool) {
        if mm > self.mm {
            self.mm = mm;
            self.event = Some(json!({
                "depth_mm": mm, "step": step, "node": name, "collidable": collidable
            }));
        }
    }
}

#[test]
#[ignore = "requires the generated midsize export with independent front panels"]
fn loaded_corner() {
    let files = kit_corner_fixture::files();
    let file = |ext: &str| &files.iter().find(|(n, _)| n.ends_with(ext)).unwrap().1;
    let drawing = glb::read(file(".glb")).unwrap();
    let skin = flexskin::SkinBytes::parse(file(".rskin")).unwrap();
    let panels = ["fender_l", "bumper_cover_front_c"].map(|name| {
        let m = drawing.meshes.iter().find(|m| m.name == name).unwrap();
        (
            flexskin::glb_mesh(&drawing, m),
            skin.mesh(name).unwrap().verts().collect::<Vec<_>>(),
        )
    });
    let name = "kit_midsize";
    let car = crash_templates::template_from_files(name, &files).unwrap();
    let node = |name: &str| car.desc.nodes.iter().position(|n| n.name == name).unwrap();
    let indices = EDGES.map(node);
    let ids: Vec<_> = skin.nodes.iter().map(|n| node(n)).collect();
    let s = cr::get("S01").unwrap();
    let (family, base) = s.family().unwrap();
    let values = family
        .parse_onto(base, &[("car".into(), name.into())])
        .unwrap();
    let s = s.with_values(&values).unwrap();
    let templates = cr::Templates::from([(name.to_string(), car)]);
    let mut runs = Vec::new();
    let mut crossings = Vec::new();
    for run in 0..8 {
        let mut built = s
            .build(&templates, Jitter::run(run), Contact::Continuous)
            .unwrap();
        built.fleet[0].series_bar = true;
        let mut w = CpuRunner::new(&built).0;
        let [a, b, c, d] = indices;
        let faces = [face(&w.vehicles[0], a, b), face(&w.vehicles[0], c, d)];
        let initial = &w.vehicles[0];
        let skin_rest: Vec<_> = ids.iter().map(|&i| initial.nodes[i].pos).collect();
        let surface = contact_surface_positions(initial);
        let edges = indices.map(|n| surface[n]);
        let mut peak = f64::NEG_INFINITY;
        let mut events = Vec::new();
        let mut peak_pose = None;
        let mut min_gap = f32::INFINITY;
        let mut closest = None;
        let mut supported_steps = 0;
        let mut sampled = Depth::default();
        let mut fine = Depth::default();
        let mut guarded = Depth::default();
        let (centre, half) = built.layout.boxes[0];
        let names = &templates[name].desc.nodes;
        for k in 0..s.samples(&built.layout) {
            // Same cadence as the CPU reference's fine trace.
            for v in &mut w.vehicles {
                v.check_wings();
                v.rebase_origin();
            }
            for j in 0..cr::SAMPLE_STEPS {
                let step = k * cr::SAMPLE_STEPS as usize + j as usize;
                let v = &w.vehicles[0];
                let p = contact_surface_positions(v);
                let current = indices.map(|n| p[n]);
                let pair = Pair::at(current);
                let before = pair.speed(indices.map(|n| v.nodes[n].vel));
                let alive = faces
                    .iter()
                    .all(|&t| !v.tri_dead.get(t).copied().unwrap_or(false));
                let coords: Vec<_> = ids.iter().map(|&i| v.nodes[i].pos).collect();
                w.step();
                let v = &w.vehicles[0];
                let dat = w.continuous.as_ref().unwrap();
                // Match all.box_depth_m at the reference sample cadence. Also
                // keep the worst substep, even after a corner face retires.
                for (i, n) in v.nodes.iter().enumerate() {
                    let mm = 1000. * (half - (v.origin + n.pos - centre).abs()).min_element();
                    if mm > 0. {
                        let collidable = !n.has(engine_softbody::explicit_beams::NODE_NO_GROUND);
                        fine.observe(mm, step + 1, &names[i].name, collidable);
                        if collidable && !v.is_retired(i) {
                            guarded.observe(mm, step + 1, &names[i].name, true);
                        }
                        if j + 1 == cr::SAMPLE_STEPS {
                            sampled.observe(mm, step + 1, &names[i].name, collidable);
                        }
                    }
                }
                let loss = -dat.last.ccd.ke;
                assert!(loss.is_finite() && pair.gap().is_finite());
                if !alive {
                    continue;
                }
                supported_steps += 1;
                if pair.gap() < min_gap {
                    min_gap = pair.gap();
                    closest = Some((step, coords.clone(), current));
                }
                if loss <= 0. {
                    continue;
                }
                let after = pair.speed(indices.map(|n| v.nodes[n].vel));
                assert!(before.into_iter().chain(after).all(f32::is_finite));
                events.push(json!({
                    "step": step,
                    "gap_mm": pair.gap() * 1000.,
                    "before_mps": before,
                    "after_mps": after,
                    "all_ccd_loss_j": loss
                }));
                if loss > peak {
                    peak = loss;
                    peak_pose = Some((step, coords, pair));
                }
            }
        }
        let dat = w.continuous.as_ref().unwrap();
        assert!(dat.self_contact);
        assert_eq!(dat.total.ccd.unresolved, 0);
        assert!(supported_steps > 0);
        let (step, coords, current) = closest.unwrap();
        let profile = json!({
            "closest_step":step,
            "rest_mm":fender_profile(&panels[0], &skin_rest, edges),
            "closest_mm":fender_profile(&panels[0], &coords, current)
        });
        let at_peak = peak_pose.map(|(step, coords, pair)| {
            let points = pair.points_on(edges);
            let rest = [0, 1].map(|i| {
                let (mesh, verts) = &panels[i];
                1000. * paint_distance(mesh, verts, &skin_rest, points[i])
            });
            let gaps = [0, 1].map(|i| {
                let (mesh, verts) = &panels[i];
                1000. * paint_distance(mesh, verts, &coords, pair.points[i])
            });
            assert!(gaps.iter().chain(&rest).all(|x| x.is_finite()));
            json!({
                "step": step,
                "all_ccd_loss_j": peak,
                "pair_gap_mm": pair.gap() * 1000.,
                "edge_fractions": [-pair.weights[1], pair.weights[3]],
                "rest_distance_to_own_paint_mm": rest,
                "distance_to_own_paint_mm": gaps
            })
        });
        println!(
            "S01 run {run} CCD {:.3} J, peak while edges live {}",
            -dat.total.ccd.ke,
            json!(at_peak)
        );
        let wall_guard = w.vehicles[0].static_guard && w.vehicles[0].surface_contact;
        if wall_guard && guarded.mm > 0. {
            crossings.push((run, guarded.event.clone()));
        }
        runs.push(json!({
            "run": run,
            "live_steps": supported_steps,
            "min_gap_mm": min_gap * 1000.,
            "fender_profile": profile,
            "deepest_sample": sampled.event,
            "deepest_substep": fine.event,
            "deepest_live_collidable": guarded.event,
            "wall_guard": wall_guard,
            "dat_wall_loss_j": -dat.total.wall_ke,
            "wall_impulse_ns": dat.total.wall_impulse.to_array(),
            "all_ccd_loss_j": -dat.total.ccd.ke,
            "peak_step": at_peak,
            "positive_steps": events
        }));
    }
    if let Some(path) = std::env::var_os("KIT_CORNER_LOG") {
        std::fs::write(
            path,
            serde_json::to_vec(&json!({"edges":EDGES,"step_s":STEP,"runs":runs})).unwrap(),
        )
        .unwrap();
    }
    // Keep the diagnostic evidence even if an enabled guard regresses.
    assert!(
        crossings.is_empty(),
        "guarded S01 wall crossings: {crossings:?}"
    );
}
