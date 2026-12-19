//! Two independently skinned quadrilateral frames pulled apart at their
//! four fasteners. Properties come from the layout, before export.
use super::*;
use engine_softbody_authoring::authoring::{
    panel_export::{export, Fastener, Panel},
    skin::{self, BeamState, ShowcaseVisual},
};
use glam::{DMat3, DVec3, Quat};

#[derive(Clone)]
struct Fixture {
    sk: Skeleton,
    panels: Vec<Panel>,
    mounts: Vec<Fastener>,
    visual: ShowcaseVisual,
}

fn build() -> Fixture {
    let mut sk = Skeleton::new("Detachable panels");
    sk.exact_lengths = true;
    sk.full_contact = true;
    let cover = sk.part("cover");
    let mut panels = vec![];
    for (part, z) in [(0, -0.1), (cover, 0.1)] {
        let base = sk.nodes.len() as u32;
        for (x, y) in [(-0.1, -0.08), (0.1, -0.08), (0.1, 0.08), (-0.1, 0.08)] {
            let i = sk.node(Vec3::new(x, y, z), part);
            sk.nodes[i as usize].mass = 1.;
            for j in base..i {
                assert!(sk.beam(i, j, Material::new(100_000., 0., 10_000., 50_000., 1.)));
            }
        }
        let collision = vec![[base, base + 1, base + 2], [base, base + 2, base + 3]];
        sk.collision.extend(&collision);
        // Four 1 kg masses at the corners, no distributed mass.
        panels.push(Panel {
            part,
            kg: 4.,
            centre_m: DVec3::Z * z as f64,
            inertia: DMat3::from_diagonal(DVec3::new(0.0256, 0.04, 0.0656)),
            collision,
        });
    }
    let mounts = (0..4)
        .map(|a| {
            assert!(sk.beam(a, a + 4, Material::new(20_000., 0., 200., 200., 1.)));
            Fastener {
                ends: [a, a + 4],
                strength_n: 200.,
                stiffness_n_m: 10_000.,
            }
        })
        .collect();
    let nodes: Vec<_> = sk.nodes.iter().map(|n| n.p).collect();
    let mut visual = ShowcaseVisual {
        node_count: nodes.len() as u32,
        node_rest: nodes.iter().map(|p| p.to_array()).collect(),
        ..Default::default()
    };
    for &t in &sk.collision {
        let [a, b, c] = t.map(|i| sk.pos(i));
        let base = visual.positions.len() as u32;
        // Three painted triangles per collision face. The centroid
        // requires all three drivers and is off the surface by 1 mm.
        for point in [a, b, c, (a + b + c) / 3.] {
            let p = point + Vec3::Z * 0.001;
            let (coord, normal) = skin::frame_coords(&nodes, t, p, Vec3::Z);
            visual.positions.push(p.to_array());
            visual.normals.push(Vec3::Z.to_array());
            visual.bind_nodes.push(t);
            visual.bind_coords.push(coord);
            visual.bind_normal.push(normal);
            visual.bind_rest.push([a.distance(b), a.distance(c)]);
            visual.part.push(sk.nodes[t[0] as usize].part);
            visual.smooth.push(0);
        }
        for i in 0..3 {
            visual
                .indices
                .extend([base + i, base + (i + 1) % 3, base + 3]);
        }
    }
    Fixture {
        sk,
        panels,
        mounts,
        visual,
    }
}

#[test]
fn both_skins_survive_physical_release() {
    let Fixture {
        sk,
        panels,
        mounts,
        visual,
    } = build();
    // Each pair stores F²/(2k)=2 J at failure. Initial energy per
    // pair is v² for two equal masses, so 0.5 m/s retains, 2 releases.
    for speed in [0.5, 2.] {
        let out = export(&sk, &visual, &panels, &mounts).unwrap();
        let mut s = out.solver;
        s.ground = -1000.;
        for n in &mut s.nodes {
            n.vel.z = n.pos.z.signum() * speed;
        }
        let mut onset = None;
        for step in 1..=400 {
            s.step_nodes();
            for n in &mut s.nodes {
                n.force = Vec3::ZERO;
            }
            s.step_rest();
            if out.fasteners.iter().any(|&j| s.beams[j].broken) {
                onset.get_or_insert(s.nodes[4].pos.z - s.nodes[0].pos.z - 0.2);
            }
            let state: Vec<_> = s
                .beams
                .iter()
                .map(|b| BeamState {
                    rest: b.rest,
                    broken: b.broken,
                })
                .collect();
            let (verts, normals) = skin::deform_beams(&visual, &s.positions(), None, Some(&state));
            for j in 0..verts.len() {
                let index = 4 * visual.part[j] as usize;
                let translation = s.nodes[index].pos - sk.nodes[index].p;
                let expected = Vec3::from(visual.positions[j]) + translation;
                assert!(
                    verts[j].distance(expected) < 2e-5,
                    "vertex {j} at step {step}"
                );
                assert!(normals[j].distance(Vec3::Z) < 2e-5);
            }
            assert!((0..s.triangles.len()).all(|i| !s.tri_torn(i)));
        }
        assert!(s
            .beams
            .iter()
            .enumerate()
            .all(|(i, b)| b.broken == (speed > 1. && out.fasteners.contains(&i))));
        if speed > 1. {
            // First crossing of 200 N / 10 kN/m within one 0.5 ms step.
            assert!((0.01999..0.02201).contains(&onset.unwrap()));
            assert!(s.nodes[4].pos.z - s.nodes[0].pos.z > 0.5);
        }
    }
}

#[test]
fn detached_panel_rotation_preserves_normals_and_offsets() {
    let Fixture {
        sk,
        panels,
        mounts,
        visual,
    } = build();
    let s = export(&sk, &visual, &panels, &mounts).unwrap().solver;
    // Independent rendering probe, never fed back into the solver.
    let turn = Quat::from_rotation_y(1.3) * Quat::from_rotation_x(0.8);
    let map = |v: Vec3| turn * v + Vec3::new(0.8, -1.2, 0.3);
    let mut nodes = s.positions();
    for p in &mut nodes[4..] {
        *p = map(*p);
    }
    let (pos, nrm) = skin::deform(&visual, &nodes);
    for (i, &initial) in visual.positions.iter().enumerate() {
        let cover = visual.part[i] == 1;
        let p = Vec3::from(initial);
        assert!(pos[i].distance(if cover { map(p) } else { p }) < 2e-6);
        assert!(nrm[i].distance(if cover { turn * Vec3::Z } else { Vec3::Z }) < 2e-6);
    }
}

#[test]
fn reject_loss_of_intent_before_returning_a_truck() {
    let fixture = build();
    let reject = |message: &str, change: fn(&mut Fixture)| {
        let mut f = fixture.clone();
        change(&mut f);
        let err = export(&f.sk, &f.visual, &f.panels, &f.mounts)
            .err()
            .unwrap_or_else(|| panic!("accepted {message}"));
        assert!(err.contains(message), "wanted {message}, got {err}");
    };
    reject("mass", |f| f.sk.nodes[0].mass += 0.1);
    reject("centre", |f| {
        f.sk.nodes[0].mass += 0.1;
        f.sk.nodes[1].mass -= 0.1;
    });
    reject("inertia", |f| {
        for i in 0..4 {
            f.sk.nodes[i].mass += if i % 2 == 0 { 0.1 } else { -0.1 };
        }
    });
    reject("collision faces", |f| f.sk.collision.truncate(2));
    reject("foreign", |f| {
        f.sk.collision[1][0] = 5;
        f.panels[0].collision[1][0] = 5;
    });
    reject("undeclared link", |f| {
        f.sk.beam(0, 6, Material::new(10_000., 0., 1000., 1e20, 1.));
    });
    reject("missing", |f| f.sk.remove_beam(0, 4));
    reject("strength", |f| f.mounts[0].strength_n = 250.);
    reject("gate", |f| {
        f.sk.beams.last_mut().unwrap().mat.deform = 1000.
    });
    reject("stiffness", |f| f.mounts[0].stiffness_n_m = 200.);
    reject("backing", |f| {
        f.sk.remove_beam(0, 1);
        f.sk.remove_beam(0, 2);
    });
    reject("degenerate visual", |f| f.visual.indices[0] = 1);
    reject("independent", |f| f.sk.beams.last_mut().unwrap().group = 1);
    reject("splits", |f| {
        for j in 1..4 {
            f.sk.remove_beam(0, j);
        }
    });
    reject("disconnected", |f| {
        for i in 0..4 {
            f.sk.remove_beam(i, i + 4);
        }
        f.mounts.clear();
    });
    reject("outside owner", |f| f.visual.bind_nodes[8] = [0, 1, 2]);
    reject("crosses", |f| f.visual.indices[0] = 8);
    reject("rest frame", |f| f.visual.bind_coords[4][2] += 0.1);
}

// A prescribed rendering probe. Fold the two triangles through their
// shared diagonal. Check every corner and centroid against the triangle's
// own normal offset, independently of the binding implementation.
#[test]
fn paint_follows_each_fold_face() {
    let Fixture {
        sk,
        panels,
        mounts,
        visual,
    } = build();
    let s = export(&sk, &visual, &panels, &mounts).unwrap().solver;
    for dz in [-0.06, 0.06] {
        let mut p = s.positions();
        p[5].z += dz;
        p[7].z += dz;
        let (vertices, normals) = skin::deform(&visual, &p);
        for (i, t) in s.triangles.iter().enumerate() {
            let [a, b, c] = t.nodes.map(|j| p[j as usize]);
            let normal = (b - a).cross(c - a).normalize();
            for (j, point) in [a, b, c, (a + b + c) / 3.].into_iter().enumerate() {
                let k = 4 * i + j;
                assert!(vertices[k].distance(point + normal * 0.001) < 2e-6);
                assert!(normals[k].distance(normal) < 2e-6);
            }
        }
    }
}
