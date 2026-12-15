//! Run the same CPU load case on a pair of generated midsize exports.
//! KIT_CORNER_RIG (absolute path) points to the FE_TYRE_CARRIER_STOPS=1 export. Set
//! KIT_TYRE_CONTROL=1 only for reporting the matching unmodified control.
//! This circular CPU post approximates the WebGPU lab's sixteen-sided post.
//! Run with cargo test --profile fast -p engine-softbody-authoring --lib
//! tread_contact_on_post -- --ignored --nocapture
//!
//! Projections use the current axle and knuckle. They describe a cylindrical
//! nominal tyre envelope, not signed distances to the rendered tread.

use crate::crash_templates;
use engine_softbody::{
    crash_reference::{Extent, SAMPLE_STEPS},
    explicit_beams::{ExplicitBeams, ExplicitKind, StaticShape, STEP},
    explicit_contact::{Dat, ExplicitBeamsWorld},
};
use glam::Vec3;
#[path = "../../../../../tests/kit_corner_fixture/mod.rs"]
mod kit_corner_fixture;

#[test]
#[ignore = "requires the generated midsize in KIT_CORNER_RIG"]
fn tread_contact_on_post() {
    let control = std::env::var("KIT_TYRE_CONTROL").as_deref() == Ok("1");
    let t =
        crash_templates::template_from_files("kit_midsize", &kit_corner_fixture::files()).unwrap();
    let d = &t.desc;
    let id = |s: &str| d.nodes.iter().position(|n| n.name == s).unwrap();
    let [inner, outer] = ["hub_fl_ai", "hub_fl_ao"].map(id);
    let wheel = d
        .wheels
        .iter()
        .find(|w| w.node1 as usize == inner || w.node2 as usize == inner)
        .unwrap();
    let targets = ["b13l", "bpf3l"].map(id);
    let ext = Extent::of(d);
    let low = ext.wheel_low.unwrap().min(ext.lo.y);
    let (mut car, _) = ExplicitBeams::from_desc_jbeam_raycast(
        d,
        -low * Vec3::Y,
        Vec3::Z * (50. / 3.6),
        t.settings,
    )
    .unwrap();
    car.edge_contact = true;
    car.surface_contact = true;
    car.series_bar = true;
    let center = Vec3::new((ext.hi.x + ext.lo.x) * 0.5 + 0.82, 1.5, ext.hi.z + 1.127);
    car.shapes.push(StaticShape::cylinder(center, 0.127, 1.5));
    car.finish();
    let mut probes = Vec::new();
    for (i, b) in car.beams.iter().enumerate() {
        if !matches!(b.kind, ExplicitKind::JbeamSupport | ExplicitKind::Support) {
            continue;
        }
        let (a, b) = (b.a as usize, b.b as usize);
        let node = if [inner, outer].contains(&a) {
            b
        } else if [inner, outer].contains(&b) {
            a
        } else {
            continue;
        };
        probes.push(Probe {
            beam: Some(i),
            node,
            ..Default::default()
        });
    }
    for node in targets {
        let present = probes.iter().any(|q| q.node == node);
        assert_eq!(
            present, !control,
            "unexpected support state for {}",
            d.nodes[node].name
        );
        if control {
            probes.push(Probe {
                node,
                ..Default::default()
            });
        }
    }
    let up = id("hub_fl_up");
    let mut w = ExplicitBeamsWorld::new(vec![car]);
    w.continuous = Some(Dat::new(0.08, 0.85));
    w.enable_ledger();
    let mut gain = 0f64;
    for k in 0..800 {
        if k % SAMPLE_STEPS == 0 {
            w.vehicles[0].check_wings();
            w.vehicles[0].rebase_origin();
        }
        let before: Vec<_> = w.vehicles[0].nodes.iter().map(|n| n.vel).collect();
        w.step();
        let v = &w.vehicles[0];
        let pos = |i: usize| v.nodes[i].pos;
        let axis = (pos(outer) - pos(inner)).normalize();
        let center = 0.5 * (pos(inner) + pos(outer));
        let forward = axis.cross(pos(up) - center).normalize();
        let vertical = forward.cross(axis);
        for q in &mut probes {
            let p = pos(q.node) - center;
            let x = p.dot(axis);
            let r = (p - axis * x).length();
            let theta = p.dot(vertical).atan2(p.dot(forward));
            let delta = theta - *q.angle.get_or_insert(theta);
            q.excursion = q
                .excursion
                .max(delta.sin().atan2(delta.cos()).abs().to_degrees());
            let inside = x.abs() <= wheel.width * 0.5;
            if inside {
                q.depth = q.depth.max(wheel.radius - r);
            }
            let Some(beam) = q.beam else { continue };
            let b = &v.beams[beam];
            let (a, z) = (b.a as usize, b.b as usize);
            // As in EnergyLedger::account the previous beam pass supplies the
            // force consumed on this step. This estimates one stop's part in
            // w_beams. Negative work includes energy later returned by the spring.
            let dx = |i: usize| (before[i] + v.nodes[i].vel) * (0.5 * STEP);
            let work = q.previous.as_dvec3().dot((dx(a) - dx(z)).as_dvec3());
            q.work += work;
            q.negative += work.min(0.);
            if b.broken {
                q.previous = Vec3::ZERO;
                continue;
            }
            let link = pos(a) - pos(z);
            q.previous = link.normalize() * b.force;
            let compression = (b.rest - link.length()).max(0.);
            q.elastic = q.elastic.max(0.5 * b.k * compression * compression);
            if b.force > 0. {
                q.max_x = q.max_x.max(x.abs());
                if inside {
                    q.first.get_or_insert(k + 1);
                    q.peak = q.peak.max(b.force);
                } else {
                    q.outside = q.outside.max(b.force);
                }
            }
        }
        let e = w.ledger.as_ref().unwrap();
        assert!(e.mechanical().is_finite());
        gain = gain.max(e.mechanical() - e.start);
    }
    for q in &probes {
        println!(
            "support={} first_step={:?} in_width_n={:.1} outside_n={:.1} loaded_x_mm={:.1} \
             in_width_depth_mm={:.1} swing_deg={:.1} peak_elastic_j={:.2} net_work_j={:.2} negative_j={:.2}",
            d.nodes[q.node].name, q.first, q.peak, q.outside, q.max_x*1000.,
            q.depth*1000., q.excursion, q.elastic, q.work, q.negative
        );
    }
    let e = w.ledger.as_ref().unwrap();
    // w_self_contact includes the post's surface pass. Node contact with the
    // post is part of the ground terms. The CCD statistic is not additive.
    println!(
        "control={control} peak_gain_j={gain} beam_loss_j={} self_and_surface_j={} \
         ccd_loss_j={} ground_and_static_nodes_j={} shift_j={}",
        e.beam_dissipation(),
        e.w_self_contact,
        -w.continuous.as_ref().unwrap().total.ccd.ke,
        e.w_ground_vertical + e.w_ground_horizontal,
        e.w_contact_shift + e.w_ground_shift
    );
    assert!(gain <= 0.001 * e.start, "net energy creation");
    for q in &probes {
        let name = &d.nodes[q.node].name;
        assert_eq!(q.outside, 0., "{name} pushed outside tyre width");
        if !control && targets.contains(&q.node) {
            assert!(q.first.is_some(), "{name} missed carrier contact");
        }
    }
}

#[derive(Default)]
struct Probe {
    beam: Option<usize>,
    node: usize,
    work: f64,
    negative: f64,
    peak: f32,
    outside: f32,
    max_x: f32,
    depth: f32,
    elastic: f32,
    angle: Option<f32>,
    excursion: f32,
    first: Option<u32>,
    previous: Vec3,
}
