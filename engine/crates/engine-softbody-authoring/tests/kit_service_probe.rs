#[path = "stock_kit/launch.rs"]
mod launch;
mod stock_kit;
use engine_softbody::{
    crash_reference::Template,
    explicit_contact::{Dat, ExplicitBeamsWorld},
    BeamKind,
};
fn eligible(t: &Template) -> Vec<(usize, String)> {
    let desc = &t.desc;
    let mut output = Vec::new();
    for (i, b) in desc.beams.iter().enumerate() {
        let [a, z] = [b.a as usize, b.b as usize];
        let group = desc.nodes[a].self_group;
        if group == 0
            || desc.nodes[z].self_group != group
            || !matches!(
                desc.node_groups[group as usize - 1].as_str(),
                "kit_midsize_body" | "kit_midsize_hood"
            )
            || b.kind != BeamKind::Normal
            || !b.deform.is_finite()
            || !b.strength.is_infinite()
            || b.break_group != 0
            || b.precompression != 1.0
        {
            continue;
        }
        output.push((i, desc.node_groups[group as usize - 1].clone()));
    }
    output
}
#[test]
#[ignore = "V8 diagnostic only, suppress yield to measure elastic demand"]
fn elastic_demand() {
    let t = stock_kit::template();
    let mut t1 = t.clone();
    let e = eligible(&t);
    assert!(!e.is_empty());
    for (i, _) in &e {
        t1.desc.beams[*i].deform = f32::INFINITY;
        t1.desc.beams[*i].jbeam.as_mut().unwrap().deform = f32::INFINITY;
    }
    let mut peaks = vec![0f32; t.desc.beams.len()];
    for speed in [0., 50., -50.] {
        let car = launch::launcher(&t1, speed, false)(1.).0;
        let mut w = ExplicitBeamsWorld::new(vec![car]);
        let mut d = Dat::new(0.08, 0.85);
        d.velocity = true;
        d.measure_energy = true;
        w.continuous = Some(d);
        for _step in 1..=600 {
            w.step();
            let car = &w.vehicles[0];
            for (i, _) in &e {
                let b = &car.beams[*i];
                assert_eq!(b.a, t.desc.beams[*i].a);
                assert!(b.force.is_finite());
                peaks[*i] = peaks[*i].max(b.force.abs());
            }
        }
    }
    for (i, g) in &e {
        let b = &t.desc.beams[*i];
        let peak = peaks[*i];
        let eps = peak / (t.desc.rest_length(b) * b.spring);
        println!(
            "probe {} {} {} {} {} {} {} {} {}",
            g,
            i,
            t.desc.nodes[b.a as usize].name,
            t.desc.nodes[b.b as usize].name,
            peak,
            b.deform,
            peak / b.deform,
            eps,
            b.spring
        );
    }
}
