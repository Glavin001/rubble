//! The same box, the same kind of blow, nothing changed but what it is made of.

use engine_crash::{Material, Sim};
use engine_crash_lab::scenes::scene;

struct Outcome {
    /// The most the two boxes were crushed together (m).
    crush: f64,
    /// Speed they part at, as a share of the speed they met at.
    bounce: f64,
    /// Share of the blow that bent the material for good.
    bent: f64,
    /// Energy still sprung in it at the end, as a share of the most there was.
    sprung: f64,
}

fn hit(material: Material, kmh: f64, time: f64) -> Outcome {
    let v = kmh / 3.6;
    let mut set = scene("tubes", v, 1, material);
    // A light load behind each box, so that every metal can stop it.
    set.model.lumps.iter_mut().for_each(|l| l.1 *= 0.1);
    let m = &set.model;
    let mut s = Sim::new(m);
    let half = m.lumps.len() / 2;
    let ends = |s: &Sim| {
        let mean = |l: &[(u32, f64)]| {
            l.iter().map(|&(i, _)| s.x[i as usize].x).sum::<f64>() / l.len() as f64
        };
        mean(&m.lumps[half..]) - mean(&m.lumps[..half])
    };
    // They start 0.1 m apart.
    let start = ends(&s) - 0.1;
    let dt = 0.95 * s.stable_step();
    let (mut least, mut speed, mut top) = (f64::MAX, 0.0, 0.0f64);
    while s.time < time {
        let before = ends(&s);
        s.step(dt);
        least = least.min(ends(&s));
        speed = (ends(&s) - before) / dt;
        top = top.max(s.ledger.elastic);
    }
    let l = s.ledger;
    assert!(l.gap().abs() < 0.01 * l.start && l.contact.abs() < 0.01 * l.start);
    Outcome {
        crush: start - least,
        bounce: speed / (2.0 * v),
        bent: l.plastic / l.start,
        sprung: l.elastic / top,
    }
}

#[test]
fn every_material_behaves_like_itself() {
    // Crushed flat, mild steel takes a tenth of a second to push the boxes apart.
    let mild = hit(Material::mild(), 40.0, 0.12);
    let strong = hit(Material::steel("DP800", 462e6, 839e6), 40.0, 0.05);
    let light = hit(Material::aluminium(), 40.0, 0.08);
    // Rubber this thin can only take a tap.
    let rubber = hit(Material::rubber(), 1.0, 3.0);
    for (name, o) in [
        ("mild steel", &mild),
        ("DP800", &strong),
        ("aluminium", &light),
        ("rubber", &rubber),
    ] {
        println!(
            "{name:10} crushed {:3.0} mm, parted at {:3.0} % of the speed; {:3.0} % of the blow bent it for good, {:3.0} % of the most still sprung",
            o.crush * 1e3,
            100.0 * o.bounce,
            100.0 * o.bent,
            100.0 * o.sprung
        );
    }
    // The strong steel gives least, aluminium of the same gauge most.
    assert!(strong.crush < 0.8 * mild.crush && mild.crush < 0.8 * light.crush);
    // Metal stays bent and barely bounces, the strongest most.
    for o in [&mild, &strong, &light] {
        assert!(
            o.bent > 0.6 && (0.0..0.35).contains(&o.bounce),
            "bent {:.2}, bounced {:.2}",
            o.bent,
            o.bounce
        );
    }
    assert!(strong.bounce > mild.bounce);
    // Rubber buckles, glances off and straightens itself out.
    assert!(
        rubber.bent == 0.0 && rubber.sprung < 0.5,
        "rubber bent {:.2}, sprung {:.2}",
        rubber.bent,
        rubber.sprung
    );
}
