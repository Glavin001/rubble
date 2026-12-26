//! A member bent until it folds: the hinge must hold what real sections hold at their peak, and
//! give way after it as a finely meshed tube does, however the member is cut into lengths.

use engine_crash_lab::bend::{Bend, Bent};
use engine_crash_lab::press::Metal;
use std::thread;

fn tube(side: f64, thick: f64, metal: Metal) -> Bend {
    Bend {
        side,
        thick,
        length: 4.0 * side,
        time: 0.4 * side,
        ..Bend::small(metal)
    }
}

/// Kecman's greatest moment for a square tube, as a share of the plastic moment (Masuda and
/// Chen 2017, equations 2 to 9): the pressed wall buckles before it yields, or soon after.
fn kecman(b: &Bend) -> f64 {
    let y = b.steel.flow.at(0.0).0 as f64;
    let plate = std::f64::consts::PI.powi(2) * b.steel.e / (12.0 * (1.0 - b.steel.nu.powi(2)));
    let buckle = (5.23 + 0.16) * plate * (b.thick / b.side).powi(2) / y;
    let elastic = 4.0 / 3.0 / 1.5;
    if buckle < 1.0 {
        (3.0 + 5.0 * (0.7 * buckle + 0.3)) / 6.0 / 1.5
    } else {
        elastic + (1.0 - elastic) * (buckle - 1.0).min(1.0)
    }
}

fn all(bends: Vec<Bend>) -> Vec<(Bend, Bent)> {
    let runs: Vec<_> = bends
        .into_iter()
        .map(|b| thread::spawn(move || (b.bend(|s| 0.9 * s), b)))
        .collect();
    let runs = runs.into_iter().map(|r| r.join().unwrap());
    runs.map(|(r, b)| {
        println!(
            "{:.0} × {:.1} mm, {}: peak {:.2} (Kecman {:.2}), work to 50° {:.2}, gap {:.2} %",
            b.side * 1e3,
            b.thick * 1e3,
            b.metal,
            r.peak / b.plastic(),
            kecman(&b),
            r.mean(0, 50) / b.plastic(),
            100.0 * r.gap
        );
        assert!(r.gap.abs() < 0.005);
        (b, r)
    })
    .collect()
}

const SHAPES: [(f64, f64); 4] = [
    (0.1, 0.0012),
    (0.08, 0.0016),
    (0.05, 0.0015),
    (0.05, 0.0025),
];

#[test]
fn a_member_holds_kecmans_moment_and_folds_alike_in_any_lengths() {
    for (side, thick) in SHAPES {
        let cut = [2, 3, 4, 6].map(|lengths| tube(side, thick, Metal::Beam { lengths }));
        let runs = all(cut.into());
        let work: Vec<f64> = runs.iter().map(|(_, r)| r.work[50]).collect();
        let mean = work.iter().sum::<f64>() / work.len() as f64;
        for ((b, r), work) in runs.iter().zip(&work) {
            // Kecman's metal does not harden; this one is a tenth to a fifth stronger by then.
            let share = r.peak / b.plastic() / kecman(b);
            assert!((0.95..1.25).contains(&share), "{share}");
            assert!((work / mean - 1.0).abs() < 0.1, "{work} {mean}");
        }
    }
}

/// Eight cells a side show the folds. Members come out up to half too strong after the peak,
/// which is what is left to better in the law; none may be worse, or much too weak.
#[test]
fn a_hinge_gives_way_as_in_a_finely_meshed_tube() {
    for (side, thick) in [SHAPES[0], SHAPES[1]] {
        let fine = Metal::Sheet {
            cells: 8,
            resolved: true,
        };
        let runs = all(vec![
            tube(side, thick, fine),
            tube(side, thick, Metal::Beam { lengths: 3 }),
        ]);
        let share = runs[1].1.work[50] / runs[0].1.work[50];
        println!("member {share:.2} of fine");
        assert!((0.85..1.6).contains(&share), "{share}");
    }
}
