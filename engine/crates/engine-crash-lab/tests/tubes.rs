//! Folds too small for the mesh: a tube takes the force the published formula gives, and the same
//! force on any mesh, though a coarse mesh shows none of the folds.

use engine_crash_lab::press::{Metal, Press};
use std::thread;

fn all(presses: Vec<Press>) -> Vec<f64> {
    let runs: Vec<_> = presses
        .into_iter()
        .map(|p| {
            thread::spawn(move || {
                let r = p.crush(|s| 0.9 * s);
                let share = r.mean / p.theory();
                println!(
                    "{:3.0} mm, mesh {}{}: {share:.2} of theory, gap {:.2} %",
                    p.side * 1e3,
                    p.metal,
                    if p.pair { ", off-centre pair" } else { "" },
                    100.0 * r.gap
                );
                assert!(r.gap.abs() < 0.01);
                share
            })
        })
        .collect();
    runs.into_iter().map(|r| r.join().unwrap()).collect()
}

/// Real tubes lie within about 15 % of Abramowicz and Jones; so must these, from one cell a side
/// to six, thick wall and thin (c/t 33 and 250).
#[test]
fn a_tube_folds_at_the_published_force_on_any_mesh() {
    let mut set: Vec<Press> = [1, 2, 3, 4, 6].map(Press::small).into();
    set.extend([1, 2, 3, 4, 6].map(|n| Press {
        side: 0.3,
        thick: 1.2e-3,
        length: 0.6,
        // Faster, and getting the metal moving takes a share of the force: ρAv², 9 % at 16 m/s.
        speed: 8.0,
        ..Press::small(n)
    }));
    for share in all(set) {
        assert!((share - 1.0).abs() < 0.16, "{share}");
    }
}

/// Hit off-centre, where no formula holds, the judge is a mesh fine enough to show every fold.
/// How the walls start out of flat moves a run's force by 3 %, so several are averaged.
#[test]
fn off_centre_a_coarse_pair_does_as_a_fine_one() {
    let set = |cells, resolved| {
        [0.27, 0.3, 0.33, 0.36].map(|waves| Press {
            pair: true,
            length: 0.1,
            speed: 16.0,
            waves,
            metal: Metal::Sheet { cells, resolved },
            ..Press::small(1)
        })
    };
    let presses = [set(8, true), set(2, false), set(3, false), set(4, false)];
    let got = all(presses.into_iter().flatten().collect());
    let mean = |a: &[f64]| a.iter().sum::<f64>() / a.len() as f64;
    let share = mean(&got[4..]) / mean(&got[..4]);
    println!("coarse {share:.2} of fine");
    assert!((share - 1.0).abs() < 0.2);
}

/// A member shows no folds at all, whatever its lengths, so it must take the same force too.
#[test]
fn a_member_folds_at_the_published_force_in_any_lengths() {
    let set = [2, 3, 6, 10].into_iter().flat_map(|lengths| {
        let metal = Metal::Beam { lengths };
        let small = Press {
            metal,
            ..Press::small(1)
        };
        let large = Press {
            side: 0.1,
            thick: 1.8e-3,
            length: 0.4,
            ..small.clone()
        };
        [small, large]
    });
    for share in all(set.collect()) {
        assert!((share - 1.0).abs() < 0.1, "{share}");
    }
}
