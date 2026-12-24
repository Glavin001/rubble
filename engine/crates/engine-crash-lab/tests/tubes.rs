//! Folds too small for the mesh: a tube takes the force the published formula gives, and the same
//! force on any mesh, though a coarse mesh shows none of the folds.

use engine_crash_lab::press::Press;
use std::thread;

fn all(presses: Vec<Press>) -> Vec<f64> {
    let runs: Vec<_> = presses
        .into_iter()
        .map(|p| {
            thread::spawn(move || {
                let r = p.crush(0.9);
                let share = r.mean / p.theory();
                println!(
                    "{:3.0} mm, {} cells{}{}: {share:.2} of theory, gap {:.2} %",
                    p.side * 1e3,
                    p.cells,
                    if p.pair { ", off-centre pair" } else { "" },
                    if p.resolved {
                        ", folds left to the mesh"
                    } else {
                        ""
                    },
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
#[test]
fn off_centre_a_coarse_pair_does_as_a_fine_one() {
    let pair = |n, resolved| Press {
        pair: true,
        length: 0.1,
        speed: 16.0,
        resolved,
        ..Press::small(n)
    };
    let got = all(vec![
        pair(8, true),
        pair(2, false),
        pair(3, false),
        pair(4, false),
    ]);
    let mean = got[1..].iter().sum::<f64>() / 3.0;
    println!("coarse {:.2} of fine", mean / got[0]);
    assert!((mean / got[0] - 1.0).abs() < 0.2);
}
