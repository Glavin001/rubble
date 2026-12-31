//! Members in two halves give way across as the same tube does whose sheets show every fold.

use engine_crash_lab::press::{Metal, Press};
use engine_crash_lab::squash::Squash;
use std::thread;

/// The work of a post that goes in by 0.8 of its width (J): short of where it lies flat.
fn work(side: f64, thick: f64, metal: &str, block: bool) -> f64 {
    let rig = Squash::new(side, thick, metal.parse().unwrap(), block);
    let stroke = 0.8 * side;
    let r = Squash { stroke, ..rig }.press();
    println!(
        "{:3.0} mm, {} {metal:>3}: {:6.0} J, metal {:.2} of it, gap {:.2} %",
        side * 1e3,
        if block { "on a block" } else { "by its ends" },
        r.work,
        r.bent,
        r.gap * 100.0
    );
    r.work
}

#[test]
fn halves_give_across_as_fine_sheets_do() {
    let rigs = [
        (0.1, 0.0015, true),
        (0.1, 0.0015, false),
        (0.08, 0.0012, true),
    ];
    let runs = rigs.map(|(side, thick, block)| {
        thread::spawn(move || {
            let [fine, halves] = ["8f", "h6"].map(|m| work(side, thick, m, block));
            // One piece cannot be squashed: held by its ends it takes too much.
            let whole = (!block).then(|| work(side, thick, "b6", block) / fine);
            (halves / fine, whole)
        })
    });
    for (halves, whole) in runs.map(|r| r.join().unwrap()) {
        assert!((0.75..1.25).contains(&halves), "{halves} of fine sheets");
        assert!(whole.is_none_or(|w| w > 1.4), "{whole:?}");
    }
}

/// Pushed at its end it makes next to no difference whether a tube is one piece or two.
#[test]
fn halves_fold_along_as_one_piece_does() {
    let mean = |metal: Metal| {
        let p = Press {
            side: 0.1,
            thick: 0.0015,
            metal,
            ..Press::small(1)
        };
        p.crush(|s| 0.9 * s).mean
    };
    let [one, two, beside] = ["b5", "h5", "s5"].map(|m| mean(m.parse().unwrap()));
    println!("{one:.0} {two:.0} {beside:.0} N");
    assert!((two / one - 1.0).abs() < 0.1 && (beside / one - 1.0).abs() < 0.1);
}
