//! A cone through a steel plate, against the published test.

use engine_crash::crossing::Before;
use engine_crash_lab::punch::{Punch, MEASURED};

/// It tears where the real plate did and holds as much until then, nothing passes through
/// anything on the way, and the force falls as the crack runs.
#[test]
fn a_plate_tears_where_the_test_did() {
    press(0.06, true);
}

/// So it does with finer triangles.
#[test]
fn a_finer_plate_tears_there_too() {
    press(0.04, false);
}

fn press(cell: f64, watched: bool) {
    let p = Punch {
        cell,
        speed: 2.0,
        far: 0.24,
    };
    let mut was: Option<Before> = None;
    let (mut crossed, mut missed) = (0, 0);
    let r = p.press(|s| {
        // All the way it would take too long: from just before it tears.
        if watched && s.time * p.speed > 0.2 {
            if let Some(was) = was.replace(Before::of(s)) {
                crossed += was.crossed(s).len();
                missed += was.overlooked(s).len();
            }
        }
    });
    println!(
            "{:.0} mm cells: tears at {:.0} mm, most {:.0} kN at {:.0} mm, {:.0} kN at the end, {} tears, books out by {:.3} %",
            cell * 1e3,
            r.tore * 1e3,
            r.peak.1 / 1e3,
            r.peak.0 * 1e3,
            r.at(p.far) / 1e3,
            r.tears,
            r.gap * 100.0
        );
    assert_eq!((crossed, missed), (0, 0));
    assert!(r.gap.abs() < 1e-3, "{}", r.gap);
    let [.., peak, after] = MEASURED;
    for (far, force) in MEASURED.into_iter().filter(|m| m.0 >= 0.1 && m.0 < 0.2) {
        let got = r.at(far);
        assert!(
            (got / force - 1.0).abs() < 0.1,
            "{far} m: {got} for {force}"
        );
    }
    assert!((r.tore / peak.0 - 1.0).abs() < 0.1, "{}", r.tore);
    assert!((r.peak.1 / peak.1 - 1.0).abs() < 0.1, "{}", r.peak.1);
    assert!(r.at(p.far) < 0.5 * peak.1 && r.at(p.far) > 0.5 * after.1);
}
