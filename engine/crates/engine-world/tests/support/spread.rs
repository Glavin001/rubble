//! A chaotic scene's outcome held to a bar by more than one run.
//!
//! Hundreds of shots into a ship, or a cascade after a wall's first split: a shot a millionth
//! faster breaks other joints, and so does another platform's rounding. One run says little about
//! such an outcome when its bar lies inside that spread. The bar stays where it is: a run that
//! meets it passes, and where it does not, four more with the shots a hair faster are run and the
//! middle one of the five has to.

/// What the shots' speed is multiplied by in the four more runs.
const SHOTS: [f32; 4] = [1.0 + 1e-6, 1.0 + 2e-6, 1.0 + 3e-6, 1.0 + 4e-6];

/// `first`, a run's outcomes, each at least `bar`; or the medians of five runs are.
pub fn at_least(what: &str, names: &[&str], bar: f64, first: Vec<f64>, mut again: impl FnMut(f32) -> Vec<f64>) {
    if first.iter().all(|&x| x >= bar) {
        return;
    }
    let mut runs = vec![first];
    runs.extend(SHOTS.map(&mut again));
    for (k, name) in names.iter().enumerate() {
        let mut of: Vec<f64> = runs.iter().map(|r| r[k]).collect();
        eprintln!("{what}, {name}: {of:.3?} in five runs, to be {bar} in the middle one");
        of.sort_by(f64::total_cmp);
        assert!(of[2] >= bar, "{what}, {name}: {:.3} in the middle one of five runs, under {bar}", of[2]);
    }
}
