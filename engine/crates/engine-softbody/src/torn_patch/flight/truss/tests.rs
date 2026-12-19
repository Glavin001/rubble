use super::*;

// Equal 1 kg endpoint masses, perpendicular unit segments. A moving
// transverse edge crosses the stationary edge at both midpoints. Neither
// endpoint traverses the opposing segment. D = 4*(1/2)^2 = 1/kg.
fn crossed(pre: f64) -> Drift {
    let from = vec![-V::X, V::X, -V::Y + V::Z, V::Y + V::Z];
    let to = vec![-V::X, V::X, -V::Y - V::Z, V::Y - V::Z];
    Drift {
        from,
        to,
        velocity: vec![V::ZERO, V::ZERO, -2. * V::Z, -2. * V::Z],
        pre: vec![V::ZERO, V::ZERO, -pre * V::Z, -pre * V::Z],
        inverse: vec![1.; 4],
    }
}
fn strike(d: &mut Drift) -> Result<(f64, f64, f64)> {
    let paths = [0, 1, 2, 3].map(|k| d.path(node(k)));
    let hit = sweep::first(&paths, true, None)?.unwrap();
    assert!(hit.position.length() < 1e-12 && (hit.time - 0.5).abs() < 1e-12);
    d.impact(paths, &hit, 1. - hit.time)
}
#[test]
fn equal_edges_exchange_velocity_and_conserve_work() {
    let mut d = crossed(2.);
    let (j, w, mid) = strike(&mut d).unwrap();
    assert_eq!((j, w, mid), (4., 0., 0.));
    assert_eq!(d.velocity, [-2. * V::Z, -2. * V::Z, V::ZERO, V::ZERO]);
    assert_eq!(d.to, [-V::X - V::Z, V::X - V::Z, -V::Y, V::Y]);
}
#[test]
fn limit_rebound_by_both_work_measures() {
    let mut d = crossed(1.);
    // Incoming velocity −1 m/s becomes −2 after the kick. A 4 N s
    // elastic rebound adds 2 J of midpoint work. J=3 gives zero.
    let (j, w, mid) = strike(&mut d).unwrap();
    assert_eq!((j, w, mid), (3., -1.5, 0.));
    let mut d = crossed(-1.);
    let before = d.to.clone();
    assert_eq!(
        strike(&mut d).unwrap_err(),
        "elastic truss has no passive separating impulse"
    );
    assert_eq!(before, d.to);
}
