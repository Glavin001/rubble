//! Cast split-spoke face. The drum, rotor, machined lip and lug recesses
//! all spin about the wheel axle with the existing rim binding.
use super::*;
use crate::mesh::closed_lathe;
use std::f64::consts::TAU;

pub(super) fn alloy() -> Mesh {
    use Mat::*;
    let lathe = |section: &[(f64, f64)], n, mat| {
        let mut m = closed_lathe(section, n, mat);
        for p in &mut m.v {
            *p *= 0.001
        }
        m
    };
    let mut rim = lathe(
        &[(188., -90.), (216., -90.), (216., 89.), (189., 89.)],
        112,
        TrimBlack,
    );
    let mut disc = lathe(
        &[(37., 21.), (152., 21.), (152., 38.), (37., 38.)],
        80,
        MetalBare,
    );
    disc.tint([0.52, 0.51, 0.51, 1.]);
    rim.add(&disc);
    for r in [82., 91., 108., 127., 143., 149.] {
        let mut track = lathe(
            &[(r, 37.7), (r + 0.8, 37.7), (r + 0.8, 38.3), (r, 38.3)],
            96,
            MetalBare,
        );
        track.tint([0.27, 0.26, 0.25, 1.]);
        rim.add(&track);
    }
    rim.add(&lathe(
        &[
            (194., 84.),
            (216., 84.),
            (219., 90.),
            (215., 94.),
            (201., 94.),
            (194., 91.),
        ],
        128,
        Chrome,
    ));
    rim.add(&lathe(
        &[(0., 34.), (73., 34.), (75., 62.), (62., 74.), (0., 74.)],
        72,
        MetalBare,
    ));
    rim.add(&lathe(
        &[(0., 74.), (31., 74.), (31., 81.), (0., 81.)],
        44,
        TrimBlack,
    ));
    rim.add(&lathe(
        &[(26., 79.), (31., 79.), (31., 83.), (26., 83.)],
        44,
        Chrome,
    ));
    for k in 0..5 {
        let theta = TAU * k as f64 / 5.;
        let axis = V::new(0., (theta + 0.1 * TAU).cos(), (theta + 0.1 * TAU).sin());
        let mut socket = lathe(&[(0., 0.), (13., 0.), (13., 4.), (0., 4.)], 20, TrimBlack);
        socket.add(&lathe(
            &[(0., 4.), (8., 4.), (8., 10.), (0., 10.)],
            6,
            Chrome,
        ));
        socket.transform(None, V::X * 0.073 + axis * 0.051);
        rim.add(&socket);
        for s in [-1., 1.] {
            let spoke = |u: f64, v: f64, depth: f64| {
                let r = mix(55., 203., u);
                let a = theta + s * mix(0.177, 0.213, ease(u)) + (v - 0.5) * mix(23., 16., u) / r;
                let h = 73. + 21. * ease(u) + 6. * (u * std::f64::consts::PI).sin();
                point(h + depth, r * a.cos(), -r * a.sin())
            };
            let mut cast = panel(16, 5, MetalBare, 15., V::X, |u, v| {
                spoke(u, v, -2.5 * (2. * v - 1.).powi(4))
            });
            cast.tint([0.26, 0.27, 0.30, 1.]);
            rim.add(&cast);
            rim.add(&panel(16, 3, Chrome, 1.1, V::X, |u, v| {
                spoke(
                    mix(0.04, 0.98, u),
                    mix(0.13, 0.87, v),
                    1.3 - (2. * v - 1.).powi(2),
                )
            }));
        }
    }
    rim
}

/// Continuous carcass, moulded bead guards, rain channels and swept
/// shoulder blocks, within the original 336 mm rolling radius.
pub(super) fn tyre() -> Mesh {
    let mut section = vec![
        (214., -90.),
        (214., 90.),
        (220., 94.),
        (222., 97.),
        (226., 97.),
        (228., 95.),
        (235., 96.5),
        (238., 98.),
        (240., 98.),
        (242., 97.5),
        (254., 100.),
        (268., 101.),
        (285., 100.),
        (294., 98.5),
        (296., 99.5),
        (298., 99.),
        (299., 97.5),
        (305., 96.),
        (312., 94.),
        (317., 91.),
        (322., 85.),
        (325., 80.),
        (327., 65.),
        (328., 58.),
    ];
    for x in [54., 18., -18., -54.] {
        let r = 336. - 0.00074 * x * x;
        section.extend([
            (r - 1., x + 5.),
            (r - 7., x + 3.),
            (r - 7., x - 3.),
            (r - 1., x - 5.),
        ]);
        if x > -54. {
            section.push((336. - 0.00074 * (x - 18.) * (x - 18.), x - 18.));
        }
    }
    section.extend([
        (328., -58.),
        (327., -65.),
        (325., -80.),
        (322., -85.),
        (317., -91.),
        (312., -94.),
        (300., -97.),
        (280., -100.),
        (261., -101.),
        (235., -96.),
        (220., -94.),
    ]);
    let mut tyre = closed_lathe(&section, 144, Mat::Rubber);
    for p in &mut tyre.v {
        *p *= 0.001;
    }
    // Leave the moulded grooves between the shoulders, not flat decals.
    for s in [-1., 1.] {
        for k in 0..71 {
            let theta = (k as f64 + s * 0.16) * TAU / 71.;
            let axis = V::new(0., theta.cos(), theta.sin());
            tyre.add(&panel(8, 3, Mat::Rubber, 5.8, axis, |u, v| {
                let x = 59. + u * 36.;
                let radius = profile(
                    u,
                    &[
                        (0., 333.),
                        (0.40, 332.),
                        (0.70, 328.),
                        (0.92, 317.),
                        (1., 308.),
                    ],
                ) - 1.5 * (2. * v - 1.).powi(4);
                let a = theta + u * 0.039 + (v - 0.5) * 0.075;
                V::new(x * s, radius * a.cos(), radius * a.sin()) * 0.001
            }));
        }
    }
    tyre
}

/// The caliper rides the upright and does not spin with the rotor.
pub(super) fn caliper() -> Mesh {
    let mut carrier = Mesh::new();
    for (a, b, h, w, mat) in [
        (-0.52, 0.52, 48., 19., Mat::MetalBare),
        (-0.38, 0.38, 53., 12., Mat::TrimBlack),
    ] {
        carrier.add(&panel(28, 5, mat, w, V::X, |u, v| {
            let r = mix(114., 164., v) - (u * 2. - 1.).powi(6) * 5.;
            let t = mix(a, b, u);
            point(h - 8. * (2. * u - 1.).powi(4), r * t.sin(), r * t.cos())
        }));
    }
    carrier
}
