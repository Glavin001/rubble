use super::*;
use std::f64::consts::FRAC_PI_2;

pub(super) fn belt(d: f64) -> f64 {
    profile(
        d,
        &[
            (-380., 852.),
            (-100., 909.),
            (110., 946.),
            (290., 1002.),
            (520., 946.),
            (1700., 990.),
            (2710., 1034.),
            (3170., 1081.),
        ],
    )
}
pub(super) fn edge(d: f64) -> f64 {
    profile(
        d,
        &[
            (-380., 772.),
            (80., 777.),
            (290., 770.),
            (520., 821.),
            (1300., 823.),
            (2000., 814.),
            (2710., 780.),
            (3170., 690.),
        ],
    )
}
// The shoulder is a shared feature line. Put rows on it so the
// highlight does not jump between rows as the wheel arch changes height.
fn ridge(d: f64) -> f64 {
    // A gentle rise over the doors with a longer sweep into the nose.
    809. + 0.041 * d - 68. * (-((d + 428.) / 424.).powi(2)).exp() - 21. * ease((d - 2360.) / 1070.)
}

fn section(d: f64, foot: f64, v: f64) -> f64 {
    let r = ridge(d);
    let y = v * 64.;
    if y < 33. {
        mix(foot, r - 48., y / 33.)
    } else if y <= 53. {
        r + (y - 43.) * 4.8
    } else {
        mix(r + 48., belt(d), (y - 53.) / 11.)
    }
}

pub(super) fn width(d: f64, h: f64) -> f64 {
    let top = belt(d);
    let wide = profile(
        d,
        &[
            (-380., 889.),
            (-80., 907.),
            (450., 904.),
            (1400., 915.),
            (2300., 906.),
            (2790., 902.),
            (3170., 887.),
        ],
    );
    let roll = profile(
        h,
        &[
            (215., -64.),
            (244., -37.),
            (275., -29.),
            (317., -30.),
            (365., -36.),
            (560., -11.),
            (690., 0.),
            (805., -9.),
            (960., -33.),
        ],
    );
    let shoulder = ridge(d);
    // Smooth highlight on each side of the pressed shoulder. An
    // abrupt change of curvature here splits a long reflected strip.
    let delta = h - shoulder;
    let inset = 5.5 * (-(delta / 17.).powi(2)).exp()
        - 3.9 * (-((delta + 24.) / 39.).powi(2)).exp()
        - 8. * ease(delta / 57.);
    let door_hem =
        25. * (1. - ease((h - 270.) / 39.)) * ease((d - 380.) / 180.) * ease((2410. - d) / 210.);
    // Measured front door section at d=1260 mm. The belt crease
    // approaches the glass sooner here than at the wheel shoulders.
    let centre = ease((d - 270.) / 530.) * ease((2710. - d) / 560.);
    let correction = profile(
        h,
        &[
            (300., 0.),
            (550., 1.),
            (690., 3.),
            (805., 5.),
            (860., 10.),
            (890., 11.),
            (940., 3.),
            (970., 0.),
        ],
    );
    let x = wide + roll + inset - door_hem - centre * correction;
    let upper = mix(
        x,
        edge(d),
        ease(
            ((h - shoulder - 6.) / (top - shoulder - 6.))
                .max(0.)
                .powf(1.25),
        ),
    );
    let r = (h - 336.).max(0.).hypot(d.abs().min((d - 2790.).abs()));
    let lip = profile(
        r,
        &[(375., -2.), (386., 3.), (401., 3.), (417., 0.), (475., 0.)],
    );
    mix(upper, wide + 5. + lip, 1. - ease((r - 400.) / 93.))
}
// The exposed rocker is the sill stamping, not a continuation of
// the door skin. The fit puts the sill at x=815..820 mm under
// the main door span. Blend into the much wider arch ends.
pub(super) fn sill(d: f64, h: f64) -> f64 {
    let span = ease((d - 380.) / 180.) * ease((2410. - d) / 210.);
    mix(
        width(d, h),
        profile(h, &[(205., 786.), (240., 815.), (267., 820.)]),
        span,
    )
}

fn rear_joint(h: f64) -> f64 {
    profile(
        h,
        &[
            (270., 2220.),
            (405., 2300.),
            (605., 2425.),
            (708., 2545.),
            (773., 2673.),
            (866., 2724.),
            (1036., 2752.),
        ],
    )
}
fn joint(h: f64) -> f64 {
    1598. + 0.060 * (h - 270.)
}
fn front(h: f64) -> f64 {
    472. - 0.036 * (h - 270.)
}
fn height(d: f64) -> f64 {
    let q = d.abs().min((d - 2790.).abs());
    336. + (380. * 380. - q * q).max(0.).sqrt()
}

pub(super) fn draw(parts: &mut Parts, side: &str, s: f64, front_returns: Option<&mut Mesh>) {
    let p = |d, h| point(s * width(d, h), h, d);
    let normal = V::X * s;
    let paint = |n, m, f: &dyn Fn(f64, f64) -> V| panel(n, m, Mat::Paint, 1.2, normal, f);
    // One continuous stamping, from the leading arch, around the
    // vertical leg, to the door. Fan the columns out above the opening.
    // Keep the arch return and hood-side flange in this pressing so both
    // leave with the wing. Preserve the original 64 shoulder rows. These
    // drawing dimensions are estimates, independent of the load-bearing rig.
    let mut wing = paint(144, 72, &|u, row| {
        let j = (row * 72.).round() as usize;
        let v = (j.clamp(4, 68) - 4) as f64 / 64.;
        let mut end = front(270.) - 2.;
        for _ in 0..5 {
            end = front(section(end, 270., v)) - 2.;
        }
        let t = u * 144.;
        let (z, foot) = if t <= 124. {
            let a = std::f64::consts::PI * t / 124.;
            (-380. * a.cos(), 336. + 380. * a.sin())
        } else if t <= 132. {
            (380., mix(336., 270., (t - 124.) / 8.))
        } else {
            (mix(380., end, (t - 132.) / 12.), 270.)
        };
        let d = mix(z, mix(-380., end, u), ease(v * 64. / 33.));
        let (inset, rise) = match j {
            // The hem rolls back above the separate wheel-well liner.
            0 => (15., 4.5),
            1 => (8., 3.5),
            2 => (3., 2.5),
            3 => (0.9, 1.4),
            // Stepped upper flange drops beneath the adjacent hood.
            69 => (3., -1.),
            70 => (6., -9.),
            71 => (10., -12.),
            72 => (26., -12.),
            _ => (0., 0.),
        };
        p(d, section(d, foot, v)) + point(-s * inset, rise, 0.)
    });
    // The inner face has a dull protective finish. Keep the thickness
    // walls painted. Both faces still use the same physical panel.
    let outer_vertices = 145 * 73;
    for (face, material) in wing.q.iter().zip(&mut wing.qm) {
        if face.iter().all(|i| *i >= outer_vertices) {
            *material = Mat::TrimBlack;
        }
    }
    put(parts, &format!("fender_{side}"), wing);
    for rear in [false, true] {
        let row = if rear { "rear" } else { "front" };
        let mut door = paint(88, 64, &|u, v| {
            let (mut a, mut b) = if rear { (1610., 2220.) } else { (472., 1598.) };
            for _ in 0..5 {
                let ha = section(a, 270., v);
                let hb = section(b, 270., v);
                a = if rear { joint(ha) } else { front(ha) } + 2.;
                b = if rear { rear_joint(hb) } else { joint(hb) } - 2.;
            }
            let d = mix(a, b, u);
            let h = section(d, 270., v);
            let dz = if rear { d - 2545. } else { d - 1465. };
            let dy = if rear { h - 876. } else { h - 853. };
            let recess = 17. * (1. - ease(((dz / 84.).hypot(dy / 43.) - 0.32) / 0.68));
            p(d, h) - normal * (recess * 0.001)
        });
        // Finish the visible lower edge by returning it to the inner pressings.
        door.add(&panel(88, 2, Mat::Paint, 1.1, V::NEG_Y, |u, v| {
            let (a, b) = if rear {
                (joint(270.), rear_joint(270.))
            } else {
                (front(270.), joint(270.))
            };
            let d = mix(a + 2., b - 2., u);
            point(s * mix(width(d, 270.), 790., v), 270. + v * 6., d)
        }));
        put(parts, &format!("door_{row}_outer_{side}"), door);
    }
    let mut body = paint(140, 9, &|u, v| {
        let d = mix(380., 2410., u);
        let h = mix(205., 267., v);
        point(s * sill(d, h), h, d)
    });
    // A narrow scuff strip follows the exposed sill without crossing
    // the door seam or bridging the wheel openings.
    body.add(&panel(140, 4, Mat::TrimBlack, 2., normal, |u, v| {
        let d = mix(468., 2330., u);
        let h = 219. + 13. * v + 10. * (2. * u - 1.).powi(8);
        point(s * (sill(d, h) + 3.), h, d)
    }));
    // Under the rockers the return goes all the way to the floor.
    body.add(&panel(84, 3, Mat::Paint, 1.3, V::NEG_Y, |u, v| {
        let d = mix(380., 2410., u);
        point(s * mix(sill(d, 205.), 675., v), 205., d)
    }));
    // One edge follows the rear shut line, the other is the leading half
    // of the wheel opening. Extend the arc vertically to meet the sill.
    body.add(&paint(18, 76, &|u, v| {
        let (d, y) = if v < 0.08 {
            (2410., mix(270., 336., v / 0.08))
        } else if v < 0.70 {
            let a = FRAC_PI_2 * (v - 0.08) / 0.62;
            (2790. - 380. * a.cos(), 336. + 380. * a.sin())
        } else {
            (2790., mix(716., belt(2790.), (v - 0.70) / 0.30))
        };
        let mut a = rear_joint(y) + 2.;
        for _ in 0..4 {
            let h = mix(270., belt(a), (y - 270.) / (belt(d) - 270.));
            a = rear_joint(h) + 2.;
        }
        let z = mix(a, d, u);
        p(z, mix(270., belt(z), (y - 270.) / (belt(d) - 270.)))
    }));
    body.add(&paint(46, 30, &|u, v| {
        let d = 2790. + 380. * (FRAC_PI_2 * u).sin();
        p(d, mix(height(d), belt(d), v))
    }));
    // Hem the edges with a rolled arch and a dark inner return.
    let mut wells = Mesh::new();
    let separate = std::env::var("FE_LINERS").as_deref() == Ok("1");
    let mut liner = Mesh::new();
    for centre in [0., 2790.] {
        let dst = if separate && centre == 0. {
            &mut liner
        } else {
            &mut wells
        };
        dst.add(&panel(100, 5, Mat::Rubber, 1.5, V::NEG_Y, |u, v| {
            let a = u * std::f64::consts::PI;
            let d = centre - 380. * a.cos();
            let h = 336. + 380. * a.sin();
            point(s * mix(width(d, h), 699., v), h, d)
        }));
    }
    let leg = |d: f64, y: f64| {
        panel(
            5,
            6,
            Mat::Rubber,
            2.,
            if d == -380. || d == 2410. {
                V::NEG_Z
            } else {
                V::Z
            },
            |u, v| {
                let h = mix(y, 336., v);
                point(s * mix(width(d, h), 694., u), h, d)
            },
        )
    };
    // The front closing panel follows the cover edge down to its tray.
    // All six bottom stations coincide with the tray's last column. Carry
    // the entire panel on one side of the joint so a departing cover takes
    // its return without pulling the curved liner off the body.
    front_returns.unwrap_or(&mut wells).add(&leg(-380., 190.));
    for (d, y) in [(380., 205.), (2410., 205.), (3170., 211.)] {
        if separate && d == 380. {
            liner.add(&leg(d, y));
        } else {
            wells.add(&leg(d, y));
        }
    }
    if separate {
        put(
            parts,
            &format!("wheel_liner_F{}", side.to_ascii_uppercase()),
            liner,
        );
    }
    put(parts, &format!("wheel_well_{side}"), wells);
    if s > 0. {
        // A rounded access panel formed directly on the quarter.
        let mut flap = Mesh::new();
        for (pad, mat, depth) in [(3., Mat::TrimBlack, 2.5), (0., Mat::Paint, 4.5)] {
            flap.add(&panel(18, 18, mat, 2., normal, |u, v| {
                let y = v * 2. - 1.;
                let d = 3030. + (u * 2. - 1.) * (97. + pad - 13. * ease((y.abs() - 0.74) / 0.26));
                p(d, 875. + (76. + pad) * y) + normal * (depth * 0.001)
            }));
        }
        put(parts, "fuel_flap", flap);
    }
    put(parts, &format!("body_side_outer_{side}"), body);
}
