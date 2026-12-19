//! Wrap each valance and its inset parts round the same section. The parameter
//! t runs from the centreline to the vertical tangent at the wheel opening.
use super::sides::{belt, edge, width};
use super::*;
use crate::mesh::closed_lathe;

mod aperture;

// Station, height (mm) and reflector radius (mm) on the front cover.
const PROJECTORS: [(f64, f64, f64); 2] = [(0.496, 686., 44.), (0.630, 707., 46.)];

#[derive(Clone, Copy)]
struct End {
    rear: bool,
}

/// Outer surface shared by the optical drawing and the optional housing reduction.
pub fn headlamp_lens(side: f64, u: f64, v: f64) -> V {
    let end = End { rear: false };
    let (t, h) = end.lamp_profile(u, v);
    let rim = (4. * u * (1. - u) * 4. * v * (1. - v)).sqrt();
    end.skin(side * t, h, 14. + 17. * rim)
}

impl End {
    fn dir(self) -> V {
        if self.rear {
            -V::Z
        } else {
            V::Z
        }
    }
    fn join(self) -> f64 {
        if self.rear {
            3170.
        } else {
            -380.
        }
    }
    fn crown(self, t: f64) -> (f64, f64, f64) {
        let a = t.abs();
        if self.rear {
            let x = profile(
                a,
                &[
                    (0., 0.),
                    (0.5, 486.),
                    (0.69, 631.),
                    (0.84, 692.),
                    (1., 690.),
                ],
            );
            let h = profile(a, &[(0., 1014.), (0.69, 1020.), (0.85, 1048.), (1., 1081.)]);
            let d = profile(
                a,
                &[
                    (0., 3772.),
                    (0.20, 3766.),
                    (0.50, 3735.),
                    (0.69, 3680.),
                    (0.84, 3498.),
                    (1., 3170.),
                ],
            );
            (t.signum() * x, h, d)
        } else {
            (
                772. * t,
                742. + 110. * a.powf(1.72),
                -842. + 462. * a.powf(2.1),
            )
        }
    }
    fn skin(self, t: f64, h: f64, relief: f64) -> V {
        let a = t.abs();
        let (x_top, top, d_top) = self.crown(t);
        let (x, z, depth, shoulder) = if self.rear {
            (
                profile(
                    a,
                    &[
                        (0., 0.),
                        (0.4, 430.),
                        (0.62, 659.),
                        (0.78, 802.),
                        (0.90, 865.),
                        (1., 887.),
                    ],
                ),
                profile(
                    a,
                    &[
                        (0., 3861.),
                        (0.18, 3856.),
                        (0.40, 3830.),
                        (0.62, 3765.),
                        (0.78, 3646.),
                        (0.90, 3440.),
                        (1., 3170.),
                    ],
                ),
                profile(
                    h,
                    &[
                        (200., -118.),
                        (267., -65.),
                        (337., -9.),
                        (425., 0.),
                        (564., -6.),
                        (608., -16.),
                        (648., -61.),
                        (800., -65.),
                        (948., -73.),
                        (1020., -80.),
                    ],
                ),
                948.,
            )
        } else {
            (
                profile(
                    a,
                    &[
                        (0., 0.),
                        (0.4, 426.),
                        (0.61, 645.),
                        (0.78, 807.),
                        (0.90, 877.),
                        (1., 889.),
                    ],
                ),
                profile(
                    a,
                    &[
                        (0., -945.),
                        (0.17, -940.),
                        (0.4, -905.),
                        (0.61, -828.),
                        (0.78, -693.),
                        (0.90, -550.),
                        (1., -380.),
                    ],
                ),
                profile(
                    h,
                    &[
                        (189., 53.),
                        (222., 3.),
                        (250., 0.),
                        (311., 16.),
                        (444., 10.),
                        (501., 8.),
                        (551., 17.),
                        (602., 41.),
                        (730., 78.),
                        (856., 118.),
                    ],
                ),
                569.,
            )
        };
        let side = self.join();
        let u = ease((h - shoulder) / (top - shoulder));
        let k = ease((a - 0.60) / 0.40);
        // Cancel the lateral interpolation at the end station, so both panel
        // edges are on the exact same 3D curve, all the way down to the sill.
        let mid = if self.rear { 887. } else { 889. };
        let mut w = mix(x, x_top.abs(), u) + k * (width(side, h) - mix(mid, edge(side), u));
        let d = mix(z + depth * (1. - k), d_top, u);
        if !self.rear {
            // Carry the wing tangent around the bumper instead of meeting
            // it at a kink. The character line dies out towards the lamp.
            let run = side - d;
            let dx = 0.064
                + ease((h - 600.) / 110.) * ((width(side + 3., h) - width(side, h)) / 3. - 0.064);
            let seam = width(side, h) - dx * run - 0.00044 * run * run;
            w = mix(
                w,
                seam,
                (1. - ease(run / 145.)) * (1. - ease((h - 747.) / 90.)),
            );
        }
        point(t.signum() * (w + k * relief), h, d) + self.dir() * (relief * (1. - 0.7 * k) * 0.001)
    }
    fn cover(self, parts: &mut Parts) {
        let name = if self.rear {
            "bumper_cover_rear_c"
        } else {
            "bumper_cover_front_c"
        };
        let division = |t: f64| 646. + 66. * ease((t.abs() - 0.36) / 0.29);
        const COLUMNS: usize = 208;
        let mut m = panel(COLUMNS, 76, Mat::Paint, 2., self.dir(), |u, v| {
            let t = u * 2. - 1.;
            let y = if self.rear {
                division(t) - 2.
            } else {
                self.crown(t).1 - 1.8
            };
            let bottom = if self.rear {
                mix(267., 211., ease(t.abs()))
            } else {
                mix(204., 190., ease(t.abs()))
            };
            self.skin(t, mix(bottom, y, v), 0.)
        });
        // The independently mounted headlamps sit in through-openings.
        // An uncut cover can fold through the lenses as the mounts yield.
        if !self.rear {
            m = aperture::cut(m, COLUMNS, self);
        }
        // Return under the bottom edge instead of ending in a wafer at the arch.
        m.add(&panel(170, 5, Mat::TrimBlack, 2., V::NEG_Y, |u, v| {
            let t = 2. * u - 1.;
            let h = if self.rear {
                mix(267., 211., ease(t.abs()))
            } else {
                mix(204., 190., ease(t.abs()))
            };
            let outer = self.skin(t, h, 0.);
            outer.lerp(point(t * 694., h, self.join()), v)
        }));
        put(parts, name, m);
        if self.rear {
            let mut lid = panel(108, 25, Mat::Paint, 1.2, self.dir(), |u, v| {
                let t = mix(-0.686, 0.686, u);
                self.skin(t, mix(division(t) + 2., self.crown(t).1, v), 0.)
            });
            // The deck edge rolls round to the quarter at the backlight.
            lid.add(&panel(100, 32, Mat::Paint, 1.2, V::Y, |u, v| {
                let t = 2. * u - 1.;
                let (x, h, d) = self.crown(0.69 * t);
                let edge = point(
                    690. * t,
                    1081. + 7. * (1. - t * t),
                    3170. + 99. * (1. - t * t),
                );
                edge.lerp(point(x, h, d), v) + V::Y * (0.011 * (v * std::f64::consts::PI).sin())
            }));
            put(parts, "trunk_outer_c", lid);
            for (s, key) in [(1., "l"), (-1., "r")] {
                let mut quarter = panel(36, 29, Mat::Paint, 1.3, V::X * s, |u, v| {
                    let t = s * mix(0.69, 1., u);
                    self.skin(t, mix(division(t) + 2., self.crown(t).1, v), 0.)
                });
                quarter.add(&panel(36, 6, Mat::Paint, 1.2, V::Y, |u, v| {
                    let (x, h, d) = self.crown(s * mix(0.69, 1., u));
                    let (a, b, c) = self.crown(s * 0.69);
                    let inside = point(s * 690., 1081., 3170.).lerp(point(a, b, c), 1. - u)
                        + V::Y * 0.011 * (u * std::f64::consts::PI).sin();
                    inside.lerp(point(x, h, d), v) + V::X * s * 0.001 * (1. - v)
                }));
                put(parts, &format!("trunk_outer_{key}_2"), quarter);
            }
        } else {
            let skin = |u: f64, v: f64| {
                let t = 2. * u - 1.;
                let (x, h, d) = self.crown(t);
                let z = mix(d, 135. + 155. * t * t, v);
                // A single cubic Bezier meridian eliminates changes of
                // curvature on the bonnet. Roll gently into each shoulder.
                let f = v * (1. + (1. - v) * (0.96 - 0.42 * v));
                let y = mix(h, 1008. - 6. * t * t, f);
                let side_d = mix(-380., 290., v);
                let side_error = belt(side_d) - mix(852., 1002., f);
                let blend = ease((t.abs() - 0.70) / 0.30);
                let line = 0.57 + 0.16 * v;
                let crease = 12. * (-((t.abs() - line) / 0.103).powi(2)).exp()
                    - 5. * (-((t.abs() - line + 0.17) / 0.131).powi(2)).exp();
                point(
                    x + t * (edge(side_d) - 772.) * blend,
                    y + side_error * blend
                        + crease * (1. - blend) * (v * std::f64::consts::PI).sin(),
                    z,
                )
            };
            let hood = panel(148, 78, Mat::Paint, 1.4, V::Y, skin);
            // Form the inner pressing from the same surface. A second,
            // independently fitted crown cut through the skin at the ribs.
            let inner = panel(96, 48, Mat::Paint, 0.95, V::NEG_Y, |u, v| {
                let x = 2. * (u - 0.5).abs();
                let edge = ease(x.min(1. - x) * 15.) * ease(v.min(1. - v) * 12.);
                let channel = 1. - ease(((x - v * 0.8).abs() - 0.035) / 0.075);
                let web = 1. - ease(((v - 0.54).abs() - 0.03) / 0.06);
                skin(mix(0.006, 0.994, u), mix(0.008, 0.992, v))
                    - V::Y * (0.004 + 0.018 * edge * (1. - channel.max(web)))
            });
            put(parts, "hood_inner_c", inner);
            put(parts, "hood_outer_c", hood);
        }
    }
    fn lamp_profile(self, u: f64, v: f64) -> (f64, f64) {
        let t = if self.rear {
            mix(0.386 + 0.038 * (1. - v), 0.886 - 0.062 * (1. - v), u)
        } else {
            mix(0.355 + 0.071 * v, 0.935 - 0.123 * (1. - v), u)
        };
        let top = if self.rear {
            944. + 19. * u
        } else {
            self.crown(t).1 - 13. - 14. * u
        };
        let lower = if self.rear {
            profile(
                u,
                &[
                    (0., 823.),
                    (0.41, 800.),
                    (0.61, 756.),
                    (0.82, 785.),
                    (1., 912.),
                ],
            )
        } else {
            profile(
                u,
                &[
                    (0., 614.),
                    (0.32, 625.),
                    (0.64, 654.),
                    (0.86, 712.),
                    (1., top - 24.),
                ],
            )
        };
        (t, mix(lower, top, v))
    }
    fn lamp(self, parts: &mut Parts, side: &str, s: f64) {
        let name = if self.rear { "tail_lamp" } else { "headlamp" };
        let at = |u: f64, v: f64, depth: f64| {
            let (t, h) = self.lamp_profile(u, v);
            self.skin(s * t, h, depth)
        };
        let normal = self.dir() + s * V::X;
        let mut base = panel(72, 18, Mat::TrimBlack, 4., normal, |u, v| at(u, v, 4.));
        // A separate outer lens over the reflector and inner projector.
        // Keep this as one homogeneous transparent draw in the replay.
        let lens = panel(72, 18, Mat::LampLens, 1.8, normal, |u, v| {
            if self.rear {
                let rim = (4. * u * (1. - u) * 4. * v * (1. - v)).sqrt();
                at(u, v, 12. + 3. * rim)
            } else {
                headlamp_lens(s, u, v)
            }
        });
        put(parts, &format!("{name}_{side}_lens"), lens);
        if self.rear {
            let mut red = panel(54, 12, Mat::LampEmissive, 2., normal, |u, v| {
                at(mix(0.009, 0.991, u), mix(0.024, 0.973, v), 7.)
            });
            red.tint([0.52, 0.003, 0.007, 1.]);
            base.add(&red);
            let mut bars = Mesh::new();
            for i in 0..2 {
                let mut line = panel(44, 2, Mat::LampEmissive, 2., normal, |u, v| {
                    at(mix(0.035, 0.94, u), 0.75 - 0.19 * i as f64 + 0.077 * v, 10.)
                });
                line.tint([1., 0.024, 0.015, 1.]);
                bars.add(&line);
            }
            for i in 0..15 {
                let mut cell = panel(2, 3, Mat::LampEmissive, 1.8, normal, |u, v| {
                    at(0.055 + 0.044 * i as f64 + 0.031 * u, 0.385 + 0.101 * v, 9.)
                });
                cell.tint([0.87, 0.014, 0.008, 1.]);
                bars.add(&cell);
            }
            base.add(&bars);
            base.add(&panel(30, 3, Mat::Chrome, 2., normal, |u, v| {
                at(mix(0.055, 0.53, u), 0.14 + v * 0.16, 10.)
            }));
        } else {
            let mut marker = panel(10, 4, Mat::LampEmissive, 2., normal, |u, v| {
                at(0.77 + u * 0.143, 0.30 + 0.48 * v, 9.)
            });
            marker.tint([1., 0.24, 0.008, 1.]);
            base.add(&marker);
            for j in 0..8 {
                let mut flute = panel(2, 5, Mat::LampEmissive, 1.2, normal, |u, v| {
                    at(0.779 + j as f64 * 0.016 + u * 0.006, 0.32 + 0.43 * v, 11.)
                });
                flute.tint([1., 0.46, 0.045, 1.]);
                base.add(&flute);
            }
            let mut bezel = Mesh::new();
            let mut lights = Mesh::new();
            for (t, h, r) in PROJECTORS {
                let mut ring = closed_lathe(
                    &[
                        (r * 0.49, 11.),
                        (r * 0.56, 17.),
                        (r * 0.61, 17.),
                        (r * 0.65, 8.),
                        (r * 0.74, 9.),
                        (r * 0.88, 15.),
                        (r * 0.92, 18.),
                        (r, 16.),
                        (r, 6.),
                        (r * 0.49, 6.),
                    ],
                    48,
                    Mat::Chrome,
                );
                // Machined reflector flutes and a dark annular stop.
                for p in &mut ring.v {
                    let rho = p.y.hypot(p.z);
                    if rho > r * 0.69 && rho < r * 0.91 {
                        p.x += 1.7 * (16. * p.y.atan2(p.z)).cos();
                    }
                }
                ring.add(&closed_lathe(
                    &[
                        (r * 0.602, 10.),
                        (r * 0.674, 10.),
                        (r * 0.674, 13.),
                        (r * 0.602, 13.),
                    ],
                    64,
                    Mat::TrimBlack,
                ));
                let mut lens = closed_lathe(
                    &[
                        (0., 20.),
                        (r * 0.20, 19.),
                        (r * 0.39, 16.),
                        (r * 0.51, 12.),
                        (r * 0.51, 3.),
                        (0., 3.),
                    ],
                    48,
                    Mat::LampEmissive,
                );
                for m in [&mut ring, &mut lens] {
                    for p in &mut m.v {
                        // Lens centres are circular in the front elevation. Invert the curved
                        // housing at each height so the optics do not shear with the shoulder.
                        let target = self.skin(t, h, 0.).x - s * p.z * 0.001;
                        let mut lo = 0.34;
                        let mut hi = 0.81;
                        for _ in 0..18 {
                            let mid = (lo + hi) * 0.5;
                            if self.skin(mid, h + p.y, 0.).x < target {
                                lo = mid
                            } else {
                                hi = mid
                            }
                        }
                        let q = self.skin(s * hi, h + p.y, 0.);
                        *p = V::new(q.x, q.y, q.z + p.x * 0.001);
                    }
                }
                lens.tint([0.037, 0.074, 0.119, 1.]);
                bezel.add(&ring);
                lights.add(&lens);
            }
            lights.add(&panel(56, 2, Mat::LampEmissive, 2., normal, |u, v| {
                at(mix(0.03, 0.96, u), 0.065 + 0.062 * v, 8.)
            }));
            bezel.add(&panel(72, 3, Mat::Chrome, 2., normal, |u, v| {
                at(u, 0.912 + 0.064 * v, 8. + 2. * v)
            }));
            for j in 0..23 {
                let mut cell = panel(3, 2, Mat::LampEmissive, 1.2, normal, |u, v| {
                    at(
                        0.048 + j as f64 * 0.037 + u * 0.028,
                        0.077 + 0.043 * v,
                        10.5,
                    )
                });
                cell.tint([0.61, 0.82, 1., 1.]);
                lights.add(&cell);
            }
            put(parts, &format!("{name}_{side}_bezel"), bezel);
            put(parts, &format!("{name}_{side}_projector"), lights);
        }
        put(parts, &format!("{name}_{side}"), base);
    }
}

pub(super) fn draw(parts: &mut Parts) {
    for rear in [true, false] {
        let end = End { rear };
        end.cover(parts);
        end.trim(parts);
        for (side, s) in [("l", 1.), ("r", -1.)] {
            end.lamp(parts, side, s)
        }
    }
}

impl End {
    fn trim(self, parts: &mut Parts) {
        let mut grille = Mesh::new();
        let mut bars = Mesh::new();
        let n = self.dir();
        if self.rear {
            let mut garnish = brightwork::plate(|x, h, depth| self.skin(-x / 1075., h, depth));
            garnish.add(&brightwork::crest(true, |x, y, h| {
                self.skin(x / 1075., 944. + y, 6. + h)
            }));
            // Rear plate plinth, bright strip, lower valance and paired reflectors.
            garnish.add(&panel(40, 8, Mat::TrimBlack, 3., n, |u, v| {
                self.skin((u - 0.5) * (0.42 + 0.056 * v), mix(691., 884., v), 5.)
            }));
            garnish.add(&panel(86, 3, Mat::Chrome, 3., n, |u, v| {
                self.skin(
                    (u - 0.5) * 0.82,
                    mix(881., 898., v) + 8. * (u * 2. - 1.).powi(2),
                    9.,
                )
            }));
            put(parts, "trunk_outer_c_garnish", garnish);
            // Flush parking transducers moulded into the bumper.
            for centre in [-0.737, -0.30, 0.30, 0.737] {
                let mut sensor = closed_lathe(
                    &[(0., 1.), (12., 1.), (12., 2.5), (0., 2.5)],
                    32,
                    Mat::TrimBlack,
                );
                sensor.add(&closed_lathe(
                    &[(0., 2.), (10., 2.), (10., 3.), (0., 3.)],
                    32,
                    Mat::Paint,
                ));
                for p in &mut sensor.v {
                    *p = self.skin(centre + p.z / 1120., 503. + p.y, p.x)
                }
                grille.add(&sensor);
            }
            grille.add(&panel(86, 6, Mat::TrimBlack, 3., n, |u, v| {
                let t = (u - 0.5) * 1.36;
                self.skin(t, mix(270., 364. - 81. * ease(t.abs() / 0.68), v), 4.)
            }));
            for s in [-1., 1.] {
                let mut strip = panel(19, 2, Mat::LampEmissive, 3., n, |u, v| {
                    self.skin(
                        s * mix(0.578, 0.757, u),
                        398. + u * 32. + v * (26. - 13. * u),
                        4.,
                    )
                });
                strip.tint([0.72, 0.012, 0.008, 1.]);
                bars.add(&strip);
            }
        } else {
            bars.add(&brightwork::crest(false, |x, y, h| {
                // The centre of the upper grille narrows as it rises.
                let height = 660. + y;
                let share = ease((height - 569.) / 173.);
                self.skin(x / mix(1065., 772., share), height, 14. + h)
            }));
            for upper in [false, true] {
                let at = |u: f64, v: f64, offset| {
                    let x = u * 2. - 1.;
                    let t = x * if upper {
                        0.339 + 0.081 * v
                    } else {
                        0.524 - 0.079 * v
                    };
                    let h = if upper {
                        mix(590. + 27. * x * x, 728. + 20. * x * x, v)
                    } else {
                        mix(259. + 5. * x * x, 471. + 16. * x * x, v)
                    };
                    self.skin(t, h, offset)
                };
                grille.add(&panel(84, 15, Mat::TrimBlack, 4., n, |u, v| at(u, v, 4.)));
                // Recessed web behind the leading blades. Keep the
                // lip, carrier and louvres on one continuous deformation field.
                for i in 1..if upper { 16 } else { 32 } {
                    let f = i as f64 / if upper { 16. } else { 32. };
                    bars.add(&panel(2, 12, Mat::TrimBlack, 3., n, |u, v| {
                        at(f + (u - 0.5) * 0.005, v, 6.8)
                    }));
                }
                for end in [0., 1.] {
                    bars.add(&panel(
                        4,
                        16,
                        if upper { Mat::Chrome } else { Mat::TrimBlack },
                        3.,
                        n,
                        |u, v| {
                            at(
                                mix(end, 1. - end, u * 0.012),
                                v,
                                9. + 2. * (u * std::f64::consts::PI).sin(),
                            )
                        },
                    ));
                    bars.add(&panel(
                        84,
                        4,
                        if upper { Mat::Chrome } else { Mat::TrimBlack },
                        4.,
                        n,
                        |u, v| {
                            at(
                                u,
                                mix(end, 1. - end, v * 0.047),
                                10. + 3. * (v * std::f64::consts::PI).sin(),
                            )
                        },
                    ));
                }
                let count = if upper { 4 } else { 7 };
                for i in 0..count {
                    let y = (i as f64 + 0.5) / count as f64;
                    for (mat, lip) in [
                        (Mat::TrimBlack, false),
                        (if upper { Mat::Chrome } else { Mat::MetalBare }, true),
                    ] {
                        let mut slat = panel(84, 4, mat, if lip { 2. } else { 6. }, n, |u, v| {
                            let dh = if lip { 0.029 } else { 0.075 };
                            let depth = if lip {
                                14. + 1.5 * (v * std::f64::consts::PI).sin()
                            } else {
                                10. + 3. * v
                            };
                            at(mix(0.01, 0.99, u), y + (v - 0.5) * dh, depth)
                        });
                        if !upper && lip {
                            slat.tint([0.28, 0.30, 0.32, 1.]);
                        }
                        bars.add(&slat);
                    }
                }
            }
            for s in [-1., 1.] {
                let vent = |u: f64, v: f64, depth| {
                    let t = mix(0.578 + 0.050 * v, 0.727 + 0.055 * v, u);
                    self.skin(s * t, mix(261. + u * 22., 452. + u * 62., v), depth)
                };
                grille.add(&panel(18, 14, Mat::TrimBlack, 5., n, |u, v| vent(u, v, 5.)));
                for i in 0..2 {
                    bars.add(&panel(18, 3, Mat::MetalBare, 4., n, |u, v| {
                        vent(mix(0.04, 0.95, u), 0.68 + 0.17 * i as f64 + 0.034 * v, 10.)
                    }));
                }
                // Set a small fog projector in each side pod.
                for (r0, r1, mat, depth) in [
                    (0., 46., Mat::TrimBlack, 10.),
                    (33., 42., Mat::Chrome, 14.),
                    (0., 32., Mat::LampEmissive, 15.),
                ] {
                    let mut fog = closed_lathe(
                        &[
                            (r0, 6.),
                            (r1, 6.),
                            (r1, depth),
                            (0.96 * r1, depth + 2.),
                            (r0, depth + 3.),
                        ],
                        56,
                        mat,
                    );
                    if mat == Mat::LampEmissive {
                        fog.tint([0.12, 0.16, 0.2, 1.]);
                    }
                    for p in &mut fog.v {
                        let y = 0.34 + p.y / 216.;
                        *p = vent(0.48 - s * p.z / 151. - 0.31 * (y - 0.34), y, p.x)
                    }
                    bars.add(&fog);
                }
            }
        }
        let key = if self.rear {
            "bumper_cover_rear_c"
        } else {
            "bumper_cover_front_c"
        };
        put(parts, &format!("{key}_grille"), grille);
        put(parts, &format!("{key}_grille_louvres"), bars);
    }
}
