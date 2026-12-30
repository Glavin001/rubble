use super::sides::{belt, edge, width};
use super::*;

fn rail(d: f64) -> (f64, f64) {
    let x = profile(
        d,
        &[
            (290., 770.),
            (600., 706.),
            (1110., 570.),
            (1460., 543.),
            (1920., 533.),
            (2320., 540.),
            (2510., 551.),
            (3170., 690.),
        ],
    );
    let h = profile(
        d,
        &[
            (290., 1002.),
            (670., 1180.),
            (1110., 1354.),
            (1450., 1417.),
            (1840., 1432.),
            (2180., 1424.),
            (2510., 1367.),
            (2890., 1216.),
            (3170., 1081.),
        ],
    );
    (x, h)
}
fn top(d: f64) -> f64 {
    profile(
        d,
        &[
            (520., 963.),
            (925., 1187.),
            (1170., 1298.),
            (1420., 1344.),
            (1740., 1359.),
            (2010., 1355.),
            (2240., 1326.),
            (2410., 1254.),
            (2640., 1110.),
            (2750., 1047.),
        ],
    )
}
fn pane_x(d: f64, h: f64) -> f64 {
    let y = (h - belt(d)).max(0.);
    edge(d) - 0.365 * y - 0.00054 * y * y
}
pub(super) fn side(parts: &mut Parts, side: &str, s: f64) {
    let n = V::X * s;
    let pane = |d, h, offset| point(s * (pane_x(d, h) + offset), h, d);
    let mut bright = Mesh::new();
    let mut seals = Mesh::new();
    // The roof surround follows the roof. The lower seal and bright
    // strip sit on the doors. A single strip across both doors followed
    // the pillar straight through the post as the door folded in.
    let surround = |mat, from, to, offset| {
        panel(144, 3, mat, 2., n, |u, v| {
            let d = mix(520., 2750., u);
            pane(d, top(d) - mix(from, to, v), offset)
        })
    };
    bright.add(&surround(Mat::Chrome, 2., 10., 4.));
    seals.add(&surround(Mat::TrimBlack, -1., 20., 1.));
    for (row, start, end) in [("F", 520., 1639.), ("R", 1643., 2750.)] {
        let corner = format!("{row}{}", side.to_ascii_uppercase());
        let lower = |mat, from, to, offset| {
            panel(72, 3, mat, 2., n, |u, v| {
                let d = mix(start, end, u);
                pane(d, belt(d) + mix(from, to, v), offset)
            })
        };
        put(
            parts,
            &format!("door_trim_bezel_{corner}"),
            lower(Mat::Chrome, 2., 10., 4.),
        );
        put(
            parts,
            &format!("door_trim_seal_{corner}"),
            lower(Mat::TrimBlack, -1., 20., 1.),
        );
    }
    // Each pane is a separate flexbody so breakage leaves its seals behind.
    for (which, a, b) in [
        ("door_front", 535., 1600.),
        ("door_rear", 1710., 2377.),
        ("quarter", 2399., 2735.),
    ] {
        let samples = match which {
            "quarter" => 24,
            "door_rear" => 48,
            _ => 66,
        };
        let glass = panel(samples, 21, Mat::Glass, 3.5, n, |u, v| {
            let d = mix(a, b, u)
                + if which == "quarter" {
                    0.
                } else if a < 1000. {
                    u * 46. * v
                } else {
                    (1. - u) * 46. * v
                };
            pane(d, mix(belt(d) + 8., top(d) - 8., v), -3.)
        });
        put(parts, &format!("glass_{which}_{side}"), glass);
    }
    for (a, b, rake) in [
        (520., 681., 62.),
        (1595., 1714., 46.),
        (2372., 2403., 0.),
        (2720., 2750., -24.),
    ] {
        seals.add(&panel(9, 26, Mat::TrimBlack, 10., n, |u, v| {
            let d = mix(a, b, u) + rake * v;
            pane(d, mix(belt(d) + 6., top(d) - 6., v), 0.)
        }));
    }
    put(parts, &format!("window_bezel_{side}"), bright);
    put(parts, &format!("window_seal_{side}"), seals);
    // Lower edges of both pillars run into the same shoulder as the doors.
    let body = &mut parts
        .iter_mut()
        .find(|(key, _)| key == &format!("body_side_outer_{side}"))
        .unwrap()
        .1;
    for (start, end, count) in [(291., 520., 22), (520., 2750., 152), (2750., 3169., 36)] {
        body.add(&panel(count, 12, Mat::Paint, 1.4, n + V::Y, |u, v| {
            let d = mix(start, end, u);
            let (x, y) = rail(d);
            let h = if count == 152 { top(d) } else { belt(d) };
            let bulge = 0.12 * (y - h).min(130.);
            point(
                s * (mix(pane_x(d, h), x, v) + 4. * v * (1. - v) * bulge),
                mix(h, y, v),
                d,
            )
        }));
    }
}

pub(super) fn draw(parts: &mut Parts) {
    let mut gasket = Mesh::new();
    for (name, a, b, start, end, mat) in [
        ("glass_windshield_c", 290., 1110., -155., -84., Mat::Glass),
        ("roof_panel_c", 1110., 2510., -84., 52., Mat::Paint),
        ("glass_rear_c", 2510., 3170., 52., 99., Mat::Glass),
    ] {
        let roof = mat == Mat::Paint;
        let at = |u: f64, v: f64| {
            let d = mix(a, b, v);
            let (x, h) = rail(d);
            let c = 2. * u - 1.;
            let crown = profile(
                d,
                &[
                    (290., 6.),
                    (1110., 14.),
                    (1800., 20.),
                    (2510., 14.),
                    (3170., 7.),
                ],
            );
            point(
                c * x,
                h + crown * (1. - c * c),
                d + mix(start, end, v) * (1. - c * c),
            )
        };
        let mesh = panel(
            80,
            if roof { 64 } else { 48 },
            mat,
            if roof { 1.4 } else { 4. },
            V::Y,
            at,
        );
        put(parts, name, mesh);
        if a == 290. {
            gasket.add(&brightwork::wipers(at));
        }
        if !roof {
            for far in [false, true] {
                gasket.add(&panel(80, 2, Mat::TrimBlack, 3., V::Y, |u, v| {
                    let w = 0.035 * v;
                    at(u, if far { 1. - w } else { w }) + V::Y * 0.0015
                }));
                gasket.add(&panel(2, 48, Mat::TrimBlack, 3., V::Y, |u, v| {
                    let w = 0.016 * u;
                    at(if far { 1. - w } else { w }, v) + V::Y * 0.0019
                }));
            }
        }
    }
    put(parts, "window_seal_c", gasket);
    // Keep the inner door pressings, pillars and reinforcement flanges below the finish.
    // Nothing in this pass is written back to the structural assembly.
    for (key, m) in parts {
        if key.starts_with("door_") && (key.contains("_inner_") || key.contains("_beam_"))
            || [
                "a_pillar_",
                "b_pillar_",
                "c_pillar_",
                "hinge_pillar_",
                "rear_wheel_house_",
                "roof_rail_",
                "sill_",
            ]
            .iter()
            .any(|k| key.starts_with(k))
        {
            for p in &mut m.v {
                let (h, d) = (p.y * 1000., -p.z * 1000.);
                let limit = if h < 270. && (380.0..=2410.0).contains(&d) {
                    super::sides::sill(d, h)
                } else if h <= belt(d) {
                    width(d, h)
                } else {
                    pane_x(d, h)
                };
                p.x = p.x.signum() * p.x.abs().min((limit - 18.) * 0.001);
            }
            if key.starts_with("rear_wheel_house_") {
                m.set_mat(Mat::Rubber);
            } else if key.contains("_inner_") || key.contains("_pillar_") {
                m.set_mat(Mat::InteriorPlastic);
            }
        }
    }
}
