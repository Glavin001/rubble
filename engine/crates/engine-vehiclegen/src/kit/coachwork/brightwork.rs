//! Exterior hardware in the local coordinates of the panel carrying it.
use super::*;
use crate::mesh::{closed_lathe, rbox, rot_y};

/// Recessed mirror, weather lip, two-piece cap and inlaid repeater.
pub(super) fn mirror(s: f64) -> (Mesh, Mesh) {
    let base = point(s * sides::width(657., 883.), 883., 657.);
    let mount = rbox(base, V::new(0.022, 0.032, 0.071), 0.022, 3, Mat::TrimBlack);
    let mut arm = rbox(
        V::ZERO,
        V::new(0.062, 0.019, 0.026),
        0.015,
        3,
        Mat::TrimBlack,
    );
    for p in &mut arm.v {
        p.y += p.x * 0.54;
        p.z -= p.x * 0.38;
    }
    if s < 0. {
        arm.mirror_x();
    }
    arm.translate(base + V::new(0.049 * s, 0.032, -0.022));

    let mut cap = rbox(V::ZERO, V::new(0.108, 0.063, 0.066), 0.049, 6, Mat::Paint);
    cap.add(&rbox(
        V::new(0., -0.026, -0.013),
        V::new(0.105, 0.041, 0.053),
        0.034,
        5,
        Mat::TrimBlack,
    ));
    cap.add(&rbox(
        V::new(0., 0., -0.052),
        V::new(0.104, 0.062, 0.019),
        0.018,
        5,
        Mat::TrimBlack,
    ));
    // Its edges stand clear of the housing's back too, though it is bent forward there.
    let mut glass = rbox(
        V::new(0., 0., -0.0745),
        V::new(0.095, 0.052, 0.002),
        0.002,
        4,
        Mat::Chrome,
    );
    for p in &mut glass.v {
        p.z += 0.32 * p.x * p.x;
    }
    cap.add(&glass);
    for (mat, y) in [(Mat::TrimBlack, -0.009), (Mat::Chrome, -0.008)] {
        let mut strip = panel(44, 3, mat, 1.4, V::Z, |u, v| {
            let t = u * 1.39;
            let bright = mat == Mat::Chrome;
            let r = if bright { 0.052 } else { 0.05 };
            V::new(
                0.059 + r * t.sin(),
                y + (v - 0.5) * if bright { 0.006 } else { 0.013 } + 0.014 * u * u,
                0.017 + r * t.cos(),
            )
        });
        strip.add(&rbox(
            V::new(0.032, y, if mat == Mat::Chrome { 0.068 } else { 0.066 }),
            V::new(
                0.028,
                if mat == Mat::Chrome { 0.003 } else { 0.0065 },
                0.001,
            ),
            0.0009,
            1,
            mat,
        ));
        cap.add(&strip);
    }
    for p in &mut cap.v {
        p.y = p.y * (1. - p.x * 1.7) + 0.034 * p.x;
        p.z -= 1.16 * p.x * p.x;
    }
    if s < 0. {
        cap.mirror_x();
    }
    cap.transform(
        Some(rot_y(0.19 * s)),
        base + V::new(0.137 * s, 0.103, -0.042),
    );
    arm.add(&cap);
    (mount, arm)
}

/// Rubble monogram on the cover grille or the trunk garnish.
pub(super) fn crest(rear: bool, at: impl Fn(f64, f64, f64) -> V) -> Mesh {
    let sign = if rear { -1. } else { 1. };
    let mut disk = closed_lathe(
        &[(0., 0.), (51., 0.), (51., 5.), (0., 5.)],
        72,
        Mat::TrimBlack,
    );
    disk.add(&closed_lathe(
        &[
            (46., 3.),
            (48., 8.),
            (51., 8.),
            (54., 4.),
            (53., 0.),
            (46., 0.),
        ],
        72,
        Mat::Chrome,
    ));
    for p in &mut disk.v {
        *p = at(-sign * p.z, p.y * 0.76, p.x);
    }
    // A slanted R. x increases towards the right in the front view.
    for (a, b, c, d) in [
        (-23., -23., -15., 22.),
        (-19., 19., 13., 19.),
        (12., 20., 24., 11.),
        (23., 13., 20., 3.),
        (22., 4., 9., -2.),
        (12., -2., -7., -2.),
        (3., -3., 19., -22.),
    ] {
        let dx: f64 = c - a;
        let dy: f64 = d - b;
        let scale = 4. / dx.hypot(dy);
        disk.add(&panel(4, 3, Mat::Chrome, 3., V::Z * sign, |u, v| {
            let w = (2. * v - 1.) * scale;
            at(
                sign * (mix(a, c, u) + w * dy),
                mix(b, d, u) - w * dx,
                9. + 1.5 * (v * std::f64::consts::PI).sin(),
            )
        }));
    }
    disk
}

/// Parked arms and blade rubbers follow the compound curve of the screen.
pub(super) fn wipers(at: impl Fn(f64, f64) -> V) -> Mesh {
    let mut mesh = Mesh::new();
    for (a, b, pivot, level) in [(0.06, 0.44, 0.47, 0.067), (0.43, 0.93, 0.90, 0.112)] {
        for (height, gauge, width, mat) in [
            (5., 4., 0.008, Mat::Rubber),
            (11., 7., 0.012, Mat::TrimBlack),
        ] {
            mesh.add(&panel(48, 2, mat, gauge, V::Y, |u, v| {
                at(mix(a, b, u), level - 0.032 * u + (v - 0.5) * width) + V::Y * 0.001 * height
            }));
        }
        mesh.add(&panel(28, 2, Mat::TrimBlack, 7., V::Y, |u, v| {
            at(
                mix(pivot, 0.5 * (a + b), u),
                mix(0.012, level - 0.016, u) + 0.013 * (v - 0.5),
            ) + V::Y * (0.011 + 0.009 * u)
        }));
    }
    mesh
}

/// Embossed fleet plate on the boot lid. Local X grows to the right
/// when looking at the rear. Digits identify the kit's 427-node rig.
pub(super) fn plate(at: impl Fn(f64, f64, f64) -> V) -> Mesh {
    let mut tag = panel(32, 12, Mat::LampEmissive, 3., V::NEG_Z, |u, v| {
        let y = 2. * v - 1.;
        at(
            (2. * u - 1.) * (155. - 5. * y.powi(16)),
            784. + 75. * y,
            12.,
        )
    });
    tag.tint([0.78, 0.82, 0.83, 1.]);
    let mut stroke = |x: f64, y: f64, w: f64, h: f64, mat: Mat| {
        tag.add(&panel(4, 2, mat, 1.6, V::NEG_Z, |u, v| {
            at(x + (u - 0.5) * w, y + (v - 0.5) * h, 14.)
        }));
    };
    for side in [-1., 1.] {
        stroke(side * 148., 784., 3., 133., Mat::MetalBare);
        stroke(0., 784. + 66. * side, 296., 3., Mat::MetalBare);
        for h in [729., 839.] {
            stroke(side * 98., h, 9., 7., Mat::Chrome);
        }
    }
    // Stamped test-fleet number 427 flanked by short bars.
    for (x, segments) in [(-52., "bcfg"), (0., "abdeg"), (52., "abc")] {
        for (id, dx, dy, w, h) in [
            ('a', 0., 39., 36., 9.),
            ('b', 16., 19., 9., 36.),
            ('c', 16., -19., 9., 38.),
            ('d', 0., -39., 36., 9.),
            ('e', -16., -19., 9., 38.),
            ('f', -16., 19., 9., 38.),
            ('g', 0., 0., 36., 9.),
        ] {
            if segments.contains(id) {
                stroke(x + dx, 784. + dy, w, h, Mat::TrimBlack);
            }
        }
    }
    for side in [-1., 1.] {
        stroke(108. * side, 784., 28., 6., Mat::MetalBare);
    }
    tag
}
