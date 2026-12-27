//! What is under the bonnet, drawn closer to the real things (`KIT_BAY=1`): a four-cylinder engine
//! across the car with its gearbox, manifolds and belt, a battery with its clamps, the steering
//! rack and rubber mounts. All of it stays inside the block that the assembly has there, which is
//! what other things touch; that block's place, weight and joints are none of this file's.
//!
//! Millimetres: out from the middle to the left, up from the road, aft of the front axle.
use super::interior::block;
use super::*;
use crate::mesh::{closed_lathe, rot_z};
use crate::parts::ax_to_mz;
use std::f64::consts::{FRAC_PI_2, TAU};
use Mat::*;

/// Which way something round looks: out to the left, up, or aft.
#[derive(Clone, Copy)]
enum Way {
    Out,
    Up,
    Aft,
}

/// Something turned on a lathe, by its outline: how far along, and how far from its middle there.
/// It is closed at both ends.
fn turned(at: [f64; 3], way: Way, outline: &[(f64, f64)], mat: Mat) -> Mesh {
    let (first, last) = (outline[0].0, outline[outline.len() - 1].0);
    let mut line = vec![(0., first)];
    line.extend(outline.iter().map(|&(along, r)| (r, along)));
    line.push((0., last));
    let mut m = closed_lathe(&line, 24, mat);
    for p in &mut m.v {
        *p *= 0.001;
    }
    let turn = match way {
        Way::Out => None,
        Way::Up => Some(rot_z(FRAC_PI_2)),
        Way::Aft => Some(ax_to_mz()),
    };
    m.transform(turn, point(at[0], at[1], at[2]));
    m
}

/// A plain round one, its edges broken.
fn drum(at: [f64; 3], way: Way, long: f64, r: f64, mat: Mat) -> Mesh {
    let (h, e) = (0.5 * long, (0.12 * r).min(0.2 * long).min(4.));
    let line = [(-h, r - e), (-h + e, r), (h - e, r), (h, r - e)];
    turned(at, way, &line, mat)
}

/// A smooth line through some places, `n` steps between two of them.
fn curve(through: &[[f64; 3]], n: usize) -> Vec<V> {
    let p: Vec<V> = through.iter().map(|&[x, h, d]| point(x, h, d)).collect();
    let last = p.len() - 1;
    let mut out = Vec::new();
    for i in 0..last {
        let (a, b) = (p[i.saturating_sub(1)], p[(i + 2).min(last)]);
        for k in 0..n {
            let t = k as f64 / n as f64;
            // Catmull and Rom's.
            let (u, v) = (0.5 * (p[i + 1] - a), 0.5 * (b - p[i]));
            let (t2, t3) = (t * t, t * t * t);
            out.push(
                p[i] * (2. * t3 - 3. * t2 + 1.)
                    + u * (t3 - 2. * t2 + t)
                    + p[i + 1] * (3. * t2 - 2. * t3)
                    + v * (t3 - t2),
            );
        }
    }
    out.push(p[last]);
    out
}

/// A pipe along a line, as thick as `r` says at each share of it; a ring if it ends where it begins.
fn pipe(line: &[V], ring: bool, r: impl Fn(f64) -> f64, mat: Mat) -> Mesh {
    const ROUND: usize = 12;
    let n = line.len();
    let along = |i: usize| {
        let (a, b) = if ring {
            (line[(i + n - 1) % n], line[(i + 1) % n])
        } else {
            (line[i.saturating_sub(1)], line[(i + 1).min(n - 1)])
        };
        (b - a).normalize()
    };
    // A ring lies in a plane, whose normal serves all along; elsewhere the last one is carried on.
    let flat = (line[n / 3] - line[0]).cross(line[2 * n / 3] - line[0]);
    let mut side = if ring {
        flat.normalize()
    } else {
        along(0).any_orthonormal_vector()
    };
    let mut v = Vec::new();
    for i in 0..n {
        let t = along(i);
        side = (side - t * side.dot(t)).normalize();
        let (up, wide) = (t.cross(side), 0.001 * r(i as f64 / (n - 1) as f64));
        v.extend((0..ROUND).map(|k| {
            let (s, c) = (TAU * k as f64 / ROUND as f64).sin_cos();
            line[i] + (side * c + up * s) * wide
        }));
    }
    let at = |i: usize, k: usize| ((i % n) * ROUND + k % ROUND) as u32;
    let (mut faces, mut ends) = (Vec::new(), Vec::new());
    for i in 0..if ring { n } else { n - 1 } {
        faces.extend((0..ROUND).map(|k| [at(i, k), at(i, k + 1), at(i + 1, k + 1), at(i + 1, k)]));
    }
    if !ring {
        let k = v.len() as u32;
        v.extend([line[0], line[n - 1]]);
        for j in 0..ROUND {
            ends.push([k, at(0, j + 1), at(0, j)]);
            ends.push([k + 1, at(n - 1, j), at(n - 1, j + 1)]);
        }
    }
    Mesh::from_faces(v, faces, ends, mat, None, -1)
}

fn hose(through: &[[f64; 3]], r: f64, mat: Mat) -> Mesh {
    pipe(&curve(through, 6), false, |_| r, mat)
}

fn battery() -> Mesh {
    // Its case, narrower below, with ribs; the lid with its strip of vents; and what holds it down.
    let mut m = block(0., -14., 0., [119., 68., 94.], 7., TrimBlack);
    for x in [-90., -54., -18., 18., 54., 90.] {
        for s in [-1., 1.] {
            m.add(&block(x, -18., s * 95., [5., 54., 3.], 2., TrimBlack));
        }
    }
    m.add(&block(0., 52., 0., [125., 11., 100.], 5., InteriorPlastic));
    m.add(&block(0., 64., 34., [104., 5., 20.], 3., TrimBlack));
    for x in [-85., -51., -17., 17., 51., 85.] {
        m.add(&drum([x, 69., 34.], Way::Up, 4., 11., InteriorPlastic));
    }
    // The maker's label.
    m.add(&block(0., 63.4, -8., [70., 1.6, 18.], 1., Chrome));
    for (x, to) in [(-92., -1.), (92., 1.)] {
        m.add(&drum([x, 68., -62.], Way::Up, 14., 9., MetalBare));
        m.add(&block(x, 68., -62., [15., 5., 13.], 3., MetalBare));
        m.add(&drum([x + to * 16., 69., -62.], Way::Aft, 30., 4., Chrome));
        let line = [
            [x, 70., -70.],
            [x - to * 10., 74., -84.],
            [x - to * 26., 58., -95.],
            [x - to * 34., 10., -96.],
        ];
        m.add(&hose(&line, 5., Rubber));
    }
    m.add(&block(0., 66., -36., [124., 4., 7.], 2., MetalBare));
    for x in [-122., 122.] {
        m.add(&drum([x, -5., -36.], Way::Up, 146., 3., Chrome));
    }
    m
}

/// The engine itself: block, head, sump and what stands on its front and back.
fn engine(m: &mut Mesh) {
    m.add(&block(
        120.,
        465.,
        -150.,
        [178., 137., 126.],
        14.,
        MetalBare,
    ));
    for x in [-30., 30., 90., 150., 210., 270.] {
        m.add(&block(x, 465., -150., [5., 128., 131.], 3., MetalBare));
    }
    for (h, w) in [(336., 6.), (598., 5.)] {
        m.add(&block(120., h, -150., [186., w, 136.], 3., MetalBare));
    }
    for x in [0., 60., 120., 180., 240.] {
        m.add(&drum([x, 430., -276.], Way::Aft, 8., 17., Chrome));
    }
    m.add(&block(120., 268., -150., [160., 66., 112.], 26., TrimBlack));
    m.add(&block(150., 228., -150., [116., 30., 96.], 20., TrimBlack));
    m.add(&drum([200., 222., -248.], Way::Aft, 14., 11., Chrome));
    m.add(&drum([40., 370., -318.], Way::Aft, 90., 38., TrimBlack));
    m.add(&drum([40., 370., -270.], Way::Aft, 14., 44., MetalBare));
    // The head, and its cover with four coils down the middle.
    m.add(&block(120., 634., -150., [182., 34., 122.], 9., MetalBare));
    m.add(&block(120., 688., -150., [174., 26., 108.], 18., TrimBlack));
    m.add(&block(120., 712., -150., [166., 12., 40.], 10., TrimBlack));
    for s in [-1., 1.] {
        m.add(&block(
            120.,
            710.,
            -150. + s * 72.,
            [160., 7., 14.],
            6.,
            TrimBlack,
        ));
        for k in 0..6 {
            let x = -40. + 64. * k as f64;
            m.add(&drum([x, 676., -150. + s * 112.], Way::Up, 18., 7., Chrome));
        }
    }
    for x in [0., 80., 160., 240.] {
        m.add(&block(x, 730., -150., [17., 14., 26.], 5., InteriorPlastic));
        m.add(&block(x, 732., -184., [10., 8., 12.], 3., Rubber));
        m.add(&drum([x, 745., -140.], Way::Up, 5., 6., Chrome));
    }
    let loom = [
        [-46., 700., -196.],
        [0., 738., -198.],
        [120., 740., -198.],
        [240., 738., -198.],
        [288., 720., -196.],
        [296., 660., -230.],
    ];
    m.add(&hose(&loom, 8., Rubber));
    m.add(&drum([282., 736., -112.], Way::Up, 30., 27., TrimBlack));
    m.add(&block(282., 755., -112., [24., 7., 5.], 3., TrimBlack));
    let stick = [
        [70., 420., -286.],
        [72., 560., -300.],
        [66., 660., -292.],
        [58., 742., -286.],
    ];
    m.add(&hose(&stick, 4., MetalBare));
    m.add(&pipe(&ring([58., 756., -286.], 12.), true, |_| 3., Chrome));
}

/// A circle that looks out to the left.
fn ring([x, h, d]: [f64; 3], r: f64) -> Vec<V> {
    let at = |k: usize| {
        let (s, c) = (TAU * k as f64 / 16.).sin_cos();
        point(x, h + r * s, d + r * c)
    };
    (0..16).map(at).collect()
}

/// Air in at the front, and burnt gas out at the back.
fn manifolds(m: &mut Mesh) {
    let chest = [(-160., 30.), (-140., 42.), (140., 42.), (156., 28.)];
    m.add(&turned(
        [110., 575., -398.],
        Way::Out,
        &chest,
        InteriorPlastic,
    ));
    for x in [0., 80., 160., 240.] {
        let line = [
            [x, 596., -404.],
            [x, 664., -398.],
            [x, 690., -340.],
            [x, 655., -286.],
            [x, 640., -262.],
        ];
        m.add(&hose(&line, 21., InteriorPlastic));
        m.add(&block(x, 640., -274., [31., 26., 6.], 4., MetalBare));
    }
    let valve = [
        (-26., 33.),
        (-20., 38.),
        (-14., 33.),
        (14., 33.),
        (20., 38.),
        (26., 38.),
    ];
    m.add(&turned([-72., 575., -398.], Way::Out, &valve, MetalBare));
    // The duct to it is pleated.
    let duct = curve(
        &[
            [-96., 575., -398.],
            [-170., 584., -392.],
            [-236., 640., -330.],
            [-262., 690., -262.],
        ],
        18,
    );
    let pleats = |t: f64| 34. + 3. * (t * 26. * TAU).cos();
    m.add(&pipe(&duct, false, pleats, Rubber));
    m.add(&block(-250., 694., -186., [76., 60., 84.], 12., TrimBlack));
    m.add(&block(-250., 712., -186., [81., 5., 89.], 3., TrimBlack));
    for (x, d) in [(-325., -150.), (-325., -222.), (-176., -150.)] {
        m.add(&block(x, 712., d, [5., 14., 9.], 2., Chrome));
    }
    for (k, x) in [0., 80., 160., 240.].into_iter().enumerate() {
        let to = 96. + 16. * k as f64;
        let line = [
            [x, 630., -34.],
            [x, 622., 22.],
            [0.5 * (x + to), 566., 58.],
            [to, 486., 64.],
        ];
        m.add(&hose(&line, 19., MetalBare));
        m.add(&block(x, 632., -26., [30., 24., 6.], 4., MetalBare));
    }
    let cat = [
        (-150., 28.),
        (-110., 58.),
        (30., 58.),
        (70., 44.),
        (84., 44.),
    ];
    m.add(&turned([120., 412., 72.], Way::Up, &cat, MetalBare));
    m.add(&hose(
        &[[120., 270., 72.], [116., 236., 80.], [104., 224., 146.]],
        27.,
        MetalBare,
    ));
    // Its shield, pressed with beads.
    m.add(&block(120., 560., 104., [150., 62., 3.], 2., Chrome));
    for h in [528., 560., 592.] {
        m.add(&block(120., h, 108., [132., 5., 3.], 2., Chrome));
    }
}

/// The belt and what it turns, at the engine's left end.
fn belt(m: &mut Mesh) {
    m.add(&block(302., 470., -150., [5., 200., 118.], 4., TrimBlack));
    let wheels = [
        ([310., 300., -150.], 66., MetalBare),
        ([310., 486., -160.], 48., MetalBare),
        ([310., 432., -346.], 27., Chrome),
        ([310., 296., -330.], 50., MetalBare),
    ];
    for (at, r, mat) in wheels {
        let line = [
            (-9., r),
            (-7., r + 3.),
            (-6., r - 1.),
            (6., r - 1.),
            (7., r + 3.),
            (9., r),
        ];
        m.add(&turned(at, Way::Out, &line, mat));
        m.add(&drum(
            [at[0] + 10., at[1], at[2]],
            Way::Out,
            8.,
            0.4 * r,
            Chrome,
        ));
    }
    // Round the outside of all four: from one wheel's edge straight to the next one's.
    let leaves = |p: ([f64; 3], f64, Mat), q: ([f64; 3], f64, Mat)| {
        let (h, d) = (q.0[1] - p.0[1], q.0[2] - p.0[2]);
        h.atan2(d) - ((p.1 - q.1) / h.hypot(d)).acos()
    };
    let mut line = Vec::new();
    for k in 0..4 {
        let [a, b, c] = [3, 0, 1].map(|j| wheels[(k + j) % 4]);
        let from = leaves(a, b);
        let round = (leaves(b, c) - from).rem_euclid(TAU);
        for j in 0..=6 {
            let (s, c) = (from + round * j as f64 / 6.).sin_cos();
            line.push(point(
                b.0[0],
                b.0[1] + (b.1 + 2.) * s,
                b.0[2] + (b.1 + 2.) * c,
            ));
        }
    }
    m.add(&pipe(&line, true, |_| 5., Rubber));
    let dynamo = [
        (-40., 40.),
        (-34., 55.),
        (-12., 58.),
        (12., 58.),
        (34., 55.),
        (40., 40.),
    ];
    m.add(&turned([254., 432., -346.], Way::Out, &dynamo, MetalBare));
    for x in [234., 254., 274.] {
        m.add(&drum([x, 432., -346.], Way::Out, 5., 62., MetalBare));
    }
    let pump = [(-55., 34.), (-48., 46.), (30., 46.), (34., 50.), (44., 50.)];
    m.add(&turned([250., 296., -330.], Way::Out, &pump, MetalBare));
}

/// The gearbox at its right end, with the drive to the wheels.
fn gearbox(m: &mut Mesh) {
    let bell = [
        (-272., 62.),
        (-262., 78.),
        (-190., 84.),
        (-180., 104.),
        (-100., 112.),
        (-40., 150.),
        (-14., 154.),
        (-12., 160.),
        (0., 160.),
    ];
    m.add(&turned([-58., 420., -150.], Way::Out, &bell, MetalBare));
    for k in 0..10 {
        let mut rib = Mesh::new();
        let line = [
            V::new(-0.250, 0.078, 0.),
            V::new(-0.165, 0.104, 0.),
            V::new(-0.028, 0.150, 0.),
        ];
        for w in line.windows(2) {
            rib.add(&pipe(w, false, |_| 5., MetalBare));
        }
        rib.transform(
            Some(crate::mesh::rot_x(TAU * k as f64 / 10.)),
            point(-58., 420., -150.),
        );
        m.add(&rib);
    }
    let last = [(-60., 46.), (-46., 74.), (46., 82.), (60., 46.)];
    m.add(&turned([-150., 318., 20.], Way::Out, &last, MetalBare));
    for x in [-222., -78.] {
        m.add(&drum([x, 318., 20.], Way::Out, 26., 34., Rubber));
    }
    m.add(&block(-200., 548., -150., [44., 12., 30.], 5., MetalBare));
    m.add(&drum([-200., 566., -150.], Way::Up, 26., 12., Chrome));
    let water = [
        [-52., 650., -200.],
        [-92., 640., -250.],
        [-120., 560., -340.],
        [-124., 500., -426.],
    ];
    m.add(&hose(&water, 17., Rubber));
    m.add(&drum([-58., 648., -192.], Way::Out, 22., 26., MetalBare));
}

/// A rubber bush between two plates.
fn mount(at: V, half: V) -> Mesh {
    let (r, h) = (1e3 * half.x.min(half.z), 1e3 * half.y);
    let mid = [1e3 * at.x, 1e3 * at.y, -1e3 * at.z];
    let bush = [
        (-0.8 * h, 0.7 * r),
        (-0.4 * h, 0.95 * r),
        (0.4 * h, 0.95 * r),
        (0.8 * h, 0.7 * r),
    ];
    let mut m = turned(mid, Way::Up, &bush, Rubber);
    for s in [-1., 1.] {
        let plate = [mid[0], mid[1] + s * 0.86 * h, mid[2]];
        m.add(&block(
            plate[0],
            plate[1],
            plate[2],
            [r, 0.12 * h, r],
            2.,
            MetalBare,
        ));
    }
    m.add(&drum(mid, Way::Up, 2. * h, 0.22 * r, Chrome));
    m
}

/// The steering's rack in its tube, with a bellows at both ends, by its middle. The assembly's
/// block for it is as wide as the car and 13 cm thick, room for its rods too. This is its real
/// size, which is also what a crash has of it.
fn rack(mid: V) -> Mesh {
    const HALF: f64 = 300.;
    const LONG: f64 = 130.;
    let [x, h, d] = [1e3 * mid.x, 1e3 * mid.y, -1e3 * mid.z];
    let mut m = drum(
        [x, h, d],
        Way::Out,
        2. * (HALF - 0.9 * LONG),
        15.,
        MetalBare,
    );
    for s in [-1., 1.] {
        // The folds are smaller towards the rod.
        let fold = |k: usize| {
            let t = k as f64 / 16.;
            let wide = if k % 2 == 0 { 22. } else { 16. };
            (s * (HALF - LONG * t), wide * (0.72 + 0.28 * t))
        };
        let mut line: Vec<_> = (0..=16).map(fold).collect();
        if s > 0. {
            line.reverse();
        }
        m.add(&turned([x, h, d], Way::Out, &line, Rubber));
    }
    m.add(&drum([x - 90., h, d], Way::Out, 48., 21., MetalBare));
    m
}

/// The same thing closer to real, if it is one of these.
pub(super) fn drawn(key: &str, was: &Mesh) -> Option<Mesh> {
    let (lo, hi) = was.bbox();
    let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
    if key.starts_with("lump_") && key.contains("_mount") {
        return Some(mount(mid, half));
    }
    match key {
        "lump_battery" => {
            let mut m = battery();
            m.translate(mid);
            Some(m)
        }
        "lump_steering" => Some(rack(mid)),
        "lump_powertrain" => {
            let mut m = Mesh::new();
            for draw in [engine, manifolds, belt, gearbox] {
                draw(&mut m);
            }
            Some(m)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// Each is made of closed skins that look outwards, and stays inside the block that collides.
    #[test]
    fn inside_its_block() {
        let of = |lo: [f64; 3], hi: [f64; 3]| {
            let (lo, hi) = (V::from_array(lo), V::from_array(hi));
            crate::mesh::box_(0.5 * (lo + hi), 0.5 * (hi - lo), MetalBare, None)
        };
        // The midsize car's, and what of it a crash can touch, if that is less.
        let engine = of([-0.333, 0.196, -0.154], [0.328, 0.775, 0.45]);
        let battery = of([0.33, 0.572, 0.293], [0.58, 0.742, 0.495]);
        let rack = of([-0.698, 0.238, -0.246], [0.719, 0.37, -0.114]);
        let core = of([-0.302, 0.281, -0.202], [0.323, 0.326, -0.157]);
        let mount = of([0.1, 0.24, 0.43], [0.16, 0.3, 0.49]);
        for (key, was, touched) in [
            ("lump_powertrain", &engine, &engine),
            ("lump_battery", &battery, &battery),
            ("lump_steering", &rack, &core),
            ("lump_powertrain_mount0", &mount, &mount),
        ] {
            let m = drawn(key, was).unwrap();
            let ((lo, hi), (a, b)) = (touched.bbox(), m.bbox());
            let out = (lo - a).max(b - hi).max_element();
            assert!(out < 1e-3, "{key} is {:.1} mm outside: {a} {b}", 1e3 * out);
            let (mut edges, mut volume) = (BTreeMap::new(), 0.0);
            for t in m.triangles() {
                let [a, b, c] = t.map(|i| m.v[i as usize]);
                volume += a.dot(b.cross(c)) / 6.0;
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    *edges.entry((a.min(b), a.max(b))).or_insert(0) += if a < b { 1 } else { -1 };
                }
            }
            println!("{key}: {} triangles, {:.1} l", m.ntris(), 1e3 * volume);
            assert!(edges.values().all(|&e| e == 0) && volume > 0.0, "{key}");
        }
        assert!(drawn("lump_fuel", &of([0.; 3], [1.; 3])).is_none());
    }
}
