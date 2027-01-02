//! What is painted on the car: fields of colour, numbers and names. Each is a prism that cuts the
//! painted triangles along its sides, so an edge is as sharp as it is painted and the metal's own
//! shine goes on across it.

use super::art::{Corner, Face, Rgb};
use glam::DVec3;

/// All that is on the inner side of every plane (`n · p > d`) and faces as asked.
pub struct Field {
    pub planes: Vec<(DVec3, f64)>,
    pub face: Option<DVec3>,
    pub rgb: Rgb,
}

fn cut(f: &Face, n: DVec3, d: f64, inside: &mut Vec<Face>, outside: &mut Vec<Face>) {
    // Closer than this to the plane is on it, so that no sliver is cut off (m).
    const ON: f64 = 2e-6;
    let h = f.c.map(|c| {
        let h = n.dot(c.at) - d;
        if h.abs() < ON { 0.0 } else { h }
    });
    if h.iter().all(|h| *h >= 0.0) {
        inside.push(*f);
        return;
    }
    if h.iter().all(|h| *h <= 0.0) {
        outside.push(*f);
        return;
    }
    let mut sides: [Vec<Corner>; 2] = [Vec::new(), Vec::new()];
    for k in 0..3 {
        let (a, b, p, q) = (f.c[k], f.c[(k + 1) % 3], h[k], h[(k + 1) % 3]);
        if p >= 0.0 {
            sides[0].push(a);
        }
        if p <= 0.0 {
            sides[1].push(a);
        }
        if p * q < 0.0 {
            // The same from either end of an edge.
            let (a, b, p, q) = if p < 0.0 { (b, a, q, p) } else { (a, b, p, q) };
            let t = p / (p - q);
            let m = Corner { at: a.at.lerp(b.at, t), out: a.out.lerp(b.out, t).normalize_or(a.out) };
            sides.iter_mut().for_each(|s| s.push(m));
        }
    }
    for (s, to) in sides.iter().zip([inside, outside]) {
        for k in 2..s.len() {
            to.push(Face { c: [s[0], s[k - 1], s[k]], ..*f });
        }
    }
}

impl Field {
    pub fn paint(&self, all: Vec<Face>) -> Vec<Face> {
        let mut done = Vec::with_capacity(all.len());
        for f in all {
            let turned = self.face.is_some_and(|n| f.c.iter().map(|c| c.out.dot(n)).sum::<f64>() < 0.9);
            let off = |(n, d): &(DVec3, f64)| f.c.iter().all(|c| n.dot(c.at) <= *d);
            if turned || self.planes.iter().any(off) {
                done.push(f);
                continue;
            }
            let mut inside = vec![f];
            for &(n, d) in &self.planes {
                let mut next = Vec::new();
                inside.iter().for_each(|f| cut(f, n, d, &mut next, &mut done));
                inside = next;
            }
            done.extend(inside.into_iter().map(|f| Face { rgb: self.rgb, ..f }));
        }
        done
    }
}

/// Where something is painted: from where, which way is right and up, and which side it is on.
#[derive(Clone, Copy)]
pub struct Place {
    pub at: DVec3,
    pub right: DVec3,
    pub up: DVec3,
}

impl Place {
    /// On the car's side, as someone beside it reads: `z` and `y` of its middle.
    pub fn side(left: bool, z: f64, y: f64) -> Self {
        let s = if left { 1.0 } else { -1.0 };
        Place { at: DVec3::new(s, y, z), right: DVec3::Z * -s, up: DVec3::Y }
    }
    /// As someone ahead of the car reads it.
    pub fn ahead(x: f64, y: f64) -> Self {
        Place { at: DVec3::new(x, y, 2.0), right: DVec3::X, up: DVec3::Y }
    }
    pub fn above(x: f64, z: f64) -> Self {
        Place { at: DVec3::new(x, 1.0, z), right: DVec3::X, up: DVec3::NEG_Z }
    }
    pub fn behind(x: f64, y: f64) -> Self {
        Place { at: DVec3::new(x, y, -2.0), right: DVec3::NEG_X, up: DVec3::Y }
    }
    pub fn leaning(self, by: f64) -> Self {
        Place { up: self.up + self.right * by, ..self }
    }

    /// The field that a polygon makes, its corners in turn either way.
    pub fn shape(&self, of: &[[f64; 2]], rgb: Rgb) -> Field {
        let face = self.right.cross(self.up).normalize();
        let on = |p: &[f64; 2]| self.at + self.right * p[0] + self.up * p[1];
        let mid = of.iter().map(on).sum::<DVec3>() / of.len() as f64;
        let planes = (0..of.len()).map(|k| {
            let (a, b) = (on(&of[k]), on(&of[(k + 1) % of.len()]));
            let n = face.cross(b - a).normalize();
            if n.dot(mid - a) > 0.0 { (n, n.dot(a)) } else { (-n, -n.dot(a)) }
        });
        // This side of the car only.
        let middle = (face, -0.2);
        Field { planes: planes.chain([middle]).collect(), face: Some(face), rgb }
    }
    pub fn bar(&self, wide: f64, high: f64, rgb: Rgb) -> Field {
        let (w, h) = (0.5 * wide, 0.5 * high);
        self.shape(&[[-w, -h], [w, -h], [w, h], [-w, h]], rgb)
    }
    /// A line of letters about the middle, so high, with strokes of that share of its height.
    pub fn text(&self, line: &str, high: f64, bold: f64, rgb: Rgb) -> Vec<Field> {
        let gap = 0.20 + bold;
        let wide: f64 = line.chars().map(|c| width(c) + gap).sum::<f64>() - gap;
        let mut x = -0.5 * wide;
        let mut all = Vec::new();
        for c in line.chars() {
            for stroke in strokes(c) {
                for k in 1..stroke.len() {
                    let ends = [stroke[k - 1], stroke[k]].map(|p| {
                        // The strokes' edges are at the letter's height, not their middles.
                        [(x + p[0]) * high, (p[1] * (1.0 - bold) + 0.5 * bold - 0.5) * high]
                    });
                    all.push(self.stroke(ends, 0.5 * bold * high, rgb));
                }
            }
            x += width(c) + gap;
        }
        all
    }
    fn stroke(&self, [a, b]: [[f64; 2]; 2], r: f64, rgb: Rgb) -> Field {
        let d = [b[0] - a[0], b[1] - a[1]];
        let l = d[0].hypot(d[1]).max(1e-9);
        let (d, n) = ([d[0] / l * r, d[1] / l * r], [-d[1] / l * r, d[0] / l * r]);
        // Its ends are cut off half way, so that two meet in a corner.
        let e = 0.45;
        let at = |p: [f64; 2], s: f64, t: f64| [p[0] + d[0] * s + n[0] * t, p[1] + d[1] * s + n[1] * t];
        self.shape(&[at(a, -1.0, -e), at(a, -e, -1.0), at(b, e, -1.0), at(b, 1.0, -e), at(b, 1.0, e), at(b, e, 1.0), at(a, -e, 1.0), at(a, -1.0, e)], rgb)
    }
}

/// How wide a letter is, between the middles of its outer strokes, for a height of one.
fn width(c: char) -> f64 {
    match c {
        'I' | '1' | '.' | '!' => 0.0,
        ' ' => 0.12,
        '-' => 0.30,
        'M' | 'W' => 0.72,
        'L' | 'E' | 'F' | 'T' => 0.46,
        _ => 0.54,
    }
}

/// A letter as lines from point to point: square, with its corners cut.
fn strokes(c: char) -> Vec<Vec<[f64; 2]>> {
    let (w, k) = (width(c), 0.17);
    let v = |p: &[[f64; 2]]| p.to_vec();
    let ring = || v(&[[k, 0.0], [w - k, 0.0], [w, k], [w, 1.0 - k], [w - k, 1.0], [k, 1.0], [0.0, 1.0 - k], [0.0, k], [k, 0.0]]);
    let post = |x: f64| v(&[[x, 0.0], [x, 1.0]]);
    let bar = |y: f64| v(&[[0.0, y], [w, y]]);
    let bowl = |low: f64, high: f64| v(&[[0.0, low], [w - 0.13, low], [w, low + 0.13], [w, high - 0.13], [w - 0.13, high], [0.0, high]]);
    match c {
        'A' => vec![v(&[[0.0, 0.0], [0.0, 1.0 - k], [k, 1.0], [w - k, 1.0], [w, 1.0 - k], [w, 0.0]]), bar(0.42)],
        'B' => vec![post(0.0), bowl(0.0, 0.52), bowl(0.52, 1.0)],
        'C' => vec![v(&[[w, 0.76], [w, 1.0 - k], [w - k, 1.0], [k, 1.0], [0.0, 1.0 - k], [0.0, k], [k, 0.0], [w - k, 0.0], [w, k], [w, 0.24]])],
        'D' => vec![post(0.0), bowl(0.0, 1.0)],
        'E' => vec![v(&[[w, 0.0], [0.0, 0.0], [0.0, 1.0], [w, 1.0]]), v(&[[0.0, 0.5], [0.85 * w, 0.5]])],
        'F' => vec![v(&[[0.0, 0.0], [0.0, 1.0], [w, 1.0]]), v(&[[0.0, 0.5], [0.85 * w, 0.5]])],
        'G' => vec![v(&[[w, 0.80], [w - k, 1.0], [k, 1.0], [0.0, 1.0 - k], [0.0, k], [k, 0.0], [w - k, 0.0], [w, k], [w, 0.46], [0.5 * w, 0.46]])],
        'H' => vec![post(0.0), post(w), bar(0.5)],
        'I' | '1' => vec![post(0.0)],
        'K' => vec![post(0.0), v(&[[w, 1.0], [0.08, 0.5], [w, 0.0]])],
        'L' => vec![v(&[[0.0, 1.0], [0.0, 0.0], [w, 0.0]])],
        'M' => vec![v(&[[0.0, 0.0], [0.0, 1.0], [0.5 * w, 0.40], [w, 1.0], [w, 0.0]])],
        'N' => vec![v(&[[0.0, 0.0], [0.0, 1.0], [w, 0.0], [w, 1.0]])],
        'O' | '0' => vec![ring()],
        'P' => vec![post(0.0), bowl(0.45, 1.0)],
        'R' => vec![post(0.0), bowl(0.45, 1.0), v(&[[0.45 * w, 0.45], [w, 0.0]])],
        'S' => vec![v(&[[w, 0.80], [w - k, 1.0], [k, 1.0], [0.0, 1.0 - k], [0.0, 0.62], [0.13, 0.5], [w - 0.13, 0.5], [w, 0.38], [w, k], [w - k, 0.0], [k, 0.0], [0.0, 0.20]])],
        'T' => vec![v(&[[0.5 * w, 0.0], [0.5 * w, 1.0]]), bar(1.0)],
        'U' => vec![v(&[[0.0, 1.0], [0.0, k], [k, 0.0], [w - k, 0.0], [w, k], [w, 1.0]])],
        'V' => vec![v(&[[0.0, 1.0], [0.5 * w, 0.0], [w, 1.0]])],
        'W' => vec![v(&[[0.0, 1.0], [0.18, 0.0], [0.5 * w, 0.62], [w - 0.18, 0.0], [w, 1.0]])],
        'X' => vec![v(&[[0.0, 0.0], [w, 1.0]]), v(&[[0.0, 1.0], [w, 0.0]])],
        'Y' => vec![v(&[[0.0, 1.0], [0.5 * w, 0.5], [w, 1.0]]), v(&[[0.5 * w, 0.5], [0.5 * w, 0.0]])],
        '2' => vec![v(&[[0.0, 0.80], [k, 1.0], [w - k, 1.0], [w, 1.0 - k], [w, 0.60], [0.0, 0.14], [0.0, 0.0], [w, 0.0]])],
        '4' => vec![v(&[[0.75 * w, 0.0], [0.75 * w, 1.0], [0.0, 0.30], [w, 0.30]])],
        '5' => vec![v(&[[w, 1.0], [0.0, 1.0], [0.0, 0.56], [w - k, 0.60], [w, 0.60 - k], [w, k], [w - k, 0.0], [k, 0.0], [0.0, 0.16]])],
        '7' => vec![v(&[[0.0, 1.0], [w, 1.0], [0.35 * w, 0.0]])],
        '8' => vec![ring(), bar(0.52)],
        '-' => vec![bar(0.5)],
        '.' => vec![v(&[[0.0, 0.0], [0.0, 0.01]])],
        _ => Vec::new(),
    }
}
