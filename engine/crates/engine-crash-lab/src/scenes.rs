//! Small violent scenes, for contact and for speed.

use engine_crash::{Material, Model};

/// A scene ready to run.
pub struct Scene {
    pub model: Model,
    /// Stop the presses once they are this close (m).
    pub press_gap: Option<f64>,
    /// How long it is worth watching (s).
    pub time: f64,
    pub title: String,
    pub note: &'static str,
}

pub const NAMES: [&str; 4] = ["tubes", "edges", "hoods", "stack"];

/// `v` is each side's own speed (m/s); `fine` divides every cell.
pub fn scene(name: &str, v: f64, fine: usize, material: Material) -> Scene {
    let mut m = Model::default();
    let mat = m.material(material);
    let parts = [m.part("left"), m.part("right")];
    let sides = [(-1.0, parts[0]), (1.0, parts[1])];
    let kmh = (v * 3.6).round();
    let (title, note) = match name {
        "tubes" => (
            "Steel tubes nose to nose",
            "Two square tubes of 1.2 mm mild steel, 300 mm wide, with 300 kg behind each.",
        ),
        "edges" => (
            "Sheets edge to edge",
            "Two 0.8 mm steel sheets thrown edge-on at each other, half a gauge out of line.",
        ),
        "hoods" => (
            "Hood over hood",
            "Two sloping 0.8 mm steel sheets meet edge first, 20 mm apart in height.",
        ),
        _ => (
            "Eight sheets in a press",
            "Eight loose 1 mm steel sheets squeezed flat between two presses.",
        ),
    };
    let mut out = Scene {
        model: Model::default(),
        press_gap: None,
        time: 0.03,
        title: format!("{title}, {kmh} + {kmh} km/h"),
        note,
    };
    let throw = |m: &mut Model, from: usize, v: [f64; 3]| {
        let n = m.points.len() as u32;
        m.set_velocity(from as u32..n, v);
    };
    match name {
        // Square tubes with 300 kg behind each, nose to nose, a little out of line.
        "tubes" => {
            // A third of a gauge out of flat, well within what a real tube is allowed.
            let bumps = 0.4e-3;
            for ((side, part), off) in sides.into_iter().zip([[0.0, 0.0], [0.013, 0.021]]) {
                let start = m.points.len();
                let (n, nz) = (4 * fine, 12 * fine);
                let ids = m.square_tube([off[0], off[1], 0.0], 0.3, 0.8, n, nz, 1.2e-3, mat, part);
                m.wave(&ids, [off[0], off[1], 0.0], 0.3, bumps);
                for &i in &ids {
                    let p = &mut m.points[i as usize];
                    // Along x, mirrored.
                    *p = [side * (p[2] + 0.05), p[1], p[0]];
                }
                for &i in &ids[nz * 4 * n..] {
                    m.lumps.push((i, 300.0 / (4 * n) as f64));
                }
                throw(&mut m, start, [-side * v, 0.0, 0.0]);
            }
        }
        // A sheet flying edge-on into another's edge, nearly in one plane.
        "edges" => {
            for ((side, part), y) in sides.into_iter().zip([0.0, 0.0004]) {
                let start = m.points.len();
                m.sheet(
                    [side * 0.05, y, 0.0],
                    [side * 0.8, 0.0, 0.0],
                    [0.0, 0.012, 0.8],
                    8 * fine,
                    8 * fine,
                    0.8e-3,
                    mat,
                    part,
                );
                throw(&mut m, start, [-side * v, 0.0, 0.0]);
            }
        }
        // Two sloping hoods sliding over each other.
        "hoods" => {
            for ((side, part), y) in sides.into_iter().zip([0.0, 0.02]) {
                let start = m.points.len();
                m.sheet(
                    [side * 0.05, y, 0.0],
                    [side * 1.0, 0.18, 0.05],
                    [0.0, 0.0, 1.2],
                    10 * fine,
                    10 * fine,
                    0.8e-3,
                    mat,
                    part,
                );
                throw(&mut m, start, [-side * v, 0.0, 0.0]);
            }
        }
        // Eight loose sheets squeezed flat between two presses.
        "stack" => {
            for k in 0..8 {
                let t = k as f64 * 0.37;
                let o = [
                    -0.3 + 0.01 * t.sin(),
                    k as f64 * 0.05 + 0.03,
                    -0.3 + 0.01 * t.cos(),
                ];
                m.sheet(
                    o,
                    [0.6, 0.02 * t.sin(), 0.0],
                    [0.0, 0.02 * t.cos(), 0.6],
                    6 * fine,
                    6 * fine,
                    1e-3,
                    mat,
                    parts[k % 2],
                );
            }
            let press = m.part("press");
            for (y, to) in [(-0.02, 1.0), (0.44, -1.0)] {
                let ids = m.sheet(
                    [-0.5, y, -0.5],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    2,
                    2,
                    2e-3,
                    mat,
                    press,
                );
                m.set_velocity(ids.iter().copied(), [0.0, to * v, 0.0]);
                m.fixed.extend(ids);
            }
            out.press_gap = Some(0.05);
            out.time = 0.04;
        }
        _ => panic!("no scene {name}: {NAMES:?}"),
    }
    out.model = m;
    out
}
