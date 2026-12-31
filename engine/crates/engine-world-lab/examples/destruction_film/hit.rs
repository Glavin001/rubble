//! Inside a hit: the solver's own state of one step's strike window, every few substeps
//! (`World::film_stress_window`), and a film of it hundreds of times slower.

use glam::{DQuat, DVec3};
use stress_ref::math::{Mat3, Vec3};
use stress_rubble::render::{FfmpegSink, Overlay, SHOT};

use super::draw::{heat, mat3, Set, SIZE};
use super::take::Recorded;

/// The window at one time: x, y, z, turn (x, y, z, w) of each struck piece's displacement since
/// the step began, about its centre of mass; the joints; the shots.
#[derive(Clone, Debug, Default)]
pub struct Moment {
    pub time: f32,
    /// The piece (counted over the take's parts), its centre, its displacement and turn.
    pub pieces: Vec<([f32; 3], [f32; 3], [f32; 4])>,
    pub ids: Vec<u32>,
    /// Its two pieces (places in `pieces`), the force on the first (N), its load over its strength
    /// at the most so far, 1 once it has let go.
    pub joints: Vec<([u32; 2], [f32; 3], f32, u32)>,
    /// Per shot: its centre, displacement and speed (0: not in the hit).
    pub shots: Vec<([f32; 3], [f32; 3], f32)>,
}

#[derive(Clone, Debug, Default)]
pub struct Hit {
    pub step: usize,
    pub moments: Vec<Moment>,
}

fn put(out: &mut Vec<u8>, v: &[f32]) {
    out.extend_from_slice(bytemuck::cast_slice(v));
}

impl Hit {
    pub fn save(&self, path: &str) -> anyhow::Result<()> {
        let mut out = Vec::new();
        out.extend_from_slice(bytemuck::cast_slice(&[self.step as u32, self.moments.len() as u32]));
        for m in &self.moments {
            out.extend_from_slice(bytemuck::cast_slice(&[m.pieces.len() as u32, m.joints.len() as u32, m.shots.len() as u32]));
            put(&mut out, &[m.time]);
            out.extend_from_slice(bytemuck::cast_slice(&m.ids));
            for (c, u, q) in &m.pieces {
                [&c[..], &u[..], &q[..]].iter().for_each(|v| put(&mut out, v));
            }
            for (ab, f, load, broken) in &m.joints {
                out.extend_from_slice(bytemuck::cast_slice(ab));
                put(&mut out, f);
                put(&mut out, &[*load]);
                out.extend_from_slice(&broken.to_le_bytes());
            }
            for (c, u, v) in &m.shots {
                put(&mut out, c);
                put(&mut out, u);
                put(&mut out, &[*v]);
            }
        }
        Ok(engine_gpu_wait::write_file(path, out)?)
    }

    pub fn load(path: &str) -> anyhow::Result<Hit> {
        let all: Vec<u32> = bytemuck::pod_collect_to_vec(&std::fs::read(path)?);
        let mut at = 0;
        let mut u = || {
            at += 1;
            all[at - 1]
        };
        let (step, n) = (u() as usize, u() as usize);
        let mut moments = Vec::new();
        for _ in 0..n {
            let (pieces, joints, shots) = (u(), u(), u());
            let mut m = Moment { time: f32::from_bits(u()), ..Moment::default() };
            m.ids = (0..pieces).map(|_| u()).collect();
            m.pieces = (0..pieces).map(|_| ([0; 3].map(|_| f32::from_bits(u())), [0; 3].map(|_| f32::from_bits(u())), [0; 4].map(|_| f32::from_bits(u())))).collect();
            m.joints = (0..joints).map(|_| ([u(), u()], [0; 3].map(|_| f32::from_bits(u())), f32::from_bits(u()), u())).collect();
            m.shots = (0..shots).map(|_| ([0; 3].map(|_| f32::from_bits(u())), [0; 3].map(|_| f32::from_bits(u())), f32::from_bits(u()))).collect();
            moments.push(m);
        }
        Ok(Hit { step, moments })
    }
}

/// Where a moment has a shot, a piece: displaced from where the step began.
fn d3(v: [f32; 3]) -> DVec3 {
    DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64)
}

pub fn draw(from: &str, hit: &str, to: &str, options: &[String]) -> anyhow::Result<()> {
    let value = |name: &str| options.iter().position(|o| o == name).and_then(|i| options.get(i + 1)).cloned();
    let still: Option<usize> = value("--still").map(|v| v.parse()).transpose()?;
    // Pictures a moment, and how long the last one stays (s).
    let each: usize = value("--each").map_or(Ok(2), |v| v.parse())?;
    let rec = Recorded::load(from)?;
    let hit = Hit::load(hit)?;
    anyhow::ensure!(hit.step > 0 && !hit.moments.is_empty(), "nothing was struck in step {}", hit.step);
    let set = Set::new(&rec)?;
    let start = set.place(&rec.steps[hit.step - 1], false);
    let pieces: usize = rec.chunks.iter().sum::<u32>() as usize;
    let time0 = hit.step as f64 * super::DT;
    let camera = (set.take.inside)(time0);
    // The scale of the forces: a hundredth of the joints carry more, at the busiest moment.
    let mut most = 0.0f64;
    for m in &hit.moments {
        let mut f: Vec<f64> = m.joints.iter().filter(|j| j.3 == 0).map(|j| d3(j.1).length()).collect();
        f.sort_by(f64::total_cmp);
        most = most.max(f.get(f.len() * 99 / 100).copied().unwrap_or(0.0));
    }
    let span = hit.moments.last().expect("a moment").time as f64 - hit.moments[0].time as f64;
    let count = hit.moments.len();
    let slower = (count * each) as f64 / 60.0 / span;
    let mut film = still.is_none().then(|| FfmpegSink::new(std::path::Path::new(to), SIZE.0, SIZE.1, 60)).transpose()?;
    // When each joint let go.
    let mut let_go: std::collections::HashMap<[u32; 2], usize> = std::collections::HashMap::new();
    let mut lines: Vec<(f64, usize)> = Vec::new();
    for (k, m) in hit.moments.iter().enumerate() {
        for j in m.joints.iter().filter(|j| j.3 != 0) {
            let_go.entry([m.ids[j.0[0] as usize], m.ids[j.0[1] as usize]]).or_insert(k);
        }
        let speed = m.shots.iter().map(|s| s.2 as f64).fold(0.0, f64::max);
        lines.push((speed, let_go.values().filter(|&&at| at > 0 || k > 0).count()));
        if still.is_some_and(|s| s != k) {
            continue;
        }
        let mut poses = start.clone();
        let mut load = vec![0.0f32; m.pieces.len()];
        for j in m.joints.iter().filter(|j| j.3 == 0) {
            for p in j.0 {
                load[p as usize] = load[p as usize].max(j.2);
            }
        }
        let mut centres = Vec::new();
        for ((c, u, q), (&id, &l)) in m.pieces.iter().zip(m.ids.iter().zip(&load)) {
            let turn = DQuat::from_xyzw(q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64).normalize();
            let c = d3(*c);
            centres.push(c + d3(*u));
            let p = poses[id as usize].as_mut().expect("a piece");
            p.0 = c + d3(*u) + turn * (p.0 - c);
            p.1 = turn * p.1;
            let h = heat(l);
            p.2 = [h[0], h[1], h[2], 1.0];
        }
        for (s, slot) in m.shots.iter().zip(&mut poses[pieces..]) {
            if s.2 > 0.0 {
                *slot = Some((d3(s.0) + d3(s.1), slot.map_or(DQuat::IDENTITY, |p| p.1), SHOT));
            }
        }
        let drawn: Vec<Option<(Mat3, Vec3, [f32; 4])>> = poses.iter().map(|p| p.map(|(x, q, c)| (mat3(q), Vec3::new(x.x, x.y, x.z), c))).collect();
        let mut image = set.renderer.render_posed(&set.gpu, &drawn, &camera);
        let mut o = Overlay { rgba: &mut image, width: SIZE.0, height: SIZE.1 };
        let at = |p: DVec3| camera.project(Vec3::new(p.x, p.y, p.z), SIZE.0, SIZE.1);
        // The forces, the largest last: a line from piece to piece, wider the more it carries.
        let mut force: Vec<(f64, &([u32; 2], [f32; 3], f32, u32))> = m.joints.iter().filter(|j| j.3 == 0).map(|j| (d3(j.1).length() / most, j)).filter(|f| f.0 > 0.02).collect();
        force.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (f, j) in force {
            let (a, b) = (centres[j.0[0] as usize], centres[j.0[1] as usize]);
            if let (Some(a), Some(b)) = (at(a), at(b)) {
                // Pulled apart: warm; pressed or sheared: white.
                let along = d3(j.1).dot((centres[j.0[1] as usize] - centres[j.0[0] as usize]).normalize_or_zero());
                let color = if along > 0.5 * d3(j.1).length() { [255, 150, 60] } else { [255, 255, 255] };
                o.line((a.0, a.1), (b.0, b.1), 1.0 + 4.0 * f.min(1.5).sqrt(), color, (0.25 + 0.6 * f.min(1.0).sqrt()) as f32);
            }
        }
        for (ab, &when) in &let_go {
            let age = k - when;
            if age < 12 && (when > 0) {
                let place = |id: u32| poses[id as usize].map(|p| p.0);
                if let (Some(a), Some(b)) = (place(ab[0]), place(ab[1])) {
                    if let Some(p) = at(0.5 * (a + b)) {
                        o.line((p.0, p.1), (p.0 + 0.1, p.1), 7.0, [255, 60, 30], 0.8 * (1.0 - age as f32 / 12.0));
                    }
                }
            }
        }
        caption(&mut o, m, &lines, &hit, slower, most);
        super::draw::platform(&mut o, &rec.device);
        match &mut film {
            Some(f) => (0..if k + 1 == count { 60 } else { each }).try_for_each(|_| f.write(&image))?,
            None => super::draw::save_png(to, &image)?,
        }
    }
    if let Some(f) = film {
        f.finish()?;
    }
    println!("{to}: {count} moments over {:.2} ms, {slower:.0}x slower", span * 1e3);
    Ok(())
}

fn caption(o: &mut Overlay, m: &Moment, lines: &[(f64, usize)], hit: &Hit, slower: f64, most: f64) {
    const INK: [u8; 3] = [240, 240, 235];
    let (w, h) = (o.width as i32, o.height as i32);
    o.rect(0, h - 44, w, 44, [10, 12, 16], 0.55);
    o.text(20, h - 30, 2, INK, &format!("Inside one step of 16.67 ms: {:.2} ms since the touch", (m.time - hit.moments[0].time) * 1e3));
    let (speed, broken) = *lines.last().expect("this moment");
    let right = format!("ball {speed:.1} m/s   {broken} joints broken   {:.0}x slower", (slower / 10.0).round() * 10.0);
    o.text(w - 20 - Overlay::text_width(&right, 2), h - 30, 2, INK, &right);
    o.rect(16, 16, 330, 104, [10, 12, 16], 0.55);
    o.text(26, 24, 2, INK, "Pieces: load / strength");
    for x in 0..256 {
        let c = heat((x as f32 / 255.0).powi(2)).map(|c| (c * 255.0) as u8);
        o.rect(26 + x, 42, 1, 8, c, 1.0);
    }
    o.text(26, 54, 1, INK, "0      5%        25%                   100%");
    o.line((26.0, 76.0), (66.0, 76.0), 5.0, [255, 255, 255], 0.9);
    o.text(76, 72, 1, INK, &format!("force through a joint, {:.0} kN: pressed", most * 1e-3));
    o.line((26.0, 90.0), (66.0, 90.0), 5.0, [255, 150, 60], 0.9);
    o.text(76, 86, 1, INK, "the same, pulled apart");
    o.line((45.0, 105.0), (45.1, 105.0), 7.0, [255, 60, 30], 0.9);
    o.text(76, 101, 1, INK, "a joint that just let go");
    // The ball's speed and the joints broken, over the hit.
    let (x0, y0, gw, gh) = (w - 326, 16, 310, 120);
    o.rect(x0, y0, gw, gh, [10, 12, 16], 0.55);
    let fastest = lines.iter().map(|l| l.0).fold(1e-9, f64::max);
    let all = hit.moments.last().map_or(1, |m| m.joints.iter().filter(|j| j.3 != 0).count()).max(1) as f64;
    let n = hit.moments.len().max(2) - 1;
    let px = |k: usize| x0 as f64 + 10.0 + (gw - 20) as f64 * k as f64 / n as f64;
    let py = |v: f64| (y0 + gh - 10) as f64 - (gh - 44) as f64 * v.min(1.0);
    for k in 1..lines.len() {
        o.line((px(k - 1), py(lines[k - 1].0 / fastest)), (px(k), py(lines[k].0 / fastest)), 2.5, [120, 200, 255], 1.0);
        o.line((px(k - 1), py(lines[k - 1].1 as f64 / all)), (px(k), py(lines[k].1 as f64 / all)), 2.5, [255, 90, 60], 1.0);
    }
    o.text(x0 + 10, y0 + 8, 1, [120, 200, 255], &format!("ball: {speed:.1} m/s"));
    o.text(x0 + 10, y0 + 20, 1, [255, 90, 60], &format!("joints broken: {broken}"));
}

/// The recorder's side: the film of the step just taken.
pub fn record(w: &mut rubble::World, step: usize, placed: &[rubble::DestructibleId], chunks: &[u32], shots: &[Option<rubble::BodyId>]) -> anyhow::Result<Hit> {
    let film = w.stress_window_film()?;
    let mut first = Vec::new();
    let mut flat = 0;
    for (&d, &n) in placed.iter().zip(chunks) {
        first.push((w.stress_first_chunk(d)?, n, flat));
        flat += n;
    }
    let id = |chunk: u32| -> anyhow::Result<u32> {
        first.iter().find(|(f, n, _)| (*f..f + n).contains(&chunk)).map(|(f, _, flat)| chunk - f + flat).ok_or_else(|| anyhow::anyhow!("chunk {chunk} is no part's"))
    };
    let moments = film
        .iter()
        .map(|f| {
            Ok(Moment {
                time: f.time,
                ids: f.pieces.iter().map(|p| id(p.chunk)).collect::<anyhow::Result<_>>()?,
                pieces: f.pieces.iter().map(|p| (p.centre, p.motion.moved, p.motion.turned)).collect(),
                joints: f.joints.iter().map(|j| ([j.a, j.b], j.force, j.load, j.broken as u32)).collect(),
                shots: shots
                    .iter()
                    .map(|s| {
                        let hit = s.and_then(|b| f.strikers.iter().find(|k| k.body == b.index()));
                        hit.map_or(([0.0; 3], [0.0; 3], 0.0), |k| (k.centre, k.motion.moved, k.motion.velocity.iter().map(|v| v * v).sum::<f32>().sqrt()))
                    })
                    .collect(),
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(Hit { step, moments })
}
