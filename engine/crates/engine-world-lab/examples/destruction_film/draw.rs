//! A film of a recorded take.

use glam::{DQuat, DVec3};
use stress_ref::math::{Mat3, Vec3};
use stress_rubble::render::{material_color, material_surface, FfmpegSink, Overlay, Renderer, SHOT};

use super::take::{Recorded, Step};
use super::{takes, DT};

pub const SIZE: (u32, u32) = (1280, 720);

pub fn mat3(q: DQuat) -> Mat3 {
    let m = glam::DMat3::from_quat(q);
    Mat3 { m: std::array::from_fn(|r| std::array::from_fn(|c| m.col(c)[r])) }
}

/// Blue (unloaded) through green and yellow to red (at its strength), by the square root: a
/// building at rest uses a few hundredths of its strength.
pub fn heat(load: f32) -> [f32; 3] {
    const STOPS: [[f32; 3]; 5] = [[0.13, 0.20, 0.42], [0.10, 0.48, 0.62], [0.30, 0.68, 0.36], [0.95, 0.78, 0.22], [0.88, 0.16, 0.10]];
    let x = load.max(0.0).sqrt().min(1.0) * (STOPS.len() - 1) as f32;
    let i = (x as usize).min(STOPS.len() - 2);
    std::array::from_fn(|c| STOPS[i][c] + (STOPS[i + 1][c] - STOPS[i][c]) * (x - i as f32))
}

/// A body's transform in the stress frame (Z up).
pub fn pose(p: &[f32; 8]) -> (DVec3, DQuat) {
    let q = DQuat::from_xyzw(p[3] as f64, -p[5] as f64, p[4] as f64, p[6] as f64).normalize();
    (DVec3::from(super::from_world([p[0], p[1], p[2]])), q)
}

/// A take ready to draw: its pieces' meshes, and where each stands in its part.
pub struct Set {
    pub gpu: stress_gpu::gpu::Gpu,
    pub renderer: Renderer,
    pub take: takes::Take,
    rest: Vec<Vec<(DVec3, DQuat, [f32; 3], f32)>>,
    /// Per joint of every part its two pieces, counted over the parts.
    pub joints: Vec<[usize; 2]>,
}

/// Where something is drawn, its colour and its surface.
pub type Placed = Option<(DVec3, DQuat, [f32; 4])>;

impl Set {
    pub fn new(rec: &Recorded) -> anyhow::Result<Set> {
        let take = takes::take(&rec.name)?;
        let parts = take.parts.iter().map(|p| takes::load(&p.pack)).collect::<anyhow::Result<Vec<_>>>()?;

        // The meshes: every part's pieces about their own centres, where the part stands.
        let gpu = stress_gpu::gpu::Gpu::new().map_err(|e| anyhow::anyhow!(e))?;
        let mut meshes: Option<stress_ref::solver::ReferenceSolver> = None;
        let mut rest: Vec<Vec<(DVec3, DQuat, [f32; 3], f32)>> = Vec::new();
        let mut joints = Vec::new();
        for (p, l) in take.parts.iter().zip(&parts) {
            let world = stress_ref::world::World::new(&l.scene);
            let mut solver = world.solver;
            let mut of = Vec::new();
            let mut k = 0;
            for st in &solver.structures {
                for ch in &st.chunks {
                    let m = &ch.rotation.m;
                    let axes = DQuat::from_mat3(&glam::DMat3::from_cols_array_2d(&[[m[0][0], m[1][0], m[2][0]], [m[0][1], m[1][1], m[2][1]], [m[0][2], m[1][2], m[2][2]]]));
                    let centre = st.initial_position + ch.center;
                    of.push((DVec3::new(centre.x, centre.y, centre.z), axes, material_color(&ch.material), material_surface(&ch.material)));
                    k += 1;
                }
            }
            let first: usize = rest.iter().map(Vec::len).sum();
            let mut chunk = first;
            for st in &solver.structures {
                joints.extend(st.bonds.iter().map(|b| [chunk + b.geometry.a, chunk + b.geometry.b]));
                chunk += st.chunks.len();
            }
            anyhow::ensure!(k == l.desc.chunks.len(), "{:?}: {k} pieces drawn, {} in the World", p.pack, l.desc.chunks.len());
            // The asset's own frame against the scene's (a pack is placed on its middle).
            let off: Vec<DVec3> = of.iter().zip(&l.desc.chunks).map(|(s, c)| DVec3::from(super::from_world(c.pose.position)) - s.0).collect();
            let mean = off.iter().copied().sum::<DVec3>() / k as f64;
            let spread = off.iter().map(|o| (*o - mean).length()).fold(0.0, f64::max);
            anyhow::ensure!(spread < 1e-3, "{:?}: its pieces are {spread} m from where the World has them", p.pack);
            of.iter_mut().for_each(|s| s.0 += mean);
            rest.push(of);
            match &mut meshes {
                None => meshes = Some(solver),
                Some(m) => {
                    m.structures.append(&mut solver.structures);
                    m.chunks.append(&mut solver.chunks);
                }
            }
        }
        let mut meshes = meshes.expect("a part");
        meshes.bonds.clear();
        let shots: Vec<stress_ref::world::Impactor> = take
            .shots
            .iter()
            .map(|s| stress_ref::world::Impactor::from_desc(&s.desc(), &parts[0].scene))
            .collect();
        let renderer = Renderer::new(&gpu, &meshes, &shots, SIZE.0, SIZE.1);
        Ok(Set { gpu, renderer, take, rest, joints })
    }

    /// A step's poses: the pieces', then the shots'.
    pub fn place(&self, s: &Step, load_view: bool) -> Vec<Placed> {
        let mut out = Vec::new();
        for (p, (centre, axes, color, surface)) in s.pieces.iter().zip(self.rest.iter().flatten()) {
            let (x, q) = pose(p);
            let c = if load_view { heat(p[7]) } else { *color };
            out.push(Some((x + q * *centre, q * *axes, [c[0], c[1], c[2], if load_view { 1.0 } else { *surface }])));
        }
        out.extend(s.shots.iter().map(|p| {
            let (x, q) = pose(p);
            (p[7] != 0.0).then_some((x, q, if p[7] > 0.0 { SHOT } else { [0.42, 0.40, 0.37, 0.0] }))
        }));
        out
    }
}

pub fn draw(from: &str, to: &str, options: &[String]) -> anyhow::Result<()> {
    let value = |name: &str| options.iter().position(|o| o == name).and_then(|i| options.get(i + 1)).cloned();
    let view = value("--view");
    let (load_view, force_view) = (view.as_deref() == Some("load"), view.as_deref() == Some("forces"));
    let since: Option<usize> = value("--since").map(|v| v.parse()).transpose()?;
    let slow: usize = value("--slow").map_or(Ok(1), |v| v.parse())?;
    let still: Option<usize> = value("--still").map(|v| v.parse()).transpose()?;
    let range: Option<(usize, usize)> = value("--steps").map(|v| -> anyhow::Result<_> {
        let (a, b) = v.split_once(':').ok_or_else(|| anyhow::anyhow!("--steps FROM:TO"))?;
        Ok((a.parse()?, b.parse()?))
    })
    .transpose()?;
    let rec = Recorded::load(from)?;
    let mut set = Set::new(&rec)?;
    set.renderer.set_fx(&set.gpu, options.iter().any(|o| o == "--dust"));
    let (take, gpu, r) = (&set.take, &set.gpu, &set.renderer);
    let place = |s: &Step| set.place(s, load_view);
    let (first, last) = range.unwrap_or((0, rec.steps.len()));
    let last = last.min(rec.steps.len());
    let forces = force_view.then(|| super::forces::Forces::new(&rec, set.joints.clone(), since, first..last)).transpose()?;
    let mut film = still.is_none().then(|| FfmpegSink::new(std::path::Path::new(to), SIZE.0, SIZE.1, 60)).transpose()?;
    let mut before = place(&rec.steps[first]);
    for k in first..last {
        let s = &rec.steps[k];
        let now = place(s);
        for sub in 1..=slow {
            if still.is_some_and(|at| at != k || sub != slow) {
                continue;
            }
            let f = sub as f64 / slow as f64;
            let poses: Vec<Option<(Mat3, Vec3, [f32; 4])>> = before
                .iter()
                .zip(&now)
                .map(|(a, b)| {
                    let b = (*b)?;
                    let (x, q) = a.map_or((b.0, b.1), |a| (a.0.lerp(b.0, f), a.1.slerp(b.1, f)));
                    Some((mat3(q), Vec3::new(x.x, x.y, x.z), b.2))
                })
                .collect();
            let time = (k as f64 + f) * DT;
            r.set_fx_dt(DT / slow as f64);
            let camera = (take.camera)(time);
            let mut image = r.render_posed(gpu, &poses, &camera);
            let mut o = Overlay { rgba: &mut image, width: SIZE.0, height: SIZE.1 };
            if let Some(f) = &forces {
                f.draw(&mut o, &rec, k, &now, &camera);
            }
            caption(&mut o, take.title, s, time, slow, load_view);
            platform(&mut o, &rec.device);
            match &mut film {
                Some(f) => f.write(&image)?,
                None => save_png(to, &image)?,
            }
        }
        before = now;
    }
    if let Some(f) = film {
        f.finish()?;
    }
    println!("{to}: simulated on {}, drawn on {}", rec.device, set.gpu.device_line());
    Ok(())
}

/// What the World ran on, over the caption's bar: every film says it.
pub fn platform(o: &mut Overlay, device: &str) {
    let text = format!("simulated on {}", if device.is_empty() { "a platform its file does not name" } else { device });
    let (w, h) = (Overlay::text_width(&text, 1), o.height as i32);
    o.rect(0, h - 62, w + 28, 18, [10, 12, 16], 0.55);
    o.text(20, h - 57, 1, [200, 205, 210], &text);
}

fn caption(o: &mut Overlay, title: &str, s: &Step, time: f64, slow: usize, load_view: bool) {
    let (w, h) = (o.width as i32, o.height as i32);
    o.rect(0, h - 44, w, 44, [10, 12, 16], 0.55);
    o.text(20, h - 30, 2, [240, 240, 235], title);
    let speeds: Vec<String> = s.shots.iter().filter(|p| p[7] > 0.0).map(|p| format!("{:.1}", p[7])).collect();
    let mut right = format!("{} joints broken", s.broken);
    if !speeds.is_empty() {
        right = format!("ball {} m/s   {right}", speeds.join(" / "));
    }
    right += &format!("   {time:.2} s");
    if slow > 1 {
        right += &format!("   {slow}x slower");
    }
    o.text(w - 20 - Overlay::text_width(&right, 2), h - 30, 2, [240, 240, 235], &right);
    if load_view {
        o.rect(16, 16, 300, 52, [10, 12, 16], 0.55);
        o.text(26, 22, 2, [240, 240, 235], "load / strength");
        for x in 0..256 {
            let c = heat((x as f32 / 255.0).powi(2)).map(|c| (c * 255.0) as u8);
            o.rect(26 + x, 40, 1, 10, c, 1.0);
        }
        for (load, text) in [(0.0f32, "0"), (0.05, "5%"), (0.25, "25%"), (1.0, "100%")] {
            let x = 26 + (load.sqrt() * 255.0) as i32;
            o.text(if load == 1.0 { x - 22 } else { x }, 54, 1, [240, 240, 235], text);
        }
    }
}

pub fn save_png(path: &str, rgba: &[u8]) -> anyhow::Result<()> {
    use std::io::Write as _;
    let mut child = std::process::Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", &format!("{}x{}", SIZE.0, SIZE.1), "-i", "-", "-frames:v", "1", path])
        .stdin(std::process::Stdio::piped())
        .spawn()?;
    child.stdin.take().expect("ffmpeg's input").write_all(rgba)?;
    anyhow::ensure!(child.wait()?.success(), "ffmpeg");
    Ok(())
}
