//! Offline convergence diagnostic for the glazing launch. This is a
//! reduced model with independently assembled Hooke forces, a velocity
//! Verlet split and frictionless tip impacts inside the moving central
//! face. It omits all other collision pairs. Fine steps serve only to
//! verify the expected sequence. No release or World coverage here.
use super::*;
const TIP: usize = 9;
const N: usize = TIP + 5;
type Field = [DVec3; N];

struct Rig {
    p: Field,
    v: Field,
    inv: [f64; N],
    rest: Field,
    glass: [bool; 6],
    backing: bool,
    peak: [f64; 6],
}

impl Rig {
    fn new(backing: bool, phase: f64, angle: f64, m: f64) -> Self {
        let mut p = [DVec3::ZERO; N];
        let rot = glam::DQuat::from_rotation_z(angle);
        for (j, (r, shift)) in [(0.12, 0.), (0.30, 0.5), (0.24, 0.)]
            .into_iter()
            .enumerate()
        {
            for i in 0..3 {
                let ang = std::f64::consts::TAU * (i as f64 + shift) / 3.;
                p[3 * j + i] = rot * DVec3::new(r * ang.cos(), r * ang.sin(), 0.);
            }
        }
        let mut v = [DVec3::ZERO; N];
        let mut inv = [0.; N];
        inv[..3].fill(10.);
        inv[TIP] = 1. / m;
        inv[TIP + 1..].fill(4. / (0.5 - m));
        v[TIP..].fill(-5. * DVec3::Z);
        p[TIP] = DVec3::Z * (0.05 + phase * 0.0025);
        for (i, (x, y)) in [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .into_iter()
            .enumerate()
        {
            p[TIP + 1 + i] = p[TIP] + rot * DVec3::new(x * 0.05, y * 0.05, 0.1);
        }
        Self {
            p,
            v,
            inv,
            rest: p,
            glass: [true; 6],
            backing,
            peak: [0.; 6],
        }
    }
    fn kick(&mut self, h: f64) {
        let mut f = [DVec3::ZERO; N];
        let mut add = |a: usize, b: usize, k: f64, tie: Option<usize>| {
            let d = self.p[b] - self.p[a];
            let load = k * (d.length() - self.rest[b].distance(self.rest[a]));
            if let Some(i) = tie {
                if !self.glass[i] {
                    return;
                }
                self.peak[i] = self.peak[i].max(load.abs());
                if load.abs() > 300. {
                    self.glass[i] = false;
                    return;
                }
            }
            if k == 5000. {
                assert!(load.abs() < 250.);
            }
            let force = d.normalize() * load;
            f[a] += force;
            f[b] -= force;
        };
        for i in 0..3 {
            add(i, (i + 1) % 3, 2e5, None);
            add(i, i + 3, 2e5, Some(2 * i));
            add(i, 3 + (i + 2) % 3, 2e5, Some(2 * i + 1));
            if self.backing {
                add(i, i + 6, 5000., None);
            }
        }
        for i in TIP..N {
            for j in i + 1..N {
                add(i, j, if i == TIP { 3750. } else { 1e5 }, None);
            }
        }
        for (i, fi) in f.iter().enumerate() {
            if self.inv[i] > 0. {
                self.v[i] += h * (*fi * self.inv[i] - 9.807 * DVec3::Y);
            }
        }
    }
    fn normal(&self) -> DVec3 {
        (self.p[1] - self.p[0])
            .cross(self.p[2] - self.p[0])
            .normalize()
    }
    fn gap(&self) -> f64 {
        (self.p[TIP] - self.p[0]).dot(self.normal())
    }
    fn drift(&mut self, h: f64) {
        for i in 0..N {
            self.p[i] += self.v[i] * h;
        }
    }
    fn energy(&self) -> f64 {
        (0..N)
            .filter(|&i| self.inv[i] > 0.)
            .map(|i| 0.5 * self.v[i].length_squared() / self.inv[i])
            .sum()
    }
    fn fly(&mut self, h: f64) -> f64 {
        // Estimate the zero crossing by linearly interpolating the
        // signed distance over the free drift. Contact time converges
        // with step refinement. Use the face at the crossing.
        let d = self.gap();
        let at = |i: usize| self.p[i] + self.v[i] * h;
        let end = (at(TIP) - at(0)).dot((at(1) - at(0)).cross(at(2) - at(0)).normalize());
        if end > 0. {
            self.drift(h);
            return 0.;
        }
        let t = h * (d / (d - end)).clamp(0., 1.);
        self.drift(t);
        let n = self.normal();
        let pt = self.p[TIP];
        let mut w = [0.; N];
        for i in 0..3 {
            w[i] = -(self.p[(i + 1) % 3] - pt)
                .cross(self.p[(i + 2) % 3] - pt)
                .dot(n);
            assert!(w[i] < 0.);
        }
        let area = -w.iter().sum::<f64>();
        for a in &mut w[..3] {
            *a /= area;
        }
        w[TIP] = 1.;
        let u: f64 = (0..N).map(|i| w[i] * self.v[i].dot(n)).sum();
        let inv: f64 = (0..N).map(|i| w[i] * w[i] * self.inv[i]).sum();
        let energy = self.energy();
        let j = -2. * u / inv;
        assert!(j > 0.);
        for i in 0..N {
            self.v[i] += n * (j * w[i] * self.inv[i]);
        }
        assert!((self.energy() - energy).abs() < 1e-10);
        self.drift(h - t);
        j
    }
}
#[test]
#[ignore = "offline convergence diagnostic"]
fn convergence() {
    for mass in [0.005, 0.010] {
        convergence_at(mass);
    }
}

fn convergence_at(mass: f64) {
    for ratio in [16, 64] {
        let h = 0.0005 / ratio as f64;
        for film in [false, true] {
            for k in 0..8 {
                let mut rig = Rig::new(film, k as f64 / 8., k as f64 * 0.73, mass);
                let (mut release, mut separated, mut post, mut last) = (0., 0., 0., 0.);
                let mut ruptures = [0.; 6];
                for tick in 1..=180 * ratio {
                    rig.kick(h * 0.5);
                    let j = rig.fly(h);
                    rig.kick(h * 0.5);
                    let now = tick as f64 * h * 1000.;
                    for (i, r) in ruptures.iter_mut().enumerate() {
                        if !rig.glass[i] && *r == 0. {
                            *r = now;
                        }
                    }
                    if !rig.glass.contains(&true) {
                        if release == 0. {
                            release = now;
                        }
                        if rig.gap() > 0.003 && separated == 0. {
                            separated = now;
                        }
                        if j > 0.001 && separated > 0. {
                            post = now;
                        }
                    }
                    if j > 0.001 {
                        last = now;
                    }
                }
                let held: Vec<_> = (0..6)
                    .filter(|&i| rig.glass[i])
                    .map(|i| rig.peak[i])
                    .collect();
                assert!(held.is_empty() && release > 0. && separated >= release);
                assert!(!film || post > separated);
                println!("V6 ref {ratio}x {mass} kg film={film} k={k} release={release:.3} separated={separated:.3} post={post:.3} last={last:.3} held={held:.2?} ties={ruptures:.3?}");
            }
        }
    }
}
