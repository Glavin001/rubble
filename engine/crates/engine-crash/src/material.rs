//! What a sheet or a member is made of. Real numbers only: nothing here is tuned to a crash.

use serde::{Deserialize, Serialize};

/// A strain rate acts over about this long (s), so that a wave's front does not switch it on
/// and off.
pub(crate) const SMOOTH: f32 = 20e-6;
/// The most that metal made softer for a step springs before it flows; true steel flows at a
/// hundredth of it. Metal crushed so small that the step cannot carry its strength within that is
/// weaker instead. Springing further it would hold energy like rubber, and a sheet squeezed
/// further than a third pushes back less and less, in the end not at all.
pub(crate) const SPRINGY: f32 = 1.0 / 3.0;
/// Points in a flow curve.
const N: usize = 33;
/// Plastic strain at the last point; the curve is flat past it.
const TOP: f32 = 1.5;

/// Yield stress against plastic strain, sampled evenly in √strain (steep near zero, where metal
/// hardens fastest), and how it rises with strain rate.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Flow {
    pub pa: Vec<f32>,
    /// Stress rises by the factor 1 + `rate` · ln(rate / 1 per second) above one a second.
    pub rate: f32,
}

impl Flow {
    /// Never yields.
    pub fn elastic() -> Self {
        Flow {
            pa: vec![f32::MAX; N],
            rate: 0.0,
        }
    }
    /// Yields at one stress and never hardens.
    pub fn perfect(yield_pa: f64) -> Self {
        Flow {
            pa: vec![yield_pa as f32; N],
            rate: 0.0,
        }
    }
    /// Swift hardening σ = K (ε₀ + ε)ⁿ through the yield stress and through the (engineering)
    /// ultimate, which a bar reaches where necking starts: true strain n, true stress UTS·eⁿ.
    pub fn swift(yield_pa: f64, ultimate_pa: f64, n: f64, rate: f64) -> Self {
        // K solves σ(n − ε₀) = UTS·e^(n − ε₀) with σ(0) = yield; a few fixed-point steps do.
        let mut e0 = 0.002;
        let mut k = 0.0;
        for _ in 0..50 {
            k = ultimate_pa * (n - e0_cap(e0, n)).exp() / n.powf(n);
            e0 = (yield_pa / k).powf(1.0 / n);
        }
        let pa = (0..N)
            .map(|i| (k * (e0 + strain(i) as f64).powf(n)) as f32)
            .collect();
        Flow {
            pa,
            rate: rate as f32,
        }
    }
    /// Yield stress at plastic strain `ep`, and its slope there.
    #[inline]
    pub fn at(&self, ep: f32) -> (f32, f32) {
        let s = (ep.max(0.0) / TOP).sqrt() * (N - 1) as f32;
        let i = (s as usize).min(N - 2);
        let (a, b) = (strain(i), strain(i + 1));
        let slope = (self.pa[i + 1] - self.pa[i]) / (b - a);
        if ep >= TOP {
            return (self.pa[N - 1], 0.0);
        }
        (self.pa[i] + slope * (ep - a), slope)
    }
    /// The factor a plastic strain rate (1/s) raises the yield stress by.
    #[inline]
    pub fn rate_factor(&self, per_s: f32) -> f32 {
        if self.rate == 0.0 || per_s <= 1.0 {
            1.0
        } else {
            1.0 + self.rate * per_s.ln()
        }
    }
}

fn e0_cap(e0: f64, n: f64) -> f64 {
    e0.min(0.9 * n)
}

fn strain(i: usize) -> f32 {
    let s = i as f32 / (N - 1) as f32;
    TOP * s * s
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Material {
    pub name: String,
    /// kg/m³
    pub density: f64,
    /// Young's modulus, Pa.
    pub e: f64,
    /// Poisson's ratio.
    pub nu: f64,
    pub flow: Flow,
    /// What is brittle breaks long before it would flow.
    #[serde(default)]
    pub breaks: Option<Breaks>,
    /// How far a sheet of it is drawn, kept from narrowing, before it necks (true strain): the
    /// exponent n of a metal's hardening. Then it tears ([`crate::tear`]). Nothing here: it never does.
    #[serde(default)]
    pub necks: Option<f64>,
}

/// How a sheet of something brittle breaks: at once, where its surface is pulled too hard.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Breaks {
    /// The pull it breaks at (Pa).
    pub pa: f64,
    /// What a layer in it goes on holding the pieces with (N for each metre across), and it stays
    /// one sheet. If there is none a whole pane falls to dice.
    pub film: f64,
}

impl Material {
    /// Steel of a yield and ultimate stress (Pa). The hardening exponent and the rate
    /// sensitivity follow the AISI/DOE high-rate tests of automotive grades: n 0.20 in mild
    /// steel falling to 0.08 in the strongest, and about 20 MPa more stress for every tenfold
    /// rate whatever the grade.
    pub fn steel(name: &str, yield_pa: f64, ultimate_pa: f64) -> Self {
        let n = (0.2 - (ultimate_pa - 300e6) / 1000e6 * 0.11).clamp(0.06, 0.22);
        let rate = 20e6 / std::f64::consts::LN_10 / (0.5 * (yield_pa + ultimate_pa));
        Material {
            name: name.into(),
            density: 7850.0,
            e: 210e9,
            nu: 0.3,
            flow: Flow::swift(yield_pa, ultimate_pa, n, rate),
            breaks: None,
            necks: Some(n),
        }
    }
    /// Mild steel, the usual body panel.
    pub fn mild() -> Self {
        Self::steel("mild steel", 180e6, 300e6)
    }
    /// 6000-series aluminium sheet.
    pub fn aluminium() -> Self {
        Material {
            name: "aluminium".into(),
            density: 2700.0,
            e: 70e9,
            nu: 0.33,
            flow: Flow::swift(140e6, 240e6, 0.22, 0.0),
            breaks: None,
            necks: Some(0.22),
        }
    }
    /// Vulcanised rubber: soft and fully elastic.
    pub fn rubber() -> Self {
        Material {
            name: "rubber".into(),
            density: 1100.0,
            e: 10e6,
            nu: 0.45,
            flow: Flow::elastic(),
            breaks: None,
            necks: None,
        }
    }
    /// Window glass that breaks as `breaks` says.
    fn glass(name: &str, breaks: Breaks) -> Self {
        Material {
            name: name.into(),
            density: 2500.0,
            e: 70e9,
            nu: 0.22,
            flow: Flow::elastic(),
            breaks: Some(breaks),
            necks: None,
        }
    }
    /// A windscreen: two sheets of glass and a layer of polyvinyl butyral between them. It cracks
    /// at 50 MPa, which is what fits heads thrown at real ones best (Peng and others 2013). The
    /// layer, 0.76 mm of it, yields at 8 to 19 MPa and breaks at 25 to 30 at the rates of a crash
    /// (Elkilani and others 2024), and only once it is more than twice as long: 20 MPa here.
    pub fn laminated() -> Self {
        let (pa, film) = (50e6, 20e6 * 0.76e-3);
        Self::glass("laminated glass", Breaks { pa, film })
    }
    /// A side or rear window. Quenching it leaves its surface squeezed by 90 to 150 MPa, and that
    /// has to be undone before it is pulled at all: 100 MPa more than plain glass. Once a crack is
    /// through that skin nothing stops it, and the pane is dice within a millisecond.
    pub fn tempered() -> Self {
        let (pa, film) = (150e6, 0.0);
        Self::glass("tempered glass", Breaks { pa, film })
    }
    /// The filled polypropylene of bumper covers and trim. A grade with 12 % of talc holds 22 MPa
    /// pulled at 2.5 1/s, and 20 between 8 and 12 % of strain; at 100 1/s it starts as high but
    /// takes up a third less by 10 % (Palička and others 2026), which is not followed here. One with
    /// 20 % of rubber as well parts at a true strain of 0.66 when it is pulled at 0.001 1/s and,
    /// by the law fitted to that and to slower and faster tests, at 0.23 at 1 1/s (Wang and others
    /// 2019). We found none pulled apart at a crash's rates, where it should be less still.
    pub fn plastic() -> Self {
        Material {
            name: "plastic".into(),
            density: 1050.0,
            e: 1.8e9,
            nu: 0.4,
            flow: Flow::perfect(25e6),
            breaks: None,
            necks: Some(0.23),
        }
    }
    /// Expanded polystyrene board (30 kg/m³): crushes at about 0.2 MPa and stays crushed.
    pub fn styrofoam() -> Self {
        Material {
            name: "styrofoam".into(),
            density: 30.0,
            e: 8e6,
            nu: 0.1,
            flow: Flow::perfect(0.2e6),
            breaks: None,
            necks: None,
        }
    }
    /// The stress to reckon folding work with: midway between yield and ultimate, as the tube
    /// tests behind the folding formulas do.
    pub fn folding(&self) -> f64 {
        let top = self
            .flow
            .pa
            .iter()
            .enumerate()
            .map(|(i, &s)| s as f64 * (-strain(i) as f64).exp())
            .fold(0.0, f64::max);
        0.5 * (self.flow.pa[0] as f64 + top)
    }
    /// The most a sheet of it holds when it is drawn and kept from narrowing, for its gauge as it
    /// was made (Pa).
    pub fn most_held(&self) -> f64 {
        let wide = 2.0 / 3f64.sqrt();
        let all = (0..500).map(|i| i as f64 * 2e-3);
        all.map(|e| wide * self.flow.at((wide * e) as f32).0 as f64 * (-e).exp())
            .fold(0.0, f64::max)
    }
    /// Speed of a stretching wave in a thin sheet (m/s).
    pub fn sheet_wave(&self) -> f64 {
        (self.e / (self.density * (1.0 - self.nu * self.nu))).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_steel_yields_and_peaks_where_its_grade_says() {
        for (y, u) in [(180e6, 300e6), (340e6, 450e6), (1000e6, 1400e6)] {
            let m = Material::steel("s", y, u);
            assert!((m.flow.at(0.0).0 as f64 / y - 1.0).abs() < 0.01);
            // Largest engineering stress along the curve: σ·e^(−ε).
            let peak = (0..4000)
                .map(|i| i as f32 * 1e-4)
                .map(|e| m.flow.at(e).0 * (-e).exp())
                .fold(0.0, f32::max);
            assert!((peak as f64 / u - 1.0).abs() < 0.03, "{y} {u}: {peak}");
        }
    }
}
