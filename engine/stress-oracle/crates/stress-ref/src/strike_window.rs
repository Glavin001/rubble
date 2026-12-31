//! The strike window: a hit solved as the short explicit motion of the pieces it reaches.
//!
//! From the moment a striker touches a structure, a few milliseconds of the bonded pieces'
//! own dynamics decide what breaks: the contact force follows from the piece it presses on,
//! which follows from the bonds behind it as they soften and let go. The window integrates
//! exactly that and nothing else, starting from the standing solve's displacements
//! (`load_path.rs`), and hands back which bonds let go, every piece's momentum and the
//! striker's velocity. It only ever runs forwards.
//!
//! This is the reference's physics (joint.rs, world.rs) in the form a GPU kernel can take
//! in one or two short dispatches a substep, in 32-bit floats:
//! - no clusters, no split bookkeeping, no reductions: a bond follows its two pieces
//!   through finite rotations (its axes turn with their mean), so a fragment that flies off
//!   turning needs no frame of its own;
//! - a broken bond stays as the one-sided frictional contact between its two pieces, with
//!   the area they still share, so a struck piece keeps pushing on what is behind it;
//! - every force acts on both sides at one common point: linear and angular momentum are
//!   conserved to rounding, whatever the step.
//!
//! - pieces that never shared a bond meet where the rigid engine had them touching at the
//!   window's start ([`Touch`]); what comes to touch later is the next step's.
//!
//! What it leaves out, against the reference: strain-rate factors, rebar.

/// The scalar of the window: 32-bit, as on the GPU.
pub type F = f32;
pub type V = [F; 3];

#[inline]
fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn mul(a: V, s: F) -> V {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn dot(a: V, b: V) -> F {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross(a: V, b: V) -> V {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
fn norm(a: V) -> F {
    dot(a, a).sqrt()
}

/// A unit quaternion `[x, y, z, w]`.
pub type Q = [F; 4];
#[inline]
fn qv(q: Q) -> V {
    [q[0], q[1], q[2]]
}
#[inline]
fn qmul(a: Q, b: Q) -> Q {
    let (u, v) = (qv(a), qv(b));
    let c = cross(u, v);
    [a[3] * v[0] + b[3] * u[0] + c[0], a[3] * v[1] + b[3] * u[1] + c[1], a[3] * v[2] + b[3] * u[2] + c[2], a[3] * b[3] - dot(u, v)]
}
#[inline]
fn qnormalize(q: Q) -> Q {
    let n = 1.0 / (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    [q[0] * n, q[1] * n, q[2] * n, q[3] * n]
}
/// `(R(q) - 1) v`, without cancellation for a small turn.
#[inline]
fn turn_less(q: Q, v: V) -> V {
    let u = qv(q);
    let t = mul(cross(u, v), 2.0);
    add(mul(t, q[3]), cross(u, t))
}
#[inline]
fn turn(q: Q, v: V) -> V {
    add(v, turn_less(q, v))
}
#[inline]
fn conj(q: Q) -> Q {
    [-q[0], -q[1], -q[2], q[3]]
}
/// A rotation vector's quaternion (first order in the angle squared: the turn of a substep).
#[inline]
fn small_turn(w: V) -> Q {
    qnormalize([0.5 * w[0], 0.5 * w[1], 0.5 * w[2], 1.0])
}

/// A piece: what does not change in a window.
#[derive(Clone, Copy, Debug)]
pub struct Piece {
    /// Centre at rest, box half extents and box axes (columns) in the structure's frame.
    pub centre: V,
    pub half: V,
    pub axes: [V; 3],
    pub inv_mass: F,
    /// Inverse inertia about the box axes.
    pub inv_inertia: V,
    /// Plane-strain modulus (the contact with a striker).
    pub modulus: F,
}

impl Piece {
    /// A structure's chunk as the window takes it, its centre from `origin`; a supported one
    /// does not move.
    pub fn new(ch: &crate::structure::ChunkData, origin: crate::math::Vec3, stiffness_scale: f64) -> Piece {
        let v = |x: crate::math::Vec3| [x.x as F, x.y as F, x.z as F];
        let fixed = ch.support != crate::scene::Support::None;
        // The inertia about the box axes (its own axes for a box; the diagonal for a hull).
        let i = ch.rotation.transpose() * ch.inertia * ch.rotation;
        let inv = |k: usize| if fixed { 0.0 } else { (1.0 / i.col(k)[k]) as F };
        Piece {
            centre: v(origin + ch.center),
            half: v(ch.half_extents),
            axes: [v(ch.rotation.col(0)), v(ch.rotation.col(1)), v(ch.rotation.col(2))],
            inv_mass: if fixed { 0.0 } else { (1.0 / ch.mass) as F },
            inv_inertia: [inv(0), inv(1), inv(2)],
            modulus: (ch.youngs_modulus * stiffness_scale / (1.0 - ch.poisson_ratio * ch.poisson_ratio)) as F,
        }
    }
}

/// The contacts' dashpot over critical, from the scene's restitution.
pub fn contact_damping(restitution: f64) -> f64 {
    let l = restitution.max(1e-6).ln();
    -l / (std::f64::consts::PI.powi(2) + l * l).sqrt()
}

/// What a structure's window runs with: each chunk's inertia over its own, eased to hold a
/// substep of `target` s, and the substep that is then stable (s; before any safety).
pub fn tune(st: &crate::structure::Structure, stiffness_scale: f64, target: f64) -> (Vec<F>, f64) {
    let pieces: Vec<Piece> = st.chunks.iter().map(|c| Piece::new(c, crate::math::Vec3::ZERO, stiffness_scale)).collect();
    let ties = st.bonds.iter().map(|b| Tie::of(b, st, 0.0)).collect();
    let n = pieces.len();
    let own: Vec<F> = pieces.iter().map(|p| p.inv_mass).collect();
    let none = Striker { radius: 0.0, mass: 1.0, inertia: 1.0, modulus: 1.0, friction: 0.0, damping: 0.0, x: [0.0; 3], v: [0.0; 3], w: [0.0; 3], cube: None, q: [0.0, 0.0, 0.0, 1.0] };
    let mut w = Window::new(pieces, ties, vec![Motion::default(); n], vec![[0.0; 3]; n], none);
    w.ease(target);
    let stable = w.stable_step();
    (own.iter().zip(&w.pieces).map(|(m, p)| if p.inv_mass > 0.0 { m / p.inv_mass } else { 1.0 }).collect(), stable)
}

/// A piece's motion: displacement of the centre, turn, velocity and spin.
#[derive(Clone, Copy, Debug)]
pub struct Motion {
    pub u: V,
    pub q: Q,
    pub v: V,
    pub w: V,
}

impl Default for Motion {
    fn default() -> Motion {
        Motion { u: [0.0; 3], q: [0.0, 0.0, 0.0, 1.0], v: [0.0; 3], w: [0.0; 3] }
    }
}

/// A bond: what does not change in a window.
#[derive(Clone, Copy, Debug)]
pub struct Tie {
    pub a: u32,
    pub b: u32,
    /// The patch's centre from each piece's centre, its axes (two tangents, normal).
    pub ra: V,
    pub rb: V,
    pub axes: [V; 3],
    /// Shear, normal, bending about each tangent, torsion.
    pub ks: F,
    pub kn: F,
    pub kb: [F; 2],
    pub kt: F,
    /// Dashpot over stiffness (s).
    pub beta: F,
    pub area: F,
    pub width: [F; 2],
    /// Section moduli of bending about each tangent, and of torsion.
    pub section: [F; 2],
    pub torsion: F,
    pub tensile: F,
    pub compressive: F,
    pub cohesion: F,
    pub friction: F,
    pub shear_cap: F,
    pub g_tension: F,
    pub g_shear: F,
    pub g_compression: F,
    pub ductile: bool,
    /// Buckling load (infinite when the member is stocky).
    pub buckling: F,
    /// The contact's dashpot over critical once the bond is broken.
    pub loose_damping: F,
    /// The pair's reduced mass.
    pub m_red: F,
}

/// A bond's history.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tear {
    pub damage: F,
    pub crush: F,
    pub kappa: F,
    pub kappa_c: F,
    /// Friction slip of the cracked share (two tangents) and twist.
    pub slip: [F; 2],
    pub twist: F,
    /// The overlap the crushed joint left between its loose pieces.
    pub offset: F,
}

/// A rigid striker: a sphere, or a box.
#[derive(Clone, Copy, Debug)]
pub struct Striker {
    pub radius: F,
    pub mass: F,
    pub inertia: F,
    pub modulus: F,
    pub friction: F,
    /// Contact dashpot over critical.
    pub damping: F,
    pub x: V,
    pub v: V,
    pub w: V,
    /// A box (its half extents, axes, inverse mass and inertia, and modulus; `radius` and
    /// `inertia` unused) and its turn since the window's start.
    pub cube: Option<Piece>,
    pub q: Q,
}

/// A contact point between two pieces that share no bond in the window: the rigid engine's,
/// as it was at the window's start.
#[derive(Clone, Copy, Debug)]
pub struct Touch {
    pub a: u32,
    pub b: u32,
    /// The point from each piece's centre, and from `a`'s to `b`'s.
    pub ra: V,
    pub rb: V,
    pub gap: V,
    /// From `a` to `b`.
    pub normal: V,
    pub stiffness: F,
    pub friction: F,
    /// How far its pieces slide before the contact is gone.
    pub width: F,
    pub damping: F,
    /// The overlap that pushes nothing: what there was at the start, and no more than since.
    pub slack: F,
}

/// What one bond does over a substep: the force on piece `a` (minus on `b`) at the patch's
/// middle, and the couple on `a` (minus on `b`).
struct Pull {
    force: V,
    couple: V,
    /// The point of action from each piece's centre.
    from_a: V,
    from_b: V,
    /// Elastic energy the bond holds (J), at the substep's start.
    stored: F,
}

/// Damage at the failure index `k` with ductility `r` (joint.rs `damage_law`).
#[inline]
fn damage_at(ductile: bool, k: F, r: F) -> F {
    if k <= 1.0 {
        0.0
    } else if ductile {
        if k >= 0.5 * (r + 1.0) {
            1.0
        } else {
            1.0 - 1.0 / k
        }
    } else if r <= 1.0 {
        1.0
    } else {
        (r * (k - 1.0) / (k * (r - 1.0))).min(1.0)
    }
}

/// Loose contacts a piece is taken to be in at once, for the implicit contact's share of its
/// mass.
const LOOSE_SHARE: F = 2.0;

/// Gauss points of the cracked share's no-tension patch, in half widths: their two-point
/// rule carries the patch's area and second moments exactly when it is closed.
const GAUSS: F = 0.577_350_26;

/// One bond over a substep.
fn pull(t: &Tie, s: &mut Tear, ma: &Motion, mb: &Motion, dt: F) -> Pull {
    // The bond's axes turn with the mean of its pieces' turns.
    let q = qnormalize([ma.q[0] + mb.q[0], ma.q[1] + mb.q[1], ma.q[2] + mb.q[2], ma.q[3] + mb.q[3]]);
    let e = [turn(q, t.axes[0]), turn(q, t.axes[1]), turn(q, t.axes[2])];
    let (pa, pb) = (turn(ma.q, t.ra), turn(mb.q, t.rb));
    let gap = sub(add(mb.u, turn_less(mb.q, t.rb)), add(ma.u, turn_less(ma.q, t.ra)));
    let rel = qmul(mb.q, conj(ma.q));
    let phi = mul(qv(rel), if rel[3] < 0.0 { -2.0 } else { 2.0 });
    let d = [dot(e[0], gap), dot(e[1], gap), dot(e[2], gap)];
    let a = [dot(e[0], phi), dot(e[1], phi), dot(e[2], phi)];
    // The common point: both patches' centres are half the gap away.
    let (from_a, from_b) = (add(pa, mul(gap, 0.5)), sub(pb, mul(gap, 0.5)));
    let rate = sub(add(mb.v, cross(mb.w, from_b)), add(ma.v, cross(ma.w, from_a)));
    let spin = sub(mb.w, ma.w);
    let dr = [dot(e[0], rate), dot(e[1], rate), dot(e[2], rate)];
    let ar = [dot(e[0], spin), dot(e[1], spin), dot(e[2], spin)];

    // The undamaged forces and their indices (joint.rs `stress_measures`, `failure_indices`).
    let n = t.kn * d[2];
    let (v1, v2) = (t.ks * d[0], t.ks * d[1]);
    let (m1, m2, mt) = (t.kb[0] * a[0], t.kb[1] * a[1], t.kt * a[2]);
    let mut out_n = 0.0;
    let (mut out_v, mut out_m, mut out_t) = ([0.0 as F; 2], [0.0 as F; 2], 0.0);
    let intact = s.damage < 1.0;
    if !intact {
        // The overlap that pushes nothing: the deepest corner's (`GAUSS`), the pieces being
        // tilted on each other as well as pressed.
        let tilt = 0.5 * GAUSS * (a[0].abs() * t.width[1] + a[1].abs() * t.width[0]);
        s.offset = s.offset.min((tilt - d[2]).max(0.0));
    }
    let mut cracked = [0.0 as F; 3]; // the patch's normal force and moments
    // The share of the patch the pieces still face each other over (1 while bonded).
    let share = if intact { 1.0 } else { ((1.0 - d[0].abs() / t.width[0]).max(0.0) * (1.0 - d[1].abs() / t.width[1]).max(0.0)).min(1.0) };
    let patch = |crush: F, rest: F| -> [F; 3] {
        let k = 0.25 * t.kn * (1.0 - crush) * share;
        let (g1, g2) = (0.5 * GAUSS * t.width[0], 0.5 * GAUSS * t.width[1]);
        let mut p = [0.0 as F; 3];
        for (s1, s2) in [(-g1, -g2), (g1, -g2), (-g1, g2), (g1, g2)] {
            let open = d[2] + rest + a[0] * s2 - a[1] * s1;
            if open < 0.0 {
                p[0] += k * open;
                p[1] += k * open * s2;
                p[2] -= k * open * s1;
            }
        }
        p
    };
    if s.damage > 0.0 && intact {
        cracked = patch(s.crush, 0.0);
    }
    if intact {
        let axial = n / t.area;
        let bending = m1.abs() / t.section[0] + m2.abs() / t.section[1];
        if intact {
            let shear = (v1 * v1 + v2 * v2).sqrt() / t.area + mt.abs() / t.torsion;
            let tension = (axial + bending) / t.tensile;
            let tau = (t.cohesion + t.friction * (-axial).max(0.0)).min(t.shear_cap);
            let shear = shear / tau;
            let (k, g) = if tension >= shear { (tension, t.g_tension) } else { (shear, t.g_shear) };
            if k > s.kappa {
                if k > 1.0 {
                    let psi = 0.5 * (t.ks * (d[0] * d[0] + d[1] * d[1]) + t.kb[0] * a[0] * a[0] + t.kb[1] * a[1] * a[1] + t.kt * a[2] * a[2] + if d[2] > 0.0 { t.kn * d[2] * d[2] } else { 0.0 });
                    if psi > 0.0 {
                        let r = g * t.area * k * k / psi;
                        s.damage = damage_at(t.ductile, k, r).max(s.damage);
                    }
                }
                s.kappa = k;
            }
        }
        if n < 0.0 {
            // Crushing, on what the joint really transmits.
            let keep = 1.0 - s.damage;
            let (c1, c2) = (m1 * keep + cracked[1] * s.damage, m2 * keep + cracked[2] * s.damage);
            let press = (-axial + c1.abs() / t.section[0] + c2.abs() / t.section[1]) / t.compressive;
            let buckle = -n / t.buckling;
            let k = press.max(buckle);
            if k > s.kappa_c {
                if k > 1.0 {
                    let psi = 0.5 * t.kn * d[2] * d[2];
                    let r = t.g_compression * t.area * k * k / psi;
                    s.crush = damage_at(t.ductile || buckle > press, k, r).max(s.crush);
                    if s.crush >= 1.0 {
                        s.damage = 1.0;
                    }
                }
                s.kappa_c = k;
            }
        }
    }
    if intact && s.damage >= 1.0 {
        // What was crushed stays crushed; from here the pieces meet at full stiffness. The
        // force goes on from where the crushed joint left it.
        s.offset = s.crush * (-d[2]).max(0.0);
        s.crush = 0.0;
    }
    let keep = 1.0 - s.damage;
    let mut stored = 0.0;
    if keep > 0.0 {
        // The intact share, with its dashpot.
        let kn = if d[2] > 0.0 { t.kn } else { t.kn * (1.0 - s.crush) };
        let b = t.beta;
        out_n += keep * kn * (d[2] + b * dr[2]);
        out_v[0] += keep * t.ks * (d[0] + b * dr[0]);
        out_v[1] += keep * t.ks * (d[1] + b * dr[1]);
        out_m[0] += keep * t.kb[0] * (a[0] + b * ar[0]);
        out_m[1] += keep * t.kb[1] * (a[1] + b * ar[1]);
        out_t += keep * t.kt * (a[2] + b * ar[2]);
        stored += 0.5 * keep * (kn * d[2] * d[2] + t.ks * (d[0] * d[0] + d[1] * d[1]) + t.kb[0] * a[0] * a[0] + t.kb[1] * a[1] * a[1] + t.kt * a[2] * a[2]);
    }
    if s.damage > 0.0 {
        // The cracked share: the no-tension patch, Coulomb sliding and twisting on it.
        let rest = s.offset;
        let mut p = patch(s.crush, rest);
        let k = 0.25 * t.kn * (1.0 - s.crush) * share;
        let (g1, g2) = (0.5 * GAUSS * t.width[0], 0.5 * GAUSS * t.width[1]);
        let mut ease = 1.0;
        if !intact {
            // Loose pieces knocking: each quarter of the patch a spring and dashpot taken at
            // the substep's end, never pulling. The pair's mass is shared with whatever else
            // knocks the two pieces (`LOOSE_SHARE`), so the contact adds nothing the bonds'
            // own step cannot carry.
            let c = 2.0 * t.loose_damping * (4.0 * k * t.m_red).sqrt() * 0.25;
            let stiff = k * dt + c;
            ease = 1.0 / (1.0 + 4.0 * stiff * dt * LOOSE_SHARE / t.m_red);
            p = [0.0; 3];
            for (s1, s2) in [(-g1, -g2), (g1, -g2), (-g1, g2), (g1, g2)] {
                let open = d[2] + rest + a[0] * s2 - a[1] * s1;
                if open < 0.0 {
                    let f = ((k * open + stiff * (dr[2] + ar[0] * s2 - ar[1] * s1)) * ease).min(0.0);
                    p[0] += f;
                    p[1] += f * s2;
                    p[2] -= f * s1;
                }
            }
        }
        for (s1, s2) in [(-g1, -g2), (g1, -g2), (-g1, g2), (g1, g2)] {
            stored += s.damage * 0.5 * k * ease * (d[2] + rest + a[0] * s2 - a[1] * s1).min(0.0).powi(2);
        }
        let hold = -p[0] * t.friction;
        if !intact {
            // Coulomb drag at the sliding speed: loose pieces keep no friction spring.
            let sp = (dr[0] * dr[0] + dr[1] * dr[1]).sqrt();
            let f = hold.min((0.1 * t.m_red / dt).min(hold / SLIDE_SPEED) * sp);
            if sp > 0.0 {
                out_v[0] += f * dr[0] / sp;
                out_v[1] += f * dr[1] / sp;
            }
            s.slip = [d[0], d[1]];
            s.twist = a[2];
        }
        let hold = if intact { hold } else { 0.0 };
        let (f1, f2) = (t.ks * (d[0] - s.slip[0]), t.ks * (d[1] - s.slip[1]));
        let f = (f1 * f1 + f2 * f2).sqrt();
        let (f1, f2) = if f > hold {
            let g = hold / f;
            let (h1, h2) = (f1 * g, f2 * g);
            s.slip = [d[0] - h1 / t.ks, d[1] - h2 / t.ks];
            (h1, h2)
        } else {
            (f1, f2)
        };
        let grip = hold * (t.width[0] + t.width[1]) / 6.0;
        let ft = t.kt * (a[2] - s.twist);
        let ft = if ft.abs() > grip {
            let h = grip * ft.signum();
            s.twist = a[2] - h / t.kt;
            h
        } else {
            ft
        };
        let g = s.damage;
        stored += 0.5 * g * ((f1 * f1 + f2 * f2) / t.ks + ft * ft / t.kt);
        out_n += g * p[0];
        out_v[0] += g * f1;
        out_v[1] += g * f2;
        out_m[0] += g * p[1];
        out_m[1] += g * p[2];
        out_t += g * ft;
    }
    Pull {
        force: add(add(mul(e[0], out_v[0]), mul(e[1], out_v[1])), mul(e[2], out_n)),
        couple: add(add(mul(e[0], out_m[0]), mul(e[1], out_m[1])), mul(e[2], out_t)),
        from_a,
        from_b,
        stored,
    }
}

/// The regularised friction's sliding speed (world.rs `FRICTION_REGULARIZATION`).
const SLIDE_SPEED: F = 1e-3;

/// The force of a spring `k` and dashpot `c` pressed `x` deep and going deeper at `v`, over a
/// substep `h` that moves by its end's velocity, between bodies that give `light` (velocity per
/// impulse): the one that puts the pair where the motion itself would be at the substep's end
/// (`x'' = -light (k x + c x')`), however few substeps its oscillation takes.
fn spring(k: F, c: F, x: F, v: F, light: F, h: F) -> F {
    let s = 0.5 * c * light * h;
    let e = (-s).exp();
    let w2 = k * light * h * h - s * s;
    // 1 + e^2 - 2 e cos(w): what is left of the depth's own pull, without cancelling.
    let turn = if w2 >= 0.0 { let q = (0.5 * w2.sqrt()).sin(); 4.0 * e * q * q } else { let q = (0.5 * (-w2).sqrt()).sinh(); -4.0 * e * q * q };
    let pull = (1.0 - e) * (1.0 - e) + turn;
    ((pull / h * x + (1.0 - e * e) * v) / (light * h)).max(0.0)
}

/// The striker against a piece's box: the force on the piece and the point it acts at, from
/// `slack` deep on (the overlap it started with). `deepest`: how deep it is.
fn press(p: &Piece, m: &Motion, k: &Striker, dt: F, slack: F, deepest: &mut F) -> Option<(V, V, F)> {
    let reach = k.radius + norm(p.half);
    let r = sub(k.x, add(p.centre, m.u));
    if dot(r, r) >= reach * reach {
        return None;
    }
    // The striker's centre in the box's frame.
    let back = turn(conj(m.q), r);
    let l = [dot(p.axes[0], back), dot(p.axes[1], back), dot(p.axes[2], back)];
    let c = [l[0].clamp(-p.half[0], p.half[0]), l[1].clamp(-p.half[1], p.half[1]), l[2].clamp(-p.half[2], p.half[2])];
    let o = sub(l, c);
    let dist = norm(o);
    let (out, depth, at) = if dist > 1e-9 {
        if dist >= k.radius {
            return None;
        }
        (mul(o, 1.0 / dist), k.radius - dist, c)
    } else {
        // The centre is inside: out through the nearest face.
        let f = (0..3).min_by(|&i, &j| (p.half[i] - l[i].abs()).total_cmp(&(p.half[j] - l[j].abs()))).unwrap();
        let mut o = [0.0; 3];
        o[f] = if l[f] < 0.0 { -1.0 } else { 1.0 };
        let inside = p.half[f] - l[f].abs();
        (o, k.radius + inside, l)
    };
    *deepest = depth;
    if depth <= slack {
        return None;
    }
    let depth = depth - slack;
    let world = |v: V| turn(m.q, add(add(mul(p.axes[0], v[0]), mul(p.axes[1], v[1])), mul(p.axes[2], v[2])));
    // Stiffness of the two half-thicknesses along the line of centres (`contact_stiffness`).
    let dir = mul(l, 1.0 / norm(l).max(1e-9));
    let (mut h, mut area) = (0.0, 0.0);
    for i in 0..3 {
        h += dir[i].abs() * p.half[i];
        area += dir[i].abs() * 4.0 * p.half[(i + 1) % 3] * p.half[(i + 2) % 3];
    }
    // The sphere as its bounding cube along the world axes, as the reference takes it.
    let dw = mul(r, 1.0 / norm(r).max(1e-9));
    let s = dw[0].abs() + dw[1].abs() + dw[2].abs();
    let area = area.min(4.0 * k.radius * k.radius * s);
    let kc = area / (h / p.modulus + s * k.radius / k.modulus);
    let normal = mul(world(out), -1.0);
    let point = world(at);
    let arm = sub(point, r);
    let m_red = 1.0 / (p.inv_mass + 1.0 / k.mass);
    // What the contact really moves: each body turns about its centre too.
    let c1 = turn(conj(m.q), cross(point, normal));
    let c2 = cross(arm, normal);
    let light: F = (0..3).map(|i| dot(p.axes[i], c1).powi(2) * p.inv_inertia[i]).sum::<F>() + dot(c2, c2) / k.inertia + p.inv_mass + 1.0 / k.mass;
    let rel = sub(add(m.v, cross(m.w, point)), add(k.v, cross(k.w, arm)));
    let vn = dot(rel, normal);
    let c_max = m_red / dt;
    let damp = 2.0 * k.damping * (kc * m_red).sqrt();
    let f = spring(kc, damp, depth, -vn, light, dt);
    let slide = sub(rel, mul(normal, vn));
    let speed = norm(slide);
    let hold = (k.friction * f).min((0.25 * c_max).min(k.friction * f / SLIDE_SPEED) * speed);
    let drag = if speed > 0.0 { mul(slide, -hold / speed) } else { [0.0; 3] };
    Some((add(mul(normal, f), drag), point, 0.5 * kc * depth * depth))
}

/// `press` for a box: the corners and face centres of each inside the other push out through its
/// nearest face (contact.rs `points_inside`, as the reference takes its box impactors). The
/// force on the piece, its couples about the piece's centre and the striker's, and the energy
/// held.
fn press_box(p: &Piece, m: &Motion, k: &Striker, c: &Piece, dt: F, slack: F, deepest: &mut F) -> Option<(V, V, V, F)> {
    let pc = add(p.centre, m.u);
    let d = sub(k.x, pc);
    let reach = norm(p.half) + norm(c.half);
    if dot(d, d) >= reach * reach {
        return None;
    }
    let (xp, xc) = (p.axes.map(|x| turn(m.q, x)), c.axes.map(|x| turn(k.q, x)));
    let mut hits: Vec<(V, V, F)> = Vec::new();
    for i in 0..28 {
        let ((h, x, at), (h2, x2, at2), side) = if i < 14 { ((p.half, &xp, pc), (c.half, &xc, k.x), 1.0) } else { ((c.half, &xc, k.x), (p.half, &xp, pc), -1.0) };
        let l = sample(h, i % 14);
        let q = add(at, add(add(mul(x[0], l[0]), mul(x[1], l[1])), mul(x[2], l[2])));
        let r = sub(q, at2);
        let l2 = [0, 1, 2].map(|a| dot(x2[a], r));
        let room = [0, 1, 2].map(|a| h2[a] - l2[a].abs());
        let a = (0..3).min_by(|&i, &j| room[i].total_cmp(&room[j])).unwrap();
        if room[a] <= 0.0 {
            continue;
        }
        *deepest = deepest.max(room[a]);
        if room[a] > slack {
            hits.push((q, mul(x2[a], side * l2[a].signum()), room[a] - slack));
        }
    }
    if hits.is_empty() {
        return None;
    }
    let line = mul(d, 1.0 / norm(d).max(1e-9));
    let face = |p: &Piece, x: &[V; 3]| {
        let c = [0, 1, 2].map(|k| dot(x[k], line).abs());
        ((0..3).map(|i| c[i] * p.half[i]).sum::<F>(), (0..3).map(|i| c[i] * 4.0 * p.half[(i + 1) % 3] * p.half[(i + 2) % 3]).sum::<F>())
    };
    let ((tp, ap), (tc, ac)) = (face(p, &xp), face(c, &xc));
    let stiff = ap.min(ac) / (tp / p.modulus + tc / c.modulus) / (hits.len().max(10) as F);
    let own = Motion { q: k.q, ..Motion::default() };
    let (mut force, mut on_p, mut on_k, mut held) = ([0.0; 3], [0.0; 3], [0.0; 3], 0.0);
    for (q, n, depth) in &hits {
        let (rp, rk) = (sub(*q, pc), sub(*q, k.x));
        let light = lightness(p, m, rp, *n) + lightness(c, &own, rk, *n);
        // The points that push move the pair together.
        let split = hits.len() as F * light;
        let rate = sub(add(m.v, cross(m.w, rp)), add(k.v, cross(k.w, rk)));
        let vn = dot(rate, *n);
        let f = spring(stiff, 2.0 * k.damping * (stiff / light).sqrt(), *depth, -vn, split, dt);
        let slide = sub(rate, mul(*n, vn));
        let speed = norm(slide);
        let hold = (k.friction * f).min((0.4 / (dt * split)).min(k.friction * f / SLIDE_SPEED) * speed);
        let drag = if speed > 0.0 { mul(slide, -hold / speed) } else { [0.0; 3] };
        let f = add(mul(*n, f), drag);
        force = add(force, f);
        on_p = add(on_p, cross(rp, f));
        on_k = add(on_k, cross(rk, f));
        held += 0.5 * stiff * depth * depth;
    }
    Some((force, on_p, on_k, held))
}

/// `n I^-1 n` of a piece, for a push along `n` at `arm` from its centre.
fn lightness(p: &Piece, m: &Motion, arm: V, n: V) -> F {
    let c = turn(conj(m.q), cross(arm, n));
    p.inv_mass + (0..3).map(|i| dot(p.axes[i], c).powi(2) * p.inv_inertia[i]).sum::<F>()
}

/// A contact over a substep: a spring and dashpot along the normal at the substep's end, from
/// its slack on, and Coulomb drag. The force on `a` (minus on `b`) and where it acts on each.
/// `shares`: over how many contacts each piece's mass is shared (each acts knowing nothing of
/// the others: together they must not turn a piece back faster than it came).
fn meet(t: &mut Touch, pieces: (&Piece, &Piece), motions: (&Motion, &Motion), shares: (F, F), dt: F) -> Option<(V, V, V)> {
    let (ma, mb) = motions;
    let (la, lb) = (turn_less(ma.q, t.ra), turn_less(mb.q, t.rb));
    let moved = sub(add(mb.u, lb), add(ma.u, la));
    let gap = add(t.gap, moved);
    let depth = (-dot(gap, t.normal)).max(0.0);
    t.slack = t.slack.min(depth);
    let share = (1.0 - norm(sub(gap, mul(t.normal, dot(gap, t.normal)))) / t.width).max(0.0);
    let (from_a, from_b, k) = (add(add(t.ra, la), mul(gap, 0.5)), sub(add(t.rb, lb), mul(gap, 0.5)), t.stiffness * share);
    if depth <= t.slack || k <= 0.0 {
        return None;
    }
    let rate = sub(add(mb.v, cross(mb.w, from_b)), add(ma.v, cross(ma.w, from_a)));
    let vn = dot(rate, t.normal);
    let (a, b) = (lightness(pieces.0, ma, from_a, t.normal), lightness(pieces.1, mb, from_b, t.normal));
    if a + b <= 0.0 {
        return None;
    }
    let split = a * shares.0 + b * shares.1;
    let push = spring(k, 2.0 * t.damping * (k / (a + b)).sqrt(), depth - t.slack, -vn, split, dt);
    let slide = sub(rate, mul(t.normal, vn));
    let speed = norm(slide);
    let hold = (t.friction * push).min((0.4 / (dt * split)).min(t.friction * push / SLIDE_SPEED) * speed);
    let drag = if speed > 0.0 { mul(slide, hold / speed) } else { [0.0; 3] };
    Some((sub(drag, mul(t.normal, push)), from_a, from_b))
}

/// Two pieces that share no joint and may run into each other: the corners and face centres of
/// each inside the other's box push it out through that box's nearest face (world.rs
/// `pair_contact`). (Those whose joint let go meet at its faces: `pull`.)
#[derive(Clone, Debug)]
pub struct Near {
    pub a: u32,
    pub b: u32,
    pub friction: F,
    pub damping: F,
    /// Per point (the 14 of `a`, then of `b`): the overlap it was found with, which pushes
    /// nothing, less as it opens; negative: outside.
    pub offset: [F; 28],
}

/// Sample point `i` of a piece's box, in the box's axes (contact.rs `for_each_sample`).
fn sample(half: V, i: usize) -> V {
    if i < 8 {
        [0, 1, 2].map(|k| if i >> k & 1 == 0 { -0.9 * half[k] } else { 0.9 * half[k] })
    } else {
        let mut v = [0.0; 3];
        v[(i - 8) / 2] = if i % 2 == 0 { -half[(i - 8) / 2] } else { half[(i - 8) / 2] };
        v
    }
}

/// The force of `t`'s points on `a` (minus on `b`), each with its place from the pieces' centres.
fn bump(t: &mut Near, pieces: (&Piece, &Piece), motions: (&Motion, &Motion), dt: F, mut push: impl FnMut(V, V, V)) {
    let (pa, pb) = pieces;
    let (ma, mb) = motions;
    let (ca, cb) = (add(pa.centre, ma.u), add(pb.centre, mb.u));
    let d = sub(cb, ca);
    let reach = norm(pa.half) + norm(pb.half);
    if dot(d, d) >= reach * reach {
        t.offset = [-1.0; 28];
        return;
    }
    let turned = |p: &Piece, m: &Motion| p.axes.map(|x| turn(m.q, x));
    let (xa, xb) = (turned(pa, ma), turned(pb, mb));
    let mut hits: Vec<(usize, V, V, F)> = Vec::new();
    for i in 0..28 {
        let ((h, x, c), (h2, x2, c2), side) = if i < 14 { ((pa.half, &xa, ca), (pb.half, &xb, cb), 1.0) } else { ((pb.half, &xb, cb), (pa.half, &xa, ca), -1.0) };
        let l = sample(h, i % 14);
        let p = add(c, add(add(mul(x[0], l[0]), mul(x[1], l[1])), mul(x[2], l[2])));
        let r = sub(p, c2);
        let l2 = [0, 1, 2].map(|k| dot(x2[k], r));
        let room = [0, 1, 2].map(|k| h2[k] - l2[k].abs());
        let k = (0..3).min_by(|&i, &j| room[i].total_cmp(&room[j])).unwrap();
        if room[k] <= 0.0 {
            t.offset[i] = -1.0;
            continue;
        }
        let n = mul(x2[k], side * l2[k].signum());
        hits.push((i, p, n, room[k]));
    }
    let line = mul(d, 1.0 / norm(d).max(1e-9));
    let face = |p: &Piece, x: &[V; 3]| {
        let c = [0, 1, 2].map(|k| dot(x[k], line).abs());
        ((0..3).map(|i| c[i] * p.half[i]).sum::<F>(), (0..3).map(|i| c[i] * 4.0 * p.half[(i + 1) % 3] * p.half[(i + 2) % 3]).sum::<F>())
    };
    let ((ta, aa), (tb, ab)) = (face(pa, &xa), face(pb, &xb));
    let pair = aa.min(ab) / (ta / pa.modulus + tb / pb.modulus);
    let rate_at = |p: V| sub(add(ma.v, cross(ma.w, sub(p, ca))), add(mb.v, cross(mb.w, sub(p, cb))));
    for (i, p, n, depth) in &hits {
        if t.offset[*i] < 0.0 {
            // Deeper than a substep could carry it: it was there already.
            let carried = 2.0 * dot(rate_at(*p), *n).abs() * dt + 1e-6;
            t.offset[*i] = if *depth > carried { *depth } else { 0.0 };
        }
        t.offset[*i] = t.offset[*i].min(*depth);
    }
    let engaged = hits.iter().filter(|(i, _, _, d)| *d > t.offset[*i]).count().max(10) as F;
    let k = pair / engaged;
    for (i, p, n, depth) in hits {
        let depth = depth - t.offset[i];
        if depth <= 0.0 {
            continue;
        }
        let (ra, rb) = (sub(p, ca), sub(p, cb));
        let light = lightness(pa, ma, ra, n) + lightness(pb, mb, rb, n);
        if light <= 0.0 {
            return;
        }
        // The points that push move the pair together.
        let split = engaged * light;
        let rate = rate_at(p);
        let vn = dot(rate, n);
        let f = spring(k, 2.0 * t.damping * (k / light).sqrt(), depth, -vn, split, dt);
        let slide = sub(rate, mul(n, vn));
        let speed = norm(slide);
        let hold = (t.friction * f).min((0.4 / (dt * split)).min(t.friction * f / SLIDE_SPEED) * speed);
        let drag = if speed > 0.0 { mul(slide, -hold / speed) } else { [0.0; 3] };
        push(add(mul(n, f), drag), ra, rb);
    }
}

/// A window over one or more structures and one striker.
#[derive(Clone, Debug)]
pub struct Window {
    pub pieces: Vec<Piece>,
    pub ties: Vec<Tie>,
    /// The contacts between pieces that share no bond.
    pub touches: Vec<Touch>,
    pub near: Vec<Near>,
    pub motions: Vec<Motion>,
    pub tears: Vec<Tear>,
    /// Steady loads (weight): force on each piece.
    pub load: Vec<V>,
    pub striker: Striker,
    /// Time from the window's start, and when each bond let go (infinite: it holds).
    pub time: f64,
    pub broke: Vec<F>,
    /// The striker's impulse on the structures so far.
    pub impulse: V,
    /// Elastic energy of the bonds and the striker's contact at the last substep's start (J).
    pub stored: f64,
    /// The work each bond, then each contact, did on its pieces (J), when asked for: as long
    /// as `ties` and `touches` together.
    pub work: Vec<f64>,
    force: Vec<(V, V)>,
    /// Per piece, how deep the striker may be in it without a push: as deep as it was at the
    /// window's start, and no deeper than since.
    pub slack: Vec<F>,
}

impl Window {
    pub fn new(pieces: Vec<Piece>, ties: Vec<Tie>, motions: Vec<Motion>, load: Vec<V>, striker: Striker) -> Window {
        let (n, b) = (pieces.len(), ties.len());
        Window { pieces, ties, touches: Vec::new(), near: Vec::new(), work: Vec::new(), motions, tears: vec![Tear::default(); b], load, striker, time: 0.0, broke: vec![F::INFINITY; b], impulse: [0.0; 3], stored: 0.0, force: vec![([0.0; 3], [0.0; 3]); n], slack: vec![F::INFINITY; n] }
    }

    /// One substep: every force from the state at its start, then the pieces and the
    /// striker (velocity first: symplectic).
    pub fn step(&mut self, dt: F) {
        for (f, l) in self.force.iter_mut().zip(&self.load) {
            *f = (*l, [0.0; 3]);
        }
        let mut stored = 0.0f64;
        for (i, (t, s)) in self.ties.iter().zip(&mut self.tears).enumerate() {
            let (a, b) = (t.a as usize, t.b as usize);
            let held = s.damage < 1.0;
            let p = pull(t, s, &self.motions[a], &self.motions[b], dt);
            stored += p.stored as f64;
            if held && s.damage >= 1.0 {
                self.broke[i] = self.time as F;
            }
            if let Some(w) = self.work.get_mut(i) {
                let (ma, mb) = (&self.motions[a], &self.motions[b]);
                let rate = sub(add(ma.v, cross(ma.w, p.from_a)), add(mb.v, cross(mb.w, p.from_b)));
                *w += (dt * (dot(rate, p.force) + dot(sub(ma.w, mb.w), p.couple))) as f64;
            }
            let fa = &mut self.force[a];
            *fa = (add(fa.0, p.force), add(fa.1, add(p.couple, cross(p.from_a, p.force))));
            let fb = &mut self.force[b];
            *fb = (sub(fb.0, p.force), sub(fb.1, add(p.couple, cross(p.from_b, p.force))));
        }
        if !self.touches.is_empty() {
            let mut count = vec![0u32; self.pieces.len()];
            for t in &self.touches {
                count[t.a as usize] += 1;
                count[t.b as usize] += 1;
            }
            for (i, t) in self.touches.iter_mut().enumerate() {
                let (a, b) = (t.a as usize, t.b as usize);
                let (ma, mb) = (&self.motions[a], &self.motions[b]);
                if let Some((f, from_a, from_b)) = meet(t, (&self.pieces[a], &self.pieces[b]), (ma, mb), (count[a].max(4) as F, count[b].max(4) as F), dt) {
                    if let Some(w) = self.work.get_mut(self.ties.len() + i) {
                        *w += (dt * dot(sub(add(ma.v, cross(ma.w, from_a)), add(mb.v, cross(mb.w, from_b))), f)) as f64;
                    }
                    let fa = &mut self.force[a];
                    *fa = (add(fa.0, f), add(fa.1, cross(from_a, f)));
                    let fb = &mut self.force[b];
                    *fb = (sub(fb.0, f), sub(fb.1, cross(from_b, f)));
                }
            }
        }
        for t in &mut self.near {
            let (a, b) = (t.a as usize, t.b as usize);
            let force = &mut self.force;
            bump(t, (&self.pieces[a], &self.pieces[b]), (&self.motions[a], &self.motions[b]), dt, |f, ra, rb| {
                let fa = &mut force[a];
                *fa = (add(fa.0, f), add(fa.1, cross(ra, f)));
                let fb = &mut force[b];
                *fb = (sub(fb.0, f), sub(fb.1, cross(rb, f)));
            });
        }
        let k = self.striker;
        let (mut on, mut twist) = ([0.0; 3], [0.0; 3]);
        for (((p, m), f), slack) in self.pieces.iter().zip(&self.motions).zip(&mut self.force).zip(&mut self.slack) {
            let mut deepest = 0.0;
            if let Some(cube) = &k.cube {
                let push = press_box(p, m, &k, cube, dt, *slack, &mut deepest);
                *slack = slack.min(deepest);
                if let Some((push, on_p, on_k, held)) = push {
                    *f = (add(f.0, push), add(f.1, on_p));
                    on = sub(on, push);
                    twist = sub(twist, on_k);
                    stored += held as f64;
                }
                continue;
            }
            let push = press(p, m, &k, dt, *slack, &mut deepest);
            *slack = slack.min(deepest);
            if let Some((push, at, held)) = push {
                *f = (add(f.0, push), add(f.1, cross(at, push)));
                on = sub(on, push);
                stored += held as f64;
                twist = sub(twist, cross(sub(add(add(p.centre, m.u), at), k.x), push));
            }
        }
        for ((p, m), f) in self.pieces.iter().zip(&mut self.motions).zip(&self.force) {
            if p.inv_mass == 0.0 {
                continue;
            }
            m.v = add(m.v, mul(f.0, dt * p.inv_mass));
            // The inertia turns with the box.
            let b = turn(conj(m.q), f.1);
            let mut w = [0.0; 3];
            for i in 0..3 {
                w = add(w, mul(p.axes[i], dot(p.axes[i], b) * p.inv_inertia[i]));
            }
            m.w = add(m.w, mul(turn(m.q, w), dt));
            m.u = add(m.u, mul(m.v, dt));
            m.q = qnormalize(qmul(small_turn(mul(m.w, dt)), m.q));
        }
        let k = &mut self.striker;
        k.v = add(k.v, mul(on, dt / k.mass));
        if let Some(c) = &k.cube {
            let b = turn(conj(k.q), twist);
            let w = (0..3).fold([0.0; 3], |w, i| add(w, mul(c.axes[i], dot(c.axes[i], b) * c.inv_inertia[i])));
            k.w = add(k.w, mul(turn(k.q, w), dt));
            k.q = qnormalize(qmul(small_turn(mul(k.w, dt)), k.q));
        } else {
            k.w = add(k.w, mul(twist, dt / k.inertia));
        }
        k.x = add(k.x, mul(k.v, dt));
        self.impulse = sub(self.impulse, mul(on, dt));
        self.time += dt as f64;
        self.stored = stored;
    }

    /// The intact bonds' generalised force on a displacement `x` (3 + 3 a piece), each
    /// bond's stiffness times `1/4 dt^2 + 1/2 dt beta`: the substep `dt` is stable while no
    /// mode of the result, over the masses, passes 1 (explicit spring and dashpot).
    fn respond(&self, dt: f64, x: &[(V, V)], y: &mut [(V, V)]) {
        y.fill(([0.0; 3], [0.0; 3]));
        for t in &self.ties {
            let (a, b) = (t.a as usize, t.b as usize);
            let s = (0.25 * dt * dt + 0.5 * dt * t.beta as f64) as F;
            let gap = sub(add(x[b].0, cross(x[b].1, t.rb)), add(x[a].0, cross(x[a].1, t.ra)));
            let phi = sub(x[b].1, x[a].1);
            let (mut f, mut m) = ([0.0; 3], [0.0; 3]);
            for i in 0..3 {
                f = add(f, mul(t.axes[i], s * [t.ks, t.ks, t.kn][i] * dot(t.axes[i], gap)));
                m = add(m, mul(t.axes[i], s * [t.kb[0], t.kb[1], t.kt][i] * dot(t.axes[i], phi)));
            }
            y[a] = (sub(y[a].0, f), sub(y[a].1, add(m, cross(t.ra, f))));
            y[b] = (add(y[b].0, f), add(y[b].1, add(m, cross(t.rb, f))));
        }
    }

    /// The largest mode of `respond` over the masses, by power iteration, and the pieces'
    /// shares of it.
    fn loudest(&self, dt: f64) -> (f64, Vec<f64>) {
        let n = self.pieces.len();
        let r = |i: usize, k: u32| ((i as u32).wrapping_mul(2654435761).wrapping_add(k.wrapping_mul(40503)) >> 16) as F / 65536.0 - 0.5;
        let mut x: Vec<(V, V)> = (0..n).map(|i| ([r(i, 1), r(i, 2), r(i, 3)], [0.0; 3])).collect();
        let mut y = x.clone();
        let mut top = 0.0f64;
        let mut share = vec![0.0; n];
        for round in 0..400 {
            self.respond(dt, &x, &mut y);
            // Rayleigh's quotient: x K x over x M x.
            let (mut up, mut down) = (0.0f64, 0.0f64);
            for (i, p) in self.pieces.iter().enumerate() {
                let (ax, spin) = self.accelerate(p, y[i]);
                up += (dot(ax, y[i].0) + dot(spin, y[i].1)) as f64;
                down += (dot(x[i].0, y[i].0) + dot(x[i].1, y[i].1)) as f64;
                share[i] = (dot(ax, y[i].0) + dot(spin, y[i].1)) as f64;
                x[i] = (ax, spin);
            }
            let next = if down > 0.0 { up / down } else { 0.0 };
            let size = x.iter().map(|x| dot(x.0, x.0).max(1e-4 * dot(x.1, x.1))).fold(0.0, F::max).sqrt().max(1e-30);
            for x in &mut x {
                *x = (mul(x.0, 1.0 / size), mul(x.1, 1.0 / size));
            }
            let done = round > 20 && (next - top).abs() < 1e-5 * next;
            top = next;
            if done {
                break;
            }
        }
        let all: f64 = share.iter().sum();
        share.iter_mut().for_each(|s| *s /= all.max(1e-300));
        (top, share)
    }

    fn accelerate(&self, p: &Piece, y: (V, V)) -> (V, V) {
        let mut spin = [0.0; 3];
        for k in 0..3 {
            spin = add(spin, mul(p.axes[k], dot(p.axes[k], y.1) * p.inv_inertia[k]));
        }
        (mul(y.0, p.inv_mass), spin)
    }

    /// The largest stable substep of the intact bonds, springs and dashpots (s).
    pub fn stable_step(&self) -> f64 {
        let (mut lo, mut hi) = (1e-8f64, 1e-3f64);
        for _ in 0..24 {
            let mid = (lo * hi).sqrt();
            if self.loudest(mid).0 > 1.0 { hi = mid } else { lo = mid }
        }
        lo
    }

    /// Adds inertia to the pieces that hold the substep below `target`, and no others: the
    /// loudest mode's pieces, a few per cent at a time. Returns the mass added over the whole.
    pub fn ease(&mut self, target: f64) -> f64 {
        let mass = |w: &Window| w.pieces.iter().filter(|p| p.inv_mass > 0.0).map(|p| 1.0 / p.inv_mass as f64).sum::<f64>();
        let before = mass(self);
        for _ in 0..4000 {
            let (top, share) = self.loudest(target);
            if top <= 1.0 {
                break;
            }
            let most = share.iter().copied().fold(0.0, f64::max);
            for (p, s) in self.pieces.iter_mut().zip(&share) {
                let by = (1.0 + (top - 1.0).min(1.0) * s / most) as F;
                p.inv_mass /= by;
                p.inv_inertia = mul(p.inv_inertia, 1.0 / by);
            }
        }
        mass(self) / before - 1.0
    }

    /// Energy of the pieces' and the striker's motion (J).
    pub fn kinetic(&self) -> f64 {
        let k = &self.striker;
        let mut e = 0.5 * (k.mass * dot(k.v, k.v)) as f64;
        e += 0.5 * k.cube.map_or(k.inertia * dot(k.w, k.w), |c| {
            let b = turn(conj(k.q), k.w);
            (0..3).map(|i| dot(c.axes[i], b).powi(2) / c.inv_inertia[i]).sum::<F>()
        }) as f64;
        for (p, m) in self.pieces.iter().zip(&self.motions) {
            if p.inv_mass > 0.0 {
                let b = turn(conj(m.q), m.w);
                let spin: F = (0..3).map(|i| dot(p.axes[i], b).powi(2) / p.inv_inertia[i]).sum();
                e += 0.5 * (dot(m.v, m.v) / p.inv_mass + spin) as f64;
            }
        }
        e
    }

    /// Linear momentum of the free pieces and the striker.
    pub fn momentum(&self) -> [f64; 3] {
        let mut out = [0.0f64; 3];
        for i in 0..3 {
            out[i] = (self.striker.mass * self.striker.v[i]) as f64 + self.pieces.iter().zip(&self.motions).filter(|(p, _)| p.inv_mass > 0.0).map(|(p, m)| (m.v[i] / p.inv_mass) as f64).sum::<f64>();
        }
        out
    }

    /// Each piece's fragment: the pieces its unbroken bonds connect it to.
    pub fn fragments(&self) -> Vec<i64> {
        let mut root: Vec<usize> = (0..self.pieces.len()).collect();
        fn find(r: &mut [usize], mut i: usize) -> usize {
            while r[i] != i {
                r[i] = r[r[i]];
                i = r[i];
            }
            i
        }
        for (t, s) in self.ties.iter().zip(&self.tears) {
            if s.damage < 1.0 {
                let (a, b) = (find(&mut root, t.a as usize), find(&mut root, t.b as usize));
                root[a.max(b)] = a.min(b);
            }
        }
        // Every supported piece is one body: the ground holds them together.
        let mut ground = None;
        for i in 0..self.pieces.len() {
            if self.pieces[i].inv_mass == 0.0 {
                let r = find(&mut root, i);
                match ground {
                    None => ground = Some(r),
                    Some(g) => root[r] = find(&mut root, g),
                }
            }
        }
        (0..self.pieces.len()).map(|i| find(&mut root, i) as i64).collect()
    }
}

impl Tie {
    /// Bond `b` of `st`.
    pub fn of(b: &crate::structure::BondData, st: &crate::structure::Structure, loose_damping: f64) -> Tie {
        let (ma, mb) = (st.chunks[b.geometry.a].mass, st.chunks[b.geometry.b].mass);
        Tie::new(b, ma * mb / (ma + mb), loose_damping)
    }

    /// A structure's bond as the window takes it.
    pub fn new(b: &crate::structure::BondData, m_red: f64, loose_damping: f64) -> Tie {
        let (g, k, s) = (&b.geometry, &b.stiffness, &b.strength);
        let v = |x: crate::math::Vec3| [x.x as F, x.y as F, x.z as F];
        let q = b.weibull;
        Tie {
            a: g.a as u32,
            b: g.b as u32,
            ra: v(g.ra),
            rb: v(g.rb),
            axes: [v(g.t1), v(g.t2), v(g.normal)],
            ks: k.ks as F,
            kn: k.kn as F,
            kb: [k.kb_t1 as F, k.kb_t2 as F],
            kt: k.kt as F,
            beta: if k.kn > 0.0 { (b.damping.lin.z / k.kn) as F } else { 0.0 },
            area: g.area as F,
            width: [g.width[0] as F, g.width[1] as F],
            section: [g.s_t1 as F, g.s_t2 as F],
            torsion: g.torsion_modulus as F,
            tensile: (s.tensile * q) as F,
            compressive: (s.compressive * q) as F,
            cohesion: (s.cohesion * q) as F,
            friction: s.friction as F,
            shear_cap: (s.shear_cap * q) as F,
            g_tension: s.g_tension as F,
            g_shear: s.g_shear as F,
            g_compression: s.g_compression as F,
            ductile: s.kind == crate::material::BondKind::Ductile,
            buckling: s.buckling_load.unwrap_or(f64::INFINITY) as F,
            loose_damping: loose_damping as F,
            m_red: m_red as F,
        }
    }
}
