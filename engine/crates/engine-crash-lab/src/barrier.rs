//! Crushable barriers: aluminium honeycomb glued between sheets, on a wall or on a cart.
//!
//! Honeycomb is a bundle of columns. Pressed along its cells each folds up at one steady pressure
//! until its folds are packed, and stays short; pushed aside it shears, at a pressure too. So a
//! block is columns here: one behind each corner of the sheet on its face, which carries what its
//! patch of honeycomb does. The sheets are metal like any other, and they are what is touched.
//!
//! Columns are glued to each other: for one to go in without the next, the cells between them have
//! to shear along their whole length. Folds form at the end that is struck, so what is behind them
//! still holds: a block's columns are held together where they stand on the sheet behind them.
//! Between two sheets that makes it a sandwich, which bends as a beam.
//!
//! What the blocks, sheets and carts are made of comes from 49 CFR 587 and from a maker's data
//! sheets (`docs/crash-solver.md`). What is not published is marked as assumed.
//!
//! The cells are shut at both ends by the sheets glued to them, so in a crash their air is pressed
//! as a gas. That is a third of what a face takes once it is half in. The rules' own strengths are
//! without it: they are of small open samples, pressed by 5 mm a minute.

use crate::shapes::anchor;
use crate::tyre::{turn, tyre, Tyre, TREAD};
use engine_crash::material::Flow;
use engine_crash::model::{Air, Anchor, Body, Mount, Tie, Tri, SKIN};
use engine_crash::{Material, Model, Sim};
use glam::DVec3;

/// How long the edges of the sheets' cells are, at most (m).
const CELL: f64 = 0.12;
/// The share of a block's depth its folds take up once they are packed: 1 - 0.73, as in sheet
/// metal (`fold.rs`).
const PACKED: f64 = 0.27;

/// A block of honeycomb, on the plate behind it or on the sheet of the block before.
#[derive(Clone, Debug)]
pub struct Block {
    /// From where to where: across from the middle, and up from the ground (m).
    pub wide: [f64; 2],
    pub high: [f64; 2],
    pub deep: f64,
    /// The pressure at which it crushes along its cells, and shears across them: sideways, and up
    /// and down (Pa). It is stronger the way its ribbons run.
    pub crush: f64,
    pub shear: [f64; 2],
    /// Sawn through from side to side, so that its rows of columns go in one without another.
    pub slots: bool,
    /// kg/m³
    pub density: f64,
    /// The sheet on its face: how thick, and what of.
    pub gauge: f64,
    pub sheet: Material,
    /// Whether it has another like it on its back, glued to what is behind that.
    pub backed: bool,
    /// Whether its cells are shut at both ends, so that their air is pressed with them.
    pub sealed: bool,
}

/// A cart to carry blocks.
#[derive(Clone, Debug)]
pub struct Cart {
    pub kg: f64,
    /// Its centre of mass with the blocks: behind the front axle, and up (m).
    pub back: f64,
    pub up: f64,
    /// About that: when it pitches, yaws and rolls (kg m²).
    pub inertia: [f64; 3],
    pub wheelbase: f64,
    pub track: f64,
    /// How far behind the blocks' plate the front axle is (m).
    pub axle: f64,
}

/// Rolled aluminium sheet of a yield and an ultimate stress (MPa).
fn alloy(name: &str, yields: f64, most: f64) -> Material {
    Material {
        name: name.into(),
        flow: Flow::swift(yields * 1e6, most * 1e6, 0.1, 0.0),
        necks: Some(0.1),
        ..Material::aluminium()
    }
}

/// Two sheets glued to each other as one: as heavy, and as strong when they are drawn or pressed.
fn both([a, b]: [(&Material, f64); 2]) -> (Material, f64) {
    let gauge = a.1 + b.1;
    let mean = |x: f64, y: f64| (x * a.1 + y * b.1) / gauge;
    let mut one = a.0.clone();
    one.name = format!("{} on {}", a.0.name, b.0.name);
    one.density = mean(a.0.density, b.0.density);
    one.e = mean(a.0.e, b.0.e);
    for (p, &q) in one.flow.pa.iter_mut().zip(&b.0.flow.pa) {
        *p = mean(*p as f64, q as f64) as _;
    }
    (one, gauge)
}

/// The block that stands still in the 40 % offset tests at 56 and 64 km/h (49 CFR 587 subpart C),
/// its lower edge 200 mm up.
pub fn offset() -> Vec<Block> {
    let sheet = || alloy("5052 sheet", 160.0, 215.0);
    let main = Block {
        wide: [-0.5, 0.5],
        high: [0.2, 0.85],
        deep: 0.45,
        crush: 0.342e6,
        shear: [0.38e6, 0.64e6],
        slots: false,
        density: 28.6,
        gauge: 0.81e-3,
        sheet: sheet(),
        backed: false,
        sealed: true,
    };
    let bumper = Block {
        high: [0.2, 0.53],
        deep: 0.09,
        crush: 1.711e6,
        shear: [1.4e6, 2.2e6],
        slots: true,
        density: 82.6,
        ..main.clone()
    };
    vec![main, bumper]
}

/// The face and the cart of the American side tests (49 CFR 587 subpart B; the sheets from NHTSA's
/// laboratory procedure TP-214D; the bumper's height and where its weight is as measured in its
/// test 7517). Assumed: densities, as in the offset block, whose honeycombs are as strong; and
/// that its ribbons run the weaker way both ways, as nobody says which.
pub fn side() -> (Vec<Block>, Cart) {
    let main = Block {
        wide: [-0.838, 0.838],
        high: [0.279, 0.838],
        deep: 0.381,
        crush: 0.310e6,
        shear: [0.38e6; 2],
        slots: false,
        density: 28.6,
        gauge: 0.81e-3,
        sheet: alloy("5052-H34 sheet", 214.0, 262.0),
        backed: false,
        sealed: true,
    };
    let bumper = Block {
        high: [0.331, 0.533],
        deep: 0.102,
        crush: 1.689e6,
        shear: [1.4e6; 2],
        density: 82.6,
        gauge: 3.2e-3,
        sheet: alloy("2024-T3 plate", 345.0, 483.0),
        backed: true,
        ..main.clone()
    };
    const INCH: f64 = 0.0254;
    // Foot-pound-seconds squared.
    const SLUG: f64 = 1.35582;
    let cart = Cart {
        kg: 1367.6,
        back: 1.129,
        up: 19.7 * INCH,
        inertia: [1669.0, 1897.0, 375.0].map(|i| i * SLUG),
        wheelbase: 102.0 * INCH,
        track: 74.0 * INCH,
        // Assumed.
        axle: 0.45,
    };
    (vec![main, bumper], cart)
}

/// The face and the cart of NHTSA's oblique tests: sizes and weights as measured in its test 8790,
/// strengths and sheets from a maker's data sheet. Its contact sheet and the cladding over it are
/// one here. Assumed: densities, by strength; how high its weight is; how hard it is to turn, by
/// the side tests' cart, which is of the same build.
pub fn oblique() -> (Vec<Block>, Cart) {
    let rear = Block {
        wide: [-1.1025, 1.1025],
        high: [0.071, 1.024],
        deep: 0.3025,
        crush: 1.711e6,
        shear: [1.4e6; 2],
        slots: false,
        density: 82.6,
        gauge: 0.5e-3,
        sheet: alloy("5251-H24 sheet", 175.0, 215.0),
        backed: false,
        sealed: true,
    };
    let front = Block {
        crush: 0.724e6,
        shear: [0.8e6; 2],
        density: 50.0,
        gauge: 2.3e-3,
        sheet: alloy("1050A and 5754 sheet", 115.0, 155.0),
        ..rear.clone()
    };
    let (_, like) = side();
    let (kg, long) = (2490.2, 4.600);
    // As the square of its length, but for rolling.
    let more = kg / like.kg;
    let turns = more * (long / 4.115f64).powi(2);
    let [pitch, yaw, rolls] = like.inertia;
    let cart = Cart {
        kg,
        back: 0.907,
        up: 0.55,
        inertia: [pitch * turns, yaw * turns, rolls * more],
        wheelbase: 2.555,
        track: 1.93,
        axle: 0.639,
    };
    (vec![rear, front], cart)
}

/// How far each of these points of a barrier's face stands behind where it was on its cart (m),
/// with how high it was, and how far left of the cart's middle: `cart` is its body, which looked
/// `way` at first.
pub fn pressed(s: &Sim, home: &[[f64; 3]], face: &[u32], cart: u32, way: DVec3) -> Vec<[f64; 3]> {
    let f = &s.frames.all[s.frames.parts[cart as usize].frame as usize];
    let left = DVec3::Y.cross(way);
    let each = face.iter().map(|&i| {
        let at = DVec3::from(home[s.made(i) as usize]);
        let now = f.stands.transpose() * (s.x[i as usize] - f.x);
        let was = at - f.home;
        [(was - now).dot(way), at.y, was.dot(left)]
    });
    each.collect()
}

/// Blocks on something that never moves, whose front is at z = 0; they face forwards.
pub fn standing(blocks: &[Block]) -> Model {
    let mut m = Model::default();
    let on = anchor(&mut m, DVec3::new(0.0, 0.5, -0.5));
    face(&mut m, on, blocks);
    m
}

/// Blocks on a cart that goes at `v` (m/s), `crab` to the right of where it faces (rad), its
/// wheels turned that way. Their plate is at z = 0, and they face forwards.
pub fn rolling(blocks: &[Block], cart: &Cart, v: f64, crab: f64) -> Model {
    /// Of a wheel with its tyre (kg), and its size (m): assumed, a usual car's.
    const WHEEL: f64 = 22.0;
    const R: f64 = 0.34;
    const WIDE: f64 = 0.2;
    let mut m = Model::default();
    let mut whole = Body {
        at: [0.0, cart.up, -cart.axle - cart.back],
        mass: cart.kg,
        inertia: [
            cart.inertia[0],
            cart.inertia[1],
            cart.inertia[2],
            0.0,
            0.0,
            0.0,
        ],
        ..Default::default()
    };
    m.bodies.push(whole.clone());
    face(&mut m, 0, blocks);
    let part = m.part("cart");
    let steel = m.material(Material::mild());
    whole.metal = Some(steel);
    // Between its wheels, which may be turned.
    let (long, wide) = (cart.wheelbase + cart.axle, cart.track - 2.0 * R);
    let at = [0.0, 0.5, -0.1 - 0.5 * long];
    m.boxed(0, at, [wide, 0.3, long], 1e-3, part);
    let way = DVec3::new(-crab.sin(), 0.0, crab.cos());
    let axle = DVec3::Y.cross(way);
    let part = m.part("cart_wheel");
    let mut wheels = Vec::new();
    for z in [-cart.axle, -cart.axle - cart.wheelbase] {
        for x in [0.5, -0.5].map(|s| s * cart.track) {
            let at = DVec3::new(x, R, z);
            // Without its tread, which goes its own ways.
            let kg = WHEEL * (1.0 - TREAD);
            let (turns, tips) = (kg * (0.62 * R).powi(2), 0.5 * kg * (0.62 * R).powi(2));
            let [x2, z2, xz] = [axle.x * axle.x, axle.z * axle.z, axle.x * axle.z];
            m.bodies.push(Body {
                at: at.into(),
                mass: kg,
                // About its axle, and less when it tips.
                inertia: [
                    tips + (turns - tips) * x2,
                    tips,
                    tips + (turns - tips) * z2,
                    0.0,
                    0.0,
                    (turns - tips) * xz,
                ],
                ..Default::default()
            });
            let wheel = m.bodies.len() as u32 - 1;
            wheels.push(wheel);
            let on = Tyre {
                r: R,
                wide: WIDE,
                kg: TREAD * WHEEL,
                load: 0.25 * cart.kg * 9.81,
            };
            tyre(&mut m, wheel, at, axle, &on, part);
            const F: f64 = Mount::FIRM;
            m.mounts.push(Mount {
                axes: [axle.into(), [0.0, 1.0, 0.0]],
                stiff: [F, F, F, 0.0, F, F],
                ..Mount::rubber([Anchor::Body(0), Anchor::Body(wheel)], at.into(), F, F, F)
            });
        }
    }
    // The frame is what is left of the whole.
    let rest = m.bodies[1..].iter().map(|b| (b.at, b.mass));
    let treads = m.lumps.iter().map(|&(i, kg)| (m.points[i as usize], kg));
    rest.chain(sheets(&m))
        .chain(treads)
        .for_each(|(at, kg)| whole.bear(at, -kg));
    m.bodies[0] = whole;
    m.drive((way * v).into());
    for w in wheels {
        turn(&mut m, w, axle * (v / R));
    }
    m
}

/// Where each metal triangle of a model is, and what it weighs (kg).
fn sheets(m: &Model) -> Vec<([f64; 3], f64)> {
    let metal = m.tris.iter().filter(|t| t.material != SKIN);
    let each = metal.map(|t| {
        let [a, b, c] = t.v.map(|i| DVec3::from(m.points[i as usize]));
        let kg = 0.5
            * (b - a).cross(c - a).length()
            * t.thick
            * m.materials[t.material as usize].density;
        (((a + b + c) / 3.0).to_array(), kg)
    });
    each.collect()
}

/// `span` cut at each of `cuts` inside it and then into cells.
fn lines(span: [f64; 2], cuts: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut at: Vec<f64> = cuts.filter(|c| (span[0]..=span[1]).contains(c)).collect();
    at.extend(span);
    at.sort_by(f64::total_cmp);
    at.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
    let each = at.windows(2).flat_map(|w| {
        let n = ((w[1] - w[0]) / CELL).ceil();
        (0..n as usize).map(move |k| w[0] + (w[1] - w[0]) * k as f64 / n)
    });
    each.chain([span[1]]).collect()
}

/// One sheet of the face: its points row by row, from which line to which, and the bodies there.
struct Sheet {
    from: [usize; 2],
    size: [usize; 2],
    points: Vec<u32>,
    bodies: Vec<u32>,
    /// The mount that holds each body, and what tips it over: up or down, and to a side (N m).
    held: Vec<(usize, [f64; 2])>,
}
impl Sheet {
    fn index(&self, i: usize, j: usize) -> usize {
        (j - self.from[1]) * self.size[0] + i - self.from[0]
    }
    /// The way round its edge, as lines.
    fn round(&self) -> Vec<[usize; 2]> {
        let ([i, j], [n, k]) = (self.from, self.size.map(|s| s - 1));
        let up = (0..k).map(|s| [i + n, j + s]);
        let back = (0..n).map(|s| [i + n - s, j + k]);
        let down = (0..k).map(|s| [i, j + k - s]);
        (0..n)
            .map(|s| [i + s, j])
            .chain(up)
            .chain(back)
            .chain(down)
            .collect()
    }
}

/// Puts blocks in front of a body, whose plate for them is at z = 0. The body gets the plate's
/// surface, as far forwards as the packed folds of the first block will stand.
fn face(m: &mut Model, on: u32, blocks: &[Block]) {
    let first = &blocks[0];
    let xs = lines(first.wide, blocks.iter().flat_map(|b| b.wide));
    let ys = lines(first.high, blocks.iter().flat_map(|b| b.high));
    let plate = m.part("barrier_plate");
    let skin = m.part("barrier_side");
    let whole = |z: f64, m: &mut Model| {
        let points: Vec<u32> = ys
            .iter()
            .flat_map(|&y| xs.iter().map(move |&x| [x, y, z]))
            .map(|p| m.point(p))
            .collect();
        m.ties.extend(points.iter().map(|&p| Tie::new(p, on)));
        m.grid(
            &points,
            xs.len() - 1,
            ys.len() - 1,
            false,
            1e-3,
            SKIN,
            plate,
        );
        Sheet {
            from: [0, 0],
            size: [xs.len(), ys.len()],
            bodies: vec![on; points.len()],
            held: Vec::new(),
            points,
        }
    };
    let back = whole(-0.05, m);
    let mut last = whole(PACKED * first.deep, m);
    wrap(m, &back, &last, plate);
    let mut z = 0.0;
    for (b, next) in blocks
        .iter()
        .zip(blocks[1..].iter().map(Some).chain([None]))
    {
        z += b.deep;
        let range = |all: &[f64], [a, b]: [f64; 2]| {
            let within = |v: &f64| (a - 1e-6..=b + 1e-6).contains(v);
            let from = all.iter().position(within).unwrap();
            (from, all[from..].iter().take_while(|v| within(v)).count())
        };
        let (i0, n) = range(&xs, b.wide);
        let (j0, k) = range(&ys, b.high);
        // What part of the lines' spacing is a corner's own.
        let own = |all: &[f64], from: usize, n: usize, i: usize| {
            let low = if i > from { all[i] - all[i - 1] } else { 0.0 };
            let high = if i + 1 < from + n {
                all[i + 1] - all[i]
            } else {
                0.0
            };
            0.5 * (low + high)
        };
        let mut sheet = Sheet {
            from: [i0, j0],
            size: [n, k],
            points: Vec::new(),
            bodies: Vec::new(),
            held: Vec::new(),
        };
        for j in j0..j0 + k {
            for i in i0..i0 + n {
                let (w, h) = (own(&xs, i0, n, i), own(&ys, j0, k, j));
                let at = [xs[i], ys[j], z];
                let behind = last.bodies[last.index(i, j)];
                let front = column(m, b, behind, at, [w, h]);
                let point = m.point(at);
                m.ties.push(Tie {
                    glued: true,
                    ..Tie::new(point, front)
                });
                sheet.points.push(point);
                // To tip one half of it has to be crushed by the other half.
                let tips = [h, w].map(|s| 0.25 * b.crush * w * h * s);
                sheet.held.push((m.mounts.len() - 1, tips));
                sheet.bodies.push(front);
            }
        }
        // Columns that stand on the plate have nowhere to go. Where others are glued together
        // they may tip as they bend: for one to fall over the next would have to go in.
        for j in j0..j0 + k {
            for i in i0..i0 + n {
                let (w, h) = (own(&xs, i0, n, i), own(&ys, j0, k, j));
                let right = (i + 1 < i0 + n).then_some(([i + 1, j], 1, b.shear[0] * h));
                let up = (j + 1 < j0 + k && !b.slots).then_some(([i, j + 1], 0, b.shear[1] * w));
                for ([p, q], way, most) in right.into_iter().chain(up) {
                    let both = [[i, j], [p, q]].map(|[i, j]| last.index(i, j));
                    if last.held.is_empty() {
                        continue;
                    }
                    let at = [0.5 * (xs[i] + xs[p]), 0.5 * (ys[j] + ys[q])];
                    let bodies = both.map(|k| last.bodies[k]);
                    glued(m, bodies, [at[0], at[1], z - 0.5 * b.deep], most * b.deep);
                    for (held, tips) in both.map(|k| last.held[k]) {
                        m.mounts[held].most[4 + way] = tips[way];
                    }
                }
            }
        }
        let part = m.part("barrier_face");
        let metal = m.material(b.sheet.clone());
        let from = m.tris.len();
        m.grid(&sheet.points, n - 1, k - 1, false, b.gauge, metal, part);
        if let Some(next) = next.filter(|b| b.backed) {
            let (one, thick) = both([(&b.sheet, b.gauge), (&next.sheet, next.gauge)]);
            let one = m.material(one);
            let within = |v: f64, [a, b]: [f64; 2]| (a - 1e-6..=b + 1e-6).contains(&v);
            let under = |&i: &u32| {
                let [x, y, _] = m.points[i as usize];
                within(x, next.wide) && within(y, next.high)
            };
            for t in m.tris[from..].iter_mut().filter(|t| t.v.iter().all(under)) {
                (t.material, t.thick) = (one, thick);
            }
        }
        wrap(m, &last, &sheet, skin);
        last = sheet;
    }
}

/// A column of honeycomb from the body `behind` it to a new one `at` the corner it holds.
fn column(m: &mut Model, b: &Block, behind: u32, at: [f64; 3], [w, h]: [f64; 2]) -> u32 {
    const F: f64 = Mount::FIRM;
    let area = w * h;
    // Half of it goes with each end.
    let kg = 0.5 * b.density * area * b.deep;
    m.bodies[behind as usize].bear([at[0], at[1], at[2] - b.deep], kg);
    let [x, y, z] = [w, h, 0.5 * b.deep].map(|s| s * s * kg / 12.0);
    m.bodies.push(Body {
        at,
        mass: kg,
        inertia: [y + z, z + x, x + y, 0.0, 0.0, 0.0],
        ..Default::default()
    });
    let front = m.bodies.len() as u32 - 1;
    let (crush, shear) = (b.crush * area, b.shear.map(|s| s * area));
    m.mounts.push(Mount {
        axes: [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        // It does not tip over by itself: the columns all round keep it upright.
        most: [crush, shear[0], shear[1], F, F, F],
        stiff: [F; 6],
        air: b.sealed.then_some(Air { area, deep: b.deep }),
        ..Mount::rubber([Anchor::Body(behind), Anchor::Body(front)], at, F, F, F)
    });
    front
}

/// Two columns side by side, by the bodies they stand on: neither goes in without the other until
/// the cells between them shear, at `most` (N).
fn glued(m: &mut Model, bodies: [u32; 2], at: [f64; 3], most: f64) {
    const F: f64 = Mount::FIRM;
    m.mounts.push(Mount {
        axes: [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        most: [most, F, F, F, F, F],
        stiff: [F, 0.0, 0.0, 0.0, 0.0, 0.0],
        ..Mount::rubber(bodies.map(Anchor::Body), at, F, F, F)
    });
}

/// Closes the way in between two sheets, round the edge of the front one: nothing holds it, but
/// nothing gets through.
fn wrap(m: &mut Model, back: &Sheet, front: &Sheet, part: u16) {
    let round = front.round();
    for (k, &[i, j]) in round.iter().enumerate() {
        let [p, q] = round[(k + 1) % round.len()];
        let [a, b] = [(i, j), (p, q)].map(|(i, j)| back.points[back.index(i, j)]);
        let [c, d] = [(p, q), (i, j)].map(|(i, j)| front.points[front.index(i, j)]);
        m.tris.extend([[a, b, c], [a, c, d]].map(|v| Tri {
            v,
            thick: 1e-3,
            material: SKIN,
            part,
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::car::scale::weigh;
    use engine_crash::Sim;

    /// Presses a plate bigger than the face in until its folds are packed, and gives the force (N) and the work
    /// done (J) at each depth (m).
    fn press(blocks: &[Block]) -> Vec<[f64; 3]> {
        const V: f64 = 5.0;
        let mut m = standing(blocks);
        let deep: f64 = blocks.iter().map(|b| b.deep).sum();
        let part = m.part("press");
        let at = [0.0, 0.6, deep + 0.05 + 2e-3];
        let (plate, _) = m.block(at, [2.5, 1.2, 0.1], 1.0, 1e-3, part);
        let plate = &mut m.bodies[plate as usize];
        (plate.fixed, plate.velocity) = (true, [0.0, 0.0, -V]);
        let (mut s, dt) = (Sim::new(&m), 1.0 / 16000.0);
        let mut read = Vec::new();
        while s.time * V < (1.0 - PACKED) * deep - 0.002 {
            let was = s.ledger.outside;
            s.step(dt);
            let force = (s.ledger.outside - was) / (V * dt);
            read.push([s.time * V, force, s.ledger.outside]);
            assert!(s.ledger.gap().abs() < 0.01 * s.ledger.outside.max(1e3));
        }
        read
    }
    /// What a block takes to press flat (N), and how far that goes (m).
    fn flat(b: &Block) -> (f64, f64) {
        let area = (b.wide[1] - b.wide[0]) * (b.high[1] - b.high[0]);
        (b.crush * area, (1.0 - PACKED) * b.deep)
    }

    /// Pressed flat a block takes what its honeycomb is certified for, all the way. With a stronger
    /// one in front it still goes first, and the plate only meets what that leaves bare once it is
    /// so much further in. The maker of the side tests' face says that it takes up 124 to 139 kJ:
    /// by its blocks' strengths and depths it is the first with packed folds in both.
    #[test]
    fn a_face_takes_what_its_honeycomb_does() {
        for mut blocks in [offset(), side().0] {
            // It is certified slowly, with samples that are open.
            blocks.iter_mut().for_each(|b| b.sealed = false);
            let (force, stroke) = flat(&blocks[0]);
            let at = |read: &[[f64; 3]], d: f64| read.iter().find(|r| r[0] >= d).unwrap()[2];
            let done = at(&press(&blocks[..1]), 0.9 * stroke) / (0.9 * stroke);
            assert!((done / force - 1.0).abs() < 0.03, "{done} for {force}");
            let high = |b: &Block| b.high[1] - b.high[0];
            let bare = 1.0 - high(&blocks[1]) / high(&blocks[0]);
            let d = 0.9 * stroke;
            let right = force * (d - bare * blocks[1].deep);
            let read = press(&blocks);
            // The sheet that is drawn down beside the bumper takes some more however short the
            // steps are, but nothing once it lies on both.
            let more = at(&read, d) / right;
            println!("face {more:.3}");
            assert!((1.0..1.17).contains(&more), "{more} of {right}");
            let end = (at(&read, d) - at(&read, d - 0.05)) / 0.05;
            assert!((end / force - 1.0).abs() < 0.02, "{end} for {force}");
        }
        let (blocks, _) = side();
        let all = blocks.iter().map(flat).map(|(f, d)| f * d).sum::<f64>();
        assert!((123e3..139e3).contains(&all), "{all}");
    }

    /// Pushed in by a bar across it, the bumper of the side tests' cart is a sandwich on a bed that
    /// crushes: it bends at P = min over a of 4·M/a + q·(a + bar), or its honeycomb shears on both
    /// sides of the bar, while its two plates bend by themselves over c there: P = 2·τ·area + q·bar +
    /// min over c of 8·m/c + q·c. Once it is in further its plates are drawn tight, and carry more.
    #[test]
    fn its_bumper_is_a_beam() {
        const V: f64 = 2.0;
        const BAR: f64 = 0.36;
        let (blocks, _) = side();
        let (bed, b) = (&blocks[0], &blocks[1]);
        let mut m = standing(&blocks);
        let part = m.part("press");
        let at = [0.0, 0.6, bed.deep + b.deep + 0.05 + 1e-3];
        let (bar, _) = m.block(at, [BAR, 1.2, 0.1], 1.0, 1e-3, part);
        let bar = &mut m.bodies[bar as usize];
        (bar.fixed, bar.velocity) = (true, [0.0, 0.0, -V]);
        let mut s = Sim::new(&m);
        // In steps short enough for how stiff it is.
        let mut done = |to: f64| {
            while s.time * V < to {
                s.step(1.0 / 256e3);
            }
            s.ledger.outside
        };
        let (from, to) = (0.005, 0.015);
        let was = done(from);
        let force = (done(to) - was) / (to - from);
        let high = b.high[1] - b.high[0];
        let pull = b.sheet.flow.pa[0] as f64 * b.gauge * high;
        let (bends, plate) = (pull * b.deep, pull * b.gauge / 4.0);
        let q = bed.crush * high;
        let hinged = 4.0 * (bends * q).sqrt() + q * BAR;
        let shorn = 2.0 * b.shear[0] * high * b.deep + q * BAR + 2.0 * (8.0 * plate * q).sqrt();
        // A narrow bar would go into the bumper itself.
        let into = b.crush * high * BAR;
        let right = hinged.min(shorn).min(into);
        println!("{force:.0} N; bent {hinged:.0}, shorn {shorn:.0}, into {into:.0}");
        assert!((0.9..1.1).contains(&(force / right)), "{force} for {right}");
    }

    /// The side tests' cart runs into a flat wall at 35 km/h, as a real one did (Honda R&D Technical
    /// Review, April 2009, p. 161, fig. 9). That chart has no numbers on its axes. Its scale follows
    /// from its area, which is the cart's energy, and from where the rest of the face touches, a
    /// bumper's depth in. Its first 25 mm are smoothed by the test's own filter.
    #[test]
    fn it_stops_at_a_wall_as_a_real_one_does() {
        const V: f64 = 35.0 / 3.6;
        const EACH: f64 = 0.025;
        // The real force (kN) round 25, 50, … mm, and how far it went (m).
        const REAL: [f64; 8] = [112.0, 216.0, 232.0, 227.0, 275.0, 381.0, 405.0, 432.0];
        const WENT: f64 = 0.227;
        let (blocks, cart) = side();
        let mut m = rolling(&blocks, &cart, V, 0.0);
        let wall = anchor(&mut m, DVec3::new(0.0, 1.0, 3.0));
        let (part, deep) = (m.part("wall"), blocks.iter().map(|b| b.deep).sum::<f64>());
        m.boxed(
            wall,
            [0.0, 1.0, deep + 0.102 + 2e-3],
            [3.0, 1.9, 0.2],
            1e-3,
            part,
        );
        let (mut s, dt) = (Sim::new(&m), 1.0 / 16e3);
        let from = s.frames.all[0].x.z;
        // When it was how far in, and with what momentum.
        let mut read = vec![[0.0, 0.0, s.momentum().0.z]];
        loop {
            s.step(dt);
            let went = s.frames.all[0].x.z - from;
            if went < read.last().unwrap()[1] {
                break;
            }
            read.push([s.time, went, s.momentum().0.z]);
        }
        let went = read.last().unwrap()[1];
        println!("goes in {went:.3} m, for {WENT}");
        assert!((went / WENT - 1.0).abs() < 0.05, "{went}");
        for (k, real) in REAL.iter().enumerate().skip(1) {
            let x = EACH * (k + 1) as f64;
            let at = |x: f64| *read.iter().find(|r| r[1] >= x).unwrap();
            let [a, b] = [x - 0.5 * EACH, x + 0.5 * EACH].map(at);
            let force = (a[2] - b[2]) / (b[0] - a[0]) * 1e-3;
            println!("{:.0} mm: {force:.0} kN, for {real}", x * 1e3);
            assert!((0.85..1.2).contains(&(force / real)), "{force} for {real}");
        }
    }

    /// The whole cart weighs, balances and turns as the rule book has it, and rolls on without
    /// slowing much.
    #[test]
    fn a_cart_is_as_heavy_as_it_should_be() {
        let (blocks, cart) = side();
        let v = 10.0;
        let mut m = rolling(&blocks, &cart, v, 27f64.to_radians());
        let w = weigh(&m);
        assert!((w.kg - cart.kg).abs() < 0.5, "{w:?}");
        let off = w.at - DVec3::new(0.0, cart.up, -cart.axle - cart.back);
        assert!(off.length() < 2e-3, "{off}");
        crate::shapes::slab(&mut m, "ground", [0.0, -0.1 - 1e-4, 0.0], [40.0, 0.2, 40.0]);
        let mut s = Sim::new(&m);
        s.gravity.y = -9.81;
        s.air = 1.2;
        let started = s.kinetic();
        while s.time < 0.1 {
            s.step(1.0 / 8000.0);
        }
        // Its wheels have flats, which cost a little.
        assert!(s.kinetic() > 0.98 * started, "{} of {started}", s.kinetic());
    }
}
