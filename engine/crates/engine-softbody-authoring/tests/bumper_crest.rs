//! V2 first impact. Two folded flanks meet along a 200 mm crest. At
//! launch the beams have their rest length and move in translation.
//! No beam loads the first kick. A one-step test can therefore isolate
//! the normal contact impulse before the structure starts to crush.
mod invariants_common;
use engine_softbody::explicit_beams::{
    ExplicitBeams, Triangle, NODE_CONTACTER, NODE_IMMOVABLE, STEP,
};
use engine_softbody::explicit_contact::{contact_surface_positions, Dat, ExplicitBeamsWorld};
use glam::Vec3;
use invariants_common::{exact, jplain, node};

const M: f32 = 0.25;
const GAP: f32 = 0.0005;
const OFFSET: f32 = 0.020;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Target {
    Wall,
    Parallel,
    Crossing,
    Quarter,
}

fn finish(b: &mut ExplicitBeams) {
    b.ground = -1000.;
    b.surface_contact = true;
    b.edge_contact = true;
    b.finish();
}

/// Rotate both flanks about the crest before the solver constructs the
/// contact normals. The skin at the crest sits exactly "distance" from
/// z=0. A quarter turn around Z makes a crossing edge.
fn crest(
    sign: f32,
    speed: f32,
    distance: f32,
    offset: f32,
    tilt_sin: f32,
    target: Target,
) -> ExplicitBeams {
    let mut b = ExplicitBeams::empty(exact());
    let cos = (1. - tilt_sin * tilt_sin).sqrt();
    for (x, y, depth) in [
        (0., -0.10, 0.),
        (0., 0.10, 0.),
        (-0.20, 0., 0.10),
        (0.20, 0., 0.10),
    ] {
        let p = Vec3::new(
            cos * x - sign * tilt_sin * depth,
            y,
            -tilt_sin * x - sign * (distance + cos * (offset + depth)),
        );
        let p = match target {
            Target::Crossing => Vec3::new(-p.y, p.x, p.z),
            Target::Quarter => Vec3::new(-p.y, p.x + 0.05, p.z),
            _ => p,
        };
        let mut n = node(p, M, NODE_CONTACTER);
        n.vel.z = sign * speed;
        b.nodes.push(n);
    }
    for (i, j) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)] {
        let l = b.nodes[i].pos.distance(b.nodes[j].pos);
        b.beams.push(jplain(
            i as u32,
            j as u32,
            1e4,
            0.,
            l,
            f32::INFINITY,
            f32::INFINITY,
        ));
    }
    for mut nodes in [[0, 1, 2], [1, 0, 3]] {
        if sign < 0. {
            nodes.swap(0, 1)
        }
        b.triangles.push(Triangle {
            nodes,
            wait: 0,
            idle: 0,
        });
    }
    b.contact_offset = vec![offset, offset, 0., 0.];
    finish(&mut b);
    for p in &contact_surface_positions(&b)[..2] {
        assert!((p.z + sign * distance).abs() < 1e-7);
    }
    b
}

fn wall() -> ExplicitBeams {
    let mut b = ExplicitBeams::empty(exact());
    for (x, y) in [(-0.5, -0.5), (0.5, -0.5), (0., 0.5)] {
        b.nodes.push(node(Vec3::new(x, y, 0.), 1., NODE_IMMOVABLE));
    }
    b.triangles.push(Triangle {
        nodes: [0, 1, 2],
        wait: 0,
        idle: 0,
    });
    finish(&mut b);
    b
}

fn step(bodies: Vec<ExplicitBeams>, paint: bool) -> ExplicitBeamsWorld {
    let mut w = ExplicitBeamsWorld::new(bodies);
    let mut d = Dat::new(0.08, 0.85);
    d.measure_energy = true;
    d.velocity = true;
    d.paint = paint;
    assert!(d.self_contact && d.velocity_restitution == 0. && d.min_gap == GAP);
    w.continuous = Some(d);
    w.enable_ledger();
    w.step();
    assert_eq!(w.continuous.as_ref().unwrap().total.ccd.unresolved, 0);
    assert_eq!(w.mesh_crossings(), 0);
    w
}

// A wall sees two independent point masses. Aligned opposing endpoints
// see two equal masses on the other side. At a crossing there is one
// impulse shared by the edge endpoints according to the contact point.
// For weights a,b on one edge and c,d on the other, the inverse mass at
// the contact is (a²+b²+c²+d²)/m. This gives the same endpoint response
// as aligned crests at midspan, and a different response at quarter span.
fn check(target: Target, speed: f32, distance: f32, offset: f32) {
    let mut bodies = vec![crest(1., speed, distance, offset, 0., Target::Parallel)];
    let count = if target == Target::Wall {
        bodies.push(wall());
        1
    } else {
        bodies.push(crest(-1., speed, distance, offset, 0., target));
        2
    };
    let w = step(bodies, false);
    let d = w.continuous.as_ref().unwrap();
    // The two opposing bodies share one numerical clearance. An authored
    // thickness greater than this clearance takes its place. A free step
    // ending short of the contact surface must transfer no momentum.
    let q = count as f64;
    let room = distance as f64 - (GAP as f64 / q - offset as f64).max(0.);
    let v = speed as f64;
    let end = (room / STEP as f64).clamp(0., v);
    let m = M as f64;
    let weights: [[f64; 2]; 2] = if target == Target::Quarter {
        [[0.25, 0.75], [0.5, 0.5]]
    } else {
        [[0.5, 0.5]; 2]
    };
    let inverse_mass = weights[..count]
        .iter()
        .flatten()
        .map(|a| a * a / m)
        .sum::<f64>();
    let impulse = q * (v - end) / inverse_mass;
    let loss = impulse * q * (v + end) / 2.;
    let context =
        format!("{target:?} {speed} m/s, offset {offset} m, initial skin distance {distance} m");
    println!(
        "{context}, contact removed {:.6} J (expected {loss:.6})",
        -d.total.contact_work
    );
    // At 46 mm, f32 spacing is <4 nm. Five roundings in the gap and
    // projection cost 40 µm/s at 2 kHz. Allow another 10 µm/s for the
    // velocity update and fixed-point impulse sums at four nodes.
    const DV: f64 = 0.00005;
    for (i, b) in w.vehicles[..count].iter().enumerate() {
        for (j, n) in b.nodes.iter().enumerate() {
            let share = weights[i].get(j).copied().unwrap_or(0.);
            let expected = v - share * impulse / m;
            assert!(
                ((1. - 2. * i as f64) * n.vel.z as f64 - expected).abs() < DV,
                "{context}, body {i}, node {j}, expected {expected} m/s, got {:?}",
                n.vel
            );
            // A closest point rounded by one f32 spacing at the 0.5 m
            // wall can tilt the normal by spacing / gap radians.
            let spacing = f64::from(f32::EPSILON) * 0.5;
            let tangent = DV + (v - expected).abs() * spacing / GAP as f64;
            assert!(
                n.vel.x.abs() < tangent as f32
                    && (n.vel.y - b.nodes[2].vel.y).abs() < tangent as f32,
                "{context}, tangential impulse {:?} baseline {:?}",
                n.vel,
                b.nodes[2].vel
            );
        }
    }
    let tol = 2. * q * m * (v + DV) * DV;
    assert!((d.total.contact_work + loss).abs() < tol, "{context}");
    assert!(
        (w.ledger.as_ref().unwrap().w_continuous + loss).abs() < tol,
        "{context}"
    );
    if impulse > 0. {
        let row = d.last.ccd.largest_loss.expect("missing contact");
        if matches!(target, Target::Quarter | Target::Crossing) {
            assert_eq!(row.split, 2, "{context}, expected edge/edge");
            assert!(
                (row.impulse as f64 - impulse).abs() < 2. * m * DV,
                "{context}"
            );
        } else if target == Target::Wall {
            assert_eq!(row.split, 3, "{context}, expected point/face");
        }
    } else {
        assert!(d.last.ccd.largest_loss.is_none() && d.total.contact_work == 0.);
    }
}

#[test]
fn bumper_crest() {
    for target in [
        Target::Wall,
        Target::Parallel,
        Target::Crossing,
        Target::Quarter,
    ] {
        for offset in [0., OFFSET] {
            // Also reproduce the 50 km/h sedan's ideal travel from
            // 25 mm clearance up to the start of its fourth step.
            let speed = 50. / 3.6;
            check(target, 12., 0.003, offset);
            check(target, speed, 0.025 - 3. * STEP * speed, offset);
            check(target, speed, 0.0075, offset);
        }
    }
    // Positive control. Interpolate on each inner flank at x=y=0.
    // The two surface points must swap sides during free flight here.
    let bodies = sloped(0.003);
    for (i, b) in bodies.iter().enumerate() {
        let p = contact_surface_positions(b);
        let crest = (p[0] + p[1]) * 0.5;
        let tip = p[2 + i];
        let fraction = crest.x / (crest.x - tip.x);
        assert!((0.0..1.0).contains(&fraction));
        let z = crest.lerp(tip, fraction).z * (1. - 2. * i as f32);
        assert!(z < 0. && z + 12. * STEP > 0.);
    }
    for paint in [false, true] {
        let w = step(bodies.clone(), paint);
        let d = w.continuous.unwrap();
        println!(
            "sloped impact paint={paint}, contact removed {:.6} J",
            -d.total.contact_work
        );
        assert!(d.retained_impulse_between(0, 1) > 0. && d.total.contact_work < 0.);
    }
}

fn sloped(distance: f32) -> Vec<ExplicitBeams> {
    [1., -1.]
        .map(|s| crest(s, 12., distance, OFFSET, 0.30, Target::Parallel))
        .into()
}

/// Both contact skins translate 6 mm towards z=0. Their closest crests
/// are shifted laterally by ±6 mm. For the first body the entire free
/// path has z - 0.18x <= -0.58 mm, with the opposite inequality on the
/// other body. All triangle interiors and intermediate times obey the
/// same bound by convexity. Gravity is common and parallel to this plane.
#[test]
#[ignore = "V2 projected contact offsets can act across a certified gap"]
fn sloping_crest_clearance() {
    let bodies = sloped(0.0055);
    let normal = Vec3::new(-0.18, 0., 1.).normalize();
    let mut gap = 0.;
    for (side, b) in bodies.iter().enumerate() {
        let sign = 1. - 2. * side as f32;
        let skin = contact_surface_positions(b);
        let mut margin = f32::MAX;
        for (p, n) in skin.iter().zip(&b.nodes) {
            for t in [0., STEP] {
                margin = margin.min(-sign * normal.dot(*p + n.vel * t));
            }
        }
        assert!(margin > GAP);
        gap += margin;
    }
    // First confirm the actual outer vertices miss one another. Then
    // require the production projection to respect this same separation.
    for paint in [true, false] {
        let w = step(bodies.clone(), paint);
        let d = w.continuous.unwrap();
        let loss = -d.total.contact_work;
        println!("sloped clearance paint={paint}, gap {gap} m, contact removed {loss:.6} J");
        assert!(
            d.retained_impulse_between(0, 1) == 0. && d.last.ccd.largest_loss.is_none() && loss == 0.,
            "projected offset contact before closure, paint={paint}, certified gap {gap} m, contact removed {loss:.6} J");
    }
}
