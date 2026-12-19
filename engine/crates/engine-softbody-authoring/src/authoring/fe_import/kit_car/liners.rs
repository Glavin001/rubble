//! A removable front wheel-house liner. The rolled outer edge clips to the
//! wing and the inboard tabs to the wheel house. The closing panel at the
//! nose is already carried by the bumper tray.
use super::super::coarse::*;
use glam::DVec3;

const MASS: f64 = 1.28;
const SECTIONS: usize = 8;
const RADIUS: f64 = 0.380;

fn link(part: &str, a: String, b: String, k: f64, role: BeamRole) -> CoarseBeam {
    CoarseBeam {
        a,
        b,
        part: part.into(),
        kind: BeamKind::Normal,
        role,
        k: Some(k),
        yield_n: None,
        break_n: None,
        break_group: None,
        deform_group: None,
        deform_limit: None,
        deform_limit_expansion: None,
        break_at_expansion: false,
        tension_yield_n: None,
        sheet_sites: None,
        precompression: None,
    }
}

pub(super) fn apply(
    car: &mut CoarseCar,
    glb: &crate::glb::Glb,
    notes: &mut Vec<String>,
) -> Result<(), String> {
    for (side, sign) in [('L', 1.), ('R', -1.)] {
        let part = format!("wheel_liner_F{side}");
        if !glb.meshes.iter().any(|m| m.name == part) {
            return Err(format!("missing {part} geometry"));
        }
        let fender = format!("fender_{side}");
        let zone = car
            .parts
            .iter()
            .find(|p| p.name == fender)
            .ok_or("liner requires independent fender")?
            .zone;
        let wheel = car
            .wheels
            .iter()
            .find(|w| w.name == format!("F{side}"))
            .ok_or("missing front wheel")?
            .clone();
        let center = DVec3::from_array(wheel.center);
        // Transfer the trim allowance locally from this side's wheel house.
        let carrier = |n: &CoarseNode| {
            n.part == "body" && n.pos[0] * sign > 0.5 && n.pos[2].abs() < 0.55 && n.mass > 1.
        };
        let donor: f64 = car
            .nodes
            .iter()
            .filter(|n| carrier(n))
            .map(|n| n.mass)
            .sum();
        if donor < 2. * MASS {
            return Err(format!("missing mass allowance for {part}"));
        }
        for n in car.nodes.iter_mut().filter(|n| carrier(n)) {
            n.mass *= 1. - MASS / donor;
        }
        car.parts.push(CoarsePart {
            name: part.clone(),
            class: PartClass::Other,
            zone,
            self_group: None,
        });
        let suffix = side.to_ascii_lowercase();
        let node = |i: usize| format!("wl{suffix}{i}");
        let start = car.nodes.len();
        for i in 0..SECTIONS {
            let theta = i.min(6) as f64 * std::f64::consts::PI / 6.;
            let h = if i == 7 {
                0.205
            } else {
                0.336 + RADIUS * theta.sin()
            };
            for j in 0..2 {
                let id = 2 * i + j;
                let x = if j == 0 {
                    0.699
                } else if i == 7 {
                    0.835
                } else {
                    0.875
                };
                let pos = DVec3::new(sign * x, h, RADIUS * theta.cos());
                car.nodes.push(CoarseNode {
                    name: node(id),
                    part: part.clone(),
                    pos: pos.to_array(),
                    mass: MASS / (2 * SECTIONS) as f64,
                    contact: true,
                    zone: None,
                });
                // One-way support measured from the axle end. Never pushes
                // outside the rolling radius and cannot pull on a departing part.
                if (pos.x - center.x).abs() <= wheel.width * 0.5 {
                    let axle = wheel.hub[j].clone();
                    let p = car
                        .nodes
                        .iter()
                        .find(|n| n.name == axle)
                        .ok_or("missing axle")?;
                    let length = pos.distance(DVec3::from_array(p.pos));
                    if length <= wheel.radius {
                        return Err("liner intersects tread".into());
                    }
                    let mut stop = link(&part, node(id), axle, 60_000., BeamRole::Stop);
                    // Once the clip lets go the liner can leave the wheel
                    // plane. A radial stop would then push a free panel
                    // beside the tread, so release it with its own clip.
                    let site = if id <= 3 {
                        format!("tray{id}")
                    } else {
                        format!("lip{i}")
                    };
                    stop.break_group = Some(format!("{part}_{site}"));
                    stop.kind = BeamKind::Support;
                    stop.precompression = Some(wheel.radius / length);
                    car.beams.push(stop);
                }
            }
            let a = i * 2;
            let mut sheet = |p, q, k| {
                let mut beam = link(&part, node(p), node(q), k, BeamRole::Panel);
                beam.yield_n = Some(k * 0.025);
                car.beams.push(beam);
            };
            sheet(a, a + 1, 36000.);
            if i > 0 {
                for j in 0..2 {
                    sheet(a + j, a + j - 2, 36000.);
                    sheet(a + j, a - 1 - j, 14000.);
                    if i > 1 {
                        sheet(a + j, a + j - 4, 4000.);
                    }
                }
                for mut t in [[a - 2, a + 1, a - 1], [a - 2, a, a + 1]] {
                    if sign < 0. {
                        t.swap(1, 2);
                    }
                    car.triangles.push(CoarseTri {
                        part: part.clone(),
                        nodes: t.map(node),
                        inner: true,
                        break_group: None,
                    });
                }
            }
        }
        // Discrete clip sites. A single failing site does not remove its neighbours.
        for (i, anchor) in [
            (1, format!("b13{suffix}")),
            (3, format!("bs21{suffix}")),
            (6, format!("b1{suffix}")),
        ] {
            let p = DVec3::from_array(car.nodes[start + i * 2].pos);
            let target = car
                .nodes
                .iter()
                .find(|n| n.name == anchor)
                .ok_or_else(|| format!("missing {anchor}"))?;
            if p.distance(DVec3::from_array(target.pos)) > 0.50 {
                return Err("remote liner mounting point".into());
            }
            let mut b = link(&part, node(i * 2), anchor, 18000., BeamRole::Mount);
            b.break_n = Some(240.);
            b.break_group = Some(format!("{part}_tab{i}"));
            car.beams.push(b);
        }
        for (i, targets) in [
            (2, [7, 3]),
            (3, [3, 8]),
            (4, [8, 6]),
            (5, [8, 6]),
            (6, [6, 0]),
            (7, [0, 6]),
        ] {
            for k in targets {
                let mut b = link(
                    &part,
                    node(i * 2 + 1),
                    format!("{fender}_{k}"),
                    26000.,
                    BeamRole::Mount,
                );
                b.break_n = Some(360.);
                b.break_group = Some(format!("{part}_lip{i}"));
                car.beams.push(b);
            }
        }
        // The nose of the arch joins the bumper return. Leaving the
        // leading stations unsupported lets gravity fold them into the
        // tread before launch. Each clip is attached to the local tray.
        for (i, anchor) in [
            (0, "bpfs4"),
            (0, "bpf2"),
            (1, "bpfs4"),
            (1, "bpf3"),
            (3, "bpf2"),
        ] {
            let mut b = link(
                &part,
                node(i),
                format!("{anchor}{suffix}"),
                18000.,
                BeamRole::Mount,
            );
            b.break_n = Some(240.);
            b.break_group = Some(format!("{part}_tray{i}"));
            car.beams.push(b);
        }
        notes.push(format!(
            "{part} independent wheel liner, {MASS} kg from wheel house trim"
        ));
    }
    car.validate()
}
