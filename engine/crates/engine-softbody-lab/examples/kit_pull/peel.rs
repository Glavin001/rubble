//! Transverse fixture. Track each authored joint as two virtual
//! points on independent local patches, not as the length of a diagonal
//! spring. Force acts at the start of a step, gap is sampled at its end.
use engine_softbody::{
    desc::SoftVehicleDesc,
    explicit_beams::{Beam, ExplicitBeams, ExplicitKind},
};
use glam::{Mat3, Vec3};
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, path::Path};

#[path = "affine.rs"]
pub mod affine;
#[path = "patch.rs"]
mod patch;
pub use patch::Pair;

type Link = (usize, usize, usize); // beam, cover node, receiver node

// Carry in-plane barycentric coordinates through stretch and rotation.
// Use a unit normal so the signed height above the sheet stays constant.
fn basis([a, b, c]: [Vec3; 3]) -> Option<Mat3> {
    let (u, v) = (b - a, c - a);
    let n = u.cross(v);
    let longest = u
        .length_squared()
        .max(v.length_squared())
        .max((c - b).length_squared());
    // A near-line has no useful orientation. Never switch patches mid-test.
    (n.length() > 0.15 * longest).then(|| Mat3::from_cols(u, v, n.normalize()))
}

struct Patch {
    nodes: [usize; 3],
    beams: [usize; 3],
    offset: Vec3,
    radius: f32,
}

impl Patch {
    fn fit(
        d: &SoftVehicleDesc,
        car: &ExplicitBeams,
        ends: &[usize],
        seat: Vec3,
    ) -> Result<Self, String> {
        let group = d.nodes[ends[0]].self_group;
        if group == 0 || ends.iter().any(|&i| d.nodes[i].self_group != group) {
            return Err("mixed ownership at arch seat".into());
        }
        let p = |i: usize| Vec3::from_array(d.nodes[i].position);
        let mut edges = BTreeMap::new();
        for (i, b) in car.beams.iter().enumerate() {
            let (a, c) = (b.a as usize, b.b as usize);
            if !b.broken
                && b.kind == ExplicitKind::JbeamPlain
                && d.nodes[a].self_group == group
                && d.nodes[c].self_group == group
            {
                edges.insert((a, c), i);
                edges.insert((c, a), i);
            }
        }
        // Closest well-conditioned triangle containing every attached end.
        let a = ends[0];
        let mut best: Option<Self> = None;
        for (&(_, b), &ab) in edges.range((a, 0)..=(a, usize::MAX)) {
            for (&(_, c), &ac) in edges.range((a, b + 1)..=(a, usize::MAX)) {
                let Some(&bc) = edges.get(&(b, c)) else {
                    continue;
                };
                let nodes = [a, b, c];
                if !ends.iter().all(|i| nodes.contains(i)) {
                    continue;
                }
                let Some(frame) = basis(nodes.map(p)) else {
                    continue;
                };
                let radius = nodes
                    .map(|i| p(i).distance(seat))
                    .into_iter()
                    .fold(0., f32::max);
                if best.as_ref().is_none_or(|q| radius < q.radius) {
                    best = Some(Self {
                        nodes,
                        beams: [ab, ac, bc],
                        offset: frame.inverse() * (seat - p(a)),
                        radius,
                    });
                }
            }
        }
        best.ok_or_else(|| format!("no supported patch at {}", d.nodes[a].name))
    }

    fn pose(&self, car: &ExplicitBeams) -> Option<(Vec3, Mat3)> {
        if self.beams.iter().any(|&i| car.beams[i].broken) {
            return None;
        }
        let p = self.nodes.map(|i| car.origin + car.nodes[i].pos);
        let frame = basis(p)?;
        Some((p[0] + frame * self.offset, axes(frame)))
    }

    fn report(&self, d: &SoftVehicleDesc) -> Value {
        json!({"nodes":self.nodes.map(|i|&d.nodes[i].name),"radiusM":self.radius,
            "weights":[1.-self.offset.x-self.offset.y,self.offset.x,self.offset.y],
            "heightM":self.offset.z})
    }
}

// Rigid axes following the receiver's first edge and current normal.
// A link may swing a long way at almost constant axial length.
fn axes(frame: Mat3) -> Mat3 {
    let x = frame.x_axis.normalize();
    Mat3::from_cols(x, frame.z_axis.cross(x), frame.z_axis)
}

// A ductile retainer adds a second direction at the same cover tab.
// Both receivers must also pass Patch::fit on one intact lamp triangle.
fn paired_grip(links: &[Link], beams: &[Beam]) -> bool {
    let &[(a, tab, first), (b, other, second)] = links else {
        return false;
    };
    let (x, y) = (&beams[a], &beams[b]);
    tab == other
        && first != second
        && x.group > 0
        && x.group == y.group
        && x.long_bound < 0.
        && y.long_bound < 0.
        && x.kind == ExplicitKind::JbeamPlain
        && y.kind == ExplicitKind::JbeamPlain
        && x.tt > 0.
        && x.tt == y.tt
        && x.strength == y.strength
        && x.strength.is_finite()
        && x.strength > x.tt
}

struct Seat {
    links: Vec<(usize, Vec3)>,
    cover: Patch,
    receiver: Patch,
    material: [glam::DVec3; 2],
    pivot: Option<Vec3>,
    geometry: Value,
}

pub struct Probe {
    side: f32,
    seats: Vec<Seat>,
    history: Vec<Value>,
}

impl Probe {
    pub fn new(
        dir: &Path,
        label: &str,
        car: &ExplicitBeams,
        d: &SoftVehicleDesc,
        links: &[Link],
        side: f32,
        start: Vec3,
    ) -> Result<Self, String> {
        let audit = fs::read(dir.join("audit/reduce_report.json"))
            .map_err(|e| format!("peel needs matching seat audit: {e}"))?;
        let report: Value = serde_json::from_slice(&audit).map_err(|e| e.to_string())?;
        let sites = report["sites"].as_array().ok_or("missing seat audit")?;
        let (bolt, want) = match label {
            "l" => ("bumper_F_bolt_2", 1.),
            "r" => ("bumper_F_bolt_3", -1.),
            _ => return Err("unknown side".into()),
        };
        if side != want {
            return Err("wrong pull direction".into());
        }
        let mut seats = Vec::new();
        let mut bolt_position = None;
        for (name, count) in [
            (bolt.into(), 3),
            (format!("headlamp_{label}_bond_3"), 1),
            (format!("headlamp_{label}_bond_5"), 1),
        ] {
            let found: Vec<_> = sites.iter().filter(|s| s["name"] == name).collect();
            if found.len() != 1 || found[0]["at"] != found[0]["to_at"] {
                return Err(format!("ambiguous seat {name}"));
            }
            let seat = Vec3::from_array(
                serde_json::from_value(found[0]["at"].clone()).map_err(|e| e.to_string())?,
            );
            let attached: Vec<_> = links
                .iter()
                .copied()
                .filter(|&(bi, _, _)| {
                    let g = car.beams[bi].group;
                    g > 0 && d.break_groups[g as usize - 1] == name
                })
                .collect();
            // Auxiliary brittle braces are measured but do not select
            // the patch. Both ductile arms define a paired lamp seat.
            let primary: Vec<_> = attached
                .iter()
                .copied()
                .filter(|&(bi, _, _)| car.beams[bi].long_bound < 0.)
                .collect();
            let paired = name != bolt && paired_grip(&attached, &car.beams);
            if (primary.len() != count && !paired)
                || seat.x * side <= 0.
                || attached.iter().any(|&(_, a, b)| {
                    !primary
                        .iter()
                        .any(|&(_, c, r)| a == c && d.nodes[b].self_group == d.nodes[r].self_group)
                })
            {
                return Err(format!("unexpected arch attachment {name}"));
            }
            let fit = |receiver: bool| {
                let ends: Vec<_> = primary
                    .iter()
                    .map(|&(_, a, b)| if receiver { b } else { a })
                    .collect();
                Patch::fit(d, car, &ends, seat)
            };
            let cover = fit(false)?;
            let receiver = fit(true)?;
            let (pivot, initial_axes) = receiver.pose(car).ok_or("invalid receiver")?;
            if pivot.distance(cover.pose(car).ok_or("invalid cover")?.0) > 1e-5 {
                return Err(format!("rest gap at {name}"));
            }
            let lever = (start - pivot).cross(Vec3::X * side).length();
            let members: Vec<_> = attached
                .iter()
                .map(|&(i, a, b)| {
                    json!({"index":i,"ruptureArm":car.beams[i].long_bound<0.,"cover":d.nodes[a].name,"receiver":d.nodes[b].name,
                    "startM":car.nodes[a].pos.distance(car.nodes[b].pos)})
                })
                .collect();
            let distance = pivot.distance(*bolt_position.get_or_insert(pivot));
            let geometry = json!({"site":name,"distanceToBoltM":distance,"links":members,"auditM":seat.to_array(),"startWorldM":pivot.to_array(),
                "transverseArmM":lever,"cover":cover.report(d),"receiver":receiver.report(d)});
            seats.push(Seat {
                material: patch::coordinates(car, [&cover, &receiver], pivot)?,
                links: attached
                    .iter()
                    .map(|&(i, _, _)| {
                        let b = &car.beams[i];
                        let delta = car.nodes[b.a as usize].pos - car.nodes[b.b as usize].pos;
                        (i, initial_axes.transpose() * delta)
                    })
                    .collect(),
                cover,
                receiver,
                pivot: Some(pivot),
                geometry,
            });
        }
        let p = |i: usize| seats[i].pivot.unwrap();
        if (p(0) - p(1)).length() < 1e-5
            || (p(1) - p(2)).length() < 1e-5
            || (p(2) - p(0)).length() < 1e-5
        {
            return Err("coincident fixture sites".into());
        }
        Ok(Self {
            side,
            seats,
            history: vec![],
        })
    }

    pub fn sample(&mut self, step: usize, car: &ExplicitBeams, before: Vec3, force: Vec3) {
        let mut values = Vec::new();
        for s in &mut self.seats {
            let lever = s.pivot.map(|p| before - p);
            let moment = lever.map(|v| v.cross(force).to_array());
            let pose = s.receiver.pose(car);
            s.pivot = pose.map(|(point, _)| point);
            let gap = s.pivot.zip(s.cover.pose(car)).map(|(r, (c, _))| c - r);
            let (lengths, shift): (Vec<_>, Vec<_>) = s
                .links
                .iter()
                .map(|&(i, initial)| {
                    let b = &car.beams[i];
                    if b.broken {
                        return (None, None);
                    }
                    let delta = car.nodes[b.a as usize].pos - car.nodes[b.b as usize].pos;
                    (
                        Some(delta.length()),
                        pose.map(|(_, r)| (r.transpose() * delta - initial).length()),
                    )
                })
                .unzip();
            let live = lengths.iter().flatten().count();
            values.push(
                json!({"gapM":gap.map(Vec3::length),"outwardM":gap.map(|v|v.x*self.side),
                "lengthsM":lengths,"endShiftM":shift,"gapWorldM":gap.map(|v|v.to_array()),
                "leverWorldM":lever.map(|v|v.to_array()),"toolMomentNm":moment,"live":live}),
            );
        }
        self.history
            .push(json!({"step":step,"toolForceN":force.to_array(),"seats":values}));
    }

    pub fn report(self) -> Value {
        json!({"sites":self.seats.into_iter().map(|s|s.geometry).collect::<Vec<_>>(),
            "history":self.history,"frame":"world X left, Y up, Z forward at rest",
            "timing":"Force at step start. Moment about receiver. Gap and lengths at end.",
            "limits":"Seat gap is projected from local patches, including extrapolation. End shift follows the receiver triangle. Null on invalid patch or broken member."})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ductile_pair_shares_tab_group_and_ratings() {
        use engine_softbody::explicit_beams::ExplicitType;
        let arm = |receiver| {
            let mut b = Beam::new(
                0,
                receiver,
                ExplicitKind::JbeamPlain,
                ExplicitType::Deformable,
                100000.,
                20.,
                0.15,
                1000.,
                1250.,
                0.,
            );
            b.group = 1;
            b.long_bound = -0.17;
            b
        };
        let links = [(0, 0, 1), (1, 0, 2)];
        let mut beams = [arm(1), arm(2)];
        assert!(paired_grip(&links, &beams));
        assert!(!paired_grip(&[(0, 0, 1), (1, 3, 2)], &beams));
        assert!(!paired_grip(&[(0, 0, 1), (1, 0, 1)], &beams));
        assert!(!paired_grip(&links[..1], &beams));
        beams[1].strength = 1300.;
        assert!(!paired_grip(&links, &beams));
        beams[1] = arm(2);
        beams[1].group = 2;
        assert!(!paired_grip(&links, &beams));
        beams[1] = arm(2);
        beams[1].long_bound = 0.17;
        assert!(!paired_grip(&links, &beams));
    }

    #[test]
    fn off_plane_seat_follows_rigid_motion() {
        let tri = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let seat = Vec3::new(0.2, 0.3, -0.04);
        let local = basis(tri).unwrap().inverse() * seat;
        let rot = Mat3::from_rotation_y(1.2);
        let moved = tri.map(|p| rot * p + Vec3::ONE);
        let after = moved[0] + basis(moved).unwrap() * local;
        assert!(after.distance(rot * seat + Vec3::ONE) < 1e-6);
        let fixed = axes(basis(tri).unwrap()).transpose() * seat;
        let measured = axes(basis(moved).unwrap()).transpose() * (rot * seat);
        assert!(fixed.distance(measured) < 1e-6);
        assert!(basis([tri[0], tri[1], Vec3::X * 2.]).is_none());
        assert!(basis([Vec3::ZERO; 3]).is_none());
    }

    // KIT_PEEL_RIG=/path/to/export cargo test --profile fast -p engine-softbody-lab
    // --example kit_pull -- --ignored
    #[test]
    #[ignore = "requires generated midsize with local lamp and outer fasteners"]
    fn transverse_controls() {
        let rig = std::env::var("KIT_PEEL_RIG").unwrap();
        assert!(
            Path::new(&rig).is_absolute(),
            "use an absolute path for KIT_PEEL_RIG"
        );
        for (side, sign) in [("l", 1.), ("r", -1.)] {
            let node = format!("bpfs4{side}");
            for stroke in [0., 0.1, 0.2] {
                let pull =
                    |label| super::super::run(Path::new(&rig), &node, stroke, 0.1, label).unwrap();
                let mut result = pull(Some(side));
                let peel = result.as_object_mut().unwrap().remove("peel").unwrap();
                assert_eq!(
                    result,
                    pull(None),
                    "instrumentation changed solver or output"
                );
                let sites = peel["sites"].as_array().unwrap();
                assert_eq!(sites.len(), 3);
                let positions: Vec<_> = sites
                    .iter()
                    .map(|s| {
                        let p =
                            Vec3::from_array(serde_json::from_value(s["auditM"].clone()).unwrap());
                        assert!(p.x * sign > 0.);
                        assert!(s["transverseArmM"].as_f64().unwrap() > 0.);
                        p
                    })
                    .collect();
                let spacing = positions[0].distance(positions[1]);
                assert!(spacing > 0.001);
                assert!(
                    (sites[1]["distanceToBoltM"].as_f64().unwrap() as f32 - spacing).abs() < 1e-5
                );
                let samples = peel["history"].as_array().unwrap();
                assert_eq!(samples.len(), 400);
                let mut max_force = 0f32;
                for (k, sample) in samples.iter().enumerate() {
                    let f = Vec3::from_array(
                        serde_json::from_value(sample["toolForceN"].clone()).unwrap(),
                    );
                    assert_eq!(sample["step"], k + 1);
                    max_force = max_force.max(f.length());
                    // Fixture begins staging on step one. One staged force
                    // remains in flight when the target reaches the end.
                    if stroke == 0. || k == 0 || k > 200 {
                        assert_eq!(f, Vec3::ZERO)
                    }
                    if stroke > 0. && k == 1 {
                        assert!(sign * f.x > 0.)
                    }
                    if stroke <= 0.1 {
                        for (seat, site) in sample["seats"].as_array().unwrap().iter().zip(sites) {
                            let g = Vec3::from_array(
                                serde_json::from_value(seat["gapWorldM"].clone()).unwrap(),
                            );
                            assert!(g.is_finite());
                            let lever = Vec3::from_array(
                                serde_json::from_value(seat["leverWorldM"].clone()).unwrap(),
                            );
                            assert_eq!(seat["toolMomentNm"], json!(lever.cross(f).to_array()));
                            assert!(
                                (g.length() - seat["gapM"].as_f64().unwrap() as f32).abs() < 1e-6
                            );
                            assert_eq!(seat["live"], site["links"].as_array().unwrap().len());
                            assert!(seat["lengthsM"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .all(|v| v.as_f64().unwrap() > 0.));
                            assert!(seat["endShiftM"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .all(|v| v.as_f64().unwrap() >= 0.));
                            if stroke == 0. {
                                assert!(g.length() < 0.005);
                                assert_eq!(seat["toolMomentNm"], json!([0., 0., 0.]));
                            }
                        }
                    }
                }
                assert_eq!(result["peakPullN"], json!(max_force));
            }
        }
    }
}
