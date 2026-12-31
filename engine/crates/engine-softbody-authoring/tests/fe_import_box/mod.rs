//! A hand-built coarse car shaped like a simple car (our own content, for the FE import
//! emitter's tests): a braced box body (six stations of four nodes, belt-level and floor
//! braces), a greenhouse (A, B and C pillars and the roof), two front rails with a bumper
//! cross member, a centre floor line, two doors on hinge and latch break groups, an engine
//! lump on four bounded and four plain mounts with two push-only stops to the firewall foot,
//! four hubs for raycast wheels, and a collision skin closed but for the two door
//! apertures, which the doors fill with a 10 mm shut gap.
//!
//! Rubble's axes: +X left, +Y up, +Z forward; the ground at y = 0, the front axle at z = 0.
//! `tests/data/fe_import/box_coarse.json` is this function's output
//! (`FE_IMPORT_WRITE_FIXTURE=1 cargo test ... fixture_is_the_generators` rewrites it).

use engine_softbody_authoring::authoring::fe_import::coarse::*;
use engine_vehiclegen::crash::Zone;
use glam::DVec3;

mod body;
use body::body;

/// The body's stations along +Z: nose, front axle, firewall (A), B, rear axle (C), tail.
const ST: [f64; 6] = [0.85, 0.0, -0.55, -1.65, -2.6, -3.35];
const HALF_W: f64 = 0.85;
const LO: f64 = 0.30;
const HI: f64 = 0.85;

struct B {
    car: CoarseCar,
}

fn side(s: char) -> f64 {
    if s == 'l' {
        1.0
    } else {
        -1.0
    }
}

impl B {
    fn part(&mut self, name: &str, class: PartClass, zone: Zone) {
        self.car.parts.push(CoarsePart {
            name: name.into(),
            class,
            zone,
            self_group: None,
        });
    }
    fn node(
        &mut self,
        name: &str,
        part: &str,
        p: [f64; 3],
        mass: f64,
        contact: bool,
        zone: Option<Zone>,
    ) {
        self.car.nodes.push(CoarseNode {
            name: name.into(),
            part: part.into(),
            pos: p,
            mass,
            contact,
            zone,
        });
    }
    fn pos(&self, n: &str) -> DVec3 {
        DVec3::from_array(
            self.car
                .nodes
                .iter()
                .find(|x| x.name == n)
                .unwrap_or_else(|| panic!("no node {n}"))
                .pos,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn beam(
        &mut self,
        a: &str,
        b: &str,
        part: &str,
        role: BeamRole,
        kind: BeamKind,
        yield_n: Option<f64>,
        break_n: Option<f64>,
        group: Option<&str>,
    ) {
        self.car.beams.push(CoarseBeam {
            a: a.into(),
            b: b.into(),
            part: part.into(),
            kind,
            role,
            yield_n,
            break_n,
            k: None,
            deform_limit: None,
            deform_limit_expansion: None,
            break_at_expansion: false,
            tension_yield_n: None,
            sheet_sites: None,
            break_group: group.map(str::to_string),
            deform_group: None,
            precompression: None,
        });
    }
    /// A plain member that yields at `y` and never breaks.
    fn member(&mut self, a: &str, b: &str, part: &str, role: BeamRole, y: f64) {
        self.beam(a, b, part, role, BeamKind::Normal, Some(y), None, None);
    }
    /// A triangle wound to face away from `centre`.
    fn tri(&mut self, a: &str, b: &str, c: &str, part: &str, centre: DVec3) {
        let (pa, pb, pc) = (self.pos(a), self.pos(b), self.pos(c));
        let n = (pb - pa).cross(pc - pa);
        let out = (pa + pb + pc) / 3.0 - centre;
        let nodes = if n.dot(out) >= 0.0 {
            [a, b, c]
        } else {
            [a, c, b]
        };
        self.car.triangles.push(CoarseTri {
            nodes: nodes.map(str::to_string),
            part: part.into(),
            inner: false,
            break_group: None,
        });
    }
    /// A quad's two triangles (corners in order round it).
    fn quad(&mut self, q: [&str; 4], part: &str, centre: DVec3) {
        self.tri(q[0], q[1], q[2], part, centre);
        self.tri(q[0], q[2], q[3], part, centre);
    }
}

fn b(i: usize, s: char, h: &str) -> String {
    format!("b{i}_{s}_{h}")
}

/// The engine lump and its mounts and stops.
fn engine(k: &mut B) {
    let mut names = Vec::new();
    for s in ['l', 'r'] {
        for (h, y) in [("lo", 0.60), ("hi", 0.80)] {
            for (e, z) in [("f", 0.65), ("r", 0.15)] {
                let n = format!("eng_{s}_{h}_{e}");
                k.node(&n, "engine", [side(s) * 0.25, y, z], 18.75, true, None);
                names.push(n);
            }
        }
    }
    for i in 0..names.len() {
        for j in i + 1..names.len() {
            let (a, c) = (names[i].clone(), names[j].clone());
            k.beam(
                &a,
                &c,
                "engine",
                BeamRole::Structure,
                BeamKind::Normal,
                None,
                None,
                None,
            );
        }
    }
    let bounded = || BeamKind::Bounded {
        travel: 0.05,
        limit_k: None,
    };
    for s in ['l', 'r'] {
        let e = |h: &str, f: &str| format!("eng_{s}_{h}_{f}");
        let mounts = [
            (e("lo", "f"), format!("rail_{s}0"), bounded()),
            (e("lo", "r"), format!("rail_{s}1"), bounded()),
            (e("hi", "f"), b(0, s, "hi"), BeamKind::Normal),
            (e("hi", "r"), b(1, s, "hi"), BeamKind::Normal),
        ];
        for (a, c, kind) in mounts {
            let rubber = matches!(kind, BeamKind::Bounded { .. });
            k.beam(
                &a,
                &c,
                "engine",
                BeamRole::Mount,
                kind,
                Some(30e3),
                Some(60e3),
                Some("engine_mount"),
            );
            if rubber {
                // (a rubber mount: soft within its travel, the limit spring past it)
                k.car.beams.last_mut().unwrap().k = Some(5e5);
            }
        }
        k.beam(
            &e("lo", "r"),
            "floor2",
            "engine",
            BeamRole::Stop,
            BeamKind::Support,
            None,
            None,
            None,
        );
    }
}

/// A door in the side's B-A aperture: four outer corners 10 mm inside it, two inner nodes,
/// hinges to the A station and the one ahead, latches to the B station and the one behind.
fn door(k: &mut B, s: char) {
    let part = if s == 'l' { "door_FL" } else { "door_FR" };
    let up = s.to_ascii_uppercase();
    let n = |x: &str| format!("door_{up}_{x}");
    let x = side(s) * HALF_W;
    let xi = side(s) * 0.72;
    for (c, p) in [
        ("fl", [x, LO + 0.01, ST[2] - 0.01]),
        ("fh", [x, HI - 0.01, ST[2] - 0.01]),
        ("rh", [x, HI - 0.01, ST[3] + 0.01]),
        ("rl", [x, LO + 0.01, ST[3] + 0.01]),
        ("if", [xi, 0.575, -0.70]),
        ("ir", [xi, 0.575, -1.50]),
    ] {
        k.node(&n(c), part, p, 25.0 / 6.0, true, None);
    }
    let all = ["fl", "fh", "rh", "rl", "if", "ir"];
    for i in 0..6 {
        for j in i + 1..6 {
            let outer = i < 4 && j < 4;
            k.member(
                &n(all[i]),
                &n(all[j]),
                part,
                if outer {
                    BeamRole::Panel
                } else {
                    BeamRole::Brace
                },
                30e3,
            );
        }
    }
    let (hg, lg) = (format!("door_{s}_hinge"), format!("door_{s}_latch"));
    // (each edge's top and bottom also held across the car, to the floor line: the door
    // cannot turn about its length)
    for (a, c) in [
        (n("if"), b(2, s, "lo")),
        (n("if"), b(2, s, "hi")),
        (n("fh"), b(1, s, "hi")),
        (n("fl"), b(1, s, "lo")),
        (n("fh"), "floor2".into()),
        (n("fl"), "floor2".into()),
    ] {
        k.beam(
            &a,
            &c,
            part,
            BeamRole::Hinge,
            BeamKind::Normal,
            Some(16e3),
            Some(40e3),
            Some(&hg),
        );
    }
    for (a, c) in [
        (n("ir"), b(3, s, "lo")),
        (n("ir"), b(3, s, "hi")),
        (n("rh"), b(4, s, "hi")),
        (n("rl"), b(4, s, "lo")),
        (n("rh"), "floor3".into()),
        (n("rl"), "floor3".into()),
    ] {
        k.beam(
            &a,
            &c,
            part,
            BeamRole::Latch,
            BeamKind::Normal,
            Some(20e3),
            Some(50e3),
            Some(&lg),
        );
    }
}

/// The hubs: an inner and an outer node per wheel, tied to the stations around them.
fn hubs(k: &mut B) {
    for (w, z, st) in [
        ("fl", 0.0, 1usize),
        ("fr", 0.0, 1),
        ("rl", -2.6, 4),
        ("rr", -2.6, 4),
    ] {
        let s = w.chars().nth(1).unwrap();
        let part = format!("hub_{w}");
        let (hi, ho) = (format!("hub_{w}_i"), format!("hub_{w}_o"));
        k.node(&hi, &part, [side(s) * 0.52, LO, z], 6.0, false, None);
        k.node(&ho, &part, [side(s) * 0.72, LO, z], 6.0, false, None);
        let mount = |k: &mut B, a: &str, c: &str| {
            k.beam(
                a,
                c,
                &part,
                BeamRole::Mount,
                BeamKind::Normal,
                None,
                None,
                None,
            )
        };
        mount(k, &hi, &ho);
        let inner_to = if st == 1 {
            format!("rail_{s}1")
        } else {
            "floor4".to_string()
        };
        for c in [
            b(st, s, "lo"),
            b(st, s, "hi"),
            b(st - 1, s, "lo"),
            b(st + 1, s, "lo"),
            inner_to.clone(),
        ] {
            mount(k, &hi, &c);
        }
        for c in [
            b(st, s, "hi"),
            b(st - 1, s, "lo"),
            b(st + 1, s, "lo"),
            inner_to,
        ] {
            mount(k, &ho, &c);
        }
        let name = w.to_ascii_uppercase();
        k.car.wheels.push(CoarseWheel {
            name: name.clone(),
            center: [side(s) * 0.62, LO, z],
            radius: 0.30,
            width: 0.20,
            mass: 18.0,
            hub: [hi, ho],
            arm: None,
            driven: name.starts_with('R'),
            steered: name.starts_with('F'),
        });
    }
}

/// The collision skin (outer triangles facing out).
fn skin(k: &mut B) {
    let c = DVec3::new(0.0, 0.7, -1.2);
    k.quad(
        [
            &b(0, 'l', "lo"),
            &b(0, 'r', "lo"),
            &b(0, 'r', "hi"),
            &b(0, 'l', "hi"),
        ],
        "body",
        c,
    );
    k.quad(
        [
            &b(5, 'l', "lo"),
            &b(5, 'r', "lo"),
            &b(5, 'r', "hi"),
            &b(5, 'l', "hi"),
        ],
        "body",
        c,
    );
    for i in 0..5 {
        for s in ['l', 'r'] {
            if i != 2 {
                k.quad(
                    [
                        &b(i, s, "lo"),
                        &b(i + 1, s, "lo"),
                        &b(i + 1, s, "hi"),
                        &b(i, s, "hi"),
                    ],
                    "body",
                    c,
                );
            }
        }
        k.quad(
            [
                &b(i, 'l', "lo"),
                &b(i + 1, 'l', "lo"),
                &b(i + 1, 'r', "lo"),
                &b(i, 'r', "lo"),
            ],
            "body",
            c,
        );
        if !(2..=3).contains(&i) {
            k.quad(
                [
                    &b(i, 'l', "hi"),
                    &b(i + 1, 'l', "hi"),
                    &b(i + 1, 'r', "hi"),
                    &b(i, 'r', "hi"),
                ],
                "body",
                c,
            );
        }
    }
    k.quad(
        [&b(2, 'l', "hi"), &b(2, 'r', "hi"), "roof_a_r", "roof_a_l"],
        "body",
        c,
    );
    k.quad(
        [&b(4, 'l', "hi"), &b(4, 'r', "hi"), "roof_c_r", "roof_c_l"],
        "body",
        c,
    );
    for s in ['l', 'r'] {
        let r = |x: &str| format!("roof_{x}_{s}");
        k.quad(
            [&b(2, s, "hi"), &b(3, s, "hi"), &r("b"), &r("a")],
            "body",
            c,
        );
        k.quad(
            [&b(3, s, "hi"), &b(4, s, "hi"), &r("c"), &r("b")],
            "body",
            c,
        );
    }
    k.quad(["roof_a_l", "roof_b_l", "roof_b_r", "roof_a_r"], "body", c);
    k.quad(["roof_b_l", "roof_c_l", "roof_c_r", "roof_b_r"], "body", c);
    for (s, part) in [('L', "door_FL"), ('R', "door_FR")] {
        let n = |x: &str| format!("door_{s}_{x}");
        k.quad([&n("fl"), &n("rl"), &n("rh"), &n("fh")], part, c);
    }
}

/// The box car.
pub fn box_car() -> CoarseCar {
    let mut k = B {
        car: CoarseCar {
            format: FORMAT,
            name: "fe_box".into(),
            source: "hand-built test car (engine-softbody-authoring tests/fe_import_box)".into(),
            parts: Vec::new(),
            nodes: Vec::new(),
            beams: Vec::new(),
            triangles: Vec::new(),
            wheels: Vec::new(),
            refs: Refs {
                origin: "b1_r_lo".into(),
                back: "b2_r_lo".into(),
                left: "b1_l_lo".into(),
                up: "b1_r_hi".into(),
            },
            gauges: Vec::new(),
            expect: Expect { total_mass: 0.0 },
            tri_aero: None,
            friction: None,
            visual: None,
        },
    };
    k.part("body", PartClass::Body, Zone::Cabin);
    k.part("rails", PartClass::Body, Zone::FrontLower);
    k.part("engine", PartClass::Lump, Zone::Other);
    k.part("door_FL", PartClass::Closure, Zone::Door);
    k.part("door_FR", PartClass::Closure, Zone::Door);
    for w in ["fl", "fr", "rl", "rr"] {
        k.part(&format!("hub_{w}"), PartClass::Wheel, Zone::Wheel);
    }
    body(&mut k);
    engine(&mut k);
    door(&mut k, 'l');
    door(&mut k, 'r');
    hubs(&mut k);
    skin(&mut k);
    for (name, a, c) in [
        ("wheelbase_left", "hub_fl_i", "hub_rl_i"),
        ("wheelbase_right", "hub_fr_i", "hub_rr_i"),
        ("door_left", "b2_l_hi", "b3_l_hi"),
        ("door_right", "b2_r_hi", "b3_r_hi"),
        ("cabin_width", "b3_l_hi", "b3_r_hi"),
        ("roof_height", "b3_l_lo", "roof_b_l"),
        ("front_overhang", "b0_l_lo", "b1_l_lo"),
    ] {
        k.car.gauges.push(CoarseGauge {
            name: name.into(),
            a: a.into(),
            b: c.into(),
        });
    }
    k.car.expect.total_mass = k.car.total_mass();
    k.car
}
