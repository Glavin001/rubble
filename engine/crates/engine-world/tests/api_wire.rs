//! The World's data types as they cross to other languages (serde, read through
//! `serde_json` as the wasm binding does): camelCase fields, a missing field takes its
//! default, an unknown one is an error, enums tagged by `type`, handles as their bits.
//! Needs no GPU.
use rubble::*;
use serde_json::{from_value, json, to_value, Value};

fn read<T: serde::de::DeserializeOwned>(v: Value) -> T {
    from_value(v.clone()).unwrap_or_else(|e| panic!("{v}: {e}"))
}

fn refused<T: serde::de::DeserializeOwned + std::fmt::Debug>(v: Value) -> String {
    match from_value::<T>(v.clone()) {
        Ok(t) => panic!("{v} was read as {t:?}"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn an_empty_body_def_is_the_default() {
    assert_eq!(read::<BodyDef>(json!({})), BodyDef::default());
}

#[test]
fn a_full_body_def_sets_every_field_it_names() {
    let d: BodyDef = read(json!({
        "type": "dynamic",
        "position": [1.0, 2.0, 3.0],
        "rotation": [0.0, 0.6, 0.0, 0.8],
        "linearVelocity": [4.0, 0.0, -1.0],
        "angularVelocity": [0.0, 2.5, 0.0],
        "linearDamping": 0.1,
        "angularDamping": 0.2,
        "gravityScale": 0.5,
        "motionLocks": { "linearY": true, "angularX": true },
        "isBullet": true,
        "ccdWhenFast": true,
        "isAwake": false,
        "name": "crate",
        "userData": 42
    }));
    let expected = BodyDef {
        body_type: BodyType::Dynamic,
        position: [1.0, 2.0, 3.0],
        rotation: [0.0, 0.6, 0.0, 0.8],
        linear_velocity: [4.0, 0.0, -1.0],
        angular_velocity: [0.0, 2.5, 0.0],
        linear_damping: 0.1,
        angular_damping: 0.2,
        gravity_scale: 0.5,
        motion_locks: MotionLocks {
            linear_y: true,
            angular_x: true,
            ..MotionLocks::default()
        },
        is_bullet: true,
        ccd_when_fast: true,
        is_awake: false,
        name: Some("crate".into()),
        user_data: 42,
        ..BodyDef::default()
    };
    assert_eq!(d, expected);
    // And back: the same object, with every field spelled out.
    let back = to_value(&d).unwrap();
    assert_eq!(back["type"], "dynamic");
    assert_eq!(back["motionLocks"]["linearY"], true);
    assert_eq!(read::<BodyDef>(back), d);
    for (name, t) in [
        ("static", BodyType::Static),
        ("kinematic", BodyType::Kinematic),
        ("dynamic", BodyType::Dynamic),
    ] {
        assert_eq!(read::<BodyDef>(json!({ "type": name })).body_type, t);
    }
}

#[test]
fn an_unknown_field_is_an_error() {
    let e = refused::<BodyDef>(json!({ "bodyType": "dynamic" }));
    assert!(e.contains("bodyType"), "{e}");
    // The Rust spelling is not the wire's.
    refused::<BodyDef>(json!({ "linear_velocity": [0.0, 0.0, 0.0] }));
    refused::<ShapeDef>(json!({ "friction": 0.5 }));
    refused::<ShapeDef>(json!({ "material": { "friction": 0.5, "bounce": 1.0 } }));
    refused::<Geometry>(json!({ "type": "sphere", "radius": 1.0, "height": 2.0 }));
    refused::<Geometry>(
        json!({ "type": "box", "half": [1.0, 1.0, 1.0], "center": [0.0, 0.0, 0.0] }),
    );
    refused::<JointDef>(json!({ "type": "revolute", "base": {}, "angle": 1.0 }));
    refused::<JointDef>(json!({ "type": "weld", "base": { "bodyC": 1 } }));
    refused::<Filter>(json!({ "categoryBits": 1, "categories": 1 }));
    refused::<Transform>(json!({ "position": [0.0, 0.0, 0.0], "scale": 2.0 }));
    refused::<QueryFilter>(json!({ "mask": 1 }));
}

#[test]
fn a_definition_with_a_wrong_type_or_variant_is_an_error() {
    refused::<BodyDef>(json!({ "type": "Dynamic" }));
    refused::<BodyDef>(json!({ "position": [0.0, 0.0] }));
    refused::<Geometry>(json!({ "type": "cone", "radius": 1.0 }));
    // Required fields: a sphere's radius, a box's half extents, a joint's type.
    refused::<Geometry>(json!({ "type": "sphere" }));
    refused::<Geometry>(json!({ "type": "box" }));
    refused::<Geometry>(json!({ "box": { "half": [1.0, 1.0, 1.0] } }));
    refused::<JointDef>(json!({ "base": {} }));
    // A height field is made with `create_height_field_shape`, not from a definition.
    refused::<Geometry>(json!({ "type": "heightField" }));
}

#[test]
fn simple_geometry_round_trips_tagged_by_type() {
    let t = Transform::new([0.0, 1.0, 0.0], [0.5, 0.5, 0.5, 0.5]);
    let cases = [
        (
            Geometry::Sphere {
                center: [0.5, 0.0, 0.0],
                radius: 0.25,
            },
            json!({ "type": "sphere", "center": [0.5, 0.0, 0.0], "radius": 0.25 }),
        ),
        (
            Geometry::Capsule {
                center: [0.0; 3],
                radius: 0.25,
                half_len: 0.5,
            },
            json!({ "type": "capsule", "center": [0.0, 0.0, 0.0], "radius": 0.25, "halfLen": 0.5 }),
        ),
        (
            Geometry::Box {
                half: [1.0, 2.0, 3.0],
                transform: t,
            },
            json!({
                "type": "box",
                "half": [1.0, 2.0, 3.0],
                "transform": { "position": [0.0, 1.0, 0.0], "rotation": [0.5, 0.5, 0.5, 0.5] }
            }),
        ),
        (
            Geometry::Plane {
                normal: [0.0, 1.0, 0.0],
                offset: -2.0,
            },
            json!({ "type": "plane", "normal": [0.0, 1.0, 0.0], "offset": -2.0 }),
        ),
    ];
    for (g, wire) in cases {
        assert_eq!(to_value(&g).unwrap(), wire, "{g:?}");
        assert_eq!(read::<Geometry>(wire), g);
    }
    // The optional fields take their defaults.
    assert_eq!(
        read::<Geometry>(json!({ "type": "box", "half": [1.0, 1.0, 1.0] })),
        Geometry::Box {
            half: [1.0; 3],
            transform: Transform::IDENTITY
        }
    );
    assert_eq!(
        read::<Geometry>(json!({ "type": "sphere", "radius": 1.0 })),
        Geometry::Sphere {
            center: [0.0; 3],
            radius: 1.0
        }
    );
    assert_eq!(
        read::<Geometry>(json!({ "type": "plane", "normal": [0.0, 1.0, 0.0] })),
        Geometry::Plane {
            normal: [0.0, 1.0, 0.0],
            offset: 0.0
        }
    );
}

#[test]
fn a_hull_crosses_as_the_points_it_wraps() {
    let points = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ];
    let g: Geometry = read(json!({ "type": "hull", "hull": { "points": points } }));
    let expected = ConvexHull::from_points(&points.map(glam::Vec3::from_array)).unwrap();
    let Geometry::Hull { hull, transform } = &g else {
        panic!("{g:?}")
    };
    assert_eq!(*hull, expected);
    assert_eq!(*transform, Transform::IDENTITY);
    // Out as its vertices, and in again to the same hull.
    let wire = to_value(&g).unwrap();
    assert_eq!(wire["type"], "hull");
    let out: Vec<[f32; 3]> = from_value(wire["hull"]["points"].clone()).unwrap();
    let vertices: Vec<[f32; 3]> = expected.vertices.iter().map(|v| v.to_array()).collect();
    assert_eq!(out, vertices);
    // In again: the same hull, its vertices and faces cooked in the order the points now
    // come in (so not `==` field for field: the same points and the same face planes).
    let Geometry::Hull {
        hull: again,
        transform,
    } = read::<Geometry>(wire)
    else {
        panic!()
    };
    assert_eq!(transform, Transform::IDENTITY);
    let sorted = |h: &ConvexHull| {
        let mut v: Vec<[u32; 3]> = h
            .vertices
            .iter()
            .map(|p| p.to_array().map(f32::to_bits))
            .collect();
        v.sort();
        let mut f: Vec<[u32; 4]> = h
            .faces
            .iter()
            .map(|f| [f.normal.x, f.normal.y, f.normal.z, f.d].map(f32::to_bits))
            .collect();
        f.sort();
        (v, f)
    };
    assert_eq!(sorted(&again), sorted(&expected));
    // A flat array is not a list of points, a hull needs four points not in one plane,
    // and the points object has no other field.
    refused::<Geometry>(
        json!({ "type": "hull", "hull": { "points": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0] } }),
    );
    refused::<Geometry>(
        json!({ "type": "hull", "hull": { "points": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] } }),
    );
    refused::<Geometry>(json!({ "type": "hull", "hull": { "points": points, "faces": [] } }));
}

#[test]
fn joints_are_tagged_by_type_with_their_base() {
    let a = BodyId::from_bits(1 << 32 | 3);
    let b = BodyId::from_bits(2 << 32 | 9);
    let j: JointDef = read(json!({
        "type": "revolute",
        "base": {
            "bodyA": a.to_bits(),
            "bodyB": b.to_bits(),
            "localFrameA": { "position": [0.5, 0.0, 0.0] },
            "collideConnected": true,
            "breakForce": 1000.0
        },
        "targetAngle": 0.25,
        "spring": { "stiffness": 10.0, "damping": 1.0 },
        "limit": [-1.0, 1.0],
        "motor": [2.0, 50.0]
    }));
    let mut base = JointBase::new(a, b);
    base.local_frame_a = Transform::new([0.5, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]);
    base.collide_connected = true;
    base.break_force = 1000.0;
    let expected = JointDef::Revolute(RevoluteJointDef {
        base,
        target_angle: 0.25,
        spring: Some(Spring {
            stiffness: 10.0,
            damping: 1.0,
        }),
        limit: Some((-1.0, 1.0)),
        motor: Some((2.0, 50.0)),
    });
    assert_eq!(j, expected);
    // Each kind by its name; an empty base is null bodies and identity frames.
    let base = json!({ "bodyA": a.to_bits(), "bodyB": b.to_bits() });
    let kinds = [
        ("prismatic", json!({ "targetTranslation": 0.5 })),
        (
            "spherical",
            json!({ "coneAngle": 0.5, "twistLimit": [-0.1, 0.1] }),
        ),
        (
            "weld",
            json!({ "linearStiffness": 100.0, "plastic": { "yieldTorque": 5.0, "breakBend": 0.3 } }),
        ),
        ("distance", json!({ "length": 2.0 })),
        ("filter", json!({})),
    ];
    for (kind, mut fields) in kinds {
        fields["type"] = json!(kind);
        fields["base"] = base.clone();
        let j: JointDef = read(fields);
        let got = match &j {
            JointDef::Prismatic(d) => {
                assert_eq!(d.target_translation, 0.5);
                &d.base
            }
            JointDef::Spherical(d) => {
                assert_eq!(
                    (d.cone_angle, d.twist_limit),
                    (Some(0.5), Some((-0.1, 0.1)))
                );
                &d.base
            }
            JointDef::Weld(d) => {
                assert_eq!(d.linear_stiffness, Some(100.0));
                assert_eq!(
                    d.plastic,
                    Some(Plastic {
                        yield_torque: 5.0,
                        break_bend: 0.3
                    })
                );
                &d.base
            }
            JointDef::Distance(d) => {
                assert_eq!(d.length, 2.0);
                &d.base
            }
            JointDef::Filter(d) => &d.base,
            other => panic!("{kind}: {other:?}"),
        };
        assert_eq!(*got, JointBase::new(a, b), "{kind}");
    }
    let JointDef::Filter(f) = read(json!({ "type": "filter", "base": {} })) else {
        panic!()
    };
    assert_eq!(f.base, JointBase::new(BodyId::NULL, BodyId::NULL));
    // `custom` is Rust only (a GPU record).
    refused::<JointDef>(json!({ "type": "custom", "bodyA": 0, "bodyB": 0 }));
}

#[test]
fn a_handle_crosses_as_its_bits() {
    let id = BodyId::from_bits(7 << 32 | 12);
    assert_eq!(to_value(id).unwrap(), json!(id.to_bits()));
    assert_eq!(read::<BodyId>(json!(id.to_bits())), id);
    assert_eq!(read::<BodyId>(json!(0)), BodyId::NULL);
    let shape = ShapeId::from_bits(u64::MAX - 1);
    assert_eq!(read::<ShapeId>(to_value(shape).unwrap()), shape);
    let joint = JointId::from_bits(3 << 32 | 1);
    assert_eq!(read::<JointId>(to_value(joint).unwrap()), joint);
    refused::<BodyId>(json!({ "index": 12 }));
    refused::<BodyId>(json!(-1));
}

#[test]
fn filters_use_the_box3d_names() {
    let f: Filter = read(json!({ "categoryBits": 2, "maskBits": 0x00F0, "groupIndex": -3 }));
    assert_eq!(
        f,
        Filter {
            category_bits: 2,
            mask_bits: 0x00F0,
            group_index: -3
        }
    );
    assert_eq!(
        to_value(f).unwrap(),
        json!({ "categoryBits": 2, "maskBits": 0x00F0, "groupIndex": -3 })
    );
    assert_eq!(read::<Filter>(json!({})), Filter::default());
    assert_eq!(
        read::<Filter>(json!({ "maskBits": 1 })),
        Filter {
            mask_bits: 1,
            ..Filter::default()
        }
    );
    let s: ShapeDef = read(json!({ "filter": { "groupIndex": 5 } }));
    assert_eq!(
        s.filter,
        Filter {
            group_index: 5,
            ..Filter::default()
        }
    );
    assert_eq!(
        s,
        ShapeDef {
            filter: s.filter,
            ..ShapeDef::default()
        }
    );
    let q: QueryFilter = read(json!({ "categoryBits": 1, "maskBits": 6 }));
    assert_eq!(
        q,
        QueryFilter {
            category_bits: 1,
            mask_bits: 6
        }
    );
    assert_eq!(read::<QueryFilter>(json!({})), QueryFilter::default());
    // A filter's bits are 16 wide.
    refused::<Filter>(json!({ "categoryBits": 0x1_0000 }));
}

#[test]
fn an_empty_shape_def_and_transform_are_the_defaults() {
    assert_eq!(read::<ShapeDef>(json!({})), ShapeDef::default());
    assert_eq!(read::<Transform>(json!({})), Transform::IDENTITY);
    let s: ShapeDef = read(json!({
        "material": { "friction": 0.9, "restitution": 0.3 },
        "density": 500.0,
        "isSensor": true,
        "enableContactEvents": true,
        "updateBodyMass": false
    }));
    assert_eq!(s.material.friction, 0.9);
    assert_eq!(s.material.restitution, 0.3);
    assert_eq!(
        s.material.contact_offset,
        SurfaceMaterial::default().contact_offset
    );
    assert_eq!(s.density, 500.0);
    assert!(s.is_sensor && s.enable_contact_events && !s.update_body_mass);
    assert_eq!(read::<ShapeDef>(to_value(&s).unwrap()), s);
}
