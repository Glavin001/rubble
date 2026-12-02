//! A polled frame for JavaScript: bulk data as flat typed arrays, the rest as
//! plain objects.

use rubble::*;
use wasm_bindgen::prelude::*;

/// Floats per body move in [`WebFrame::moves`].
pub const MOVE_STRIDE: usize = 16;
const MOVE_ASLEEP: u32 = 1;
const MOVE_WOKE: u32 = 2;
const MOVE_FIRST: u32 = 4;

/// Every ready frame folded into one (`World::poll_coalesced`).
#[wasm_bindgen]
pub struct WebFrame {
    frame: CoalescedFrame,
}

impl WebFrame {
    pub(crate) fn new(_world: &World, frame: CoalescedFrame) -> Self {
        Self { frame }
    }

    pub(crate) fn frame(&self) -> &CoalescedFrame {
        &self.frame
    }
}

#[wasm_bindgen]
impl WebFrame {
    /// Whether any step's results arrived.
    #[wasm_bindgen(getter)]
    pub fn empty(&self) -> bool {
        self.frame.steps.is_none()
    }

    /// The last step folded in (-1: none).
    #[wasm_bindgen(getter, js_name = lastStep)]
    pub fn last_step(&self) -> f64 {
        self.frame.steps.map_or(-1.0, |(_, b)| b as f64)
    }

    /// Steps folded in.
    #[wasm_bindgen(getter, js_name = stepCount)]
    pub fn step_count(&self) -> u32 {
        self.frame.steps.map_or(0, |(a, b)| (b - a + 1) as u32)
    }

    /// Per moved body, [`MOVE_STRIDE`] floats: slot, flags (1 fell asleep, 2
    /// woke, 4 first report), position xyz, rotation xyzw, previous position
    /// xyz, previous rotation xyzw (the current pose on a first report).
    pub fn moves(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.frame.moves.len() * MOVE_STRIDE);
        for m in &self.frame.moves {
            let prev = m.previous.unwrap_or(m.transform);
            let flags = u32::from(m.fell_asleep) * MOVE_ASLEEP
                | u32::from(m.woke) * MOVE_WOKE
                | u32::from(m.previous.is_none()) * MOVE_FIRST;
            out.push(m.body.index() as f32);
            out.push(flags as f32);
            out.extend_from_slice(&m.transform.position);
            out.extend_from_slice(&m.transform.rotation);
            out.extend_from_slice(&prev.position);
            out.extend_from_slice(&prev.rotation);
        }
        out
    }

    /// The results of every ray batch (`castRays`) traced by the steps folded in: one
    /// entry per batch, its `hits` in the order the rays were queued (`null`: no hit).
    #[wasm_bindgen(js_name = rayResults, unchecked_return_type = "RayBatchResult[]")]
    pub fn ray_results(&self) -> Result<JsValue, JsValue> {
        crate::api::to_js(&self.frame.ray_results)
    }

    /// Bodies destroyed for leaving the world (`WorldDef.killBelow` /
    /// `killBounds`), 5 floats each: slot, generation, position xyz. Their
    /// handles are stale; a renderer hides their slot.
    #[wasm_bindgen(js_name = leftWorld)]
    pub fn left_world(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.frame.left_world.len() * 5);
        for l in &self.frame.left_world {
            out.push(l.body.index() as f32);
            out.push(l.body.generation() as f32);
            out.extend_from_slice(&l.position);
        }
        out
    }

    /// The last step's counters (`StepCounters`) as an object, or `null`.
    pub fn counters(&self) -> JsValue {
        let Some(c) = self.frame.counters else {
            return JsValue::NULL;
        };
        let o = js_sys::Object::new();
        let set = |k: &str, v: f64| {
            let _ = js_sys::Reflect::set(&o, &k.into(), &v.into());
        };
        set("awake", f64::from(c.awake_count));
        set("contacts", f64::from(c.contact_count));
        set("colors", f64::from(c.color_count));
        set("bodies", f64::from(c.body_count));
        set("candidates", f64::from(c.candidate_count));
        set("manifolds", f64::from(c.manifold_count));
        set("overflow", f64::from(c.overflow_flags));
        set("colorRounds", f64::from(c.color_rounds));
        o.into()
    }

    /// Each folded step's GPU time (`WorldDef.gpuTiming`): `{ step, totalMs,
    /// spanMs, segments: [[name, ms], ...], unmeasured: [name, ...] }`, in
    /// step order.
    #[wasm_bindgen(js_name = gpuTimes)]
    pub fn gpu_times(&self) -> JsValue {
        js(self
            .frame
            .gpu_times
            .iter()
            .map(|(step, t)| {
                serde_json::json!({
                    "step": step, "totalMs": t.total_ms, "spanMs": t.span_ms,
                    "segments": t.segments.iter().map(|(n, ms)| serde_json::json!([n, ms])).collect::<Vec<_>>(),
                    "unmeasured": t.unmeasured,
                })
            })
            .collect())
    }
}

fn js(v: serde_json::Value) -> JsValue {
    use serde::Serialize;
    v.serialize(&serde_wasm_bindgen::Serializer::json_compatible()).unwrap_or(JsValue::NULL)
}

fn id(bits: u64) -> f64 {
    bits as f64
}

fn ground(g: GroundState) -> &'static str {
    match g {
        GroundState::OnGround => "ground",
        GroundState::OnSteepGround => "steep",
        GroundState::InAir => "air",
    }
}

#[wasm_bindgen]
impl WebFrame {
    /// Every character as the last step left it: `{ id, position, velocity,
    /// ground ('ground' | 'steep' | 'air'), groundNormal, groundBody (handle or
    /// null), groundVelocity, push, userData }`.
    pub fn characters(&self) -> JsValue {
        js(self
            .frame
            .characters
            .iter()
            .map(|c| {
                serde_json::json!({
                    "id": id(c.character.to_bits()), "position": c.position, "velocity": c.velocity,
                    "ground": ground(c.ground), "groundNormal": c.ground_normal,
                    "groundBody": (!c.ground_body.is_null()).then(|| id(c.ground_body.to_bits())),
                    "groundVelocity": c.ground_velocity, "push": c.push, "userData": c.user_data,
                })
            })
            .collect())
    }

    /// `{ id, type ('landed' | 'supportLost' | 'crushed'), groundBody, userData }`.
    #[wasm_bindgen(js_name = characterEvents)]
    pub fn character_events(&self) -> JsValue {
        js(self
            .frame
            .character_events
            .iter()
            .map(|e| {
                let kind = match e.kind {
                    CharacterEventKind::Landed => "landed",
                    CharacterEventKind::SupportLost => "supportLost",
                    CharacterEventKind::Crushed => "crushed",
                };
                serde_json::json!({
                    "id": id(e.character.to_bits()), "type": kind,
                    "groundBody": (!e.ground_body.is_null()).then(|| id(e.ground_body.to_bits())),
                    "userData": e.user_data,
                })
            })
            .collect())
    }

    /// Every projectile in flight, and each one that stopped: `{ id, position,
    /// velocity, alive, energy, hits, userData }`.
    pub fn projectiles(&self) -> JsValue {
        js(self
            .frame
            .projectiles
            .iter()
            .map(|p| {
                serde_json::json!({
                    "id": id(p.projectile.to_bits()), "position": p.position, "velocity": p.velocity,
                    "alive": p.alive, "energy": p.energy, "hits": p.hits, "userData": p.user_data,
                })
            })
            .collect())
    }

    /// `{ id, shape, body, type ('passed' | 'stopped'), thickness, userData }`.
    #[wasm_bindgen(js_name = projectileEvents)]
    pub fn projectile_events(&self) -> JsValue {
        js(self
            .frame
            .projectile_events
            .iter()
            .map(|e| {
                let (kind, thickness) = match e.kind {
                    ProjectileEventKind::Passed { thickness } => ("passed", thickness),
                    ProjectileEventKind::Stopped => ("stopped", 0.0),
                };
                serde_json::json!({
                    "id": id(e.projectile.to_bits()), "shape": id(e.shape.to_bits()),
                    "body": id(e.body.to_bits()), "type": kind, "thickness": thickness,
                    "userData": e.user_data,
                })
            })
            .collect())
    }
}

#[wasm_bindgen]
impl WebFrame {
    /// Every vehicle's state after the last step: `[{ vehicle, state }]`,
    /// `state` the `VehicleState` (camelCase: forwardSpeed, engineRpm, gear,
    /// wheels, partsLost, partsBroken, ...).
    pub fn vehicles(&self) -> JsValue {
        js(self
            .frame
            .vehicles
            .iter()
            .map(|v| serde_json::json!({ "vehicle": v.vehicle.0, "state": v.state }))
            .collect())
    }

    /// One vehicle's `VehicleState` after the last step (`null`: not in this
    /// frame).
    #[wasm_bindgen(js_name = vehicleState)]
    pub fn vehicle_state(&self, vehicle: u32) -> JsValue {
        match self.frame.vehicles.iter().rev().find(|v| v.vehicle.0 == vehicle) {
            Some(v) => js(serde_json::to_value(&v.state).unwrap_or_default()),
            None => JsValue::NULL,
        }
    }

    /// What broke, in step order: `{ step, type: 'joint', joint, index, force,
    /// torque, userData }`, `{ step, type: 'mount', vehicle, index, wheel,
    /// force, torque }`, `{ step, type: 'beam', softBody, beam, force }`,
    /// `{ step, type: 'piece', softBody, nodes, parts, mass }`. Other kinds
    /// (destructibles, assemblies) come as `{ step, type: 'other' }`.
    #[wasm_bindgen(js_name = destructionEvents)]
    pub fn destruction_events(&self) -> JsValue {
        js(self
            .frame
            .destruction_events
            .iter()
            .map(|(step, e)| {
                let step = *step as f64;
                match e {
                    DestructionEvent::JointBroke { joint, force, torque, user_data } => serde_json::json!({
                        "step": step, "type": "joint", "joint": id(joint.to_bits()), "index": joint.index(),
                        "force": force, "torque": torque, "userData": user_data,
                    }),
                    DestructionEvent::MountBroke(m) => serde_json::json!({
                        "step": step, "type": "mount", "vehicle": m.vehicle, "index": m.index, "wheel": m.wheel,
                        "force": m.force, "torque": m.torque,
                    }),
                    DestructionEvent::BeamBroke(b) => serde_json::json!({
                        "step": step, "type": "beam", "softBody": b.soft_body, "beam": b.beam, "force": b.force,
                    }),
                    DestructionEvent::PieceDetached(p) => serde_json::json!({
                        "step": step, "type": "piece", "softBody": p.soft_body.0, "nodes": p.nodes,
                        "parts": p.parts, "mass": p.mass,
                    }),
                    _ => serde_json::json!({ "step": step, "type": "other" }),
                }
            })
            .collect())
    }
}

#[wasm_bindgen]
impl WebFrame {
    /// The last step's terrain counters (`TerrainStepReport`), or `null` when
    /// no area was open: `{ blocks, maxSpeed, particles, live, parcels,
    /// deposited, escaped, airborne, bodySpeed, wheels, areaSpeed: [..] }`
    /// (`areaSpeed[slot]`, `areaAirborne`, `areaBodySpeed` by area slot).
    pub fn terrain(&self) -> JsValue {
        let Some(r) = self.frame.terrain else {
            return JsValue::NULL;
        };
        js(serde_json::json!({
            "blocks": r.blocks, "maxSpeed": r.max_speed, "particles": r.particles, "live": r.live,
            "parcels": r.parcels, "deposited": r.deposited, "escaped": r.escaped,
            "airborne": r.airborne, "bodySpeed": r.body_speed, "wheels": r.wheels,
            "areaSpeed": r.area_speed, "areaBodySpeed": r.area_body_speed, "areaAirborne": r.area_airborne,
        }))
    }

    /// Areas that baked in the folded steps: `[{ slot, shape }]` (the shape's
    /// samples in `heightFieldHeights` follow by this frame).
    #[wasm_bindgen(js_name = terrainBakes)]
    pub fn terrain_bakes(&self) -> JsValue {
        js(self
            .frame
            .terrain_bakes
            .iter()
            .map(|b| serde_json::json!({ "slot": b.slot, "shape": id(b.shape.to_bits()) }))
            .collect())
    }

    /// The open areas' live ground after the last step: `[{ slot, shape,
    /// window: [i0, j0, ni, nj], heights }]`, `heights` a `Float32Array` of
    /// `ni × nj` (j then i) in the heightfield's local y.
    #[wasm_bindgen(js_name = terrainSurface)]
    pub fn terrain_surface(&self) -> js_sys::Array {
        self.frame
            .terrain_surface
            .iter()
            .map(|v| {
                let o = js_sys::Object::new();
                let set = |k: &str, x: JsValue| {
                    let _ = js_sys::Reflect::set(&o, &k.into(), &x);
                };
                set("slot", v.slot.into());
                set("shape", id(v.shape.to_bits()).into());
                set("window", js_sys::Uint32Array::from(&v.window[..]).into());
                set("heights", js_sys::Float32Array::from(v.heights.as_slice()).into());
                JsValue::from(o)
            })
            .collect()
    }
}
