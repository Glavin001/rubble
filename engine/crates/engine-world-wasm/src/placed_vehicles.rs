//! Drivable soft vehicles placed in a World a page built itself (`sandbox.html`): the
//! vehicles of a scene the page made body by body with `create`, `createBody` and
//! `createShape`, each at its own place and heading. The scene builders
//! (`createBrickRingDrive`, `createShowcase`) place theirs at whole quarter turns; a page
//! that lets people place cars needs any heading.
//!
//! Two calls, so the vehicles' GPU kernels compile without blocking (as the scene builders
//! do) and the World is borrowed only by the synchronous one:
//! `prepareVehicleFleet(spec)` builds and places the fleet on the CPU and compiles its
//! kernels (`createComputePipelineAsync`), resolving to an [`VehicleFleet`];
//! `addVehicleFleet(fleet)` puts it in the World (`World::add_explicit_vehicles`, once per
//! World), coupled two way with the World's bodies as every scene's vehicles are. Nothing
//! about the vehicles' physics is chosen here: self-collision and vehicle–vehicle contact
//! are the solver's own (on), and the coupling is `ExplicitVehiclesDef`'s default but for
//! the room and mask the spec gives.

use crate::{err, res, WebWorld};
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, JbeamWheels};
use glam::{Quat, Vec3};
use rubble::showcase_scene::jbeam_vehicle_on;
use rubble::ExplicitVehiclesDef;
use wasm_bindgen::prelude::*;

/// The vehicles' own flat ground when the scene has none (m): far below anything a page
/// places, so it never meets a vehicle in a run (the World's bodies fall past it too).
const NO_GROUND: f32 = -1.0e6;

/// A fleet built, placed and with its kernels compiled, ready for
/// [`WebWorld::add_vehicle_fleet`].
#[wasm_bindgen]
pub struct VehicleFleet {
    vehicles: Vec<ExplicitBeams>,
    /// Each vehicle's forward at placement.
    forward: Vec<Vec3>,
    def: ExplicitVehiclesDef,
}

fn num(v: &serde_json::Value, k: &str, d: f64) -> f64 {
    v.get(k).and_then(|x| x.as_f64()).unwrap_or(d)
}

/// One model (`{ jbeam: [[name, text]], pc }` or `{ truck }`) on raycast wheels, facing +Z.
fn build_model(v: &serde_json::Value, settings: ExplicitBeamsSettings) -> Result<ExplicitBeams, JsValue> {
    if let Some(truck) = v.get("truck").and_then(|t| t.as_str()) {
        return Ok(ExplicitBeams::from_truck_raycast(truck, None, Vec3::ZERO, 0.0, Vec3::ZERO, settings).map_err(err)?.0);
    }
    let files = v
        .get("jbeam")
        .and_then(|f| f.as_array())
        .ok_or_else(|| err("prepareVehicleFleet: a model needs `truck` or `jbeam`"))?;
    let files: Vec<(&str, &str)> = files
        .iter()
        .map(|f| (f.get(0).and_then(|x| x.as_str()).unwrap_or(""), f.get(1).and_then(|x| x.as_str()).unwrap_or("")))
        .collect();
    let pc = v.get("pc").and_then(|t| t.as_str());
    Ok(res(jbeam_vehicle_on(&files, pc, settings, JbeamWheels::Raycast))?.0)
}

/// The middle of the collision skin's box (every node's when it has no triangles): a
/// file's helper nodes can sit off to one side of the body.
fn skin_middle(sim: &ExplicitBeams) -> Vec3 {
    let mut lo = Vec3::MAX;
    let mut hi = Vec3::MIN;
    let mut take = |p: Vec3| {
        lo = lo.min(p);
        hi = hi.max(p);
    };
    if sim.triangles.is_empty() {
        sim.nodes.iter().for_each(|n| take(n.pos));
    } else {
        sim.triangles.iter().flat_map(|t| t.nodes).for_each(|i| take(sim.nodes[i as usize].pos));
    }
    0.5 * (lo + hi)
}

/// `template` (facing +Z) turned `yaw` radians about +Y (forward = (sin yaw, 0, cos yaw)),
/// its skin's middle over `at`'s x and z and resting on `at.y`: its lowest wheel's bottom
/// 2 cm up (the suspension fully extended; it settles by its sag) or its lowest node at
/// the solver's spawn clearance, whichever is higher (the rule `explicitSim` spawns by).
fn place(template: &ExplicitBeams, at: Vec3, yaw: f32, ground: f32) -> ExplicitBeams {
    let mut sim = template.clone();
    if yaw != 0.0 {
        let q = Quat::from_rotation_y(yaw);
        for n in &mut sim.nodes {
            n.pos = q * n.pos;
            n.vel = q * n.vel;
        }
    }
    let mid = skin_middle(&sim);
    let lowest = sim.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    let wheel_low = sim.drive.as_ref().map(|d| {
        d.config
            .wheels
            .iter()
            .map(|w| 0.5 * (sim.nodes[w.node1 as usize].pos.y + sim.nodes[w.node2 as usize].pos.y) - w.radius)
            .fold(f32::MAX, f32::min)
    });
    let rise = match wheel_low {
        Some(wl) => (sim.spawn_clearance() - lowest).max(0.02 - wl),
        None => sim.spawn_clearance() - lowest,
    };
    let shift = Vec3::new(at.x - mid.x, at.y + rise, at.z - mid.z);
    for n in &mut sim.nodes {
        n.pos += shift;
        n.vel = Vec3::ZERO;
    }
    sim.origin = Vec3::ZERO;
    sim.ground = ground;
    sim
}

/// The fleet `spec` describes, placed, and the coupling it is added with.
fn fleet_of(spec: &serde_json::Value) -> Result<VehicleFleet, JsValue> {
    let drag = spec.get("drag").and_then(|x| x.as_bool()).unwrap_or(true);
    let settings = ExplicitBeamsSettings { fast_inv_sqrt: true, drag, turbulence: drag, ..Default::default() };
    let models = spec
        .get("models")
        .and_then(|m| m.as_array())
        .ok_or_else(|| err("prepareVehicleFleet: spec.models, an array of models"))?;
    let templates = models.iter().map(|m| build_model(m, settings)).collect::<Result<Vec<_>, _>>()?;
    let list = spec
        .get("vehicles")
        .and_then(|v| v.as_array())
        .filter(|l| !l.is_empty())
        .ok_or_else(|| err("prepareVehicleFleet: spec.vehicles, a non-empty array"))?;
    let ground = spec.get("ground").and_then(|g| g.as_f64()).map_or(NO_GROUND, |g| g as f32);
    let mut vehicles = Vec::with_capacity(list.len());
    let mut forward = Vec::with_capacity(list.len());
    for (i, v) in list.iter().enumerate() {
        let m = num(v, "model", 0.0) as usize;
        let template = templates
            .get(m)
            .ok_or_else(|| err(format!("prepareVehicleFleet: vehicles[{i}].model {m}: there are {} models", templates.len())))?;
        let at = v.get("at").and_then(|a| a.as_array());
        let c = |k: usize| at.and_then(|a| a.get(k)).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
        let yaw = num(v, "yaw", 0.0) as f32;
        if ![c(0), c(1), c(2), yaw].iter().all(|x| x.is_finite()) {
            return Err(err(format!("prepareVehicleFleet: vehicles[{i}]: position or yaw not finite")));
        }
        vehicles.push(place(template, Vec3::new(c(0), c(1), c(2)), yaw, ground));
        forward.push(Vec3::new(yaw.sin(), 0.0, yaw.cos()));
    }
    // Coupling room per vehicle (`CouplingCapacity`): the bodies and shapes one vehicle may
    // meet in one World step; more fails the step naming the limit (never drops one).
    let shapes = num(spec, "shapes", 256.0).clamp(1.0, 1024.0) as u32;
    let mut def = ExplicitVehiclesDef {
        capacity: engine_webgpu::CouplingCapacity { bodies: shapes, shapes, planes: (16 * shapes).min(65_535) },
        mask: num(spec, "mask", f64::from(u16::MAX)) as u16,
        // A drive: the vehicles stay awake while driven, as the brick ring drive's
        // (`ring_coupling`): a driver's input reaches a car that never sleeps.
        sleep: None,
        ..ExplicitVehiclesDef::default()
    };
    if let Some(on) = spec.get("bitExact").and_then(|x| x.as_bool()) {
        def.bit_exact = on;
    }
    Ok(VehicleFleet { vehicles, forward, def })
}

/// What a page needs to drive and draw vehicle `v` of `fleet` once added: its node and
/// beam counts and offsets in the World's buffers, its collision triangles (node indices
/// within the vehicle), its mass, whether it drives (raycast wheels), and its rearmost and
/// frontmost skin nodes along the heading it was placed at (the page's heading readout).
fn vehicle_info(world: &rubble::World, fleet: &VehicleFleet, v: usize) -> serde_json::Value {
    let sim = &fleet.vehicles[v];
    let g = world.explicit_vehicles();
    let forward = fleet.forward[v];
    let skin: Vec<u32> = if sim.triangles.is_empty() {
        (0..sim.nodes.len() as u32).collect()
    } else {
        sim.triangles.iter().flat_map(|t| t.nodes).collect()
    };
    let along = |i: &u32| sim.nodes[*i as usize].pos.dot(forward);
    let rear = skin.iter().copied().min_by(|a, b| along(a).total_cmp(&along(b))).unwrap_or(0);
    let front = skin.iter().copied().max_by(|a, b| along(a).total_cmp(&along(b))).unwrap_or(0);
    serde_json::json!({
        "nodes": sim.nodes.len(),
        "beams": sim.beams.len(),
        "nodeOffset": g.map_or(0, |g| g.node_offset(v)),
        "beamOffset": g.map_or(0, |g| g.beam_offset(v)),
        "triangles": sim.triangles.iter().flat_map(|t| t.nodes).collect::<Vec<u32>>(),
        "mass": sim.nodes.iter().map(|n| f64::from(n.mass)).sum::<f64>(),
        "drivable": sim.drive.is_some(),
        "wheels": sim.drive.as_ref().map_or(0, |d| d.config.wheels.len()),
        "axisNodes": [rear, front],
    })
}

#[wasm_bindgen]
impl VehicleFleet {
    /// Vehicles in the fleet.
    #[wasm_bindgen(js_name = vehicleCount)]
    pub fn vehicle_count(&self) -> u32 {
        self.vehicles.len() as u32
    }
}

#[wasm_bindgen]
impl WebWorld {
    /// Build and place drivable vehicles for [`Self::add_vehicle_fleet`], their GPU kernels
    /// compiled without blocking first: a promise of the [`VehicleFleet`]. `spec`:
    /// `{ models: [{ jbeam: [[name, text]], pc } | { truck }] (each on raycast wheels),
    /// vehicles: [{ model (index, default 0), at: [x, y, z] (the ground point under the
    /// vehicle's middle), yaw (radians about +Y; 0 faces +Z, forward (sin yaw, 0, cos yaw)) }],
    /// ground (the vehicles' own flat ground height; absent or null: none), shapes (coupling
    /// room per vehicle, 1..1024, default 256), mask (the vehicles' collision mask: leave out
    /// the World's ground, whose plane they replace with their own; default all), drag
    /// (default true), bitExact (default the engine's) }`. `progress(line)` (optional) hears
    /// each kernel's compile. Rejects if the browser loses the device meanwhile.
    #[wasm_bindgen(js_name = prepareVehicleFleet)]
    pub fn prepare_vehicle_fleet(&self, spec: JsValue, progress: Option<js_sys::Function>) -> Result<js_sys::Promise, JsValue> {
        let spec: serde_json::Value = serde_wasm_bindgen::from_value(spec).map_err(err)?;
        if self.world.explicit_vehicles().is_some() {
            return Err(err("prepareVehicleFleet: this world already has its vehicles"));
        }
        let device = self.world.device().clone();
        Ok(wasm_bindgen_futures::future_to_promise(async move {
            let hear = crate::hear_fn(progress);
            hear("spawn".into());
            let fleet = fleet_of(&spec)?;
            let mut specs =
                engine_webgpu::ExplicitBeamsGpu::compute_specs_for(&fleet.vehicles, Some(fleet.def.capacity), fleet.def.bit_exact);
            // The modules a frame can reach compiled ahead (the brick ring drive's warm-up).
            let split = engine_webgpu::ExplicitBeamsGpu::self_split_reachable(&specs)
                && engine_exec::explicit_plan::perf_bits::self_split_default();
            engine_webgpu::ExplicitBeamsGpu::ahead_reachable(&mut specs, split);
            crate::warm_pipelines(&device, &specs, hear).await.map_err(err)?;
            Ok(JsValue::from(fleet))
        }))
    }

    /// Put `fleet` (from [`Self::prepare_vehicle_fleet`]) in this world: they step from
    /// the next step on, coupled two way with its bodies. Once per world. Returns `{
    /// vehicles: [{ nodes, beams, nodeOffset, beamOffset, triangles (flat node indices
    /// within the vehicle), mass (kg), drivable, wheels, axisNodes: [rear, front] }] }`; the
    /// node buffer (`explicitNodesBuffer`: 3 `vec4<f32>` a node, its position relative to
    /// its vehicle's origin and mass, velocity, force) and the origins (`explicitMiscBuffer`:
    /// one `vec4` a vehicle, x y z as `f32` bits) give where they are.
    #[wasm_bindgen(js_name = addVehicleFleet)]
    pub fn add_vehicle_fleet(&mut self, fleet: &VehicleFleet) -> Result<JsValue, JsValue> {
        res(self.world.add_explicit_vehicles(&fleet.vehicles, &fleet.def))?;
        let vehicles: Vec<serde_json::Value> = (0..fleet.vehicles.len()).map(|v| vehicle_info(&self.world, fleet, v)).collect();
        Ok(crate::vehicle::js(serde_json::json!({ "vehicles": vehicles })))
    }
}
