//! The one-World showcase (`one-world.html`): `rubble::showcase_scene`'s staged crashes
//! on the page's device, the layout a page frames them by, and the explicit vehicles'
//! buffers a skinned renderer (`showcase-car-render.mjs`) reads in place.

use crate::{err, gpu_buffer, res, WebWorld};
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};
use rubble::explicit_scene::town_coupling;
use rubble::showcase_scene::{
    jbeam_vehicle, showcase, showcase_layout, ShowcaseHouses, ShowcaseLayout, ShowcasePreset,
};
use rubble::GpuContext;
use wasm_bindgen::prelude::*;

fn num(v: &serde_json::Value, k: &str, d: f64) -> f64 {
    v.get(k).and_then(|x| x.as_f64()).unwrap_or(d)
}

fn preset(v: &serde_json::Value) -> Result<ShowcasePreset, JsValue> {
    let name = v.get("preset").and_then(|p| p.as_str()).unwrap_or("house");
    ShowcasePreset::parse(name).ok_or_else(|| {
        err(format!(
            "unknown preset `{name}`: house, crates, twoway, convoy"
        ))
    })
}

fn layout_js(l: &ShowcaseLayout) -> JsValue {
    use serde::Serialize;
    serde_json::json!({
        "preset": l.preset,
        "ground": l.ground,
        "houses": l.houses,
        "vehicles": l.vehicles.iter().map(|v| serde_json::json!({ "front": v.front, "speed": v.speed, "turns": v.turns })).collect::<Vec<_>>(),
        "impact": l.impact,
        "impactTime": l.impact_time,
        "ropes": l.ropes.iter().map(|r| serde_json::json!({ "anchor": r.anchor, "body": r.body, "radius": r.radius })).collect::<Vec<_>>(),
        "chunks": l.chunks,
        "crates": l.crates,
    })
    .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
    .unwrap_or(JsValue::NULL)
}

/// `{ preset, ground, houses: [[x, y, z]], vehicles: [{ front, speed, turns }], impact,
/// impactTime (s), ropes: [{ anchor, body, radius }], chunks, crates }` of a showcase
/// preset (`spec` as [`WebWorld::create_showcase`]'s, without the truck).
#[wasm_bindgen(js_name = showcaseLayout)]
pub fn showcase_layout_js(spec: JsValue) -> Result<JsValue, JsValue> {
    let spec: serde_json::Value = serde_wasm_bindgen::from_value(spec).map_err(err)?;
    let l = res(showcase_layout(
        preset(&spec)?,
        num(&spec, "count", 1.0) as usize,
        num(&spec, "speed", 0.0) as f32,
        num(&spec, "runUp", 0.0) as f32,
    ))?;
    Ok(layout_js(&l))
}

#[wasm_bindgen]
impl WebWorld {
    /// A showcase preset on a new device. `spec`: `{ vehicles: [vehicle] (vehicle k of
    /// the preset is `vehicles[k % len]`), or truck: <.truck text> (one vehicle), preset:
    /// 'house' | 'crates' | 'twoway' | 'convoy', count (convoy: 2 to 4), speed (m/s, 0:
    /// the preset's), runUp (m, 0: the preset's), drag (default true), strength (× every
    /// house bond's capacity) and supportLoss (default: `ShowcaseHouses::showcase()`) }`.
    /// A vehicle: `{ truck: <.truck text> }` or a BeamNG JBeam vehicle `{ jbeam: [[name,
    /// text]], pc: <.pc text> }` (JBeam mode, its pressure wheels: [`jbeam_vehicle`]).
    #[wasm_bindgen(js_name = createShowcase)]
    pub async fn create_showcase(spec: JsValue, progress: Option<js_sys::Function>) -> Result<WebWorld, JsValue> {
        let spec: serde_json::Value = serde_wasm_bindgen::from_value(spec).map_err(err)?;
        let drag = spec.get("drag").and_then(|x| x.as_bool()).unwrap_or(true);
        let settings = ExplicitBeamsSettings {
            fast_inv_sqrt: true,
            drag,
            turbulence: drag,
            ..Default::default()
        };
        let one = spec
            .get("truck")
            .map(|t| vec![serde_json::json!({ "truck": t })]);
        let list = spec
            .get("vehicles")
            .and_then(|v| v.as_array())
            .cloned()
            .or(one)
            .filter(|l| !l.is_empty())
            .ok_or_else(|| {
                err("createShowcase: spec.vehicles ([{ truck } | { jbeam, pc }]) or spec.truck")
            })?;
        let mut templates = Vec::with_capacity(list.len());
        for v in &list {
            templates.push(
                if let Some(truck) = v.get("truck").and_then(|t| t.as_str()) {
                    ExplicitBeams::from_truck(truck, glam::Vec3::ZERO, glam::Vec3::ZERO, settings)
                        .map_err(err)?
                } else if let Some(files) = v.get("jbeam").and_then(|f| f.as_array()) {
                    let files: Vec<(&str, &str)> = files
                        .iter()
                        .map(|f| {
                            (
                                f.get(0).and_then(|x| x.as_str()).unwrap_or(""),
                                f.get(1).and_then(|x| x.as_str()).unwrap_or(""),
                            )
                        })
                        .collect();
                    let pc = v.get("pc").and_then(|t| t.as_str());
                    res(jbeam_vehicle(&files, pc, settings))?.0
                } else {
                    return Err(err("createShowcase: a vehicle needs `truck` or `jbeam`"));
                },
            );
        }
        let p = preset(&spec)?;
        let count = num(&spec, "count", 1.0) as usize;
        let speed = num(&spec, "speed", 0.0) as f32;
        let run_up = num(&spec, "runUp", 0.0) as f32;
        let n = res(showcase_layout(p, count, speed, run_up))?
            .vehicles
            .len();
        let (info, device, queue) = crate::web_device().await?;
        // The vehicles' kernels compiled without blocking first (as `createVehicleTown`).
        let fleet: Vec<ExplicitBeams> = (0..n)
            .map(|k| templates[k % templates.len()].clone())
            .collect();
        let mut specs =
            engine_webgpu::ExplicitBeamsGpu::compute_specs_for(&fleet, Some(town_coupling().capacity), town_coupling().bit_exact);
        // A lone car runs the wide passes coupled (coupled-wide.md): their reused pair
        // list's modules before the first step, as the ring page's warm-up.
        engine_webgpu::ExplicitBeamsGpu::ahead_wide_list(&mut specs);
        crate::warm_pipelines(&device, &specs, crate::hear_fn(progress)).await.map_err(err)?;
        let s = res(showcase(
            GpuContext::Shared {
                info,
                device,
                queue,
            },
            &templates,
            p,
            count,
            speed,
            run_up,
            ShowcaseHouses {
                strength_scale: num(
                    &spec,
                    "strength",
                    ShowcaseHouses::showcase().strength_scale as f64,
                ) as f32,
                support_loss: spec
                    .get("supportLoss")
                    .and_then(|x| x.as_bool())
                    .unwrap_or(ShowcaseHouses::showcase().support_loss),
            },
            &town_coupling(),
        ))?;
        crate::creation_check(&s.world).await?;
        Ok(WebWorld::of(s.world))
    }

    /// The explicit vehicles' beam state `GPUBuffer` (2 `vec4<f32>` per beam: rest
    /// length, yields, gate; strength, last force, broken 0 or 1).
    #[wasm_bindgen(js_name = explicitBeamsBuffer)]
    pub fn explicit_beams_buffer(&self) -> JsValue {
        self.world
            .explicit_vehicles()
            .map_or(JsValue::NULL, |g| gpu_buffer(g.beams_buffer()))
    }

    /// The gMisc record of the explicit nodes' retired bits (renderers hide retired
    /// debris; `ExplicitBeamsGpu::set_retired`), 0 without vehicles.
    #[wasm_bindgen(js_name = explicitRetireRecord)]
    pub fn explicit_retire_record(&self) -> u32 {
        self.world.explicit_vehicles().map_or(0, |g| g.layout().retire_rec)
    }

    /// The gMisc record of the explicit nodes' piece labels (4 bits a node: 0 the main
    /// body, 1–7 pieces torn off it; `ExplicitBeamsGpu::set_piece_labels`, from the host's
    /// beam readings): renderers cut skin that joins two pieces. 0 without vehicles.
    #[wasm_bindgen(js_name = explicitPieceLabelRecord)]
    pub fn explicit_piece_label_record(&self) -> u32 {
        self.world.explicit_vehicles().map_or(0, |g| g.layout().label_rec)
    }

    /// The crash lab renderer's records for the World's explicit vehicles
    /// (crash-lab-render.mjs: the vehicle lab's beams and nodes views): `{ tris, recs,
    /// labBeams, nodeVehicles }` as `Uint32Array`s, the same words as `ExplicitSim`'s
    /// `trisBuffer`, `beamRecordsBuffer`, `labBeamsBuffer` and `labNodeVehicles`, and the
    /// counts `{ nodes, beams, triangles }`. Spawn values: call again after a rebuild.
    #[wasm_bindgen(js_name = explicitLabRecords)]
    pub fn explicit_lab_records(&self) -> Result<JsValue, JsValue> {
        let Some(g) = self.world.explicit_vehicles() else {
            return Ok(JsValue::NULL);
        };
        let sims: Vec<&ExplicitBeams> = self.world.explicit_vehicles_as_added().iter().collect();
        let offsets: Vec<u32> = (0..sims.len()).map(|v| g.node_offset(v)).collect();
        let (tris, recs) = crate::explicit::render_records(&sims, &offsets);
        // The lab's cars face +z (their parts' front and rear by it).
        let lab: Vec<(&ExplicitBeams, glam::Vec3)> = sims.iter().map(|s| (*s, glam::Vec3::Z)).collect();
        let words = |w: &[[u32; 4]]| js_sys::Uint32Array::from(w.iter().flatten().copied().collect::<Vec<u32>>().as_slice());
        let o = js_sys::Object::new();
        let set = |k: &str, v: &JsValue| js_sys::Reflect::set(&o, &JsValue::from_str(k), v).map(|_| ());
        set("tris", &words(&tris))?;
        set("recs", &words(&recs))?;
        set("labBeams", &words(&crate::explicit::lab_beam_words(&lab)))?;
        set("nodeVehicles", &js_sys::Uint32Array::from(crate::explicit::node_vehicle_words(&sims).as_slice()))?;
        set("nodes", &JsValue::from(sims.iter().map(|s| s.nodes.len()).sum::<usize>() as u32))?;
        set("beams", &JsValue::from(recs.len() as u32))?;
        set("triangles", &JsValue::from((tris.len() / 2) as u32))?;
        Ok(o.into())
    }

    /// Per vehicle `[first node, first beam]` in the node and beam buffers.
    #[wasm_bindgen(js_name = explicitSpans)]
    pub fn explicit_spans(&self) -> Vec<u32> {
        self.world.explicit_vehicles().map_or(Vec::new(), |g| {
            (0..g.vehicle_count())
                .flat_map(|v| [g.node_offset(v), g.beam_offset(v)])
                .collect()
        })
    }
}
