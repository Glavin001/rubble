//! Explicit soft-body vehicles in the World (`explicit-world.html`): the crash town
//! (`rubble::explicit_scene::crash_town`, the native benchmark's builder) on the page's
//! device, and the buffers a renderer reads in place (no readback).

use crate::{err, gpu_buffer, res, WebWorld};
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};
use rubble::explicit_scene::{crash_town, town_coupling, town_layout};
use rubble::GpuContext;
use wasm_bindgen::prelude::*;

thread_local! {
    /// Diagnostic: an explicit-vehicles snapshot (`debugExplicitSnapshot`).
    static SNAP: std::cell::RefCell<Option<engine_webgpu::GpuSnapshot>> = const { std::cell::RefCell::new(None) };
    /// The last A/B's switched-on side as it ended (`explicitScheduleState`).
    static AB_ON: std::cell::Cell<[u8; 3]> = const { std::cell::Cell::new([0, 0, 0]) };
}

fn num(v: &serde_json::Value, k: &str, d: f64) -> f64 {
    v.get(k).and_then(|x| x.as_f64()).unwrap_or(d)
}

fn js(v: serde_json::Value) -> JsValue {
    use serde::Serialize;
    v.serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .unwrap_or(JsValue::NULL)
}

/// The schedule switches named in `v` (`{ selfSplit, groupSplit, wide, wideList, wideFused }`,
/// any subset), `wide` last (it reads the others).
fn apply_schedule(g: &mut engine_webgpu::ExplicitBeamsGpu, v: &serde_json::Value) {
    let b = |k: &str| v.get(k).and_then(|x| x.as_bool());
    if let Some(on) = b("selfSplit") {
        g.set_self_split(on);
    }
    if let Some(on) = b("groupSplit") {
        g.set_group_split(on);
    }
    if let Some(on) = b("wideList") {
        g.set_wide_list(on);
    }
    if let Some(on) = b("wideFused") {
        g.set_wide_fused(on);
    }
    if let Some(on) = b("wide") {
        g.set_wide(on);
    }
}

/// A side of [`WebWorld::explicit_ab_sides`] on `g`: its perf masks against `flags`, its
/// schedule switches, its coupling header bits.
fn apply_side(g: &mut engine_webgpu::ExplicitBeamsGpu, s: &serde_json::Value, flags: (u32, u32)) {
    let word = |k: &str| s.get(k).and_then(|x| x.as_u64()).unwrap_or(0) as u32;
    g.set_perf_flags((flags.0 | word("perfOn")) & !word("perfOff"));
    g.set_perf_flags2((flags.1 | word("perf2On")) & !word("perf2Off"));
    if let Some(sch) = s.get("schedule") {
        apply_schedule(g, sch);
    }
    g.debug_coupling_bits(word("couplingBits"));
}

/// `{ houses, ground, centres: [[x, y, z], ...] }` of a crash town for `count` vehicles
/// (at least one house per four).
#[wasm_bindgen(js_name = vehicleTownLayout)]
pub fn vehicle_town_layout(houses: u32, count: u32) -> Result<JsValue, JsValue> {
    let (centres, ground) = res(town_layout(houses as usize, count as usize))?;
    Ok(js(serde_json::json!({ "houses": centres.len(), "ground": ground, "centres": centres })))
}

#[wasm_bindgen]
impl WebWorld {
    /// The crash town on a new device. `spec`: `{ truck: <.truck text>, count, houses,
    /// speed (m/s), runUp (m), drag (default true) }`: `count` copies of the vehicle into
    /// prefractured cuboid houses (threshold destructibles), one from each side of each,
    /// past a crate each.
    #[wasm_bindgen(js_name = createVehicleTown)]
    pub async fn create_vehicle_town(spec: JsValue, progress: Option<js_sys::Function>) -> Result<WebWorld, JsValue> {
        let spec: serde_json::Value = serde_wasm_bindgen::from_value(spec).map_err(err)?;
        let truck = spec
            .get("truck")
            .and_then(|t| t.as_str())
            .ok_or_else(|| err("createVehicleTown: spec.truck (.truck text)"))?;
        let drag = spec.get("drag").and_then(|x| x.as_bool()).unwrap_or(true);
        let settings = ExplicitBeamsSettings {
            fast_inv_sqrt: true,
            drag,
            turbulence: drag,
            ..Default::default()
        };
        let template = ExplicitBeams::from_truck(truck, glam::Vec3::ZERO, glam::Vec3::ZERO, settings).map_err(err)?;
        let (info, device, queue) = crate::web_device().await?;
        // Compile the vehicles' kernels without blocking first (as `explicitSimAsync`
        // does): created synchronously inside `crash_town`, the contact frame compiles
        // past a windowed browser's GPU watchdog and the device is lost.
        let count = num(&spec, "count", 4.0) as usize;
        let fleet = vec![template.clone(); count.max(1)];
        let mut specs = engine_webgpu::ExplicitBeamsGpu::compute_specs_for(&fleet, Some(town_coupling().capacity), town_coupling().bit_exact);
        // A lone car runs the wide passes coupled (coupled-wide.md): their reused pair
        // list's modules before the first step, as the ring page's warm-up.
        engine_webgpu::ExplicitBeamsGpu::ahead_wide_list(&mut specs);
        crate::warm_pipelines(&device, &specs, crate::hear_fn(progress)).await.map_err(err)?;
        let town = res(crash_town(
            GpuContext::Shared { info, device, queue },
            &template,
            num(&spec, "houses", 0.0) as usize,
            num(&spec, "count", 4.0) as usize,
            num(&spec, "speed", 15.0) as f32,
            num(&spec, "runUp", 8.0) as f32,
            0,
            &town_coupling(),
        ))?;
        crate::creation_check(&town.world).await?;
        Ok(WebWorld::of(town.world))
    }

    /// The explicit vehicles' node state `GPUBuffer` (3 `vec4<f32>` per node: position
    /// relative to its vehicle's origin and mass, velocity, force).
    #[wasm_bindgen(js_name = explicitNodesBuffer)]
    pub fn explicit_nodes_buffer(&self) -> JsValue {
        self.world.explicit_vehicles().map_or(JsValue::NULL, |g| gpu_buffer(g.nodes_buffer()))
    }

    /// Per vehicle `vec4<u32>`: its origin's bits (xyz).
    #[wasm_bindgen(js_name = explicitMiscBuffer)]
    pub fn explicit_misc_buffer(&self) -> JsValue {
        self.world.explicit_vehicles().map_or(JsValue::NULL, |g| gpu_buffer(g.misc_buffer()))
    }

    /// Collision triangles: `vec4<u32>` per triangle (global nodes a, b, c, vehicle).
    #[wasm_bindgen(js_name = explicitTrianglesBuffer)]
    pub fn explicit_triangles_buffer(&self) -> JsValue {
        self.world.explicit_triangles().map_or(JsValue::NULL, |(b, _)| gpu_buffer(b))
    }

    #[wasm_bindgen(js_name = explicitTriangleCount)]
    pub fn explicit_triangle_count(&self) -> u32 {
        self.world.explicit_triangles().map_or(0, |(_, n)| n)
    }

    /// Run the explicit frame as the wide passes (`true`) or one workgroup per vehicle
    /// (an ablation knob; results are the same). Returns whether wide is now on.
    #[wasm_bindgen(js_name = setExplicitWide)]
    pub fn set_explicit_wide(&mut self, on: bool) -> bool {
        self.world.explicit_vehicles_mut().is_some_and(|g| g.set_wide(on))
    }

    /// The explicit frame's lossless schedule switches, as the vehicle lab sets them (its
    /// `selfSplit`, `groupSplit`, `wide`, `wideList`, `wideFused`; the same results bit for
    /// bit either way): `{ selfSplit, groupSplit, wide, wideList, wideFused }`, any subset.
    /// Returns every switch as now set (`{}` reads them without a change; `wide` the choice)
    /// and `wideNow`, whether frames run as the wide passes now.
    #[wasm_bindgen(js_name = setExplicitSchedule)]
    pub fn set_explicit_schedule(&mut self, opts: JsValue) -> Result<JsValue, JsValue> {
        let v: serde_json::Value = serde_wasm_bindgen::from_value(opts).map_err(crate::err)?;
        let Some(g) = self.world.explicit_vehicles_mut() else { return Ok(JsValue::NULL) };
        apply_schedule(g, &v);
        let [self_split, group_split, wide, wide_list, wide_fused] = g.schedule_switches();
        let out = serde_json::json!({
            "selfSplit": self_split,
            "groupSplit": group_split,
            "wide": wide,
            "wideList": wide_list,
            "wideFused": wide_fused,
            "wideNow": g.is_wide(),
        });
        // As a plain object (to_value would give a JS Map).
        serde::Serialize::serialize(&out, &serde_wasm_bindgen::Serializer::json_compatible()).map_err(crate::err)
    }

    /// Measurement: the reused self-collision pair list's margin (m; 0 off) and backoff
    /// (a list reused on fewer steps than `streak` sends the next grid steps to the walk).
    #[wasm_bindgen(js_name = setExplicitPairReuse)]
    pub fn set_explicit_pair_reuse(&mut self, margin: f32, streak: u32) -> bool {
        let Some(g) = self.world.explicit_vehicles_mut() else { return false };
        g.set_pair_reuse_margin(margin);
        g.set_pair_reuse_streak(streak);
        true
    }

    /// Measurement knobs of the explicit frame (ablations in a browser): `coupling` (the
    /// rigid coupling in the frame; off, the vehicles no longer feel the bodies),
    /// `couplingCull`, `couplingCache`, `couplingRanges`, `surfacePairs`, `surfaceCulls`, `pairReuse`
    /// (lossless paths on or off), `couplingListLevels` (the coupling's candidate list from a
    /// smaller skin for nodes past its cap, `PERF2_CPL_LIST_SHRINK`; lossless). Returns false
    /// for an unknown knob.
    #[wasm_bindgen(js_name = setExplicitKnob)]
    pub fn set_explicit_knob(&mut self, name: &str, on: bool) -> bool {
        let Some(g) = self.world.explicit_vehicles_mut() else { return false };
        match name {
            "couplingListLevels" => {
                let f = g.perf_flags2() & !engine_exec::explicit_plan::PERF2_CPL_LIST_SHRINK;
                g.set_perf_flags2(f | if on { engine_exec::explicit_plan::PERF2_CPL_LIST_SHRINK } else { 0 });
            }
            "coupling" => g.set_coupling_on(on),
            "couplingCull" => g.set_coupling_cull(on),
            "couplingCache" => g.set_coupling_workgroup_cache(on),
            "surfacePairs" => g.set_surface_pairs(on),
            "surfaceCulls" => g.set_surface_culls(on),
            "couplingRanges" => g.set_coupling_node_ranges(on),
            "pairReuse" => g.set_pair_reuse(on),
            _ => return false,
        }
        true
    }

    /// The explicit solver's errors since the last call (a loop at its cap, vehicle
    /// contact limits); empty: none.
    #[wasm_bindgen(js_name = explicitErrors)]
    pub fn explicit_errors(&mut self) -> Vec<String> {
        self.world.explicit_vehicles_mut().map_or(Vec::new(), |g| g.take_contact_errors())
    }

    /// Diagnostic: the explicit frame module's WGSL (per-vehicle workgroups).
    #[wasm_bindgen(js_name = debugExplicitFrameWgsl)]
    pub fn debug_explicit_frame_wgsl(&self) -> String {
        self.world.explicit_vehicles().map_or(String::new(), |g| g.debug_frame_wgsl())
    }

    /// Diagnostic: the explicit frame's state bindings' buffer sizes (bytes, bindings 0..=8).
    #[wasm_bindgen(js_name = debugExplicitBindingSizes)]
    pub fn debug_explicit_binding_sizes(&self) -> Vec<f64> {
        self.world.explicit_vehicles().map_or(Vec::new(), |g| g.debug_binding_sizes().into_iter().map(|x| x as f64).collect())
    }

    /// Diagnostic: extra bits in the coupling header word (an edited frame module's
    /// runtime switches).
    #[wasm_bindgen(js_name = debugExplicitCouplingBits)]
    pub fn debug_explicit_coupling_bits(&mut self, bits: u32) {
        if let Some(g) = self.world.explicit_vehicles_mut() {
            g.debug_coupling_bits(bits);
        }
    }

    /// Diagnostic: a contact module's WGSL (`which`: "solo", "groups" or "big").
    #[wasm_bindgen(js_name = debugExplicitContactWgsl)]
    pub fn debug_explicit_contact_wgsl(&self, which: &str) -> String {
        self.world.explicit_vehicles().map_or(String::new(), |g| g.debug_contact_wgsl(which))
    }

    /// Diagnostic: run `src` as a contact module.
    #[wasm_bindgen(js_name = debugSetExplicitContactWgsl)]
    pub fn debug_set_explicit_contact_wgsl(&mut self, which: &str, src: &str) {
        if let Some(g) = self.world.explicit_vehicles_mut() {
            g.debug_set_contact_wgsl(which, src);
        }
    }

    /// Diagnostic: the large contact groups' module's WGSL.
    #[wasm_bindgen(js_name = debugExplicitContactBigWgsl)]
    pub fn debug_explicit_contact_big_wgsl(&self) -> String {
        self.world.explicit_vehicles().map_or(String::new(), |g| g.debug_contact_big_wgsl())
    }

    /// Diagnostic: run `src` as the large contact groups' module.
    #[wasm_bindgen(js_name = debugSetExplicitContactBigWgsl)]
    pub fn debug_set_explicit_contact_big_wgsl(&mut self, src: &str) {
        if let Some(g) = self.world.explicit_vehicles_mut() {
            g.debug_set_contact_big_wgsl(src);
        }
    }

    /// Diagnostic: run `src` as the explicit frame module (an edited copy of
    /// [`Self::debug_explicit_frame_wgsl`]; ablations without a rebuild).
    #[wasm_bindgen(js_name = debugSetExplicitFrameWgsl)]
    pub fn debug_set_explicit_frame_wgsl(&mut self, src: &str) {
        if let Some(g) = self.world.explicit_vehicles_mut() {
            g.debug_set_frame_wgsl(src);
        }
    }

    /// Diagnostic: the explicit accumulators `GPUBuffer` (gAcc) and the word of its
    /// last proxy shape's sums (free while vehicle 0 has fewer proxy shapes than its
    /// room): `[buffer, word]`.
    #[wasm_bindgen(js_name = debugExplicitAcc)]
    pub fn debug_explicit_acc(&self) -> JsValue {
        let (Some(g), Some(c)) = (self.world.explicit_vehicles(), self.world.explicit_coupling_layout()) else {
            return JsValue::NULL;
        };
        let arr = js_sys::Array::new();
        arr.push(&gpu_buffer(g.acc_buffer()));
        arr.push(&JsValue::from(c.acc_base + c.cap.bodies + 6 * (c.cap.shapes - 1)));
        arr.into()
    }

    /// Per vehicle its frame-bounds margin (m; a vehicle's widens after it left its
    /// frame bounds).
    #[wasm_bindgen(js_name = explicitContactMargin)]
    pub fn explicit_contact_margin(&self) -> Vec<f64> {
        self.world.explicit_vehicles().map_or(Vec::new(), |g| {
            (0..g.vehicle_count()).map(|v| f64::from(g.vehicle_contact_margin(v))).collect()
        })
    }

    /// Diagnostic: the vehicle-contact records' first gMisc record (6 a vehicle: padded
    /// box lo, hi, allowed lo, hi, flags, member/own margin).
    #[wasm_bindgen(js_name = debugExplicitVvRecords)]
    pub fn debug_explicit_vv_records(&self) -> u32 {
        self.world.explicit_vehicles().map_or(0, |g| (g.vv_record_words().start / 4) as u32)
    }

    /// Diagnostic (determinism checks): keep a snapshot of the explicit vehicles' state.
    #[wasm_bindgen(js_name = debugExplicitSnapshot)]
    pub fn debug_explicit_snapshot(&self) {
        if let Some(g) = self.world.explicit_vehicles() {
            let snap = g.snapshot();
            SNAP.with(|s| *s.borrow_mut() = Some(snap));
        }
    }

    /// Diagnostic: restore the kept snapshot and run one explicit frame of `steps` steps
    /// (the vehicles alone, the coupling's records as they were).
    #[wasm_bindgen(js_name = debugExplicitRestoreAndFrame)]
    pub fn debug_explicit_restore_and_frame(&mut self, steps: u32) {
        if let Some(g) = self.world.explicit_vehicles_mut() {
            SNAP.with(|s| {
                if let Some(snap) = s.borrow().as_ref() {
                    g.restore(snap);
                }
            });
            g.frame(steps);
        }
    }

    /// A perf flag's bit-for-bit check in the browser (`vehicle_lab --ab-switch perf=MASK`'s
    /// A/B, on this device): from the vehicles' state now, `frames` frames of `steps` steps
    /// with the flags `| mask`, the state staged; the state put back, the same frames with
    /// the flags `& !mask`, staged; the state and the flags put back. Every copy and frame
    /// is submitted before this returns (the page's next step runs from the state it
    /// left); resolves, once both copies are mapped, to the differences
    /// (`engine_webgpu::state_differences`, one line per differing run of state words;
    /// the vehicle-contact plan's records masked as natively): empty, bit for bit.
    #[wasm_bindgen(js_name = explicitAb)]
    pub fn explicit_ab(&mut self, mask: u32, frames: u32, steps: u32) -> Result<js_sys::Promise, JsValue> {
        self.explicit_ab_word(mask, 0, frames, steps)
    }

    /// [`Self::explicit_ab`] for the callers' second word of perf flags (`vehicle_lab --ab-switch
    /// perf2=MASK` in the browser; `explicit_plan::PERF2_*`).
    #[wasm_bindgen(js_name = explicitAb2)]
    pub fn explicit_ab2(&mut self, mask2: u32, frames: u32, steps: u32) -> Result<js_sys::Promise, JsValue> {
        self.explicit_ab_word(0, mask2, frames, steps)
    }

    /// [`Self::explicit_ab`] for a host switch by name (`vehicle_lab --ab-switch NAME` in
    /// the browser; `ExplicitBeamsGpu::set_ab_switch`: `surffast`, `surffast_wide`,
    /// `surffast_contact`, `vvwide`): the frames with it on, then from the same state with
    /// it off, the state and the host's own setting put back. Its modules must be
    /// compiled already (the page's schedule settings at build), or its side runs
    /// without them (the same results). Resolves to the differences (empty: bit for bit).
    #[wasm_bindgen(js_name = explicitAbSwitch)]
    pub fn explicit_ab_switch(&mut self, name: &str, frames: u32, steps: u32) -> Result<js_sys::Promise, JsValue> {
        let g = self.world.explicit_vehicles_mut().ok_or_else(|| err("explicitAbSwitch: no explicit vehicles"))?;
        let snap = g.snapshot();
        let mut staged = Vec::new();
        for on in [true, false] {
            g.restore(&snap);
            if !g.set_ab_switch(name, on) {
                g.reset_schedule_switches();
                return Err(err(&format!("explicitAbSwitch: no switch {name}")));
            }
            for _ in 0..frames {
                g.frame(steps);
            }
            if on {
                AB_ON.with(|a| a.set([u8::from(g.surface_fast()), u8::from(g.vv_wide_used()), u8::from(g.is_wide())]));
            }
            staged.push(g.stage_state());
        }
        g.restore(&snap);
        g.reset_schedule_switches();
        Ok(wasm_bindgen_futures::future_to_promise(async move {
            for s in &staged {
                crate::read::map_read(s.buffer()).await?;
            }
            let lines = engine_webgpu::state_differences(&staged[0].ab_words(), &staged[1].ab_words(), 64);
            Ok(lines.into_iter().map(JsValue::from).collect::<js_sys::Array>().into())
        }))
    }

    /// [`Self::explicit_ab`] for any two settings (`engine/tools/dawn/world_ab.mjs`): `sides`
    /// is `[a, b]`, each `{ perfOn, perfOff (masks set and cleared in the perf word),
    /// schedule: { selfSplit, groupSplit, wide, wideList, wideFused } (as
    /// [`Self::set_explicit_schedule`]), couplingBits (the coupling header's extra bits,
    /// [`Self::debug_explicit_coupling_bits`]) }`. From the vehicles' state now, `frames`
    /// frames of `steps` steps with side a's settings, the state staged; the state put back,
    /// the same with side b's; then the state and every setting put back. Resolves to
    /// `{ differences (empty: bit for bit), sides: [{ selfSplitUsed, wide, vvWide,
    /// surfaceFast }] }`: what each side's last frame actually ran, so an A/B whose switch
    /// did not take (its modules not compiled yet) is visible.
    #[wasm_bindgen(js_name = explicitAbSides)]
    pub fn explicit_ab_sides(&mut self, sides: JsValue, frames: u32, steps: u32) -> Result<js_sys::Promise, JsValue> {
        let sides: Vec<serde_json::Value> = serde_wasm_bindgen::from_value(sides).map_err(err)?;
        if sides.len() != 2 {
            return Err(err("explicitAbSides: sides must be [a, b]"));
        }
        let g = self.world.explicit_vehicles_mut().ok_or_else(|| err("explicitAbSides: no explicit vehicles"))?;
        let flags = (g.perf_flags(), g.perf_flags2());
        let [self_split, group_split, wide, wide_list, wide_fused] = g.schedule_switches();
        let snap = g.snapshot();
        let mut staged = Vec::new();
        let mut ran = Vec::new();
        for s in &sides {
            g.restore(&snap);
            // (After the restore's copies: the coupling header's write is queued behind them.)
            apply_side(g, s, flags);
            for _ in 0..frames {
                g.frame(steps);
            }
            ran.push(serde_json::json!({
                "selfSplitUsed": g.self_split_used(),
                "wide": g.is_wide(),
                "vvWide": g.vv_wide_used(),
                "surfaceFast": g.surface_fast(),
            }));
            staged.push(g.stage_state());
        }
        g.restore(&snap);
        g.set_perf_flags(flags.0);
        g.set_perf_flags2(flags.1);
        g.set_self_split(self_split);
        g.set_group_split(group_split);
        g.set_wide_list(wide_list);
        g.set_wide_fused(wide_fused);
        g.set_wide(wide);
        g.debug_coupling_bits(0);
        Ok(wasm_bindgen_futures::future_to_promise(async move {
            for s in &staged {
                crate::read::map_read(s.buffer()).await?;
            }
            let lines = engine_webgpu::state_differences(&staged[0].ab_words(), &staged[1].ab_words(), 64);
            Ok(js(serde_json::json!({ "differences": lines, "sides": ran })))
        }))
    }

    /// One side of [`Self::explicit_ab_sides`] kept from the next frame on (a timing run of
    /// that setting: `world_ab.mjs --side JSON`), its perf masks against the flags now.
    #[wasm_bindgen(js_name = setExplicitSide)]
    pub fn set_explicit_side(&mut self, side: JsValue) -> Result<(), JsValue> {
        let s: serde_json::Value = serde_wasm_bindgen::from_value(side).map_err(err)?;
        let g = self.world.explicit_vehicles_mut().ok_or_else(|| err("setExplicitSide: no explicit vehicles"))?;
        let flags = (g.perf_flags(), g.perf_flags2());
        apply_side(g, &s, flags);
        Ok(())
    }

    /// Measurement: [`Self::explicit_ab`]'s two sides timed by dispatch kind
    /// (`vehicle_lab --ab-profile` in the browser). From one snapshot, with the flags
    /// `| mask` then `& !mask`: `warm` untimed frames, then `frames` frames each with
    /// every dispatch in its own timed pass (`ExplicitBeamsGpu::profile_dispatches_staged`;
    /// the passes add their own cost, the same on both sides). The state and the flags
    /// put back. Resolves to `{ on: [[label, ms a frame, dispatches a frame], ...,
    /// ["span", ms]], off: ... }`.
    #[wasm_bindgen(js_name = explicitProfileAb)]
    pub fn explicit_profile_ab(&mut self, mask: u32, warm: u32, frames: u32, steps: u32) -> Result<js_sys::Promise, JsValue> {
        let g = self.world.explicit_vehicles_mut().ok_or_else(|| err("explicitProfileAb: no explicit vehicles"))?;
        let flags = g.perf_flags();
        let snap = g.snapshot();
        let mut sides = Vec::new();
        for on in [true, false] {
            g.restore(&snap);
            g.set_perf_flags(if on { flags | mask } else { flags & !mask });
            for _ in 0..warm {
                g.frame(steps);
            }
            sides.push((0..frames).filter_map(|_| g.profile_dispatches_staged(steps)).collect::<Vec<_>>());
        }
        g.restore(&snap);
        g.set_perf_flags(flags);
        Ok(wasm_bindgen_futures::future_to_promise(async move {
            let mut out = serde_json::Map::new();
            for (name, staged) in ["on", "off"].into_iter().zip(&sides) {
                let mut rows: Vec<(&'static str, f64, f64)> = Vec::new();
                let mut span = 0.0;
                for s in staged {
                    crate::read::map_read(s.buffer()).await?;
                    let (r, sp) = s.rows();
                    span += sp;
                    for (label, ms, n) in r {
                        match rows.iter_mut().find(|q| q.0 == label) {
                            Some(q) => {
                                q.1 += ms;
                                q.2 += f64::from(n);
                            }
                            None => rows.push((label, ms, f64::from(n))),
                        }
                    }
                }
                let f = staged.len().max(1) as f64;
                let mut list: Vec<serde_json::Value> = rows.iter().map(|(l, ms, n)| serde_json::json!([l, ms / f, n / f])).collect();
                list.push(serde_json::json!(["span", span / f, staged.len()]));
                out.insert(name.into(), serde_json::Value::Array(list));
            }
            Ok(js(serde_json::Value::Object(out)))
        }))
    }

    /// `[surface contact as pipelines on the fast schedules, the last frame held vehicle
    /// contact's wide schedule, the last frame ran as the wide passes] (`ExplicitBeamsGpu::surface_fast`, `vv_wide_used`, `is_wide`) at the
    /// end of the last A/B's switched-on side: its evidence that the path was there to
    /// take.
    #[wasm_bindgen(js_name = explicitScheduleState)]
    pub fn explicit_schedule_state(&self) -> Vec<u8> {
        AB_ON.with(|a| a.get().to_vec())
    }

    /// Whether the explicit frame runs as the wide passes.
    #[wasm_bindgen(js_name = explicitWide)]
    pub fn explicit_wide(&self) -> bool {
        self.world.explicit_vehicles().is_some_and(|g| g.is_wide())
    }

    /// `[explicit steps, World steps]` the vehicles have run.
    #[wasm_bindgen(js_name = explicitSteps)]
    pub fn explicit_steps(&self) -> Vec<f64> {
        self.world
            .explicit_vehicle_steps()
            .map_or(vec![0.0, 0.0], |(s, w)| vec![s as f64, w as f64])
    }
}

impl WebWorld {
    /// [`Self::explicit_ab`] and [`Self::explicit_ab2`]: the perf words' masks on, then off.
    fn explicit_ab_word(&mut self, mask: u32, mask2: u32, frames: u32, steps: u32) -> Result<js_sys::Promise, JsValue> {
        let g = self.world.explicit_vehicles_mut().ok_or_else(|| err("explicitAb: no explicit vehicles"))?;
        let flags = g.perf_flags();
        let flags2 = g.perf_flags2();
        let snap = g.snapshot();
        let mut staged = Vec::new();
        for on in [true, false] {
            g.restore(&snap);
            g.set_perf_flags(if on { flags | mask } else { flags & !mask });
            g.set_perf_flags2(if on { flags2 | mask2 } else { flags2 & !mask2 });
            for _ in 0..frames {
                g.frame(steps);
            }
            if on {
                AB_ON.with(|a| a.set([u8::from(g.surface_fast()), u8::from(g.vv_wide_used()), u8::from(g.is_wide())]));
            }
            staged.push(g.stage_state());
        }
        g.restore(&snap);
        g.set_perf_flags(flags);
        g.set_perf_flags2(flags2);
        Ok(wasm_bindgen_futures::future_to_promise(async move {
            for s in &staged {
                crate::read::map_read(s.buffer()).await?;
            }
            let lines = engine_webgpu::state_differences(&staged[0].ab_words(), &staged[1].ab_words(), 64);
            Ok(lines.into_iter().map(JsValue::from).collect::<js_sys::Array>().into())
        }))
    }
}
