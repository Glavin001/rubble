//! Frame-locked readback around each continuous contact response. Use the
//! reference potential (including the current broken flags and plastic rest
//! lengths), never a difference between adjacent rendered frames.
use super::{err, js, ExplicitBeams, WebVehicleLab, WebWorld};
use engine_softbody::{
    explicit_beams::GRAVITY,
    explicit_contact::{elastic_energy, elastic_terms},
};
use glam::Vec3;
use serde_json::{json, Value};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
impl WebVehicleLab {
    /// Resolve after the same submission as this frame's node sample.
    #[wasm_bindgen(js_name = contactTrace)]
    pub fn contact_trace(
        &self,
        world: &WebWorld,
        nodes: Vec<u32>,
    ) -> Result<js_sys::Promise, JsValue> {
        let mut sim = self
            .contact_template
            .clone()
            .ok_or_else(|| err("ccTrace disabled"))?;
        if nodes.iter().any(|&n| n as usize >= sim.nodes.len()) {
            return Err(err("unknown ccNodes index"));
        }
        let gpu = world
            .world
            .explicit_vehicles()
            .ok_or_else(|| err("no vehicles"))?;
        let (buffer, count) = gpu.take_contact_trace().map_err(err)?;
        let end = gpu.continuous_schedule().1[1];
        Ok(wasm_bindgen_futures::future_to_promise(async move {
            crate::read::map_read(&buffer).await?;
            let result = {
                let data = buffer.slice(..).get_mapped_range().map_err(err)?;
                decode(&mut sim, &nodes, bytemuck::cast_slice(&data), count, end)
            };
            buffer.unmap();
            Ok(js(&result.map_err(err)?))
        }))
    }
}

fn vector(p: &[f32]) -> Vec3 {
    Vec3::new(p[0], p[1], p[2])
}

/// A paired trace reads one unmodified template in the exact GPU beam order.
/// The two origin records apply throughout the continuous response.
fn decode(
    sim: &mut ExplicitBeams,
    selected: &[u32],
    data: &[f32],
    count: u32,
    end: u64,
) -> Result<Value, &'static str> {
    let nw = sim.nodes.len() * 12;
    let bw = sim.beams.len() * 8;
    let material = 6 * nw + 2 * bw + 8;
    let acc = material + 2 * bw;
    let stride = acc + nw;
    if count == 0 || end < u64::from(count) || data.len() < count as usize * stride {
        return Err("incomplete CC readback");
    }
    let mut frames = Vec::new();
    for (index, row) in data.chunks_exact(stride).take(count as usize).enumerate() {
        let mut cars = Vec::new();
        for i in 0..2 {
            let states = [0, 1, 2].map(|k| &row[(2 * k + i) * nw..][..nw]);
            let beams = &row[6 * nw + i * bw..][..bw];
            let origin = vector(&row[6 * nw + 2 * bw + 4 * i..]);
            let mut car = observe(sim, states, beams, origin, selected)?;
            if let Some(budget) = car.get_mut("budget") {
                let next = &row[material + i * bw..][..bw];
                let forces = [0, 1].map(|k| &row[acc + (2 * k + i) * nw / 4..][..nw / 4]);
                record_material(sim, budget, next, forces)?;
            }
            cars.push(car);
        }
        let step = end - u64::from(count) + 1 + index as u64;
        frames.push(json!({"step": step, "cars": cars}));
    }
    Ok(Value::Array(frames))
}

// Member rest updates material state at the already integrated pose.
// Measure release there, without charging rigid translation or the predictor.
// The following ordinary pair passes add fixed-point forces for the NEXT
// update, so preserve their indices for work against that update's velocities.
fn record_material(
    sim: &mut ExplicitBeams,
    budget: &mut Value,
    next: &[f32],
    [pre, post]: [&[f32]; 2],
) -> Result<(), &'static str> {
    let initial: Vec<_> = elastic_terms(sim).collect();
    for (b, row) in sim.beams.iter_mut().zip(next.chunks_exact(8)) {
        if !row[0].is_finite() || (b.broken && row[6] == 0.) {
            return Err("invalid material transition");
        }
        b.rest = row[0];
        b.broken = row[6] != 0.;
    }
    let mut release = [0.; 2];
    for ((b, old), new) in sim.beams.iter().zip(initial).zip(elastic_terms(sim)) {
        release[usize::from(b.broken)] += old - new;
    }
    if !release.iter().all(|x| x.is_finite()) {
        return Err("invalid material energy");
    }
    let mut impulses = Vec::new();
    for (i, (a, b)) in pre.chunks_exact(3).zip(post.chunks_exact(3)).enumerate() {
        let mut dp = [0.; 3];
        for k in 0..3 {
            // explicit_beams.slang FIXED. Read integer bits even for a
            // negative accumulator whose float representation is NaN.
            let df = (b[k].to_bits() as i32)
                .checked_sub(a[k].to_bits() as i32)
                .ok_or("pair accumulator overflow")?;
            dp[k] = f64::from(df) * f64::from(engine_softbody::explicit_beams::STEP) / 32.;
        }
        if dp != [0.; 3] {
            impulses.push((i, dp));
        }
    }
    budget["nextPairNs"] = json!(impulses);
    budget["restReleaseJ"] = json!(release[0]);
    budget["breakReleaseJ"] = json!(release[1]);
    Ok(())
}

fn observe(
    sim: &mut ExplicitBeams,
    [start, before, after]: [&[f32]; 3],
    beams: &[f32],
    origin: Vec3,
    selected: &[u32],
) -> Result<Value, &'static str> {
    for (b, row) in sim.beams.iter_mut().zip(beams.chunks_exact(8)) {
        b.rest = row[0];
        b.broken = row[6] != 0.;
    }
    let mut dk = 0.;
    let mut dg = 0.;
    let mut work = 0.;
    let mut changed = 0;
    let mut impulse = glam::DVec3::ZERO;
    for (i, n) in sim.nodes.iter_mut().enumerate() {
        let a = &before[i * 12..];
        let b = &after[i * 12..];
        n.pos = vector(a);
        if !a[..7].iter().chain(&b[..7]).all(|q| q.is_finite()) || a[3] != b[3] || a[3] <= 0. {
            return Err("invalid CC node state or mass");
        }
        if a[..7] == b[..7] {
            continue;
        }
        changed += 1;
        let m = f64::from(a[3]);
        let v0 = vector(&start[i * 12 + 4..]).as_dvec3();
        let v1 = vector(&a[4..]).as_dvec3();
        let v2 = vector(&b[4..]).as_dvec3();
        let dp = m * (v2 - v1);
        impulse += dp;
        dk += 0.5 * dp.dot(v1 + v2);
        dg -= m * f64::from(GRAVITY) * (f64::from(b[1]) - f64::from(a[1]));
        // The integrator work uses the velocity at substep start, matching
        // dat_truncate_measured, distinct from the kinetic energy change.
        work += 0.5 * dp.dot(v0 + v2);
    }
    let du = if changed == 0 {
        0.
    } else {
        let u0 = elastic_energy(sim);
        for (n, p) in sim.nodes.iter_mut().zip(after.chunks_exact(12)) {
            n.pos = vector(p);
        }
        elastic_energy(sim) - u0
    };
    let de = dk + dg + du;
    if !de.is_finite() || !work.is_finite() || !origin.is_finite() {
        return Err("non-finite CC measurement");
    }
    let xyz = |state: &[f32]| {
        selected
            .iter()
            .flat_map(|&j| (vector(&state[12 * j as usize..]) + origin).to_array())
            .collect::<Vec<_>>()
    };
    // Only selected faces are needed for testing point-vs-triangle witnesses.
    let faces = sim
        .triangles
        .iter()
        .enumerate()
        .filter(|(i, tri)| {
            !sim.tri_anti_only(*i)
                && tri.nodes.iter().all(|k| selected.contains(k))
                && sim.tri_breaks.get(*i).is_none_or(|deps| {
                    deps.iter().all(|&j| {
                        j as usize >= sim.beams.len()
                            || !sim.beams[j as usize].broken
                            || beams[j as usize * 8 + 7] == 1.
                    })
                })
        })
        .flat_map(|(_, tri)| tri.nodes)
        .collect::<Vec<_>>();
    let mut result = json!({"deltaJ":de, "kineticJ":dk, "gravityJ":dg, "storedJ":du, "workJ":work,
              "changed":changed, "impulseNs":impulse.to_array(), "start":xyz(start),
              "before":xyz(before), "after":xyz(after), "faces":faces});
    // Full survey only. Keep the ordinary selected-node recorder small.
    // The snapshot is after response. Its stored energy is an absolute
    // state, distinct from du (the change relative to the free predictor).
    if selected.iter().copied().eq(0..sim.nodes.len() as u32) {
        let stored = elastic_energy(sim);
        if !stored.is_finite() {
            return Err("invalid stored energy");
        }
        let velocity = after
            .chunks_exact(12)
            .flat_map(|r| r[4..7].iter().copied())
            .collect::<Vec<_>>();
        let hits = before
            .chunks_exact(12)
            .zip(after.chunks_exact(12))
            .enumerate()
            .filter(|(_, (a, b))| a[4..7] != b[4..7])
            .map(|(j, (a, b))| {
                (
                    j,
                    (vector(&b[4..]).as_dvec3() - vector(&a[4..]).as_dvec3()).to_array(),
                )
            })
            .collect::<Vec<_>>();
        let broken = sim
            .beams
            .iter()
            .filter(|b| b.broken)
            .map(|b| [b.a, b.b])
            .collect::<Vec<_>>();
        // Node integration also applies a displacement (including ground lift).
        // Compare potential at the recorded pose against x_start + h*v_end
        // with identical material state. This includes *all* position terms
        // and roundoff. It cannot be charged to inter-car contact alone.
        let mut gravity = 0.;
        let mut max_offset = 0_f32;
        for ((n, a), b) in sim
            .nodes
            .iter_mut()
            .zip(start.chunks_exact(12))
            .zip(after.chunks_exact(12))
        {
            let drift = vector(a) + vector(&b[4..]) * engine_softbody::explicit_beams::STEP;
            let offset = n.pos - drift;
            max_offset = max_offset.max(offset.length());
            gravity -= f64::from(b[3]) * f64::from(GRAVITY) * f64::from(offset.y);
            n.pos = drift;
        }
        let position_j = stored - elastic_energy(sim) + gravity;
        for (n, b) in sim.nodes.iter_mut().zip(after.chunks_exact(12)) {
            n.pos = vector(b);
        }
        if !position_j.is_finite() {
            return Err("invalid displacement potential");
        }
        result["budget"] = json!({"elasticJ":stored, "velocity":velocity, "ccDv":hits,
            "broken":broken, "positionJ":position_j, "maxOffsetM":max_offset});
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair() -> (ExplicitBeams, [f32; 208]) {
        let panel = r#"{"panel":{"slotType":"main",
        "nodes":[["id","posX","posY","posZ"],["a",0,0,0,{"nodeWeight":2}],["b",1,0,0,{"nodeWeight":2}]],
        "beams":[["id1:","id2:"],["a","b",{"beamSpring":100}]]}}"#;
        let desc = engine_softbody::jbeam::load_jbeam(&[("panel.jbeam", panel)], None).unwrap();
        let sim = ExplicitBeams::new(&desc, Vec3::ZERO, Vec3::ZERO, Default::default());
        let mut data = [0f32; 208];
        for car in data[..144].chunks_exact_mut(24) {
            car[3] = 2.;
            car[12] = 1.;
            car[15] = 2.;
        }
        data[144] = 1.;
        data[152] = 1.;
        data[168] = 1.;
        data[176] = 1.;
        (sim, data)
    }

    #[test]
    fn substep_trace_displacement_distinct_from_velocity_and_release() {
        let (mut sim, mut data) = pair();
        let k = f64::from(sim.beams[0].k);
        // A position change only on car 0. Car 1 travels with the
        // same final extension entirely by velocity integration.
        for i in [48, 72, 96, 120] {
            data[i + 12] = 1.125;
        }
        for i in [72, 120] {
            data[i + 16] = 0.125 / engine_softbody::explicit_beams::STEP;
        }
        data[168] = 1.125;
        let rows = decode(&mut sim, &[0, 1], &data, 1, 34).unwrap();
        let a = &rows[0]["cars"][0]["budget"];
        assert_eq!(a["positionJ"], k / 128.);
        assert_eq!(a["maxOffsetM"], 0.125);
        assert_eq!(a["restReleaseJ"], k / 128.);
        assert_eq!(rows[0]["cars"][1]["budget"]["positionJ"], 0.);
    }

    #[test]
    fn substep_trace_material_and_ordinary_pair_are_separate() {
        let (mut sim, mut data) = pair();
        let k = f64::from(sim.beams[0].k);
        data[96 + 12] = 1.5;
        data[120 + 12] = 1.5;
        data[168] = 1.25;
        data[176 + 6] = 1.;
        data[184] = f32::from_bits((-128_i32) as u32);
        data[196] = f32::from_bits((-64128_i32) as u32);
        data[202] = f32::from_bits(64000);
        let rows = decode(&mut sim, &[0, 1], &data, 1, 1).unwrap();
        for (i, sign) in [-1., 1.].into_iter().enumerate() {
            let a = &rows[0]["cars"][i]["budget"];
            let dp = a["nextPairNs"][0][1][0].as_f64().unwrap();
            assert!((dp - sign).abs() < 1e-6);
            assert_eq!(a["restReleaseJ"], if i == 0 { k * 0.09375 } else { 0. });
            assert_eq!(a["breakReleaseJ"], if i == 1 { k * 0.125 } else { 0. });
        }
    }

    #[test]
    fn substep_trace_held_spring_does_no_impulse_work() {
        // A stretched 8 kN/m spring pulls its 2 kg endpoint at rest with
        // 4 kN, predicting +1 m/s over 0.5 ms. Contact keeps the endpoint
        // still. That retains 1.999 J of spring energy vs the free step.
        let (mut sim, mut data) = pair();
        sim.beams[0].k = 8000.;
        data[144] = 0.5;
        data[48] = 0.0005;
        data[48 + 4] = 1.;
        let rows = decode(&mut sim, &[], &data, 1, 1).unwrap();
        let a = &rows[0]["cars"][0];
        assert_eq!(a["workJ"], 0.);
        assert_eq!(a["kineticJ"], -1.);
        assert!((a["storedJ"].as_f64().unwrap() - 1.999).abs() < 1e-4);
    }

    #[test]
    fn substep_trace_opposing_inelastic_contact() {
        // Two 2 kg points closing at 8 m/s. Reduced mass is 1 kg.
        let (mut sim, mut data) = pair();
        for (i, velocity) in [4., -4.].into_iter().enumerate() {
            data[i * 24 + 4] = velocity;
            data[i * 24 + 48 + 4] = velocity;
            data[i * 24 + 48] = 0.0005 * velocity;
            data[144 + i * 8 + 6] = 1.;
        }
        let rows = decode(&mut sim, &[], &data, 1, 1).unwrap();
        let cars = rows[0]["cars"].as_array().unwrap();
        assert_eq!(
            cars.iter()
                .map(|c| c["workJ"].as_f64().unwrap())
                .sum::<f64>(),
            -32.
        );
        assert_eq!(
            cars.iter()
                .map(|c| c["impulseNs"][0].as_f64().unwrap())
                .sum::<f64>(),
            0.
        );
    }

    #[test]
    fn substep_trace_resolves_energy_and_uses_both_origins() {
        let (mut sim, mut data) = pair();
        data[4] = 4.;
        data[48 + 4] = 2.;
        data[96 + 12] = 1.5;
        data[164] = 10.;
        let k = sim.beams[0].k as f64;
        let rows = decode(&mut sim, &[0, 1], &data, 1, 33).unwrap();
        let a = &rows[0]["cars"][0];
        assert_eq!(rows[0]["step"], 33);
        assert_eq!(a["workJ"], -8.);
        assert_eq!(a["kineticJ"], -4.);
        assert_eq!(a["deltaJ"], k * 0.125 - 4.);
        assert_eq!(a["budget"]["elasticJ"], k * 0.125);
        assert_eq!(a["budget"]["ccDv"][0], json!([0, [-2., 0., 0.]]));
        assert_eq!(a["budget"]["velocity"][0], 0.);
        assert_eq!(a["budget"]["broken"], json!([]));
        assert_eq!(rows[0]["cars"][1]["after"][0], 10.);
        data[150] = 1.;
        assert_eq!(
            decode(&mut sim, &[], &data, 1, 34).unwrap()[0]["cars"][0]["deltaJ"],
            -4.
        );
        assert!(decode(&mut sim, &[], &data, 2, 34).is_err());
    }
}
