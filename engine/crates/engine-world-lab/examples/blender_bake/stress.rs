//! The bonded structure as one Rubble destructible under a stress model (`--model blast_gpu`
//! and the other GPU fracture models), in place of a rigid weld per constraint.
//!
//! The bodies a FIXED constraint joins become the nodes of a scene pack (the blast-stress
//! JSON `engine_fracture::pack` and the stress oracle read), each constraint a bond. Under a
//! stress model a bonded cluster is one rigid body, so it cannot sag or stretch; the model
//! solves the forces through the bonds each step and breaks a bond whose stress passes its
//! limit, and the cluster splits.
//!
//! What each bond takes from the scene, nothing tuned:
//! - its two nodes, and the constraint's own breaking force `F` (the export's
//!   `break_force`: Blender's impulse threshold over one substep);
//! - its contact patch: the faces of the two pieces that face each other within `SEAM`, as
//!   the stress oracle finds them (`stress_ref::hull::contact_patch`): normal, centroid and
//!   area `A`. Scenes cut pieces apart with a visible seam (tower-split shrinks each piece
//!   0.4 % about its centre: gaps of a few millimetres up to a centimetre);
//! - its strengths: the stress models read a pack material's `tensionFatal`,
//!   `compressionFatal` and `shearFatal` as stresses in Pa (stress-ref `scene_pack`,
//!   `authored_fatal`), so each is `F / A`: the bond holds `F` in tension, compression and
//!   shear. Elastic equals fatal (Bullet breaks a constraint outright at its threshold). A
//!   constraint that does not break gets strengths no load reaches.
//!
//! Where Blast's model is not Bullet's: Bullet holds `F` on each of a constraint's six rows
//! (the three angular ones in N m); Blast tests bending through the patch's section against
//! the tension limit. Each bond is its own material so that no threshold is rounded to share
//! one.

use super::*;
use stress_ref::hull::{contact_patch, ConvexHull as RefHull};
use stress_ref::math::Vec3 as V3;

/// Faces closer than this (m) count as touching: wider than the scenes' cut seams.
const SEAM: f64 = 0.02;
/// Limits for a constraint that never breaks: no load in these scenes comes near.
const UNBREAKABLE: f64 = 1e30;

/// The structure: its bodies in node order, and the pack.
pub struct Structure {
    /// Scene body index of each node (chunk).
    pub members: Vec<usize>,
    pub pack: Vec<u8>,
    /// Bonds without a touching face (normal from centre to centre, area of the smaller
    /// piece's largest face), reported.
    pub untouching: usize,
}

/// A body's collision shape as points relative to its origin, in Rubble's world axes.
fn world_points(b: &Value, q: Quat) -> Result<Vec<Vec3>> {
    let name = b["name"].as_str().unwrap_or("?");
    let local: Vec<Vec3> = match b["shape"].as_str() {
        Some("BOX") => {
            let d = b["dimensions"].as_array().context("dimensions")?;
            let h = Vec3::new(d[0].as_f64().unwrap() as f32, d[2].as_f64().unwrap() as f32, d[1].as_f64().unwrap() as f32) * 0.5;
            (0..8)
                .map(|k| Vec3::new(if k & 1 == 0 { -h.x } else { h.x }, if k & 2 == 0 { -h.y } else { h.y }, if k & 4 == 0 { -h.z } else { h.z }))
                .collect()
        }
        Some("CONVEX_HULL") => b["vertices"]
            .as_array()
            .context("vertices")?
            .iter()
            .map(|v| to_rubble(Vec3::new(v[0].as_f64().unwrap() as f32, v[1].as_f64().unwrap() as f32, v[2].as_f64().unwrap() as f32)))
            .collect(),
        s => bail!("{name}: a bonded body's shape {s:?} is not supported under a stress model"),
    };
    Ok(local.into_iter().map(|v| q * v).collect())
}

fn v3(v: Vec3) -> V3 {
    V3::new(v.x as f64, v.y as f64, v.z as f64)
}

fn xyz(v: V3) -> Value {
    serde_json::json!({ "x": v.x, "y": v.y, "z": v.z })
}

/// The scene's bonded bodies and constraints as a scene pack.
pub fn structure(bodies: &[Value], joints: &[Value], by_name: &HashMap<&str, usize>, poses: &[(Vec3, Quat)]) -> Result<Structure> {
    let mut node_of: HashMap<usize, usize> = HashMap::new();
    let mut members = Vec::new();
    let mut ends = Vec::with_capacity(joints.len());
    for j in joints {
        let name = j["name"].as_str().unwrap_or("?");
        ensure!(j["type"] == "FIXED", "{name}: constraint type {} is not supported yet", j["type"]);
        let mut end = |k: &str| -> Result<usize> {
            let i = *by_name.get(j[k].as_str().unwrap_or("")).with_context(|| format!("{name}: {k} not in the world"))?;
            ensure!(bodies[i]["kinematic"].as_bool() != Some(true), "{name}: a kinematic body cannot be bonded");
            Ok(*node_of.entry(i).or_insert_with(|| {
                members.push(i);
                members.len() - 1
            }))
        };
        ends.push((end("a")?, end("b")?));
    }

    let mut hulls = Vec::with_capacity(members.len());
    let mut nodes = Vec::with_capacity(members.len());
    let mut colliders = Vec::with_capacity(members.len());
    for &i in &members {
        let b = &bodies[i];
        let (p, q) = poses[i];
        let pts = world_points(b, q)?;
        let hull = RefHull::new(&pts.iter().map(|&v| v3(v)).collect::<Vec<_>>()).map_err(|e| anyhow::anyhow!("{}: {e}", b["name"]))?;
        let dynamic = b["type"] == "ACTIVE";
        nodes.push(serde_json::json!({
            "centroid": xyz(v3(p)),
            "mass": if dynamic { f(b, "mass")? as f64 } else { 0.0 },
            "volume": hull.unit_mass().volume,
        }));
        let flat: Vec<f64> = pts.iter().flat_map(|v| [v.x as f64, v.y as f64, v.z as f64]).collect();
        colliders.push(serde_json::json!({ "kind": "convex_hull", "points": flat }));
        hulls.push(hull);
    }

    let mut bonds = Vec::with_capacity(joints.len());
    let mut materials = Vec::with_capacity(joints.len());
    let mut untouching = 0;
    for (k, (j, &(n0, n1))) in joints.iter().zip(&ends).enumerate() {
        let (pa, pb) = (v3(poses[members[n0]].0), v3(poses[members[n1]].0));
        let (ha, hb) = (&hulls[n0], &hulls[n1]);
        let shared = ha
            .faces
            .iter()
            .filter(|f| f.normal.dot(pb - pa) > 0.0)
            .filter_map(|f| contact_patch(ha, pa, hb, pb, f.normal, SEAM))
            .max_by(|x, y| x.area.total_cmp(&y.area));
        let (normal, centroid, area) = match shared {
            Some(p) => (p.normal, p.centroid, p.area),
            None => {
                untouching += 1;
                let face = |h: &RefHull| -> f64 {
                    h.faces.iter().map(|f| face_area(h, &f.vertices)).fold(0.0, f64::max)
                };
                let (jp, _) = pose(&j["matrix"])?;
                ((pb - pa).normalized(), v3(jp), face(ha).min(face(hb)))
            }
        };
        ensure!(area > 0.0, "{}: no area to bond", j["name"]);
        let limit = if j["breakable"].as_bool() == Some(true) {
            f(j, "break_force")? as f64 / area
        } else {
            UNBREAKABLE
        };
        materials.push(serde_json::json!({
            "name": "reinforced-concrete",
            "tensionElastic": limit, "tensionFatal": limit,
            "compressionElastic": limit, "compressionFatal": limit,
            "shearElastic": limit, "shearFatal": limit,
            "elasticModulus": engine_fracture::pack::PACK_YOUNGS,
        }));
        bonds.push(serde_json::json!({
            "node0": n0, "node1": n1, "centroid": xyz(centroid), "normal": xyz(normal), "area": area, "m": k,
        }));
    }
    let n = members.len();
    let pack = serde_json::json!({
        "version": 2,
        "key": "blender",
        "title": "Blender rigid body world",
        "defaults": { "solver": { "gravity": -9.81, "materialScale": 1, "materials": materials } },
        "scenario": {
            "nodeTypes": vec!["chunk"; n],
            "nodeMaterials": vec!["reinforced-concrete"; n],
            "nodes": nodes,
            "bonds": bonds,
            "nodeColliders": colliders,
        },
    });
    Ok(Structure { members, pack: serde_json::to_vec(&pack)?, untouching })
}

/// A planar face's area.
fn face_area(h: &RefHull, ids: &[usize]) -> f64 {
    let p0 = h.vertices[ids[0]];
    (1..ids.len() - 1)
        .map(|k| (h.vertices[ids[k]] - p0).cross(h.vertices[ids[k + 1]] - p0).norm() * 0.5)
        .sum()
}

/// The structure's asset, and the world settings a stress model runs with: its solver flags
/// at the scene's own rate, iterations and gravity, and capacity for its chunks plus `extra`
/// other bodies.
pub fn prepare(model: StrengthModel, st: &Structure, def: &mut WorldDef, extra: usize) -> Result<DestructibleAssetDesc> {
    let asset = DestructibleAssetDesc::from_pack(&st.pack)?;
    let source = asset.stress.as_ref().context("the pack has no stress import")?;
    let mut solver = asset.solver_for(model).context("no solver for the model")?;
    solver.dt = def.solver.dt;
    solver.iterations = def.solver.iterations;
    solver.gravity_y = def.gravity[1];
    let scene = source.stress_scene(model, 1.0, solver.dt)?;
    let chunks: usize = scene.bodies.iter().map(|b| b.chunks.len()).sum();
    let mut c = stress_rubble::capacity_for(&scene);
    c.max_bodies = c.max_bodies.max(((chunks + extra + 16) as u32).next_power_of_two());
    c.max_contacts = stress_rubble::threshold::contact_capacity(chunks + extra + 16, c.max_contacts, 1 << 30);
    c.max_candidates = c.max_candidates.max(c.max_contacts);
    def.capacity = c;
    def.solver = solver;
    def.enable_sleep = false;
    def.contacts = ContactStorage::Canonical;
    Ok(asset)
}

/// The placed structure: where each member's Blender pose comes from.
pub struct Placed {
    pub id: DestructibleId,
    pub members: Vec<usize>,
    /// The inverse of the instance transform (every chunk body's origin at placement).
    inv0: (Vec3, Quat),
    /// Each member's pose at the start, in Rubble's frame.
    start: Vec<(Vec3, Quat)>,
}

fn mul(a: (Vec3, Quat), b: (Vec3, Quat)) -> (Vec3, Quat) {
    (a.0 + a.1 * b.0, (a.1 * b.1).normalize())
}

/// Place the structure so its chunks start where the scene's bodies are. The pack moves its
/// footprint (`engine_fracture::pack`, centred and lifted): the instance takes it back.
pub fn place(world: &mut World, model: StrengthModel, st: Structure, asset: &DestructibleAssetDesc, poses: &[(Vec3, Quat)]) -> Result<Placed> {
    let frame = asset.chunks[0].node_frame.context("pack chunk without its node frame")?;
    let shift = Vec3::from(frame.position) - poses[st.members[0]].0;
    let a = world.create_destructible_asset(asset)?;
    let instance = (-shift, Quat::IDENTITY);
    let id = world.create_destructible(&DestructibleDef {
        model,
        transform: tf(instance.0, instance.1),
        asleep: false,
        ..DestructibleDef::new(a)
    })?;
    let inv = instance.1.inverse();
    Ok(Placed {
        id,
        start: st.members.iter().map(|&i| poses[i]).collect(),
        members: st.members,
        inv0: (inv * -instance.0, inv),
    })
}

impl Placed {
    /// Each member's pose as of the last polled frame: its chunk body's motion since
    /// placement applied to where it started.
    pub fn update(&self, world: &World, current: &mut [Transform]) -> Result<()> {
        for (k, &i) in self.members.iter().enumerate() {
            let body = world.destructible_chunk_body(self.id, k as u32)?;
            let t = match world.body_transform(body)? {
                Some(t) => t,
                None => world.body_initial_transform(body)?,
            };
            let now = (Vec3::from(t.position), Quat::from_array(t.rotation));
            let (p, q) = mul(mul(now, self.inv0), self.start[k]);
            current[i] = tf(p, q);
        }
        Ok(())
    }
}
