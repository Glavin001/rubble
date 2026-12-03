// @ts-check
// The sandbox's vehicle tools (sandbox-tools.mjs lists them with the others): place, change,
// remove and list vehicles in the scene document, and drive one. Same conventions as every
// sandbox tool: closed input schemas, `{ ok: true, ... }` results, errors as values,
// `unavailable` where physics (or the vehicle model's files) cannot run.
import { SandboxError, LIMITS, VEHICLE_MODELS } from './sandbox-doc.mjs';

/** @typedef {import('./sandbox-doc.mjs').SceneDoc} SceneDoc */

/** The most steps one sandbox_drive_vehicle call takes (sandbox_step's limit). */
export const MAX_DRIVE_STEPS = 600;

const copy = (v) => (v === undefined ? undefined : JSON.parse(JSON.stringify(v)));

/** A vehicle record for a result: the document's fields, its model's size and mass. */
function record(v) {
  const m = VEHICLE_MODELS[v.model];
  return { ...copy(v), size: [...m.size], massKg: m.mass };
}

/**
 * @param {{ doc: SceneDoc, app: any, define: (spec: any) => any, needSim: () => Promise<any>,
 *   schema: { obj: Function, num: Function, int: Function, str: Function, bool: Function, vec3: Function, ids: Function } }} ctx
 */
export function vehicleTools({ doc, app, define, needSim, schema }) {
  const { obj, num, int, str, bool, vec3, ids } = schema;
  const models = Object.keys(VEHICLE_MODELS);
  const FIELDS = {
    name: str('Display name (default "<model> <n>").', { maxLength: 200 }),
    model: str(`Vehicle model (default "sedan"): ${models.map((k) => `${k} (${VEHICLE_MODELS[k].title}, ${VEHICLE_MODELS[k].size[0]} m long)`).join(', ')}. sandbox_list_vehicle_models describes them.`, { enum: models }),
    position: vec3('The point on the ground under the vehicle\'s middle [x, y, z], metres (default [0, ground y, 0]: standing on the ground). y is the ground height it stands on; it is placed with its wheels just above it and settles onto them.'),
    yaw: num('Heading in radians about +Y (default 0). At 0 the vehicle faces +Z; its forward is (sin yaw, 0, cos yaw), so π/2 faces +X. Stored wrapped to [-π, π).'),
    color: str("Paint colour '#rrggbb' (default from a palette)."),
  };
  const apply = (op, label) => ({ ...doc.apply(op, label), revision: doc.revision });
  const stateOf = (id) => app.sim?.vehicleStates().find((s) => s.id === id) ?? null;

  return [
    define({
      name: 'sandbox_list_vehicle_models', title: 'List vehicle models', readOnly: true,
      description: `The vehicle models sandbox_add_vehicles can place: { models: [{ name, title, description, size: [length, height, width] in metres, massKg }], limit: the most vehicles a scene holds (${LIMITS.maxVehicles}) }. Vehicles are deformable cars of nodes and beams that bend and break in a crash, collide with themselves, each other and every object, and drive on raycast wheels.`,
      inputSchema: obj({}),
      run: () => ({
        models: models.map((k) => ({ name: k, title: VEHICLE_MODELS[k].title, description: VEHICLE_MODELS[k].description, size: [...VEHICLE_MODELS[k].size], massKg: VEHICLE_MODELS[k].mass })),
        limit: LIMITS.maxVehicles,
      }),
    }),
    define({
      name: 'sandbox_add_vehicles', title: 'Add vehicles', readOnly: false,
      description: `Places vehicles in the scene in one undo step (all or nothing). Every field has a default: a sedan standing on the ground at the origin facing +Z. Give each its own position (the ground point under its middle) and yaw; a sedan is about 4.9 m long and 1.9 m wide, so keep vehicles and objects clear of each other's footprint. At most ${LIMITS.maxVehicles} vehicles in a scene. Returns { ids, count }.`,
      inputSchema: obj({ vehicles: { type: 'array', minItems: 1, maxItems: LIMITS.maxVehicles, description: 'The vehicles to add.',
        items: obj({ id: str('Optional id (1-64 letters, digits, _ . : -); assigned as "v<n>" when absent. Objects and vehicles share one id space.'), ...FIELDS }) } }, ['vehicles']),
      run: ({ vehicles }) => { const r = apply({ op: 'addVehicles', vehicles }); return { ...r, count: r.ids.length }; },
    }),
    define({
      name: 'sandbox_update_vehicles', title: 'Update vehicles', readOnly: false,
      description: 'Sets the same fields on every listed vehicle (one undo step), e.g. { ids: ["v1"], patch: { position: [0, 0, -10], yaw: 1.57 } }. Ids cannot change. Returns { ids }.',
      inputSchema: obj({ ids: ids('Vehicles to change.', LIMITS.maxVehicles), patch: obj(FIELDS, [], 'Fields to set; fields not given stay as they are.') }, ['ids', 'patch']),
      run: ({ ids: list, patch }) => apply({ op: 'updateVehicles', ids: list, patch }),
    }),
    define({
      name: 'sandbox_remove_vehicles', title: 'Remove vehicles', readOnly: false,
      description: 'Removes vehicles from the scene (one undo step). Returns { ids }.',
      inputSchema: obj({ ids: ids('Vehicles to remove.', LIMITS.maxVehicles) }, ['ids']),
      run: ({ ids: list }) => apply({ op: 'removeVehicles', ids: list }),
    }),
    define({
      name: 'sandbox_get_vehicles', title: 'Get vehicles', readOnly: true,
      description: 'The vehicles (all, or those listed): each document record { id, name, model, position, yaw, color, size, massKg } and `state`: in "edit" the edited pose at rest (live: false); while a simulation exists the live state from the World\'s nodes (live: true): position (centre of mass, m), velocity (m/s), speed (m/s), forwardSpeed (m/s along its heading, negative reversing), yaw (heading, radians, 0 faces +Z), forward, step (the World step the read was taken after; -1: not read yet) and the driver input it is driving with. Returns { state: the simulation state, vehicles, missing }.',
      inputSchema: obj({ ids: ids('Vehicle ids (default: every vehicle).', LIMITS.maxVehicles) }),
      run: ({ ids: list }) => {
        const wanted = list ?? doc.scene.vehicles.map((v) => v.id);
        const vehicles = [], missing = [];
        for (const id of wanted) {
          const v = doc.vehicle(id);
          if (v) vehicles.push({ ...record(v), state: copy(stateOf(id)) }); else missing.push(id);
        }
        return { state: app.sim?.state ?? 'edit', vehicles, missing };
      },
    }),
    define({
      name: 'sandbox_drive_vehicle', title: 'Drive a vehicle', readOnly: false,
      description: `Sets a vehicle's driver input: throttle 0..1, brake 0..1 (brakes; held once the car has stopped it reverses, as the S key does), steer -1..1 (positive turns right), handbrake. Fields not given keep their current value; the input holds until changed or the simulation is reset. While playing it applies from the next step in real time. With steps (1..${MAX_DRIVE_STEPS}) it also advances exactly that many 1/60 s steps (building the world first if needed; then paused) and returns the vehicle's state after them, so an agent can drive in a closed loop without real-time timing. Physics needs WebGPU and the vehicle model's files: where either is missing the answer is { ok: false, error: { code: "unavailable", message } }. Returns { id, input, state } (state as sandbox_get_vehicles describes it).`,
      inputSchema: obj({
        id: str('The vehicle to drive.'),
        throttle: num('Accelerator, 0..1.', { minimum: 0, maximum: 1 }),
        brake: num('Brake, 0..1; held at a standstill it reverses.', { minimum: 0, maximum: 1 }),
        steer: num('Steering, -1 (full left) .. 1 (full right).', { minimum: -1, maximum: 1 }),
        handbrake: bool('Handbrake on or off.'),
        steps: int(`Steps of 1/60 s to advance after setting the input, 1..${MAX_DRIVE_STEPS}.`, { minimum: 1, maximum: MAX_DRIVE_STEPS }),
      }, ['id']),
      run: async ({ id, steps, ...input }) => {
        if (!doc.vehicle(id)) throw new SandboxError('notFound', `no vehicle '${id}'`, 'id');
        const sim = await needSim();
        const now = sim.setVehicleInput(id, input);
        if (steps) await sim.step(steps);
        return { id, input: now, state: copy(stateOf(id)), sim: { state: sim.state, stats: sim.stats() } };
      },
    }),
  ];
}
