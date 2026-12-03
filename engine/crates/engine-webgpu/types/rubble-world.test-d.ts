// Type-level tests for the generated World API (types/rubble-world.d.ts): the calls a page
// makes must type-check, and the mistakes the types exist to catch must not. Nothing here
// runs; `npm run typecheck` compiles it (tsconfig.types.json, strict, and tsconfig.json).
// Independent of the wasm build: it imports only the generated declarations.
import type {
  BodyDef, BodyId, BodyStateRead, BodyType, ConvexHull, ExplosionDef, Filter, Geometry, JointDef,
  JointId, MassData, MotionLocks, QueryFilter, QueryId, Quat, RayBatchId, RayBatchResult, RayInput,
  RayResult, ShapeDef, ShapeId, ShapeMesh, SurfaceMaterial, Transform, Vec3, WorldApi,
} from './rubble-world';

declare const world: WorldApi;
declare const bodyA: BodyId;
declare const bodyB: BodyId;
declare const shape: ShapeId;
declare const joint: JointId;

// --- Bodies ---------------------------------------------------------------------------
const empty: BodyId = world.createBody({});
const full: BodyDef = {
  type: 'dynamic',
  position: [0, 5, 0],
  rotation: [0, 0, 0, 1],
  linearVelocity: [1, 0, 0],
  angularVelocity: [0, 1, 0],
  linearDamping: 0.1,
  angularDamping: 0.1,
  gravityScale: 1,
  sleepThreshold: null,
  motionLocks: { linearX: true, angularZ: true },
  isBullet: true,
  ccdWhenFast: false,
  enableSleep: true,
  isAwake: true,
  isEnabled: true,
  allowFastRotation: false,
  name: null,
  userData: 7,
};
const fullId: BodyId = world.createBody(full);
world.createBody({ type: 'static', name: 'ground' });

world.bodySetTransform(fullId, { position: [0, 1, 0] });
world.bodySetTransform(fullId, { position: [0, 1, 0], rotation: [0, 0, 0, 1] });
world.bodySetType(fullId, 'kinematic', { position: [0, 0, 0] }, [0, 0, 0], [0, 0, 0]);
const mass: MassData = { mass: 8, center: [0, 0, 0], rotationalInertia: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] };
world.bodySetMassData(fullId, mass);
world.bodySetVelocity(fullId, [1, 2, 3], [0, 0, 0]);
world.bodySetLinearVelocity(fullId, [1, 2, 3]);
world.bodySetAngularVelocity(fullId, [0, 0, 0]);
world.bodySetDamping(fullId, 0.1, 0.2);
world.bodySetGravityScale(fullId, 0);
world.bodySetBullet(fullId, true);
world.bodySetAwake(fullId, true);
world.bodySetMotionLocks(fullId, { linearY: true });
world.bodySetTargetTransform(fullId, { position: [0, 0, 0] });
world.bodyApplyForce(fullId, [0, 1, 0], [0, 0, 0], true);
world.bodyApplyForceToCenter(fullId, [0, 1, 0], true);
world.bodyApplyLinearImpulse(fullId, [0, 1, 0], [0, 0, 0], false);
world.bodyApplyLinearImpulseToCenter(fullId, [0, 1, 0], false);
world.bodyApplyAngularImpulse(fullId, [0, 1, 0], true);
world.bodyApplyTorque(fullId, [0, 1, 0], true);
world.bodyApplyMassFromShapes(fullId);
world.setBodyMoveReports(fullId, 'sleepWake');
world.destroyBody(fullId);

const at: BodyId | null = world.bodyAt(3);
const owned: BodyId | null = world.ownedBody(0);
const type: BodyType = world.bodyType(empty);
const pose: Required<Transform> | null = world.bodyTransform(empty);
const initial: Required<Transform> = world.bodyInitialTransform(empty);
const offset: Required<Transform> = world.bodyPoseOffset(empty);
const md: MassData | null = world.bodyMassData(empty);
const locks: Required<MotionLocks> = world.bodyMotionLocks(empty);
const damping: [number, number] = world.bodyDamping(empty);
const center: Vec3 = world.bodyLocalCenter(empty);
const shapes: ShapeId[] = world.bodyShapes(empty);
const name: string | null = world.bodyName(empty);
const flags: boolean[] = [world.bodyIsAwake(empty), world.bodyIsBullet(empty), world.bodyIsValid(empty)];
const nums: number[] = [world.bodyCount(), world.bodyGravityScale(empty), world.bodyPoseIndex(empty), world.bodyUserData(empty), world.stepCount(), world.renderVersion(), world.userData()];
const read: BodyStateRead | undefined = undefined;

// --- Shapes, one per geometry kind ----------------------------------------------------
const shapeDef: ShapeDef = {
  material: { friction: 0.6, restitution: 0, contactOffset: 0.01, userMaterialId: 3 },
  density: 1000,
  filter: { categoryBits: 1, maskBits: 0xffff, groupIndex: -1 },
  isSensor: false,
  updateBodyMass: true,
  name: 'x',
  userData: 1,
};
const hull: ConvexHull = { points: [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]] };
const sphere: ShapeId = world.createShape(empty, shapeDef, { type: 'sphere', radius: 0.5 });
const sphere2: ShapeId = world.createShape(empty, {}, { type: 'sphere', center: [0, 1, 0], radius: 0.5 });
const capsule: ShapeId = world.createShape(empty, {}, { type: 'capsule', radius: 0.2, halfLen: 0.5 });
const box: ShapeId = world.createShape(empty, {}, { type: 'box', half: [1, 1, 1] });
const box2: ShapeId = world.createShape(empty, {}, { type: 'box', half: [1, 1, 1], transform: { position: [0, 1, 0] } });
const hullShape: ShapeId = world.createShape(empty, {}, { type: 'hull', hull });
const plane: ShapeId = world.createShape(empty, {}, { type: 'plane', normal: [0, 1, 0], offset: 0 });
const geometries: Geometry[] = [{ type: 'sphere', radius: 1 }, { type: 'box', half: [1, 2, 3] }];
const convenience: ShapeId[] = [
  world.createBoxShape(empty, {}, [1, 1, 1]),
  world.createSphereShape(empty, {}, [0, 0, 0], 1),
  world.createCapsuleShape(empty, {}, [0, 0, 0], 0.3, 0.6),
  world.createHullShape(empty, {}, hull),
  world.createTransformedBoxShape(empty, {}, [1, 1, 1], { position: [0, 1, 0] }),
  world.createTransformedHullShape(empty, {}, hull, {}),
];
world.destroyShape(sphere, true);

const geo: Geometry = world.shapeGeometry(shape);
const owner: BodyId = world.shapeBody(shape);
const collider: number = world.shapeCollider(shape);
const filter: Required<Filter> = world.shapeFilter(shape);
const material: Required<SurfaceMaterial> = world.shapeSurfaceMaterial(shape);
const mesh: ShapeMesh | null = world.shapeMesh(shape);
const valid: boolean = world.shapeIsValid(shape);
const sud: number = world.shapeUserData(shape);
world.shapeSetFilter(shape, { categoryBits: 2 });
world.shapeSetSurfaceMaterial(shape, { friction: 1 });
world.setMaterialSlot(3, { friction: 0.5, restitution: 0.1 });

// --- Joints, one per JointDef kind ----------------------------------------------------
const base = { bodyA, bodyB, localFrameA: { position: [0, 1, 0] as Vec3 }, collideConnected: false, breakForce: 1e4, userData: 2 };
const revolute: JointDef = { type: 'revolute', base, targetAngle: 0, spring: { stiffness: 10, damping: 1 }, limit: [-1, 1], motor: [1, 50] };
const prismatic: JointDef = { type: 'prismatic', base, targetTranslation: 0, spring: null, limit: [0, 2], motor: null };
const spherical: JointDef = { type: 'spherical', base, coneAngle: 0.5, twistLimit: [-0.1, 0.1] };
const weld: JointDef = { type: 'weld', base: { bodyA, bodyB }, linearStiffness: null, plastic: { yieldTorque: 5, breakBend: 0.5 } };
const distance: JointDef = { type: 'distance', base, length: 2, spring: 100, limit: [0, 3] };
const filterJoint: JointDef = { type: 'filter', base: { bodyA, bodyB } };
const joints: JointId[] = [revolute, prismatic, spherical, weld, distance, filterJoint].map((d) => world.createJoint(d));
world.createJoint({ type: 'weld', base: { bodyA, bodyB } });
world.jointSetDrive(joint, 1, 0);
world.jointSetLinearPenalty(joint, 1e5);
const jvalid: boolean = world.jointIsValid(joint);
const jud: number = world.jointUserData(joint);
world.destroyJoint(joint);

// --- Queries and world settings -------------------------------------------------------
const rays: RayInput[] = [
  { origin: [0, 10, 0], translation: [0, -20, 0] },
  { origin: [0, 10, 0], translation: [0, -20, 0], ignoreBody: bodyA },
  { origin: [0, 10, 0], translation: [0, -20, 0], ignoreBody: null },
];
const batch: RayBatchId = world.castRays(rays);
declare const batchResult: RayBatchResult;
const sameBatch: RayBatchId = batchResult.batch;
const hit: RayResult | null = batchResult.hits[0];
if (hit) {
  const hs: ShapeId = hit.shape;
  const hb: BodyId = hit.body;
  const hp: Vec3 = hit.point;
  const hn: Vec3 = hit.normal;
  const hd: number = hit.distance;
}
const query: QueryId = world.overlapAabb([0, 0, 0], [1, 1, 1], { categoryBits: 1, maskBits: 0xff });
const query2: QueryId = world.overlapAabb([0, 0, 0], [1, 1, 1], {});
const qf: QueryFilter = {};
const blast: ExplosionDef = { position: [0, 0, 0], radius: 2, falloff: 1, impulsePerArea: 100, maskBits: 0xffff };
world.explode(blast);
world.explode({});
world.setGravity([0, -9.81, 0]);
world.setReadbackPoses(false);
const q: Quat = [0, 0, 0, 1];

// --- Mistakes the types must reject ---------------------------------------------------
// @ts-expect-error unknown field in BodyDef (the old hand-written names are not fields)
world.createBody({ position: [0, 0, 0], linVel: [0, 0, 0] });
// @ts-expect-error a wrong body type string
world.createBody({ type: 'moving' });
// @ts-expect-error a Vec3 with two numbers
world.createBody({ position: [0, 0] });
// @ts-expect-error a ShapeId where a BodyId is expected
world.bodySetAwake(shape, true);
// @ts-expect-error a BodyId where a JointId is expected
world.destroyJoint(bodyA);
// @ts-expect-error a plain number is not a handle
world.destroyBody(5);
// @ts-expect-error a box without its required half extents
world.createShape(empty, {}, { type: 'box' });
// @ts-expect-error a sphere without its radius
world.createShape(empty, {}, { type: 'sphere' });
// @ts-expect-error the old untagged geometry shape
world.createShape(empty, {}, { box: { half: [1, 1, 1] } });
// @ts-expect-error a hull is a list of triples, not a flat array
world.createShape(empty, {}, { type: 'hull', hull: { points: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1] } });
// @ts-expect-error a joint without its base
world.createJoint({ type: 'revolute' });
// @ts-expect-error a joint without a type
world.createJoint({ base: { bodyA, bodyB } });
// @ts-expect-error the old filter field names
world.shapeSetFilter(shape, { categories: 1, mask: 0xff, group: 0 });
// @ts-expect-error the old positional bodySetTransform
world.bodySetTransform(empty, [0, 0, 0], [0, 0, 0, 1]);
// @ts-expect-error the old flat mass data
world.bodySetMassData(empty, 8, [0, 0, 0], [1, 1, 1]);
// @ts-expect-error bodyAt may be null, which is not a BodyId
const notNull: BodyId = world.bodyAt(0);
