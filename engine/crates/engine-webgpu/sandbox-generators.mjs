// @ts-check
// Layout generators for the sandbox (sandbox-doc.mjs re-exports GENERATORS and generate()).
// Each makes a layout that starts at rest and without overlaps: boxes stand on the ground at
// y = half height, neighbours keep a 1 mm gap. Overlapping bodies at the first step would be
// pushed apart by contact, which adds energy the scene never had; a gap of 1 mm closes under
// gravity within a step or two without that.
//
// A layout is centred on x = z = 0 with its bottom on y = 0; the 'generate' op moves it to
// its `at` point. Joints refer to the generated objects by index: `a: '#0'`.

import { SandboxError, invalid, at, isPlainObject, LIMITS } from './sandbox-validate.mjs';

/** @typedef {import('./sandbox-validate.mjs').Vec3} Vec3 */
/** @typedef {import('./sandbox-validate.mjs').Quat} Quat */
/** @typedef {import('./sandbox-validate.mjs').SandboxObject} SandboxObject */
/** @typedef {import('./sandbox-validate.mjs').SandboxJoint} SandboxJoint */
/**
 * @typedef {{ type: 'integer' | 'number' | 'boolean' | 'string', default: any, minimum?: number,
 *   maximum?: number, enum?: string[], description: string }} GeneratorParam
 * @typedef {{ title: string, description: string, params: Record<string, GeneratorParam> }} GeneratorDef
 * @typedef {{ objects: Partial<SandboxObject>[], joints: (Partial<SandboxJoint> & { a: string, b: string })[] }} Generated
 */

/** The gap between neighbours (m). */
export const GAP = 0.001;

const SHAPES_ENUM = ['box', 'sphere', 'capsule'];

/** @type {Record<string, GeneratorDef>} */
export const GENERATORS = {
  stack: {
    title: 'Stack',
    description: 'A single column of equal boxes standing on the ground, one on another (1 mm apart).',
    params: {
      count: { type: 'integer', default: 10, minimum: 1, maximum: 1000, description: 'Number of boxes.' },
      size: { type: 'number', default: 1, minimum: 0.02, maximum: 20, description: 'Edge length of each cube (m).' },
      density: { type: 'number', default: 1000, minimum: 1, maximum: 100000, description: 'Density (kg/m³).' },
    },
  },
  wall: {
    title: 'Wall',
    description: 'A brick wall along the X axis, rows of bricks standing on the ground; with stagger, odd rows are shifted by half a brick (running bond).',
    params: {
      columns: { type: 'integer', default: 10, minimum: 1, maximum: 200, description: 'Bricks per row.' },
      rows: { type: 'integer', default: 6, minimum: 1, maximum: 100, description: 'Number of rows.' },
      brickLength: { type: 'number', default: 0.8, minimum: 0.02, maximum: 20, description: 'Brick length along X (m).' },
      brickHeight: { type: 'number', default: 0.4, minimum: 0.02, maximum: 20, description: 'Brick height (m).' },
      brickDepth: { type: 'number', default: 0.4, minimum: 0.02, maximum: 20, description: 'Brick depth along Z (m).' },
      stagger: { type: 'boolean', default: true, description: 'Shift odd rows by half a brick.' },
      density: { type: 'number', default: 1000, minimum: 1, maximum: 100000, description: 'Density (kg/m³).' },
    },
  },
  pyramid: {
    title: 'Pyramid',
    description: 'A two-dimensional pyramid of cubes in the XY plane: `base` cubes on the ground, one fewer in each row above, each row centred on the one below.',
    params: {
      base: { type: 'integer', default: 10, minimum: 1, maximum: 199, description: 'Cubes in the bottom row (the pyramid has base·(base+1)/2 cubes).' },
      size: { type: 'number', default: 1, minimum: 0.02, maximum: 20, description: 'Edge length of each cube (m).' },
      density: { type: 'number', default: 1000, minimum: 1, maximum: 100000, description: 'Density (kg/m³).' },
    },
  },
  grid: {
    title: 'Grid',
    description: 'A regular block of equal objects, nx by ny by nz, the bottom layer on the ground and each layer resting on the one below (1 mm gaps). Capsules stand upright.',
    params: {
      nx: { type: 'integer', default: 10, minimum: 1, maximum: 200, description: 'Objects along X.' },
      ny: { type: 'integer', default: 1, minimum: 1, maximum: 200, description: 'Layers along Y.' },
      nz: { type: 'integer', default: 10, minimum: 1, maximum: 200, description: `Objects along Z. nx·ny·nz is at most ${LIMITS.maxObjects}.` },
      shape: { type: 'string', default: 'box', enum: SHAPES_ENUM, description: 'Shape of every object.' },
      size: { type: 'number', default: 0.5, minimum: 0.02, maximum: 20, description: 'Width of each object (m): cube edge, sphere or capsule diameter. A capsule is twice as tall as wide.' },
      gap: { type: 'number', default: GAP, minimum: GAP, maximum: 100, description: 'Space between neighbours (m).' },
      density: { type: 'number', default: 1000, minimum: 1, maximum: 100000, description: 'Density (kg/m³).' },
    },
  },
  pile: {
    title: 'Pile',
    description: 'Objects of random size and orientation in a loose heap just above the ground, ready to fall into a pile. Each sits in its own cell of a jittered lattice so none overlap. Deterministic for a given seed.',
    params: {
      count: { type: 'integer', default: 200, minimum: 1, maximum: LIMITS.maxObjects, description: 'Number of objects.' },
      shape: { type: 'string', default: 'mixed', enum: [...SHAPES_ENUM, 'mixed'], description: 'Shape of the objects; mixed picks box, sphere or capsule at random.' },
      size: { type: 'number', default: 0.5, minimum: 0.02, maximum: 20, description: 'Largest width of an object (m).' },
      sizeVariation: { type: 'number', default: 0.4, minimum: 0, maximum: 0.9, description: 'Objects are 1 - sizeVariation·u times `size`, u uniform in [0, 1).' },
      layers: { type: 'integer', default: 4, minimum: 1, maximum: 100, description: 'Layers of the heap (the footprint grows to fit `count`).' },
      seed: { type: 'integer', default: 1, minimum: 0, maximum: 4294967295, description: 'Random seed: the same seed gives the same pile.' },
      density: { type: 'number', default: 1000, minimum: 1, maximum: 100000, description: 'Density (kg/m³).' },
    },
  },
  chain: {
    title: 'Chain',
    description: 'A horizontal chain of links along +X at a height, joined end to end by spherical joints; the first link is static (the chain hangs from it and swings down when played).',
    params: {
      links: { type: 'integer', default: 12, minimum: 2, maximum: Math.min(2000, LIMITS.maxJoints + 1), description: 'Number of links (links - 1 joints).' },
      shape: { type: 'string', default: 'capsule', enum: ['capsule', 'box'], description: 'Link shape, lying along X.' },
      linkLength: { type: 'number', default: 0.5, minimum: 0.02, maximum: 20, description: 'Distance between neighbouring joints (m); each link is that long less a 1 mm gap.' },
      radius: { type: 'number', default: 0.08, minimum: 0.005, maximum: 5, description: 'Link radius (capsule) or half thickness (box) (m); below linkLength / 2.' },
      height: { type: 'number', default: 6, minimum: 0, maximum: 1000, description: 'Height of the chain\'s axis above the ground (m).' },
      density: { type: 'number', default: 1000, minimum: 1, maximum: 100000, description: 'Density (kg/m³).' },
    },
  },
};

/** Checks params against the generator's definition and fills the defaults. */
function readParams(kind, params, path) {
  const def = GENERATORS[kind];
  if (params === undefined || params === null) params = {};
  if (!isPlainObject(params)) invalid(path, 'expected an object of parameters');
  /** @type {Record<string, any>} */
  const out = {};
  for (const k of Object.keys(params)) {
    if (!(k in def.params)) invalid(at(path, k), `unknown parameter (allowed: ${Object.keys(def.params).join(', ')})`);
  }
  for (const [k, p] of Object.entries(def.params)) {
    const v = params[k] === undefined ? p.default : params[k];
    const pp = at(path, k);
    if (p.type === 'boolean') { if (typeof v !== 'boolean') invalid(pp, 'expected true or false'); }
    else if (p.type === 'string') { if (!p.enum.includes(v)) invalid(pp, `expected one of ${p.enum.join(', ')}`); }
    else {
      if (typeof v !== 'number' || !Number.isFinite(v)) invalid(pp, 'expected a finite number');
      if (p.type === 'integer' && !Number.isInteger(v)) invalid(pp, 'expected an integer');
      if (v < p.minimum) invalid(pp, `must be at least ${p.minimum}`);
      if (v > p.maximum) invalid(pp, `must be at most ${p.maximum}`);
    }
    out[k] = v;
  }
  return out;
}

function tooMany(n, path) {
  if (n > LIMITS.maxObjects) throw new SandboxError('limit', `${n} objects; at most ${LIMITS.maxObjects} in a scene`, path);
}

/** A box record standing at (x, y, z) with half extents h. */
function box(x, y, z, h, density) {
  return { shape: { type: 'box', half: h }, position: /** @type {Vec3} */ ([x, y, z]), density };
}

function stack(p) {
  const s = p.size, h = s / 2;
  return { objects: Array.from({ length: p.count }, (_, i) => box(0, h + i * (s + GAP), 0, [h, h, h], p.density)), joints: [] };
}

function wall(p) {
  tooMany(p.columns * p.rows, 'params');
  const L = p.brickLength, H = p.brickHeight, hx = L / 2 - GAP / 2;
  const objects = [];
  const x0 = -(p.columns - 1) * L / 2;
  for (let r = 0; r < p.rows; r++) {
    const shift = p.stagger && r % 2 === 1 ? L / 2 : 0;
    for (let c = 0; c < p.columns; c++) {
      objects.push(box(x0 + c * L + shift, H / 2 + r * (H + GAP), 0, [hx, H / 2, p.brickDepth / 2], p.density));
    }
  }
  return { objects, joints: [] };
}

function pyramid(p) {
  const s = p.size, h = s / 2, pitch = s + GAP;
  const objects = [];
  for (let r = 0; r < p.base; r++) {
    const n = p.base - r;
    const x0 = -(n - 1) * pitch / 2;
    for (let c = 0; c < n; c++) objects.push(box(x0 + c * pitch, h + r * (s + GAP), 0, [h, h, h], p.density));
  }
  return { objects, joints: [] };
}

/** The shape record and its half extents (axis-aligned, unrotated) for a width w. */
function shapeOf(kind, w) {
  const r = w / 2;
  if (kind === 'box') return { shape: { type: 'box', half: [r, r, r] }, half: [r, r, r] };
  if (kind === 'sphere') return { shape: { type: 'sphere', radius: r }, half: [r, r, r] };
  // Capsule along local Y, twice as tall as wide: halfLen = r gives height 4r = 2w.
  return { shape: { type: 'capsule', radius: r, halfLen: r }, half: [r, 2 * r, r] };
}

function grid(p) {
  tooMany(p.nx * p.ny * p.nz, 'params');
  const { shape, half } = shapeOf(p.shape, p.size);
  const px = 2 * half[0] + p.gap, py = 2 * half[1] + p.gap, pz = 2 * half[2] + p.gap;
  const x0 = -(p.nx - 1) * px / 2, z0 = -(p.nz - 1) * pz / 2;
  const objects = [];
  for (let j = 0; j < p.ny; j++) {
    for (let k = 0; k < p.nz; k++) {
      for (let i = 0; i < p.nx; i++) {
        objects.push({ shape: structuredClone(shape), position: /** @type {Vec3} */ ([x0 + i * px, half[1] + j * py, z0 + k * pz]), density: p.density });
      }
    }
  }
  return { objects, joints: [] };
}

/** Small, fast, seedable PRNG (mulberry32): the same seed gives the same sequence everywhere. */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A uniformly random rotation (Shoemake's method) from three uniform numbers. @returns {Quat} */
function randomQuat(rand) {
  const u1 = rand(), u2 = rand() * 2 * Math.PI, u3 = rand() * 2 * Math.PI;
  const s1 = Math.sqrt(1 - u1), s2 = Math.sqrt(u1);
  return [s1 * Math.sin(u2), s1 * Math.cos(u2), s2 * Math.sin(u3), s2 * Math.cos(u3)];
}

function pile(p) {
  const rand = mulberry32(p.seed);
  // Every object fits in a sphere of radius R whatever its rotation (a capsule of width w is
  // 2w long: R = w). Cells are wider than 2R and the jitter leaves at least 2R between
  // neighbouring centres, so even the objects' bounding cubes never overlap.
  const R = p.shape === 'box' ? p.size * Math.sqrt(3) / 2 : p.shape === 'sphere' ? p.size / 2 : p.size;
  const cell = 2 * R * 1.3 + GAP;
  const jitter = (cell - 2 * R - GAP) / 2;
  const side = Math.max(1, Math.ceil(Math.sqrt(p.count / p.layers)));
  const x0 = -(side - 1) * cell / 2;
  const objects = [];
  for (let i = 0; i < p.count; i++) {
    const layer = Math.floor(i / (side * side)), inLayer = i % (side * side);
    const cx = x0 + (inLayer % side) * cell, cz = x0 + Math.floor(inLayer / side) * cell;
    const cy = R + GAP + layer * cell;
    const kind = p.shape === 'mixed' ? SHAPES_ENUM[Math.floor(rand() * 3)] : p.shape;
    // A smaller object has a smaller bounding sphere, so it still fits its cell.
    const { shape } = shapeOf(kind, p.size * (1 - p.sizeVariation * rand()));
    const jx = (rand() * 2 - 1) * jitter, jz = (rand() * 2 - 1) * jitter, jy = rand() * jitter;
    objects.push({ shape, position: /** @type {Vec3} */ ([cx + jx, cy + jy, cz + jz]),
      rotation: kind === 'sphere' ? undefined : randomQuat(rand), density: p.density });
  }
  for (const o of objects) if (o.rotation === undefined) delete o.rotation;
  return { objects, joints: [] };
}

function chain(p) {
  const L = p.linkLength, r = p.radius;
  const halfLen = L / 2 - r - GAP / 2;
  if (p.shape === 'capsule' && !(halfLen >= 0)) invalid('params.radius', `a capsule link needs radius <= (linkLength - ${GAP}) / 2`);
  if (p.shape === 'box' && !(2 * r < L)) invalid('params.radius', 'a box link needs radius < linkLength / 2');
  const y = Math.max(p.height, r + GAP);
  // Capsules lie along X: a -90 degree turn about Z takes local Y to +X.
  const s = Math.SQRT1_2;
  const objects = [];
  const x0 = -(p.links - 1) * L / 2;
  for (let i = 0; i < p.links; i++) {
    const position = /** @type {Vec3} */ ([x0 + i * L, y, 0]);
    const o = p.shape === 'capsule'
      ? { shape: { type: 'capsule', radius: r, halfLen }, position, rotation: /** @type {Quat} */ ([0, 0, -s, s]), density: p.density }
      : { shape: { type: 'box', half: [L / 2 - GAP / 2, r, r] }, position, density: p.density };
    if (i === 0) o.type = 'static';
    objects.push(o);
  }
  const joints = [];
  for (let i = 0; i + 1 < p.links; i++) {
    joints.push({ type: 'spherical', a: `#${i}`, b: `#${i + 1}`, anchor: /** @type {Vec3} */ ([x0 + (i + 0.5) * L, y, 0]) });
  }
  return { objects, joints };
}

const BUILD = { stack, wall, pyramid, grid, pile, chain };

/**
 * Makes a generator's layout: partial objects (no ids) and joints naming objects by index
 * ('#0'). Deterministic: the same kind and params always give the same layout.
 * @param {string} kind @param {object} [params] @param {string} [path] where params sit in the caller's input
 * @returns {Generated}
 */
export function generate(kind, params, path = 'params') {
  if (typeof kind !== 'string' || !Object.hasOwn(GENERATORS, kind)) {
    invalid('generator', `unknown generator (known: ${Object.keys(GENERATORS).join(', ')})`);
  }
  return BUILD[kind](readParams(kind, params, path));
}
