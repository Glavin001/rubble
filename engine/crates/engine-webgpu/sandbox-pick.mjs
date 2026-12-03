// @ts-check
// Picking for the sandbox's viewport: a ray against each object's exact shape (box, sphere,
// capsule) in its own frame. Analytic tests cost a few dozen flops an object, so a click on
// a 20,000-object scene stays instant; three's Raycaster would test every triangle of every
// instance. Pure (no three, no DOM): `node --test` can run it.

/** @typedef {[number, number, number]} Vec3 */

/** Rotates `v` by the inverse of unit quaternion `q`. */
function invRot(q, v) {
  const x = -q[0], y = -q[1], z = -q[2], w = q[3];
  const tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}

/** Nearest t >= 0 where ray o + t d meets the sphere at c of radius r (Infinity: misses). */
function raySphere(o, d, c, r) {
  const ox = o[0] - c[0], oy = o[1] - c[1], oz = o[2] - c[2];
  const b = ox * d[0] + oy * d[1] + oz * d[2];
  const cc = ox * ox + oy * oy + oz * oz - r * r;
  const dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
  const disc = b * b - dd * cc;
  if (disc < 0) return Infinity;
  const s = Math.sqrt(disc);
  const t0 = (-b - s) / dd, t1 = (-b + s) / dd;
  return t0 >= 0 ? t0 : t1 >= 0 ? 0 : Infinity;
}

/** Slab test against the box [-h, h] (local frame). */
function rayBox(o, d, h) {
  let t0 = -Infinity, t1 = Infinity;
  for (let k = 0; k < 3; k++) {
    if (Math.abs(d[k]) < 1e-12) {
      if (o[k] < -h[k] || o[k] > h[k]) return Infinity;
      continue;
    }
    let a = (-h[k] - o[k]) / d[k], b = (h[k] - o[k]) / d[k];
    if (a > b) [a, b] = [b, a];
    t0 = Math.max(t0, a);
    t1 = Math.min(t1, b);
    if (t0 > t1) return Infinity;
  }
  return t1 < 0 ? Infinity : Math.max(t0, 0);
}

/** A capsule along local Y: the two end spheres and the cylinder between them. */
function rayCapsule(o, d, r, hl) {
  let best = Math.min(raySphere(o, d, [0, hl, 0], r), raySphere(o, d, [0, -hl, 0], r));
  const a = d[0] * d[0] + d[2] * d[2];
  if (a > 1e-12) {
    const b = o[0] * d[0] + o[2] * d[2], c = o[0] * o[0] + o[2] * o[2] - r * r;
    const disc = b * b - a * c;
    if (disc >= 0) {
      const t = (-b - Math.sqrt(disc)) / a;
      if (t >= 0 && Math.abs(o[1] + t * d[1]) <= hl) best = Math.min(best, t);
    }
  }
  return best;
}

/**
 * The id of the nearest object the ray hits, or null.
 * @param {any[]} objects scene objects
 * @param {Vec3} origin @param {Vec3} dir world ray
 * @param {(o: any) => { position: ArrayLike<number>, rotation: ArrayLike<number> }} poseOf where each object is drawn now
 * @returns {string | null}
 */
export function pickRay(objects, origin, dir, poseOf) {
  return pickRayHit(objects, origin, dir, poseOf).id;
}

/**
 * The nearest object the ray hits and the ray parameter there (Infinity: none).
 * @param {any[]} objects @param {Vec3} origin @param {Vec3} dir
 * @param {(o: any) => { position: ArrayLike<number>, rotation: ArrayLike<number> }} poseOf
 * @returns {{ id: string | null, t: number }}
 */
export function pickRayHit(objects, origin, dir, poseOf) {
  let best = Infinity, id = null;
  for (const obj of objects) {
    const p = poseOf(obj), s = obj.shape;
    let t;
    if (s.type === 'sphere') t = raySphere(origin, dir, p.position, s.radius);
    else {
      const o = invRot(p.rotation, [origin[0] - p.position[0], origin[1] - p.position[1], origin[2] - p.position[2]]);
      const d = invRot(p.rotation, dir);
      t = s.type === 'box' ? rayBox(o, d, s.half) : rayCapsule(o, d, s.radius, s.halfLen);
    }
    if (t < best) { best = t; id = obj.id; }
  }
  return { id, t: best };
}

/**
 * The nearest vehicle the ray hits: each is its model's box (length along its heading,
 * width across, height up from the ground point under its middle), turned by its yaw.
 * @param {readonly { id: string, position: ArrayLike<number>, yaw: number, size: ArrayLike<number> }[]} vehicles
 *   size: [length, height, width]
 * @param {Vec3} origin @param {Vec3} dir
 * @returns {{ id: string | null, t: number }}
 */
export function pickVehicle(vehicles, origin, dir) {
  let best = Infinity, id = null;
  for (const v of vehicles) {
    const len = v.size[0], height = v.size[1], width = v.size[2];
    const c = Math.cos(v.yaw), s = Math.sin(v.yaw);
    // Into the vehicle's frame: x across, y up from its box centre, z along its heading.
    const rx = origin[0] - v.position[0], ry = origin[1] - v.position[1] - height / 2, rz = origin[2] - v.position[2];
    const o = [c * rx - s * rz, ry, s * rx + c * rz];
    const d = [c * dir[0] - s * dir[2], dir[1], s * dir[0] + c * dir[2]];
    const t = rayBox(o, d, [width / 2, height / 2, len / 2]);
    if (t < best) { best = t; id = v.id; }
  }
  return { id, t: best };
}
