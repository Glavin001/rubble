// An untagged kit GLB can contain both single sheets and pressed panels with
// an outer face, returns and an inner face. In a crush the two faces can
// trade places locally. Only a sealed panel has a hidden cavity in that case.
//
// Work on the assembled rest mesh (assembly can reorder the GLB). Weld
// coincident positions for this test only: hard edges split the draw vertices
// for their normals. Even a very narrow real gap must remain open.
export function closedPaint({ positions: p, indices, material }) {
  if (!p || !indices || !material?.includes(0)) return null;
  const n = material.length;
  const weld = new Uint32Array(n);
  const parent = new Int32Array(n).fill(-1);
  function root(i) {
    while (parent[i] >= 0) {
      if (parent[parent[i]] >= 0) parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  }
  function join(a, b) {
    a = root(a); b = root(b);
    if (a === b) return;
    if (parent[a] > parent[b]) [a, b] = [b, a];
    parent[a] += parent[b];
    parent[b] = a;
  }

  // Number keys keep the lookup small. Compare the actual coordinates on
  // every hit, including hash collisions. Signed zeros are the same point.
  const heads = new Map();
  const next = new Int32Array(n);
  const bits = new Uint32Array(p.buffer, p.byteOffset, p.length);
  const word = k => p[k] === 0 ? 0 : bits[k];
  for (let i = 0; i < n; i++) {
    if (material[i] !== 0) continue;
    const k = 3 * i;
    const hash = Math.imul(word(k), 73856093) ^ Math.imul(word(k + 1), 19349663) ^ Math.imul(word(k + 2), 83492791);
    const head = heads.get(hash) ?? -1;
    let j = head;
    while (j >= 0 && (p[3 * j] !== p[k] || p[3 * j + 1] !== p[k + 1] || p[3 * j + 2] !== p[k + 2])) j = next[j];
    if (j < 0) {
      next[i] = head;
      heads.set(hash, i);
      j = i;
    }
    weld[i] = j;
  }
  heads.clear();

  // Each oriented edge must have a reverse, including along returns
  // shared by two pressings. Unmatched edges invalidate the whole island.
  const boundary = new Map();
  function edge(a, b) {
    const key = Math.min(a, b) * n + Math.max(a, b);
    const count = (boundary.get(key) ?? 0) + (a < b ? 1 : -1);
    if (count) boundary.set(key, count);
    else boundary.delete(key);
  }
  for (let t = 0; t < indices.length; t += 3) {
    const i = indices[t], j = indices[t + 1], k = indices[t + 2];
    if (material[i] || material[j] || material[k]) continue;
    const a = weld[i], b = weld[j], c = weld[k];
    if (a === b || b === c || c === a) continue;
    join(a, b); join(a, c);
    edge(a, b); edge(b, c); edge(c, a);
  }
  // Opposite copies of a single sheet also cancel. Require positive
  // signed volume about a local origin before suppressing any back faces.
  const volume = new Float64Array(n);
  for (const k of boundary.keys()) volume[root(Math.floor(k / n))] = NaN;
  for (let t = 0; t < indices.length; t += 3) {
    const i = indices[t], j = indices[t + 1], k = indices[t + 2];
    if (material[i] || material[j] || material[k]) continue;
    const r = root(weld[i]), o = 3 * r;
    const ax = p[3 * i] - p[o], ay = p[3 * i + 1] - p[o + 1], az = p[3 * i + 2] - p[o + 2];
    const bx = p[3 * j] - p[o], by = p[3 * j + 1] - p[o + 1], bz = p[3 * j + 2] - p[o + 2];
    const cx = p[3 * k] - p[o], cy = p[3 * k + 1] - p[o + 1], cz = p[3 * k + 2] - p[o + 2];
    volume[r] += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
  }
  // The sum is six times the volume in m³. Ignore numerical dust below 0.001 mm³.
  const mask = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (material[i] === 0 && volume[root(weld[i])] > 6e-12) mask[i] = 1;
  }
  return mask;
}

export function markClosedPaint(result) {
  for (const level of [result.visual, result.visualLod, result.visualFar]) {
    if (!level) continue;
    const mask = closedPaint(level);
    if (mask?.includes(1)) level.closedPaint = mask;
  }
}
