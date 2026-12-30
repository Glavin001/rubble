// A failed boundary edge can leave a connected route around its tip. A
// global island ID alone then keeps the grille spanning the broken edge.
// Split that one face along its median, each lip supported by the live
// triangle across the corresponding side. No distance or strain trigger.
const sub = (p, q) => [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
const dot = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
const cross = (p, q) => [p[1]*q[2] - p[2]*q[1], p[2]*q[0] - p[0]*q[2], p[0]*q[1] - p[1]*q[0]];
const unit = p => p.map(x => x / Math.hypot(...p));
const pair = (a, b) => Math.min(a,b)*32 + Math.max(a,b);
const at = (arr, i) => [arr[3*i], arr[3*i+1], arr[3*i+2]];

function basis(origin, along, out) {
  const x = unit(sub(along, origin));
  const z = unit(cross(x, sub(out, origin)));
  if (!Number.isFinite(z[0])) throw Error('Collapsed rim support at rest');
  return [x, cross(z, x), z];
}

// Use only a primary, tensile, single-face edge with *two* well-defined
// neighbours. Tips on the unsupported end of a fragment have no such frame.
export function rimEdges(part, graph, nodeRest) {
  const points = graph.ids.map(i => at(nodeRest, i));
  const groups = new Map(graph.links.map(([a,b,id]) => [pair(a,b),id]));
  const names = new Map(part.nodes.slice(1).map(([name], i) => [name,i]));
  const incident = new Map();
  for (const t of graph.faces) for (let i = 0; i < 3; i++) {
    const k = pair(t[i], t[(i+1)%3]);
    if (!incident.has(k)) incident.set(k, []);
    incident.get(k).push(t[(i+2)%3]);
  }
  function side(a,c,b) {
    const fan = incident.get(pair(a,c));
    if (fan.length !== 2) return null;
    const d = fan.find(k => k !== b);
    if (d === undefined) return null;
    const links = [pair(a,c), pair(c,d), pair(d,a)].map(k => groups.get(k));
    if (links.includes(undefined)) return null;
    return { ids: [c,a,d], links, axes: basis(points[c], points[a], points[d]) };
  }
  const edges = [];
  for (const [from,to,spec] of part.beams.slice(1)) {
    if (!spec?.rubbleBreakAtExpansion || spec.breakGroupType || !names.has(from) || !names.has(to)) continue;
    const a = names.get(from), b = names.get(to);
    const fan = incident.get(pair(a,b));
    if (fan?.length !== 1) continue;
    const c = fan[0];
    const left = side(a,c,b), right = side(b,c,a);
    if (!left || !right) continue;
    const o = points[c], u = sub(points[a], o), v = sub(points[b], o);
    const n = cross(u,v), area2 = dot(n,n);
    if (area2 < 1e-18) throw Error('Degenerate tensile rim face');
    // Dual vectors for orthogonal projection of trim and panel vertices.
    const dual = [cross(v,n), cross(n,u)].map(dir => dir.map(x => x/area2));
    const length = Math.hypot(...sub(u,v));
    const id = groups.get(pair(a,b));
    if (!Number.isInteger(id) || id < 0 || id >= 0x7fffffff) throw Error('Missing tensile rim link');
    edges.push({id, o, u, v, n: unit(n), dual, length, left, right});
  }
  return edges;
}

// Locate the closest point on a finite triangle. The free hem can run just
// past its edge. Keep that overhang as a material offset, never extrapolate
// the motion of the opposite lip. Other faces also compete for ownership.
function faceProjector(o, x, y) {
  const u = sub(x,o), v = sub(y,o);
  const n = cross(u,v), area2 = dot(n,n);
  if (area2 < 1e-18) throw Error('Degenerate hood face');
  const du = cross(v,n), dv = cross(n,u);
  const edge = sub(v,u);
  const clamp = t => Math.min(1,Math.max(0,t));
  return p => {
    const r = sub(p,o);
    const a = dot(r,du)/area2, b = dot(r,dv)/area2;
    function candidate(i,j) {
      const d = r.map((val,k) => val-i*u[k]-j*v[k]);
      return {a:i,b:j,r,d2:dot(d,d)};
    }
    if (a >= 0 && b >= 0 && a+b <= 1) return candidate(a,b);
    const t = clamp(dot(sub(r,u),edge)/dot(edge,edge));
    const left = candidate(clamp(dot(r,u)/dot(u,u)),0);
    const right = candidate(0,clamp(dot(r,v)/dot(v,v)));
    const lip = candidate(1-t,t);
    const side = left.d2 <= right.d2 ? left : right;
    return lip.d2 < side.d2 ? lip : side;
  };
}

function hoodProjector(edges, graph, nodeRest) {
  const points = graph.ids.map(i => at(nodeRest,i));
  const faces = graph.faces.map(face => {
    const e = edges.find(({left,right}) => [left.ids[0],left.ids[1],right.ids[1]].every(i => face.includes(i)));
    const ids = e ? [e.left.ids[0],e.left.ids[1],e.right.ids[1]] : face;
    return {e, project:faceProjector(...ids.map(i => points[i]))};
  });
  return p => {
    let hit;
    for (const {e,project} of faces) {
      const q = project(p);
      if (!hit || q.d2 < hit.d2) hit = {...q,e};
    }
    return hit?.e && hit.a > 0 && hit.b > 0 && hit.d2 <= hit.e.length**2 ? hit : null;
  };
}

// Table header word 7 holds a pointer only on opt-in sheets. A vertex
// belongs to at most one projected face. Offsets retain material thickness,
// and all position anchors lie on the adjacent physical edge. No widening.
export function rimTable(table, part, graph, v, hoodRim = false) {
  const edges = rimEdges(part, graph, v.nodeRest);
  if (!edges.length) throw Error('No supported tensile rim');
  const project = hoodRim ? hoodProjector(edges,graph,v.nodeRest) : null;
  const pointers = new Uint32Array(table[0]);
  const extra = [];
  const start = table.length + pointers.length;
  const f = new Float32Array(1), u = new Uint32Array(f.buffer);
  const bits = x => { f[0] = x; if (!Number.isFinite(f[0])) throw Error('Invalid rim binding'); return u[0]; };
  for (let i = 0; i < table[0]; i++) {
    const vi = table[4+4*i], p = at(v.positions, vi);
    let hit = project?.(p);
    if (!project) for (const e of edges) {
      const r = sub(p,e.o), depth = Math.abs(dot(r,e.n));
      if (depth > e.length || (hit && depth >= hit.depth)) continue;
      const a = dot(r,e.dual[0]), b = dot(r,e.dual[1]);
      if (a <= 0 || b <= 0 || a+b > 1) continue;
      hit = {e,r,a,b,depth};
    }
    if (!hit) continue;
    const {e,r,a,b} = hit;
    const right = b > a;
    const side = right ? e.right : e.left;
    const t = a+b;
    const offset = sub(r, (right ? e.v : e.u).map(x => x*t));
    const encode = vector => side.axes.map(axis => bits(dot(vector,axis)));
    // Taper the local deformation to zero at the intact edges and tip.
    // The median at the failed edge itself follows its own side fully.
    const blend = 4*a*b / t;
    pointers[i] = start + extra.length;
    extra.push((e.id+1)*2+Number(right), ...side.ids, ...e.left.links, ...e.right.links,
      bits(t), bits(blend), ...encode(offset), ...encode(at(v.normals,vi)));
  }
  const out = new Uint32Array(start + extra.length);
  out.set(table);
  out[7] = table.length;
  out.set(pointers, table.length);
  out.set(extra, start);
  return out;
}
