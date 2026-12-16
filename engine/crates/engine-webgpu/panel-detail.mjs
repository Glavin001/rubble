// Optional high-detail pass over a closed, painted sheet. Positions come from
// the actual flexbody. Its two faces share displacement, the returns stay put,
// and no output goes back to the solver. The normal-only mode changes no xyz.
export function sheetPositions(glb, name) {
  return sheetPrimitives(glb, [name])?.[0] ?? null;
}

// A cover can have multiple materials in the same flexbody. Each packed
// primitive may have its own POSITION accessor. Read them all before the
// visual goes to a worker, and avoid voting twice for shared accessors.
export function sheetPrimitives(glb, names) {
  if (!glb) return null;
  const dv = new DataView(glb.buffer, glb.byteOffset, glb.byteLength);
  const size = dv.getUint32(12, true);
  const doc = JSON.parse(new TextDecoder().decode(glb.subarray(20, 20 + size)));
  const ids = new Set();
  for (const name of names) {
    const mesh = doc.meshes.find((m) => m.name === name);
    if (!mesh) return null;
    for (const prim of mesh.primitives) ids.add(prim.attributes.POSITION);
  }
  return [...ids].map(id => positions(glb, doc, size, doc.accessors[id]));
}

function positions(glb, doc, size, a) {
  const b = doc.bufferViews[a.bufferView];
  if (a.componentType !== 5126 || a.type !== 'VEC3' || b.byteStride || a.sparse || b.buffer !== 0)
    throw Error('Panel detail requires contiguous float positions');
  const offset = 28 + size + (b.byteOffset ?? 0) + (a.byteOffset ?? 0);
  if (offset + a.count * 12 > glb.byteLength) throw Error('Panel extends past the model buffer');
  // The original GLB transfers to a worker.
  return new Float32Array(glb.buffer.slice(glb.byteOffset + offset, glb.byteOffset + offset + a.count * 12));
}

// Match the source primitive after the wasm assembly has reordered the meshes.
// Check every vertex. An offset by itself is not a durable mesh identity.
export function locateSheet(positions, sheet) {
  if (!sheet.length || sheet.length % 3) throw Error('Invalid panel position count');
  outer: for (let i = 0; i <= positions.length - sheet.length; i += 3) {
    for (let j = 0; j < sheet.length; j++) if (sheet[j] !== positions[i + j]) continue outer;
    return i / 3;
  }
  throw Error('Panel rest geometry not found in the current visual');
}

// Pair the two sides of an extruded sheet by proximity along the rest
// normal. Reject ambiguous matches and the wall strips at the returns.
function pairSides(v, base, n) {
  const p = v.positions,
    normal = v.normals;
  const cell = 0.004,
    buckets = new Map();
  const key = (x, y, z) => x + ',' + y + ',' + z;
  for (let i = 0; i < n; i++) {
    const k = 3 * (base + i);
    if (normal[k + 1] > -0.55) continue;
    const id = key(Math.floor(p[k] / cell), Math.floor(p[k + 1] / cell), Math.floor(p[k + 2] / cell));
    if (!buckets.has(id)) buckets.set(id, []);
    buckets.get(id).push(i);
  }
  const mate = new Int32Array(n).fill(-1);
  for (let i = 0; i < n; i++) {
    const k = 3 * (base + i);
    if (normal[k + 1] < 0.55) continue;
    const a = Math.floor(p[k] / cell),
      b = Math.floor(p[k + 1] / cell),
      c = Math.floor(p[k + 2] / cell);
    let count = 0,
      pick = -1;
    for (let x = a - 1; x <= a + 1; x++)
      for (let y = b - 1; y <= b + 1; y++)
        for (let z = c - 1; z <= c + 1; z++) {
          for (const j of buckets.get(key(x, y, z)) ?? []) {
            const q = 3 * (base + j);
            const dx = p[k] - p[q],
              dy = p[k + 1] - p[q + 1],
              dz = p[k + 2] - p[q + 2];
            const d = Math.hypot(dx, dy, dz);
            if (d < 0.0001 || d > cell || dx * normal[k] + dy * normal[k + 1] + dz * normal[k + 2] < 0.99 * d) continue;
            if (normal[k] * normal[q] + normal[k + 1] * normal[q + 1] + normal[k + 2] * normal[q + 2] > -0.99) continue;
            pick = j;
            count++;
          }
        }
    if (count !== 1) continue;
    if (mate[pick] !== -1) {
      if (mate[pick] >= 0) mate[mate[pick]] = -1;
      mate[pick] = -2;
      continue;
    }
    mate[i] = pick;
    mate[pick] = i;
  }
  return mate;
}

export function sheetTable(v, ordered, sheet, wrinkles) {
  const base = locateSheet(v.positions, sheet),
    n = sheet.length / 3;
  const fans = Array.from({ length: n }, () => []);
  for (let i = 0; i < ordered.length; i += 3) {
    const t = [ordered[i] - base, ordered[i + 1] - base, ordered[i + 2] - base];
    if (t.every((x) => x < 0 || x >= n)) continue;
    if (!t.every((x) => x >= 0 && x < n)) throw Error('Panel shares triangles outside its primitive');
    for (let j = 0; j < 3; j++) fans[t[j]].push([t[(j + 1) % 3], t[(j + 2) % 3], i]);
  }
  // The number of faces is bounded by the actual fan, including on seam
  // vertices. Smooth the displacement to zero in three rings at open edges.
  const limit = fans.reduce((m, a) => Math.max(m, a.length), 0);
  if (!limit || limit > 128) throw Error('Panel incident face count outside 1..128');
  const mate = wrinkles ? pairSides(v, base, n) : new Int32Array(n).fill(-1);
  const rings = fans.map((f, i) => {
    const starts = new Set(f.map((t) => t[0]));
    return mate[i] >= 0 && f.length && f.every((t) => starts.has(t[1])) ? 3 : 0;
  });
  for (let pass = 0; pass < 3; pass++) {
    const before = rings.slice();
    for (let i = 0; i < n; i++)
      if (mate[i] >= 0) {
        rings[i] = Math.min(before[i], before[mate[i]], ...fans[i].map((t) => 1 + before[t[0]]));
      }
  }
  const words = new Uint32Array(4 + n * 8 + 3 * fans.reduce((s, f) => s + f.length, 0));
  const float = new Float32Array(words.buffer);
  words.set([base, n, limit, 0]);
  let at = 4 + 8 * n;
  for (let i = 0; i < n; i++) {
    const o = 4 + 8 * i;
    const upper = mate[i] >= 0 && v.normals[3 * (base + i) + 1] < 0 ? mate[i] : i;
    words.set([at, fans[i].length, upper], o);
    float[o + 3] = Math.min(rings[i], rings[mate[i]] ?? 0) / 3;
    float.set(sheet.subarray(i * 3, i * 3 + 3), o + 4);
    for (const t of fans[i]) {
      words.set(t, at);
      at += 3;
    }
  }
  return words;
}

// Two dispatches. First snapshot positions and optional paired displacements.
// Only the second dispatch writes the live vertex buffer. No neighbour reads
// from that buffer while it is being changed.
export const PANEL_WGSL = /* wgsl */ `
struct Vertex { pos:vec3f, tear:u32, normal:vec3f, wear:u32 }
@group(0) @binding(0) var<storage, read> table:array<u32>;
@group(0) @binding(1) var<storage, read> faces:array<u32>;
@group(0) @binding(2) var<storage, read_write> live:array<Vertex>;
@group(0) @binding(3) var<storage, read_write> snapshot:array<vec4f>;
fn row(i:u32)->u32 { return 4u+i*8u; }
fn rest(i:u32)->vec3f {
  let j=row(i)+4u;
  return bitcast<vec3f>(vec3u(table[j],table[j+1u],table[j+2u]));
}
fn cut(face:u32)->bool { return faces[face]==faces[face+1u]; }
fn safeNormal(v:vec3f)->vec3f { return v*inverseSqrt(max(dot(v,v),1e-26)); }

// Engineering shortening of a rest tangent in each deformed triangle.
// The inverse of the rest triangle maps that tangent into edge coordinates.
fn shortening(t:vec3f,n:vec3f,u:vec3f,v:vec3f,a:vec3f,b:vec3f)->f32 {
  let axis=safeNormal(t-dot(t,n)*n);
  let d=max(dot(cross(u,v),n),1e-16);
  let q=(dot(cross(axis,v),n)*a + dot(cross(u,axis),n)*b)/d;
  return clamp(1.0-length(q),0.0,1.0);
}
fn relief(i:u32)->vec3f {
  let o=row(i);
  let taper=bitcast<f32>(table[o+3u]);
  if(taper==0.0){return vec3f(0);}
  let a=live[table[0]+i];
  let plastic=unpack2x16float(a.wear).x;
  if(plastic<=0.0){return vec3f(0);}
  let p=rest(i);
  var sum=vec3f(0);
  var area0=vec3f(0);var area1=vec3f(0);
  var lap0=vec3f(0);var lap1=vec3f(0);var span=0.0;
  for(var k=0u;k<128u;k++){
    if(k>=table[o+1u]){break;}
    let at=table[o]+3u*k;
    if(cut(table[at+2u])){return vec3f(0);}
    let j=table[at]; let h=table[at+1u];
    let u=rest(j)-p; let v=rest(h)-p;
    let du=live[table[0]+j].pos-a.pos;
    let dv=live[table[0]+h].pos-a.pos;
    let area=cross(u,v); let n=safeNormal(area);
    let sx=shortening(vec3f(1,0,0),n,u,v,du,dv);
    let sz=shortening(vec3f(0,0,1),n,u,v,du,dv);
    sum+=length(area)*vec3f(sx,sz,1);
    // A signed bend indicator from the rest-metric cotangent Laplacian.
    // Project onto each pose's geometric normal, so rigid motion and
    // pre-existing styling lines do not create a wrinkle by themselves.
    let inv=1.0/max(length(area),1e-15);
    let cu=dot(v,v-u)*inv;let cv=dot(u,u-v)*inv;
    area0+=area;area1+=cross(du,dv);
    lap0+=cu*u+cv*v;lap1+=cu*du+cv*dv;
    span+=abs(cu)*length(u)+abs(cv)*length(v);
  }
  // Sharpen a local fold only where shortening coincides with plastic
  // strain. The signed displacement follows the existing crease. The
  // arc-length estimate bounds it by the available compressive slack.
  let n=safeNormal(area1);
  let bend=(dot(lap0,safeNormal(area0))-dot(lap1,n))/max(span,1e-8);
  let e=sum.xy/max(sum.z,1e-15);
  let slack=min(max(e.x,e.y),plastic);
  let amplitude=min(0.005,0.14*sqrt(slack)/3.14159265)*smoothstep(0.02,0.16,slack);
  return n*(amplitude*tanh(14.0*bend)*taper);
}
@compute @workgroup_size(64)
fn prepare(@builtin(global_invocation_id) id:vec3u) {
  let i=id.x;
  if(i>=table[1]){return;}
  let p=live[table[0]+i].pos;
  let delta=relief(table[row(i)+2u]);
  snapshot[i]=vec4f(p+delta,length(delta));
}
@compute @workgroup_size(64)
fn finish(@builtin(global_invocation_id) id:vec3u) {
  let i=id.x;
  if(i>=table[1]){return;}
  let o=row(i);let pos=snapshot[i].xyz;let idx=table[0]+i;
  var area=vec3f(0);var strain=0.0;
  for(var k=0u;k<128u;k++){
    if(k>=table[o+1u]){break;}
    let at=table[o]+3u*k;
    if(cut(table[at+2u])){continue;}
    let j=table[at];let h=table[at+1u];
    let u=snapshot[j].xyz-pos;
    let v=snapshot[h].xyz-pos;
    area+=cross(u,v);
    strain=max(strain,abs(length(u)/max(distance(rest(i),rest(j)),1e-7)-1.0));
  }
  // Preserve authored normals at rest, including on hard-edged returns.
  let weight=smoothstep(0.001,0.025,strain);
  if(dot(area,area)>1e-22 && weight>0.0){
    let candidate=mix(live[idx].normal,safeNormal(area),weight);
    if(dot(candidate,candidate)>1e-10){live[idx].normal=safeNormal(candidate);}
  }
  if(snapshot[i].w>0.0){live[idx].pos=pos;}
}
`;

export function panelPass(device, upload, rng) {
  const module = device.createShaderModule({ label: 'panel-detail', code: PANEL_WGSL });
  const pipeline = (entryPoint) =>
    device.createComputePipeline({
      label: 'panel-' + entryPoint,
      layout: 'auto',
      compute: { module, entryPoint },
    });
  const prepare = pipeline('prepare'),
    finish = pipeline('finish');
  return (words, index) => {
    const table = upload('panel-topology', words, GPUBufferUsage.STORAGE);
    const temp = device.createBuffer({ label: 'panel-positions', size: 16 * words[1], usage: GPUBufferUsage.STORAGE });
    const blocks = Math.ceil(words[1] / 64);
    let last, groups;
    return {
      encode(pass, out) {
        const range = rng(out);
        if (last !== out) {
          const entries = [{ buffer: table }, { buffer: index }, range, { buffer: temp }].map((resource, binding) => ({
            resource,
            binding,
          }));
          groups = [prepare, finish].map((pipe) => [
            pipe,
            device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries }),
          ]);
          last = out;
        }
        for (const [pipe, group] of groups) {
          pass.setPipeline(pipe);
          pass.setBindGroup(0, group);
          pass.dispatchWorkgroups(blocks);
        }
      },
      dispose() {
        table.destroy();
        temp.destroy();
      },
    };
  };
}
