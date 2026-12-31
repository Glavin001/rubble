// Pure CPU decoder for the full-resolution geometry written by fe_bind_check.
// Plain scripts keep the folder picker usable over file:// without a bundler.
const OrbitModel = (() => {
  function check(condition, message) {
    if (!condition) throw new Error(message);
  }

  // Follow render.py's classification, including names added by KIT_DRAW_DETAIL.
  function finish(name) {
    if (name.startsWith('glass_')) return 'Glass';
    if (name.includes('grille')) return name.includes('louvre') ? 'Vent' : 'Black';
    if (name.includes('projector')) return 'Projector';
    if (/^(handle|rim|hub)/.test(name) || name.includes('bezel')) return 'Alloy';
    if (name.startsWith('headlamp')) return 'Lamp';
    if (name.startsWith('tail_lamp')) return 'Rear';
    if (name.startsWith('wheel_')) return 'Tyre';
    if (/^(mirror|steering_wheel|dashboard|door_trim|console|carpet|window_seal|wheel_well)/.test(name)) return 'Black';
    if (name === 'instrument_panel') return 'Vent';
    if (name.startsWith('seat')) return 'Leather';
    if (name.includes('_outer') || /^(fender|fuel_flap|roof_panel|bumper_cover)/.test(name)) return 'Paint';
    return 'Steel';
  }

  function topology(scene, bytes) {
    check(bytes.byteLength >= 8, 'Truncated mesh header');
    const [vertices, triangles] = new Uint32Array(bytes, 0, 2);
    check(vertices && triangles && bytes.byteLength === 8 + (vertices + triangles) * 12, 'Incorrect mesh length');
    const indices = new Uint32Array(bytes, 8 + 12 * vertices, triangles * 3);
    const times = scene.times_ms;
    check(times?.length === scene.frames && times.length > 1 &&
      times.every((t, i) => Number.isFinite(t) && (!i || t > times[i - 1])),
      'Choose a dense film recorded with --every-ms and ascending timestamps.');
    check(Array.isArray(scene.pieces), 'No flexbody list in scene.json');
    const units = new Map((scene.units || []).map(u => [u.name, u]));
    // The exporter writes consecutive, per-part runs of vertices and triangle indices.
    let first = 0, next = 0;
    const parts = scene.pieces.map(([label, start, count], id) => {
      const name = label.split(':').pop();
      const host = label.split(':')[0].replace(scene.design + '_', '');
      check(start === next && Number.isInteger(count) && count > 0 && start + count <= vertices,
            'Invalid vertex range for ' + label);
      next += count;
      const offset = first;
      while (first < indices.length && indices[first] < next) {
        for (let j = 0; j < 3; ++j) {
          const idx = indices[first++];
          check(idx >= start && idx < next, 'Triangle outside ' + label);
        }
      }
      const mat = finish(name);
      const spans = scene.finishes?.[name];
      if (spans) {
        let size = 0;
        for (const span of spans) {
          check(span.length === 9 && span.every(Number.isFinite) && span[0] > 0 &&
            span[0] % 3 === 0, 'Invalid finish on ' + name);
          size += span[0];
        }
        check(size === first-offset, 'Mismatched material range on ' + name);
      }
      // A lamp's housing, emitter and lens share one trigger. Chrome and
      // bezel details survive it. Never infer a failure from the host alone.
      const group = units.get(name.replace(/_(lens|projector)$/, ''));
      const lamp = group?.kind === 'lamp';
      const unit = lamp ? group : units.get(name);
      const damaged = unit?.broken_ms ?? Infinity;
      const shatters = unit?.kind === 'tempered' || (lamp && name.endsWith('_lens'));
      return {id, label, name, host, mat, spans, start, count, offset, length: first - offset,
              removed: shatters ? damaged : Infinity, damaged, lamp};
    });
    check(first === indices.length && next === vertices, 'Mesh data and piece list disagree');
    const boxes = (scene.obstacles || []).map(o => {
      const b = o.box;
      check(b && b.centre?.length === 3 && b.half?.length === 3 && b.centre.every(Number.isFinite)
        && b.half.every(h => Number.isFinite(h) && h > 0), 'Expected a box obstacle');
      const yaw = b.yaw_rad ?? o.yaw_rad ?? 0;
      check(Number.isFinite(yaw), 'Invalid barrier orientation');
      return {...b, yaw};
    });
    return {scene, times, vertices, triangles, indices, parts, boxes};
  }

  // The exporter includes suspension pose but leaves spin for the renderer. Trapezoidal
  // integration of recorded angular rates follows the Blender camera, in native Y-up axes.
  function wheels(model, bytes) {
    const {scene, times, parts} = model;
    const rates = scene.wheel_spin_rad_s;
    if (!bytes || !rates || !scene.wheel_axles?.length) return [];
    const hubs = new Float32Array(bytes);
    const stride = 3 * scene.node_count;
    check(hubs.length === stride * times.length && rates.length === times.length, 'Incomplete axle samples');
    return scene.wheel_axles.map(([a, b], k) => {
      const label = ['FL', 'FR', 'RL', 'RR'][k];
      check(label && [a,b].every(i => Number.isInteger(i) && i >= 0 && i < scene.node_count),
            'Invalid wheel attachment');
      const meshes = parts.filter(p => ['wheel_', 'rim_', 'hub_'].some(prefix => p.name === prefix + label));
      let angle = 0;
      const transforms = times.map((t, i) => {
        if (i) angle += (rates[i-1][k] + rates[i][k]) * (t - times[i-1]) / 2000;
        const left = stride * i + a * 3, right = stride * i + b * 3;
        const mid = [0,1,2].map(j => 0.5 * (hubs[left+j] + hubs[right+j]));
        const axis = [0,1,2].map(j => hubs[right+j] - hubs[left+j]);
        const norm = Math.hypot(...axis) * (label.endsWith('L') ? 1 : -1);
        check(Number.isFinite(angle) && Number.isFinite(norm) && Math.abs(norm) > 1e-8,
              'Invalid axle or spin data');
        return {mid, axis: axis.map(x => x / norm), c: Math.cos(angle), s: Math.sin(angle)};
      });
      return {meshes, transforms};
    });
  }

  function roll(pos, wheel, k) {
    const {mid:[x,y,z], axis:[i,j,l], c, s} = wheel.transforms[k];
    for (const m of wheel.meshes) {
      const end = 3 * (m.start + m.count);
      for (let n = 3 * m.start; n < end; n += 3) {
        const a = pos[n]-x, b = pos[n+1]-y, d = pos[n+2]-z;
        const e = (1-c) * (i*a + j*b + l*d);
        pos[n] = x + c*a + s*(j*d-l*b) + e*i;
        pos[n+1] = y + c*b + s*(l*a-i*d) + e*j;
        pos[n+2] = z + c*d + s*(i*b-j*a) + e*l;
      }
    }
  }

  // Area-weighted vertex normals respect the generator's existing split edges.
  function normals(out, positions, index) {
    out.fill(0);
    for (let k = 0; k < index.length; k += 3) {
      const a = 3*index[k], b = 3*index[k+1], c = 3*index[k+2];
      const u = positions[b] - positions[a], v = positions[b+1] - positions[a+1], w = positions[b+2] - positions[a+2];
      const i = positions[c] - positions[a], j = positions[c+1] - positions[a+1], l = positions[c+2] - positions[a+2];
      const x = v*l - w*j, y = w*i - u*l, z = u*j - v*i;
      out[a] += x; out[a+1] += y; out[a+2] += z;
      out[b] += x; out[b+1] += y; out[b+2] += z;
      out[c] += x; out[c+1] += y; out[c+2] += z;
    }
    for (let i = 0; i < out.length; i += 3) {
      const x = out[i], y = out[i+1], z = out[i+2];
      const scale = 1 / (Math.sqrt(x*x+y*y+z*z) || 1);
      out[i] *= scale; out[i+1] *= scale; out[i+2] *= scale;
    }
  }

  function bounds(parts, pos) {
    let x = Infinity, y = Infinity, z = Infinity, X = -Infinity, Y = -Infinity, Z = -Infinity;
    for (const p of parts) {
      const end = 3*(p.start+p.count);
      for (let i = 3*p.start; i < end; i += 3) {
        x = Math.min(x,pos[i]); y = Math.min(y,pos[i+1]); z = Math.min(z,pos[i+2]);
        X = Math.max(X,pos[i]); Y = Math.max(Y,pos[i+1]); Z = Math.max(Z,pos[i+2]);
      }
    }
    check(Number.isFinite(x+y+z+X+Y+Z), 'Non-finite or missing flexbody positions');
    return {center:[(x+X)/2,(y+Y)/2,(z+Z)/2], extent:[X-x,Y-y,Z-z]};
  }
  return {topology, wheels, roll, normals, bounds};
})();

if (typeof module !== 'undefined') module.exports = OrbitModel;
