// Optional CPU-only recording check. No browser or graphics driver is required.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const model = require('./model.js');

function verify(directory) {
  const read = name => fs.readFileSync(path.join(directory,name));
  const binary = name => {
    const raw = read(name);
    return raw.buffer.slice(raw.byteOffset,raw.byteOffset + raw.byteLength);
  };
  const scene = JSON.parse(read('scene.json'));
  const m = model.topology(scene,binary('mesh.bin'));
  const wheels = model.wheels(m,scene.wheel_axles?.length && scene.wheel_spin_rad_s?.[0]?.length ?
    binary('nodes.bin') : null);
  const normal = new Float32Array(3*m.vertices);
  let maxError = 0;
  for (const [k,t] of m.times.entries()) {
    const frame = new Float32Array(binary('frame_'+String(k).padStart(4,'0')+'.bin'));
    assert.equal(frame.length,normal.length);
    for (const w of wheels) {
      const c = w.transforms[k].mid;
      const distance = i => Math.hypot(frame[i]-c[0],frame[i+1]-c[1],frame[i+2]-c[2]);
      for (const piece of w.meshes) piece.radius = distance(piece.start*3);
      model.roll(frame,w,k);
      for (const piece of w.meshes) maxError = Math.max(maxError, Math.abs(distance(piece.start*3)-piece.radius));
    }
    model.normals(normal,frame,m.indices);
    const visible = m.parts.filter(p => t < p.removed);
    const {extent} = model.bounds(visible,frame);
    assert.ok(extent.every(x => x>0));
    for (let i=0; i<normal.length; ++i) {
      if (!Number.isFinite(normal[i]) || !Number.isFinite(frame[i])) assert.fail('Bad vector in frame ' + k);
    }
  }
  assert.ok(maxError < 1e-5,'Rolling a wheel changed its radius');
  console.log(scene.scenario,m.times.length+' poses,',m.parts.length+' meshes,',m.triangles+' triangles,',
              'max sampled wheel-radius change', maxError.toExponential(2),'m');
}
assert.ok(process.argv.length > 2,'Supply one or more film folders');
process.argv.slice(2).forEach(verify);
