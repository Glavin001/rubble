// Optional integration proof. Feed the paired diagnostic from grille_release.py
// and its exact KIT_CORNER_RIG. Test actual topology, not screen pixels.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { rimTable } from '../rim-tear.mjs';

// A rolling pair need not tear the same rim on both cars. Keep the
// original two-car gate. Survey mode takes cover_faces.py's explicit
// edge failures and requires cuts only where the tear occurred.
const cases = [
  ['KIT_RIM_WITNESS', 'paired grille witness paths cross opposite lips of the recorded failed rim'],
  ['KIT_COVER_WITNESS', 'every recorded upper cover rim rupture has supported opposite cut keys'],
];
for (const [key, title] of cases) {
  test(title, {skip: !process.env[key]}, () => {
    const survey = key === 'KIT_COVER_WITNESS';
    const witness = JSON.parse(readFileSync(process.env[key]));
    if (survey) assert.equal(witness.rimTear, true, 'Survey must enable the rim shader');
    const read = name => readFileSync(join(process.env.KIT_CORNER_RIG, name));
    const digest = bytes => createHash('sha256').update(bytes).digest('hex');
    const entries = ['files.json', ...JSON.parse(read('files.json'))]
      .filter(name => !name.endsWith('/crash.json'))
      .sort((a,b) => a.localeCompare(b))
      .map(name => [name, digest(read(name))]);
    assert.equal(digest(JSON.stringify(entries)), witness.rigDigest);
    const name = 'kit_midsize_bumper_F';
    const part = JSON.parse(read('kit_midsize/' + name + '.jbeam'))[name];
    const nodes = part.nodes.slice(1);
    const rest = nodes.flatMap(([,x,y,z]) => [x,z,-y]);
    const ids = nodes.map((_,i) => i);
    const id = key => nodes.findIndex(row => row[0] === key);
    // The fixture uses JBeam-local IDs in place of solver IDs on both
    // sides of the comparison. sheetGraph tests cover the solver mapping.
    const links = part.beams.slice(1)
      .map(([a,b],i) => [id(a),id(b),i]).filter(([a,b]) => a >= 0 && b >= 0);
    const faces = part.triangles.slice(1).map(row => row.slice(0,3).map(id));
    const glb = read('kit_midsize/kit_midsize.glb');
    const size = glb.readUInt32LE(12);
    const doc = JSON.parse(glb.subarray(20,20+size));
    function vec3(i) {
      const a = doc.accessors[i];
      const view = doc.bufferViews[a.bufferView];
      assert.equal(a.type, 'VEC3');
      assert.equal(a.componentType, 5126);
      assert.ok(!view.byteStride && !a.sparse && view.buffer === 0);
      const offset = glb.byteOffset + size + 28 + (a.byteOffset ?? 0) + (view.byteOffset ?? 0);
      return new Float32Array(glb.buffer,offset,a.count*3);
    }
    assert.equal(witness.cars.length,2);
    let checked = 0;
    const grille = edge => edge.includes('bpf4l') && edge.includes('bpf4r');
    for (const car of witness.cars) {
      const event = car.events.find(e => grille(e.edge));
      if (survey && !event) continue;
      if (survey) {
        assert.ok(event.sameLivePatch, 'Disconnected rim requires a fragment witness, not a local cut');
        assert.ok(Number.isFinite(event.maskConfirmedMs), 'No newly retired face confirmed at this rupture');
        assert.equal(event.retired.length, 1);
      } else {
        assert.ok(event?.connected_peak?.span_mm > event.rest_mm);
      }
      const paths = survey ? event.retired[0].paths : event.connected_peak.paths;
      assert.ok(paths.some(p => p.material === 'paint'));
      assert.ok(paths.some(p => p.material === 'chrome'));
      const edge = part.beams.slice(1).findIndex(([a,b,spec]) =>
        survey ? grille([a,b]) : spec.breakGroup === event.group);
      assert.ok(edge >= 0);
      checked++;
      for (const path of paths) {
        const mesh = doc.meshes.find(m => m.name === path.mesh);
        const prim = mesh.primitives.find(p => doc.materials[p.material].name === path.material);
        const pos = vec3(prim.attributes.POSITION), norm = vec3(prim.attributes.NORMAL);
        const input = new Uint32Array(4 + path.vertices.length*4);
        input[0] = path.vertices.length;
        path.vertices.forEach((i,j) => input[4+4*j]=i);
        const t = rimTable(input,part,{ids,links,faces},{nodeRest:rest,positions:pos,normals:norm});
        const keys = path.vertices.map((_,i) => {
          const start = t[t[7]+i];
          if (!start) return 0;
          if (survey && (t[start]>>>1) === edge+1) {
            for (const id of t.slice(start+4,start+10)) {
              const [a,b] = part.beams[id+1];
              assert.ok(!car.events.some(e => e.brokenMs <= event.brokenMs &&
                  e.edge.includes(a) && e.edge.includes(b)), `Lip support ${a}–${b} already broken`);
            }
          }
          return t[start];
        });
        assert.ok(keys.some((key,i) => i && (key>>>1) === edge+1 && (key^keys[i-1]) === 1),
          'Missing local seam on ' + path.mesh + ' ' + path.material);
      }
    }
    assert.ok(checked > 0, 'Need a recorded rupture at the upper rim');
  });
}
