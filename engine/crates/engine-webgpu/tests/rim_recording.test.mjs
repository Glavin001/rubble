// Optional integration proof. Feed the paired diagnostic from grille_release.py
// and its exact KIT_CORNER_RIG. Test actual topology, not screen pixels.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { rimTable } from '../rim-tear.mjs';

test('paired grille witness paths cross opposite lips of the recorded failed rim',
  {skip: !process.env.KIT_RIM_WITNESS}, () => {
    const witness = JSON.parse(readFileSync(process.env.KIT_RIM_WITNESS));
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
    for (const car of witness.cars) {
      const event = car.events.find(e => e.edge.includes('bpf4l') && e.edge.includes('bpf4r'));
      assert.ok(event?.connected_peak?.span_mm > event.rest_mm);
      const paths = event.connected_peak.paths;
      assert.ok(paths.some(p => p.material === 'paint'));
      assert.ok(paths.some(p => p.material === 'chrome'));
      const edge = part.beams.slice(1).findIndex(([, , spec]) => spec.breakGroup === event.group);
      assert.ok(edge >= 0);
      for (const path of paths) {
        const mesh = doc.meshes.find(m => m.name === path.mesh);
        const prim = mesh.primitives.find(p => doc.materials[p.material].name === path.material);
        const pos = vec3(prim.attributes.POSITION), norm = vec3(prim.attributes.NORMAL);
        const input = new Uint32Array(4 + path.vertices.length*4);
        input[0] = path.vertices.length;
        path.vertices.forEach((i,j) => input[4+4*j]=i);
        const t = rimTable(input,part,{ids,links,faces},{nodeRest:rest,positions:pos,normals:norm});
        const keys = path.vertices.map((_,i) => t[t[7]+i] ? t[t[t[7]+i]] : 0);
        assert.ok(keys.some((key,i) => i && (key>>>1) === edge+1 && (key^keys[i-1]) === 1),
          'Missing local seam on ' + path.mesh + ' ' + path.material);
      }
    }
  });
