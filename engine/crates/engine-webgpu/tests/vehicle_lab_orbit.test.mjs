// Exercise the real camera path with asynchronous poses from two cars at
// rest after impact. The test world exposes no way to step or reset it.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const page = readFileSync(new URL('../vehicle-lab.html', import.meta.url), 'utf8');
function section(start, end) {
  const a = page.indexOf(start), b = page.indexOf(end, a);
  assert.ok(a >= 0 && b > a, start);
  return page.slice(a, b);
}
const source = [
  section('let loosePart =', 'function updatePlayBar()'),
  section('const sub3 =', 'const FOV ='),
  section('let pose =', 'function camReadback('),
  section('const cam = { eye:', 'let drag ='),
  section('let camFree =', "// ---------------------------------------------------------------- the script's page events"),
].join('\n');

function labCamera() {
  const controls = { follow: '0', cam: 'chase' };
  const sample = (index, time = 5) => [index * 12, 1, 0, 0, 0, 0, 0, 0, 1, 0, time, 2, index];
  const lab = { vehicleCount: () => 2, time: () => 5, pose: () => sample(0), clearView: () => 100 };
  return runInNewContext(source + `
    ({
      select: window.__inspectCar,
      state: window.__inspection,
      draw(i, time) {
        W.lab.followPose = () => sample(i, time);
        readPose(); updateCamera(0, 1/60);
        return window.__inspection();
      },
    })
  `, {
    sample, window: {}, W: { lab }, RECORD: true, PLAY: false, paused: true,
    scene: () => 'flat', get: k => controls[k], put: (k, v) => { controls[k] = v; }, syncUrl() {},
  });
}

test('paused orbit waits for the selected car at this time and keeps view across a switch', () => {
  const camera = labCamera();
  camera.select(1, { yaw: 0, pitch: 0, dist: 6 });
  assert.equal(camera.state().ready, false);
  assert.equal(camera.draw(0).ready, false);
  assert.equal(camera.draw(1, 4.9).ready, false);
  const second = camera.draw(1);
  assert.ok(second.ready && second.paused);
  assert.deepEqual([...second.at], [12, 1, 0]);
  assert.deepEqual([...second.eye], [12, 1, 6]);
  camera.select(0);
  const first = camera.draw(0);
  assert.ok(first.ready && first.paused);
  assert.equal(first.t, second.t);
  assert.deepEqual([...first.at], [0, 1, 0]);
  assert.deepEqual([...first.eye], [0, 1, 6]);
});

test('invalid requests leave the active orbit intact', () => {
  const camera = labCamera();
  camera.select(1);
  const prior = camera.draw(1);
  assert.throws(() => camera.select(2), /Unknown car/);
  assert.throws(() => camera.select(0, { dist: NaN }), /Invalid orbit/);
  assert.deepEqual(camera.state(), prior);
});
