import test from 'node:test';
import assert from 'node:assert/strict';
import { pairStart, offsetPosition, pairDrive, PAIR_END, pairSample, poseWithdrawal } from '../vehicle-lab-pair.mjs';

test('head speed is per vehicle, the other targets start stationary', () => {
  const { first, second } = pairStart('head', 25);
  assert.equal(second.angle, 180);
  assert.equal(first.kmh + second.kmh, 50);
  assert.equal(first.z, -second.z);
  for (const [kind, angle] of [['side', 90], ['oblique', 63], ['offset', 165]]) {
    const { first, second } = pairStart(kind, 50);
    assert.ok(first.z < 0);
    assert.equal(second.kmh, 0);
    assert.equal(second.angle, angle);
  }
  assert.throws(() => pairStart('wall', 50));
  assert.throws(() => pairStart('head', 0));
});

test('both drivers brake first and withdraw using throttle in their own frame', () => {
  for (const kind of ['side', 'oblique', 'offset', 'head']) {
    assert.equal(pairDrive(kind, .54).phase, 'approach');
    for (const t of [.55, 2.19, 4.1, PAIR_END]) {
      assert.ok(pairDrive(kind, t).cars.every(x => x.forward === 0 && x.brake === 1));
    }
    assert.deepEqual(pairDrive(kind, 2.2).cars, [
      { forward: -1, brake: 0 },
      { forward: ['side', 'oblique'].includes(kind) ? 1 : -1, brake: 0 },
    ]);
  }
});

test('car two gets its own origin and span beyond both beam monitors', () => {
  const plan = { nSize: 144, oSize: 32, cSize: 16, bSize: 32, fSize: 144 };
  const data = Float32Array.from({ length: 92 }, (_, i) => i);
  const first = { t: 2.3, n: [], collisionFaces: [0, 1, 2] };
  const second = { retention: {}, collisionFaces: [2, 0, 1] };
  const sample = () => pairSample(data.buffer, plan, first, {}, second, pairDrive('side', first.t));
  const { cars } = sample();
  assert.deepEqual(cars[1].n, [...data.slice(56), 40, 41, 42, 43]);
  assert.deepEqual(cars[1].collisionFaces, [2, 0, 1]);
  plan.fSize = 0;
  assert.throws(sample, /Missing paired/);
});

function posePair(compact=false, duplicate=false) {
  const points = compact
    ? [[.4326,1.4063,1.0844], [.5034,1.4264,1.4406], [.4979,1.4262,1.9494], [.3761,1.4296,2.0691]]
    : [[.6148,1.3549,1.2174], [.5242,1.3925,1.3051], [.5300,1.4262,1.9672], [.4836,1.4112,2.2376]];
  const rows = points.flatMap(([x,h,y],j)=>[['b'+j+'l',x,y,h], ['b'+j+'r',-x,y,h]]);
  if (duplicate) rows.push(['bs10l', ...rows[0].slice(1)]);
  const files = [['kit.jbeam', JSON.stringify({
    kit_midsize: { slots: [[], ['body', 'body']] }, body: { nodes: [[], ...rows] },
  })]];
  const pose = (z, speed, heading = 1) => ({
    n: [...rows.flatMap(([, x, y]) => [x*heading, 1, -y*heading, 1, 0, 0, speed, 0, 0, 0, 0, 0]), 0, 0, z, 0],
  });
  const driver = poseWithdrawal(files);
  return (f, speed = 0, heading = 1) => driver(f/60, { t: f/60, cars: [pose(-4, 0), pose(4, speed, heading)] });
}

test('pose withdrawal waits out residual velocity and gives parallel cars opposite throttle', () => {
  const step = posePair();
  assert.equal(step(32).phase, 'approach');
  for (let f = 33; f <= 138; f++) {
    const input = step(f, f === 132 ? .51 : 0);
    assert.equal(input.phase, 'brake');
    assert.ok(input.cars.every(c => c.brake && !c.forward));
  }
  for (let f = 139; f < 139+114; f++) {
    // A subsequent turn must not switch direction while driving under power.
    assert.deepEqual(step(f, 0, f > 139 ? -1 : 1).cars.map(x => x.forward), [-1, 1]);
  }
  assert.equal(step(139+114).phase, 'stop');
});

test('pose withdrawal reverses opposing cars and refuses to drive rolling cars', () => {
  const settled = posePair(), rolling = posePair();
  for (let f = 33; f < 132; f++) settled(f);
  assert.deepEqual(settled(132, 0, -1).cars.map(c => c.forward), [-1, -1]);
  for (let f = 33; f <= 204; f++) assert.equal(rolling(f, 2).phase, 'brake');
  assert.equal(rolling(205).phase, 'stop');
  assert.equal(rolling(329).phase, 'stop');
});

test('offset sensitivity varies only the lateral position, preserving the recorded control', () => {
  const position = text => offsetPosition(new URLSearchParams(text));
  const control = pairStart('offset', 115);
  assert.equal(position(''), .32);
  assert.equal(control.second.x, .32);
  for (const x of [0, .16, .38, -.24]) {
    const moved = pairStart('offset', 115, position('pairX='+x));
    assert.deepEqual(moved, {first:control.first, second:{...control.second,x}});
    assert.deepEqual(pairStart('side', 50, x), pairStart('side', 50));
  }
  for (const input of ['',' ','NaN','1m','Infinity','.2&pairX=.2']) {
    assert.throws(() => position('pairX='+input), /target position/);
  }
});

test('pose withdrawal follows the fitted cabin and rejects coincident samples', () => {
  const driver = posePair(true);
  for (let f=33; f<132; f++) driver(f);
  assert.deepEqual(driver(132,0,-1).cars.map(c=>c.forward),[-1,-1]);
  assert.throws(()=>posePair(true,true),/ambiguous paired cabin/);
  assert.throws(()=>posePair(false,true),/ambiguous paired cabin/);
});
