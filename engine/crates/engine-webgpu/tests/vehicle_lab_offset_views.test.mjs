import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import { cameras, poseHash } from '../vehicle-lab-offset-views.mjs';

test('rendering warnings follow only the selected base and trial', () => {
  const page = readFileSync(new URL('../../../tools/vehicle-kit/impact/detail/offset_trials.html', import.meta.url), 'utf8');
  // Exercise the actual status update on successive selections. Stop before
  // the unrelated mechanical panels need fixture data or a browser.
  const source = page.match(/function renderStatus\([\s\S]*?function draw\(\)\{[\s\S]*?\n\}/)[0];
  const on = {sheetFracture:true, rimTear:true, hoodRim:false};
  const runs = [undefined,on,{...on,legacy:true},{...on,rimTear:false},
    {sheetFracture:false,rimTear:false,hoodRim:false},{sheetFracture:true,rimTear:null,hoodRim:false},
    {...on,hoodRim:true}]
    .map(render=>({render,stats:[]}));
  const ui = {base:{},trial:{},renderControls:{style:{}}};
  const data = {runs,times:[0],renderMismatch:true};
  const done = new Error('status updated');
  const draw = runInNewContext(source+'\ndraw', {data,i:0,$:id=>ui[id],fixtures(){throw done;}});
  function select(base,trial){
    ui.base.value=base;
    ui.trial.value=trial;
    assert.throws(draw,e=>e===done);
    return ui.renderControls.textContent;
  }
  assert.match(select(1,2),/^Drawing settings match.*Legacy recording/);
  assert.match(select(1,3),/Diagnostic only.*Rim tear · base on → trial off/);
  assert.match(select(1,6),/Diagnostic only.*Hood tear · base off → trial on/);
  assert.match(select(4,1),/Sheet fracture · base off → trial on.*Rim tear · base off → trial on/);
  assert.match(select(2,1),/^Drawing settings match/);
  data.renderMismatch=false;
  assert.match(select(0,5),/unverified.*Sheet fracture · base unknown → trial on.*Rim tear · base unknown → trial unknown/);
  assert.match(select(5,3),/unverified.*Rim tear · base unknown → trial off/);
  assert.match(select(4,5),/differ.*Sheet fracture · base off → trial on.*Rim tear · base off → trial unknown/);
});

test('the fixed overhead cameras look down with travel to the right, side sees travel to the left', () => {
  const page = readFileSync(new URL('../vehicle-lab.html', import.meta.url), 'utf8');
  const math = page.match(/const sub3 = [\s\S]*?function invert\(a\) [\s\S]*?\n    }/)[0];
  const project = runInNewContext(math + '\nviewProj');
  const matrices = {};
  for (const set of [cameras, filmCameras]) for (const [id, { eye, at, up, fov }] of Object.entries(set)) {
    const vp = project(eye, at, 1.5, .1, 2500, up, fov);
    assert.ok(vp.every(Number.isFinite));
    assert.equal(Math.sign(vp[8]), id === '004' ? -1 : 1);
    assert.ok(vp[id === '004' ? 5 : 1] > 0);
    matrices[id] = vp;
  }
  assert.ok(matrices['010'][8] > matrices['009'][8]);
});

test('either car moving or losing a face invalidates a camera replay', () => {
  const sample = { t: .5, cars: [0, 1].map(i => ({ n: [i, 1, 2], collisionFaces: [3] })) };
  const saved = poseHash(sample);
  for (const i of [0, 1]) for (const field of ['n', 'collisionFaces']) {
    const changed = structuredClone(sample);
    changed.cars[i][field][0]++;
    assert.notEqual(poseHash(changed), saved);
  }
  assert.throws(() => poseHash({ t: .5, cars: [sample.cars[0]] }));
});

import { filmNodes } from '../vehicle-lab-film.mjs';
import { filmCameras } from '../vehicle-lab-offset-views.mjs';

test('film samples both origins into render-only nodes with masses and velocities intact', () => {
  const sample = { cars: [5, -12].map(x => ({ n: [1,2,3,4,5,6,7,8,9,10,11,12,x,3,1,0] })) };
  const original = structuredClone(sample);
  const step = { cars: [2,3].map(x => ({ after: [x,4,6] })) };
  const draw = filmNodes(sample, step);
  assert.deepEqual([...draw[0]], [-3,1,5,4,5,6,7,8,9,10,11,12]);
  assert.deepEqual([...draw[1]], [15,1,5,4,5,6,7,8,9,10,11,12]);
  assert.deepEqual(sample, original);
  step.cars[1].after[0] = NaN;
  assert.throws(() => filmNodes(sample, step));
  step.cars[1].after.pop();
  assert.throws(() => filmNodes(sample, step));
});

import { envelope, projection } from '../vehicle-lab-hood.mjs';

test('tracked projections divide by w, flip y and apply the C010 centre crop only to x', () => {
  const vp = [1,0,0,0, 0,1,0,0, 0,0,1,1, 0,0,0,0];
  assert.deepEqual(projection(vp, false)(1,1,2), [.75,.25]);
  assert.deepEqual(projection(vp, true)(1,1,2), [.875,.25]);
  assert.deepEqual(projection(vp, true)(-1,0,1), [-.25,.5]);
  assert.throws(() => projection(vp, false)(1,1,-1));
});

test('projected envelope preserves a folded edge and skips empty strips', () => {
  const points = [[0,0],[1,0],[.4,.5],[.6,.5],[0,1],[1,1]];
  assert.deepEqual(envelope(points, true), [[points[0],points[2],points[4]],[points[5],points[3],points[1]]]);
  assert.deepEqual(envelope(points, false)[0][0], points[0]);
  assert.throws(() => envelope([[1,2],[1,3]], false));
});

import { lateralLaunch, pairedKick, trialQuery, trialSettings, rimOverride, times } from '../vehicle-lab-offset-trial.mjs';

test('trial inherits a verified fracture drawing control without contaminating the paired physics hash', () => {
  const launch = 'pairTest=offset&mode=drive&car=kit_midsize&cars=2&surface=1&review=1&ccTrace=1&continuous=1&nodeTrace=1&sheetFracture=1';
  const raw = query => Buffer.from(JSON.stringify({query}));
  const nodesHash = createHash('sha256').update(raw(launch)).digest('hex');
  const query = trialQuery(launch);
  assert.equal(rimOverride([]),undefined);
  for (const flags of [['--noRimTear','--rimTear'],['--rimTear=0'],['--rimTear','--rimTear']])
    assert.throws(()=>rimOverride(flags));
  for (const rimTear of [true,false]) {
    const settings = {launch, query, rimTear, renderQuery:query+'&rimTear='+Number(rimTear)};
    const base = {nodesHash, query, rimTear};
    const override = rimOverride([rimTear?'--rimTear':'--noRimTear']);
    assert.deepEqual(trialSettings(raw(launch),base),settings);
    assert.deepEqual(trialSettings(raw(launch),{...base, renderQuery:settings.renderQuery}),settings);
    assert.deepEqual(trialSettings(raw(launch+'&rimTear='+Number(rimTear))),settings);
    assert.deepEqual(trialSettings(raw(launch),undefined,{rimTear:override}),settings);
    assert.deepEqual(trialSettings(raw(launch),{...base,rimTear:!rimTear},{rimTear:override}),settings);
    assert.throws(()=>trialSettings(raw(launch),{...base,renderQuery:query}));
    assert.throws(()=>trialSettings(raw(launch),{...base,nodesHash:'stale'}));
    assert.throws(()=>trialSettings(raw(launch),{...base,query:'stale'}));
  }
  assert.throws(()=>trialSettings(raw(launch)),/no recorded/);
  assert.throws(()=>trialSettings(raw(launch),{nodesHash,query}),/no recorded/);
  assert.throws(()=>trialSettings(raw(launch),{nodesHash,query,rimTear:'0'}));
  for (const suffix of ['&rimTear=1&rimTear=0','&rimTear=', '&sheetFracture=0&rimTear=1'])
    assert.throws(()=>trialSettings(raw(launch+suffix)));
  assert.throws(()=>trialSettings(raw(launch),undefined,{rimTear:true,intact:true}));
  assert.equal(trialSettings(raw(launch+'&rimTear=1'),undefined,{intact:true}).rimTear,false);
});

test('optional hood crack lips have independent provenance and identical physical launch', () => {
  const launch = 'pairTest=offset&mode=drive&car=kit_midsize&cars=2&surface=1&review=1&ccTrace=1&continuous=1&nodeTrace=1&sheetFracture=1';
  const bytes = Buffer.from(JSON.stringify({query:launch}));
  const nodesHash = createHash('sha256').update(bytes).digest('hex');
  const query = trialQuery(launch);
  const flags = a => rimOverride(a,'hoodRim');
  assert.equal(flags(['--noRimTear','--hoodRim']),true);
  assert.equal(flags(['--noHoodRim','--rimTear']),false);
  assert.throws(()=>flags(['--noHoodRim','--hoodRim']));
  assert.throws(()=>flags(['--hoodRim=0']));
  for (const hoodRim of [false,true]) {
    const settings = {launch,query,rimTear:false,hoodRim,renderQuery:query+'&rimTear=0&hoodRim='+Number(hoodRim)};
    const base = {...settings,nodesHash};
    assert.deepEqual(trialSettings(bytes,undefined,{rimTear:false,hoodRim}),settings);
    assert.deepEqual(trialSettings(bytes,base),settings);
    assert.equal(trialSettings(bytes,base,{hoodRim:!hoodRim}).hoodRim,!hoodRim);
    assert.throws(()=>trialSettings(bytes,{...base,hoodRim:!hoodRim}));
    assert.throws(()=>trialSettings(bytes,{...base,hoodRim:1}));
    assert.throws(()=>trialSettings(bytes,{query,nodesHash,rimTear:false,hoodRim}));
  }
  assert.throws(()=>trialSettings(bytes,undefined,{rimTear:false,hoodRim:true,intact:true}));
});

test('sparse trials require both cars, retain launch settings and cover both review instants', () => {
  const launch = 'pairTest=offset&mode=drive&car=kit_midsize&cars=2&surface=1&review=1&ccTrace=1&continuous=1&nodeTrace=1&startKmh=115';
  assert.equal(lateralLaunch(launch, null), launch);
  assert.equal(lateralLaunch(launch, null, true), launch+'&rideHeight=tyres');
  assert.equal(lateralLaunch(launch, '.16', true), launch+'&rideHeight=tyres&pairX=0.16');
  assert.throws(() => lateralLaunch(launch+'&rideHeight=nodes', null, true));
  assert.equal(lateralLaunch(launch, '.16'), launch+'&pairX=0.16');
  assert.throws(() => lateralLaunch(launch+'&pairX=0', '.16'));
  assert.throws(() => lateralLaunch(launch, '.16&cars=1'));
  assert.equal(trialQuery(launch), launch + '&record=1&clean=1&survey=1');
  for (const bad of ['cars=1', 'ccTrace=0', 'continuous=0', 'surface=0', 'survey=0'])
    assert.throws(() => trialQuery(launch + '&' + bad));
  assert.throws(() => trialQuery(launch.replace('offset', 'head')));
  for (const ms of [0, 42, 94, 134, 145, 300]) assert.ok(times.includes(ms));
});

test('align trial cameras on the first opposed impulse, even before continuous response', () => {
  const row = (...vs) => ({cars: vs.map(z => ({budget: {velocity: [0,0,z]}}))});
  const mass = [[2],[3]];
  assert.equal(pairedKick(row(10,0), row(7,2), mass), true);
  assert.equal(pairedKick(row(10,0), row(7,0), mass), false);
  assert.equal(pairedKick(row(10,0), row(7,1), mass), false);
});

import { readContactSteps } from '../vehicle-lab-offset-views.mjs';

test('offset survey separates vertical CC travel from velocity and horizontal changes', async () => {
  const car = { before:[0,1,2, 0,0,0], after:[1,1,7, 0,-.0125,0], budget:{ccDv:[]} };
  const window = { __contactSteps:[{step:17,cars:[car]}] };
  const read = expression => JSON.parse(JSON.stringify(runInNewContext(expression,{window})));
  const capture = async () => (await readContactSteps(read))[0].cars[0];
  assert.deepEqual((await capture()).ccBeforeY, [[1,0]]);
  car.before[4] = car.after[4];
  assert.deepEqual((await capture()).ccBeforeY, []);
  car.before[4] = NaN;
  await assert.rejects(capture(), /Invalid contact heights/);
  car.before.pop();
  await assert.rejects(capture(), /Missing pre-contact heights/);
});

test('offset survey preserves every step across bounded reads and rejects missing samples', async () => {
  for (const count of [33, 34]) {
    const rows = Array.from({length: count}, (_, i) => ({step: 767+i, cars: [
      {after:[i], budget:{broken:[[2,3]]}, impulseNs:[2,3,1], workJ:-5},
    ]}));
    const read = expression => {
      if (expression.endsWith('.length')) return count;
      const [,a,b] = expression.match(/slice\((\d+),(\d+)\)/);
      assert.ok(b-a <= 8);
      return rows.slice(+a,+b);
    };
    assert.deepEqual(await readContactSteps(read), rows);
    rows[8].step++;
    await assert.rejects(readContactSteps(read), /Discontinuous/);
    rows[8].step--;
    rows.pop();
    await assert.rejects(readContactSteps(read), /Incomplete/);
  }
});

import { noseViews } from '../vehicle-lab-offset-trial.mjs';

test('diagnostic nose views isolate each vehicle without changing the film cameras', () => {
  for (const ms of times) {
    const views = noseViews(ms);
    if (![0,42,94,134,170].includes(ms)) assert.deepEqual(views, []);
    else {
      assert.deepEqual(views.map(v=>v.isolate), [0,1]);
      for (const {eye,at,isolate} of views)
        assert.equal(Math.sign(eye[2]-at[2]), isolate ? -1 : 1);
    }
  }
});

import { intactLaunch } from '../vehicle-lab-offset-trial.mjs';
import { intactSurvey } from '../vehicle-lab-hood.mjs';
test('fitted control records its own query and refuses a rupturing hood', () => {
  const launch = intactLaunch('sheetFracture=1&continuous=1');
  assert.equal(launch, 'sheetFracture=0&intactSurvey=1&continuous=1');
  assert.throws(()=>intactLaunch(launch));
  const files=spec=>[['mod/kit_midsize_hood.jbeam',JSON.stringify({kit_midsize_hood:{
    nodes:[[],['hd0l'],['hd0r']],beams:[[],['hd0l','hd0r',spec],['hd0l','b0l',{beamStrength:30000}]],
    flexbodies:[[],['inner'],['hood_outer_c']]
  }})]];
  const outer=new Float32Array(12);
  assert.equal(intactSurvey(files({beamStrength:'FLT_MAX'}),outer).meshes[1],outer);
  assert.throws(()=>intactSurvey(files({beamStrength:9000}),outer), /breakable/);
  assert.throws(()=>intactSurvey(files({rubbleBreakAtExpansion:true}),outer), /breakable/);
});

import { checkCentreline } from '../vehicle-lab-hood.mjs';
test('short fitted hood tape covers both physical centre supports',()=>{
  const hood={nodes:[[],['hd1c',0,-.6068],['hd2c',0,-.0848]]};
  checkCentreline(.07,.63,hood);
  assert.throws(()=>checkCentreline(.09,.63,hood));
  assert.throws(()=>checkCentreline(.07,.59,hood));
  assert.throws(()=>checkCentreline(.07,.63));
  assert.throws(()=>checkCentreline(undefined,.63,hood));
});

import { opposedClock } from '../vehicle-lab-offset-views.mjs';

test('opposed clock records the first paired transfer even at a readback boundary', () => {
  const car = {n:[0,0,0,2,...Array(12).fill(0)]};
  const clock = opposedClock([car,car]);
  const at = (step,a,b) => ({step,cars:[a,b].map(z=>({budget:{velocity:[0,0,z]}}))});
  assert.equal(clock([at(1,10,0), at(2,7,0)]),undefined);
  assert.equal(clock([at(3,4,3), at(4,1,6)]),3);
  assert.throws(()=>clock([at(6,0,6)]),/Incomplete/);
});

import { fittedAxles } from '../vehicle-lab-hood.mjs';

test('a short fracturing hood needs the fitted wheelbase on both sides', () => {
  const files = ['fl','rl','fr','rr'].map(key=>{
    const name = 'kit_midsize_hub_'+key;
    return ['rig/'+name+'.jbeam', JSON.stringify({[name]:{nodes:[[],['hub_'+key+'_ai',0,key[0]==='f'?0:2.539]]}})];
  });
  assert.ok(fittedAxles(files));
  assert.ok(!fittedAxles(files.slice(1)));
  files[1][1] = files[1][1].replace('2.539','2.77');
  assert.ok(!fittedAxles(files));
});

test('inspection keeps the camera bounds and rejects malformed crop links', () => {
  const page = readFileSync(new URL('../../../tools/vehicle-kit/impact/detail/offset_trials.html', import.meta.url), 'utf8');
  const source = page.slice(page.indexOf('function detailOffset('),page.indexOf('function magnify('));
  const {detailPoint,detailOffset} = runInNewContext(source+'\n({detailPoint,detailOffset})');
  for (const input of [null,'','1','-1,0','4,1','0,1,1',',0','0,NaN'])
    assert.equal(detailPoint(input),null);
  assert.deepEqual([...detailPoint('.75,0.25')],[.75,.25]);
  assert.deepEqual([0,.5,1].map(detailOffset),['0%','-100%','-200%']);
});
