'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const canvas = $('viewport');
  const params = new URLSearchParams(location.search);
  const labels = {S13:'Side pole', S11:'Rigid wall', S01:'Offset barrier'};
  const options = {ground:true, barrier:true, clay:false, time:0};
  const camera = {azimuth:1, elevation:.35, range:8, focal:3.1, target:[0,0,0]};
  let renderer, run, renderRequest, timer;
  let playing = false, generation = 0, ticket = 0, previousBarrier = true;
  let offset = [0,0,0];

  function redraw() {
    if (renderRequest) return;
    renderRequest = requestAnimationFrame(() => {
      renderRequest = 0;
      if (run?.frame) renderer.draw(camera, options);
    });
  }
  function resize() {
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.round(canvas.clientWidth * ratio));
    canvas.height = Math.max(1, Math.round(canvas.clientHeight * ratio));
    if (run?.frame) fit();
  }
  new ResizeObserver(resize).observe(canvas);
  canvas.addEventListener('webglcontextlost', () => fail(new Error('Graphics context lost. Reload this page.')));

  function fail(err) {
    pause();
    generation++; ticket++;
    run = null;
    $('viewer').hidden = true;
    $('empty').hidden = false;
    $('message').textContent = err.message || String(err);
    console.error(err);
  }
  function status(message) {
    $('status').textContent = message;
  }
  function toggle(id, state) {
    options[id] = state;
    $(id).setAttribute('aria-pressed', String(state));
    if (id==='barrier') renderer?.invalidate();
    redraw();
  }
  for (const key of ['barrier','clay','ground','loop']) {
    $(key).onclick = () => toggle(key, $(key).getAttribute('aria-pressed') !== 'true');
  }
  options.loop = true;

  // Files selected from a local folder never leave the browser. The optional HTTP
  // source has the same async read interface and only loads the selected recording.
  function local(files) {
    const scenes = files.filter(f => f.name === 'scene.json');
    if (scenes.length !== 1) throw new Error('Choose one film folder with a single scene.json.');
    const root = scenes[0].webkitRelativePath.slice(0,-scenes[0].name.length);
    const map = new Map(files.map(f => [f.webkitRelativePath.slice(root.length),f]));
    return async name => {
      const file = map.get(name);
      if (!file) throw new Error('Recording is missing ' + name);
      return file.arrayBuffer();
    };
  }
  function remote(base) {
    const root = new URL(base.replace(/\/?$/,'/'), location.href);
    if (root.origin !== location.origin) throw new Error('Choose a film on this local server.');
    return async name => {
      const response = await fetch(new URL(name,root), {cache:'no-store'});
      if (!response.ok) throw new Error('Cannot load ' + name + ' (' + response.status + ')');
      return response.arrayBuffer();
    };
  }
  for (const id of ['open','browse']) $(id).onclick = () => $('folder').click();
  $('folder').onchange = () => {
    if (!$('folder').files.length) return;
    try {
      const read = local([...$('folder').files]);
      $('folder').value = '';
      load(read, null);
    } catch(err) { fail(err); }
  };

  // Cache three raw frames ahead. The mutable pose is separate so reselecting a
  // frame never spins the wheels twice. Do not collect the entire film in memory.
  function readFrame(data,k) {
    const cache = data.cache;
    if (!cache.has(k)) {
      const bytes = data.read('frame_'+String(k).padStart(4,'0')+'.bin');
      cache.set(k,bytes);
      if (cache.size > 5) cache.delete(cache.keys().next().value);
    }
    return cache.get(k);
  }
  async function load(read, button) {
    pause();
    const id = ++generation;
    ++ticket;
    run = null;
    for (const b of $('scenarios').children) b.setAttribute('aria-pressed',String(b===button));
    $('viewer').hidden = true;
    $('empty').hidden = false;
    $('message').textContent = 'Opening recording…';
    try {
      const scene = JSON.parse(new TextDecoder().decode(await read('scene.json')));
      const [mesh,nodes] = await Promise.all([read('mesh.bin'),
        scene.wheel_spin_rad_s?.[0]?.length && scene.wheel_axles?.length ? read('nodes.bin') : null]);
      if (generation !== id) return;
      const model = OrbitModel.topology(scene,mesh);
      const wheels = OrbitModel.wheels(model,nodes);
      if (scene.keyframes) {
        model.times=scene.keyframes.map(i=>scene.times_ms[i]);
        for (const wheel of wheels) wheel.transforms=scene.keyframes.map(i=>wheel.transforms[i]);
      }
      renderer ??= OrbitRenderer.create(canvas);
      renderer.load(model);
      run = {model, read, wheels, cache:new Map(), pos:new Float32Array(model.vertices*3),
             normals:new Float32Array(model.vertices*3), index:0, frame:null, focus:null, scope:'all'};
      setup(model);
      $('empty').hidden = true;
      $('viewer').hidden = false;
      resize();
      status('Reading flexbodies…');
      const start = params.has('t') ? nearest(Number(params.get('t'))) : 0;
      await show(start, true);
      if (id===generation && params.get('view')==='cutaway') {
        $('part').value='cutaway';
        $('part').onchange();
      }
    } catch(err) { if (id===generation) fail(err); }
  }
  const pretty = n => n.replaceAll('_',' ').replace(/^./, c => c.toUpperCase());
  const ms = t => (t > 0 ? '+' : '') + Math.round(t) + ' ms';
  function nearest(t) {
    const a = run.model.times;
    return a.reduce((k, x, i) => Math.abs(x-t) < Math.abs(a[k]-t) ? i : k, 0);
  }
  function setup({scene,times,parts}) {
    const overlap = scene.parameters?.overlap;
    const width = scene.scenario === 'S11' && Number.isFinite(overlap) ?
      ' · '+Math.round(overlap * 100)+'% overlap' : '';
    const title = (labels[scene.scenario] || pretty(scene.scene))+width+' · '+scene.speed_kmh+' km/h';
    const picker = $('part');
    picker.replaceChildren(new Option('Whole vehicle','all'),new Option('Cutaway','cutaway'),new Option('Cabin trim','cabin'),
                           new Option('Bare structure','structure'),new Option('Exterior paint','paint'));
    const hosts = document.createElement('optgroup');
    hosts.label = 'Assemblies';
    for (const host of [...new Set(parts.map(p => p.host))].sort()) {
      hosts.append(new Option(pretty(host),'host:'+host));
    }
    const names = document.createElement('optgroup');
    names.label = 'Individual flexbodies';
    for (const p of [...parts].sort((a,b) => a.name.localeCompare(b.name))) {
      names.append(new Option(p.name, 'mesh:'+p.id));
    }
    picker.append(hosts,names);
    $('title').textContent = title;
    $('code').textContent = scene.scenario+' / '+pretty(scene.design);
    $('source').textContent = [
      scene.provenance?.executor || 'Recorded simulation', scene.contact+' contact',
      scene.provenance?.self_collision_nodes+' self-collision nodes', scene.keyframes ? times.length+' key poses from '+scene.frames+' samples' : scene.frames+' samples',
      Math.round(1000*scene.dt)+' ms per sample', run.wheels.length ? 'Recorded wheel spin' : 'No wheel spin data'
    ].join(' · ');
    $('start').textContent = ms(times[0]);
    $('end').textContent = ms(times.at(-1));
    $('seek').max = times.length-1;
    $('seek').value = 0;
    $('contact').style.left = (100*nearest(0)/(times.length-1))+'%';
    $('contact').hidden = times[0]>=0 || times.at(-1)<=0;
    $('view').value = 'auto';
    preset();
    toggle('barrier',true);
    previousBarrier = true;
  }

  function selected(p) {
    switch (run.scope) {
      case 'all': return true;
      case 'cutaway': return !/^(glass_|window_|roof_panel|body_side_outer|fender|handle|mirror|tail_lamp|headlamp|bumper_cover|fuel_flap|hood_|trunk_|door_trim|door_.*_(inner|outer))/.test(p.name);
      case 'cabin': return /^(seat_|dashboard|steering_wheel|door_trim_[FR][LR]$|console|carpet|instrument_panel)/.test(p.name);
      case 'structure': return p.mat==='Steel';
      case 'paint': return p.mat==='Paint';
      default: return run.scope==='host:'+p.host || run.scope==='mesh:'+p.id;
    }
  }
  function applyPose(reframe) {
    const {model,index,pos,normals} = run;
    const time = options.time = model.times[index];
    const visible = model.parts.filter(p => p.removed > time && selected(p));
    const all = run.scope==='all';
    options.cutaway = run.scope==='cutaway';
    $('cutLegend').hidden = !options.cutaway;
    if (visible.length) run.focus = OrbitModel.bounds(visible,pos);
    else if (!run.focus) run.focus = OrbitModel.bounds(model.parts,pos);
    renderer.pose(pos,normals,visible,run.focus.center);
    const count = visible.reduce((n,p) => n+p.length/3,0);
    $('counts').textContent = visible.length+' / '+model.parts.length+' flexbodies · '+count.toLocaleString()+' triangles';
    const units = model.scene.units || [];
    const triggered = units.filter(u => u.broken_ms!=null && u.broken_ms<=time);
    $('pane').hidden = !triggered.length || !all;
    $('pane').textContent = [['Glass', ['tempered','laminated']], ['Lamps', ['lamp']], ['Mirrors', ['mirror']]]
      .map(([name,kinds]) => {
        const match = u => kinds.includes(u.kind), total = units.filter(match).length;
        return total ? name+' '+triggered.filter(match).length+' / '+total : '';
      }).filter(Boolean).join(' · ');
    status(visible.length ? '' : 'No visible geometry in this selection at the current frame.');
    if (reframe) fit(); else center();
  }
  $('part').onchange = () => {
    if (!run?.frame) return;
    const wasAll = run.scope === 'all';
    if (wasAll) previousBarrier = options.barrier;
    run.scope = $('part').value;
    toggle('barrier',run.scope==='all' && previousBarrier);
    applyPose(true);
  };

  async function show(k, reset=false) {
    if (!run) return;
    const active = ++ticket;
    const data = run;
    k = Math.max(0,Math.min(data.model.times.length-1,k));
    const started = performance.now();
    try {
      const bytes = await readFrame(data,k);
      if (active !== ticket || run !== data) return;
      if (bytes.byteLength !== data.pos.byteLength) throw new Error('Incorrect byte count at frame '+k);
      data.pos.set(new Float32Array(bytes));
      if (k) for (const wheel of data.wheels) OrbitModel.roll(data.pos,wheel,k);
      OrbitModel.normals(data.normals,data.pos,data.model.indices);
      data.index = k;
      data.frame = true;
      applyPose(reset);
      $('seek').value = k;
      $('time').textContent = ms(options.time);
      $('frame').textContent = (data.model.scene.keyframes ? 'Key pose ' : 'Frame ')+(k+1)+' / '+data.model.times.length;
      $('prev').disabled = k===0;
      $('next').disabled = k===data.model.times.length-1;
      if (playing) {
        // Hide network/disk latency while playing and retain at most five raw frames.
        for (let i=k+1; i<=k+3 && i<data.model.times.length; i++) {
          readFrame(data,i).catch(() => {});
        }
        schedule(performance.now()-started);
      }
    } catch(err) { if (active===ticket) fail(err); }
  }
  function schedule(elapsed) {
    clearTimeout(timer);
    const k = run.index, times = run.model.times;
    const last = k===times.length-1;
    if (last && !options.loop) return pause();
    const duration = last ? 420 : (times[k+1]-times[k])/Number($('speed').value);
    timer = setTimeout(() => {
      requestAnimationFrame(() => {
        if (playing && run && run.index===k) show(last ? 0 : k+1);
      });
    },Math.max(0,duration-elapsed));
  }
  function pause() {
    playing = false;
    clearTimeout(timer);
    $('play').setAttribute('aria-label','Play');
    $('playIcon').setAttribute('d','M5 3v14l12-7z');
  }
  function play() {
    if (!run?.frame) return;
    if (playing) return pause();
    playing = true;
    $('play').setAttribute('aria-label','Pause');
    $('playIcon').setAttribute('d','M5 4h3v12H5z M12 4h3v12h-3z');
    show(run.index===run.model.times.length-1 ? 0 : run.index+1);
  }
  function step(delta) {
    if (run?.frame) { pause(); show(run.index+delta); }
  }
  $('play').onclick = play;
  $('prev').onclick = () => step(-1);
  $('next').onclick = () => step(1);
  $('seek').oninput = () => { pause(); show(Number($('seek').value)); };
  $('contact').onclick = () => { pause(); show(nearest(0)); };
  document.addEventListener('visibilitychange',() => { if(document.hidden) pause(); });

  function center() {
    camera.target = run.focus.center.map((x,i) => x+offset[i]);
    redraw();
  }
  function fit() {
    if (!run?.frame) return;
    const e = run.focus.extent, diagonal = Math.hypot(...e);
    const aspect = canvas.width / canvas.height;
    const vertical = Math.abs(Math.cos(camera.elevation))*e[1] + Math.abs(Math.sin(camera.elevation))*Math.hypot(e[0],e[2]);
    camera.range = Math.max(.14, Math.max(diagonal/aspect,.86*vertical)*.61*camera.focal + .21*diagonal);
    offset = [0,0,0];
    center();
  }
  function preset() {
    const pole = run.model.scene.scenario === 'S13';
    const angles = {auto:[pole ? .96 : 1.93,.34], front:[0,.14], left:[Math.PI/2,.13],
      right:[-Math.PI/2,.13], rear:[Math.PI,.15], top:[Math.PI/2,Math.PI/2]};
    [camera.azimuth,camera.elevation] = angles[$('view').value] || angles.auto;
    fit();
  }
  function reset() {
    if (!run) return;
    $('view').value = 'auto';
    preset();
  }
  $('reset').onclick = reset;
  $('view').onchange = preset;
  canvas.ondblclick = reset;
  canvas.oncontextmenu = e => e.preventDefault();
  function zoom(factor) {
    camera.range = Math.max(.065,Math.min(55,camera.range*factor));
    redraw();
  }
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    zoom(Math.exp(.0013*e.deltaY*(e.deltaMode ? 16 : 1)));
  },{passive:false});
  const pointers = new Map();
  const separation = () => {
    const [[a,b],[x,y]] = pointers.values();
    return Math.hypot(a-x,b-y) || 1;
  };
  canvas.onpointerdown = e => {
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId,[e.clientX,e.clientY]);
  };
  canvas.onlostpointercapture = e => pointers.delete(e.pointerId);
  canvas.onpointermove = e => {
    if (!pointers.has(e.pointerId) || !run?.frame) return;
    const [x,y] = pointers.get(e.pointerId);
    const dx = e.clientX-x, dy = e.clientY-y;
    const oldDistance = pointers.size===2 ? separation() : 0;
    pointers.set(e.pointerId,[e.clientX,e.clientY]);
    if (oldDistance) return zoom(oldDistance/separation());
    if (e.shiftKey || (e.buttons & 6)) {
      const a=camera.azimuth,b=camera.elevation;
      const right=[Math.cos(a),0,-Math.sin(a)];
      const up=[-Math.sin(a)*Math.sin(b),Math.cos(b),-Math.cos(a)*Math.sin(b)];
      const scale=2*camera.range/(canvas.clientHeight*camera.focal);
      offset=offset.map((o,i) => o + scale*(-dx*right[i]+dy*up[i]));
      center();
    } else {
      camera.azimuth -= dx*.007;
      camera.elevation = Math.max(-1.55,Math.min(1.57,camera.elevation+dy*.007));
      $('view').value = 'custom';
      redraw();
    }
  };
  document.addEventListener('keydown', e => {
    if (e.target.matches('select,input,summary') || !run || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.code==='Space') { e.preventDefault(); play(); }
    if (e.key==='ArrowLeft' || e.key==='ArrowRight') { e.preventDefault(); step(e.key==='ArrowLeft' ? -1 : 1); }
    if (e.code==='KeyR') reset();
  });

  async function openServer() {
    const pack = $('poses');
    let sources;
    if (pack) {
      sources=JSON.parse(pack.textContent);
      pack.remove();
    } else {
      if (location.protocol==='file:') return;
      if (params.has('film')) return load(remote(params.get('film')),null);
      const response = await fetch('scenes.json',{cache:'no-store'});
      if (!response.ok || generation) return;
      sources = await response.json();
    }
    let initial;
    for (const {id,label,files} of sources) {
      const b = document.createElement('button');
      b.textContent = label;
      const read = files ? async name => {
        const str=atob(files[name]);
        const raw=new Uint8Array(str.length);
        for(let k=0;k<raw.length;k++) raw[k]=str.charCodeAt(k);
        const stream=new Blob([raw]).stream().pipeThrough(new DecompressionStream('deflate'));
        return new Response(stream).arrayBuffer();
      } : remote(id);
      b.onclick = () => load(read,b);
      $('scenarios').append(b);
      if (!initial || id===params.get('case')) initial=b;
    }
    if (!generation) initial?.click();
  }
  openServer().catch(fail);
})();
