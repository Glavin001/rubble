// Capture a lab run using one isolated Chrome session. Software by default.
// From engine/ after recording: node tools/physics-lab/capture.mjs [out/physics-lab]
import { checkGraph, checkSkins } from './verify-sheet.mjs';
import { spawn } from 'node:child_process';
import { existsSync, readFileSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { setTimeout as sleep } from 'node:timers/promises';

const dir = resolve(process.argv[2] ?? 'out/physics-lab');
const html = join(dir, 'index.html');
if (!existsSync(html)) throw Error('Record specimens with RUBBLE_LAB_OUT first.');
const exe = process.env.CHROME ?? (process.platform === 'darwin'
  ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' : 'google-chrome');
const profile = mkdtempSync(join(tmpdir(),'rubble-lab-'));
const hardware=process.env.RUBBLE_LAB_HARDWARE==='1';
const webgpu=hardware||process.env.RUBBLE_LAB_WEBGPU==='1';
const chrome = spawn(exe, [
  '--headless=new',...(webgpu?['--enable-unsafe-webgpu','--ignore-gpu-blocklist']:['--disable-gpu']),'--disable-background-networking','--no-first-run',
  '--no-default-browser-check','--remote-debugging-pipe','--user-data-dir='+profile,'about:blank'
], { stdio:['ignore','ignore','ignore','pipe','pipe'] });
const closed = new Promise(resolve => chrome.once('close',resolve));
let pending = '', id = 0, sessionId;
const queue = new Map();
chrome.stdio[4].setEncoding('utf8').on('data', chunk => {
  pending += chunk;
  for (let end; (end = pending.indexOf('\0')) !== -1; ) {
    const msg = JSON.parse(pending.slice(0,end));
    pending = pending.slice(end+1);
    queue.get(msg.id)?.(msg);
  }
});
function send(method,params = {}) {
  const key = ++id;
  return new Promise((resolve,reject)=>{
    const timer = setTimeout(()=>{queue.delete(key); reject(Error('Timeout '+method));},10000);
    queue.set(key, msg=>{
      clearTimeout(timer);
      queue.delete(key);
      if(msg.error) reject(Error(msg.error.message));
      else resolve(msg.result);
    });
    chrome.stdio[3].write(JSON.stringify({id:key,method,params,sessionId})+'\0');
  });
}
async function evaluate(expression) {
  const r = await send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true});
  if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
  return r.result.value;
}
async function capture(name) {
  const height = await evaluate('document.body.getBoundingClientRect().height');
  const shot = await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:true,
    clip:{x:0,y:0,width:1500,height:Math.ceil(height),scale:1}});
  writeFileSync(join(dir,name+'.png'),Buffer.from(shot.data,'base64'));
  console.log(name+'.png');
}

// This function runs inside the recorded viewer. Each card reuses the
// viewer's projection, data and plotting functions at a selected sample.
function gallery(title, subtitle, specs) {
  const panel = document.createElement('section');
  panel.id = 'board';
  const add = (parent,tag,label,style='') => {
    const e=document.createElement(tag);
    e.textContent=label;e.style.cssText=style;parent.append(e);return e;
  };
  panel.style.cssText='padding:32px 42px 22px';
  add(panel,'h1',title);
  add(panel,'p',data.cases.every(pass)?subtitle:'Failed checks in this recording. Inspect the acceptance table before interpreting these views.',
    'font-size:18px;max-width:none;margin:8px 0 24px');
  const grid = add(panel,'div','','display:flex;gap:18px');
  for(const [name,label,step,gain,azimuth,elevation,zoom,mesh] of specs){
    const i=data.cases.findIndex(c=>c.scene.name===name);
    if(i<0)throw Error('Missing case '+name);
    choose(i);
    const frame = step===null ? scene.frames.length-1 : scene.frames.findIndex(f=>f.step===step);
    if(frame<0)throw Error('Missing step '+step+' in '+name);
    $('#annotate').checked=!!guide?.loadNodes;
    yaw=azimuth;pitch=elevation;scale=zoom;
    $('#gain').value=String(gain);$('#mesh').checked=mesh;
    seek(frame);
    const card=add(grid,'div','','flex:1;background:white;border:1px solid #d1dcdf;border-radius:14px;overflow:hidden');
    const line=add(card,'div','','display:flex;align-items:center;justify-content:space-between;padding:18px');
    add(line,'strong',label,'font-size:21px');
    add(line,'span',$('#time').textContent,'font:16px ui-monospace,monospace;color:#516872');
    const copy=(source,bg)=>{
      const c=add(card,'canvas','','background:'+bg);
      c.width=source.width;c.height=source.height;
      c.getContext('2d').drawImage(source,0,0);
    };
    copy($('#view'),'#14323c');
    const row=add(card,'div','','display:flex;justify-content:space-between;padding:18px;font-size:17px');
    add(row,'span',scene.scene.signal);
    const value=scene.frames[frame].value;
    const display=value!==0 && Math.abs(value)<.001 ? value.toExponential(2) : fmt(value);
    add(row,'strong',display+' '+scene.scene.unit,'color:#007561');
    if (name.startsWith('Steel wall')) {
      // Slice through both skins using the original material coordinates.
      // Keep horizontal and vertical scale identical after applying the
      // viewer's displacement gain. No fitted spline through the nodes.
      const original=scene.frames[0].positions;
      const sample=scene.frames[frame].positions;
      add(card,'div','Centre section   /   Motion ×'+gain,
        'margin:0 18px;color:#48656e;font-weight:600;font-size:14px');
      const section=add(card,'canvas','','background:#fff');
      section.width=458;section.height=114;
      const ctx=section.getContext('2d');
      for (const z of [0,-.06]) {
        const ids=original.map((_,i)=>i).filter(i=>Math.abs(original[i][1])<1e-6 && Math.abs(original[i][2]-z)<1e-6)
          .sort((a,b)=>original[a][0]-original[b][0]);
        if(ids.length!==7)throw Error('Unexpected panel section');
        const points=ids.map(i=>{
          const pos=j=>original[i][j]+gain*(sample[i][j]-original[i][j]);
          return [229+650*pos(0),20-650*pos(2)];
        });
        ctx.setLineDash([4,4]);ctx.strokeStyle='#77939c';ctx.lineWidth=1.5;
        ctx.beginPath();ctx.moveTo(34,20-650*z);ctx.lineTo(424,20-650*z);ctx.stroke();
        ctx.setLineDash([]);ctx.strokeStyle=ctx.fillStyle=z===0?'#007b69':'#39567f';
        ctx.lineWidth=2.4;ctx.beginPath();for(const p of points)ctx.lineTo(...p);ctx.stroke();
        for(const p of points){ctx.beginPath();ctx.arc(...p,3.5,0,2*Math.PI);ctx.fill();}
      }
    }
    copy($('#plot'),'white');
    add(card,'div',name+'   /   Time in ms','color:#4c6972;font-size:14px;margin:0 18px 14px');
  }
  add(panel,'div','Teal   •   intact      /      Orange   •   permanent set      /      Red rings   •   broken ends      /      Violet   •   film      /      Dashed   •   original shape',
    'color:#48656e;font-size:15px;white-space:pre;margin-top:18px');
  $('main').hidden=true;document.body.append(panel);
}
const wall='Steel wall · dent';
const boards=[
  ['sections','Three ways to load a section',
    'The truss sags under a central force. The panel and tube are driven beyond yield. Motion is magnified to show how the sections move.',[
      ['Warren truss','Bending ×25',4823,25,0,0,1.02,true],
      ['Shear panel','Shear ×25',null,25,.14,.1,1.06,true],
      ['Torsion tube','Twist ×25',null,25,.72,.4,1,true]]],
  ['crush','Crushing with and without a tilt',
    'The platen loads four chords against a stronger support. An inclined platen changes the load sharing. Both plots follow the full load cycle.',[
      ['Crush box · axial','Axial load',null,1,.97,.32,1,true],
      ['Crush box · tilted platen','Tilted platen',null,1,.97,.32,1,true]]],
  ['punch','Which fold takes a permanent dent?',
    'A freely moving tool strikes a corrugated strip. Compare the light impact with two heavier strikes. Each frame shows the end of the run at true scale.',[
      ['Punch · elastic','Below yield',null,1,-.15,.38,1,true],
      ['Punch · permanent','Centre hit',null,1,-.15,.38,1,true],
      ['Punch · offset reverse','Reverse side',null,1,-.15,.38,1,true]]],
  ['release','How a bracket and a hinged panel let go',
    'Two tabs fail together. The remaining mounts carry the load until they release. On the right, the latch has released and one hinge still holds.',[
      ['Bracket · four mounts','Two mounts left · ×5',3001,5,.65,.28,1,true],
      ['Bracket · four mounts','All released · ×5',null,5,.65,.28,1,true],
      ['Closure · latch and hinges','One hinge left · ×1',3577,1,.5,.3,1,true]]],
  ['tear','Can a probe pass through a real opening?',
    'The intact strip blocks the probe. A torn seam lets it through. Moving the probe to a surviving fragment restores contact. All views show the same instant.',[
      ['Tear · intact control','Intact',null,1,.18,1.05,.9,true],
      ['Tear · open seam','Through the gap',null,1,.18,1.05,.9,true],
      ['Tear · detached face','Fragment contact',null,1,.18,1.05,.9,true]]],
  ['edges','Can two edges pass through each other?',
    'The first two pairs collide and separate. In the control, a 5 mm lateral clearance lets the edges pass. All views show 70 ms at true scale.',[
      ['Edges · two bodies','Separate bodies',null,1,.58,.84,.94,true],
      ['Edges · self contact','One body',null,1,.58,.84,.94,true],
      ['Edges · near miss','Clear passage',null,1,.58,.84,.94,true]]],
  ['pressure','Do the edges hold, then let go?',
    'Both triangles fall freely. Opposing forces balance at contact. After unloading, a brief outward pull gives each triangle 1.2 N·s of momentum.',[
      ['Edges · squeeze and release','Press · 2 N each',80,1,-1.1,.5,1,true],
      ['Edges · squeeze and release','Pull · 60 N each',190,1,-1.1,.5,1,true],
      ['Edges · squeeze and release','Coast · no force',null,1,-1.1,.5,1,true]]],
  ['glazing','What stays attached after the pane breaks?',
    'The same probe breaks the mounts in both panels. Only the second specimen includes film straps. Both views show the end of the run at true scale.',[
      ['Glazing · bare','Free fragment',null,1,.72,.68,.86,true],
      ['Glazing · retained','Retained by film',null,1,.72,.68,.86,true]]],
  ['materials','From geometry to material response',
    'Steel uses measured flow data. Foam and rubber are synthetic examples. Watch the force during unloading and the displacement that remains.',[
      ['DP600-HR · sheet','Steel tension',null,1,0,0,.85,true],
      ['Foam · synthetic','Foam compression',null,1,0,0,.85,true],
      ['Rubber · synthetic','Rubber compression',null,1,0,0,.85,true]]],
  ['panel','Permanent deformation after unloading',
    'Both panels start flat. The centre is driven inward, released and left free to oscillate. The final views magnify displacement fivefold.',[
      [wall,'50 mm stroke',1000,1,-1.12,.32,1.24,false],
      [wall,'Heavy load · settled',null,5,-1.12,.32,1.24,false],
      ['Steel wall · elastic','Light load · settled',null,5,-1.12,.32,1.24,false]]],
  ['glass','What carries load after glass breaks?',
    'Five glass ties break along a prescribed seam. The violet film links bridge the opening in the second test. Both views show the full 20 mm stroke.',[
      ['Glass · brittle','Bare glass',null,1,0,0,1.36,true],
      ['Glass · film backed','Film-backed glass',null,1,0,0,1.36,true]]],
  ['supports','Stability under compression',
    'The struts support a vertical load. The two columns receive the same sideways impulse after different amounts of compression.',[
      ['Roof support','Loaded support',1200,1,0,0,1.05,true],
      ['Column · below critical','Below critical stroke',null,1,0,0,1.04,true],
      ['Column · above critical','Above critical stroke',null,1,0,0,1.04,true]]],
  ['joints','How connections release',
    'The clip releases first and the bolt carries the bracket. The weld tests use the same total nominal strength, divided among four or seven sites.',[
      ['Clip and bolt','Surviving bolt',2400,5,0,0,1,true],
      ['Spot welds · peel','Spot welds',1000,5,0,0,1.04,true],
      ['Seam · distributed peel','Distributed seam',1000,5,0,0,1.04,true]]],
  ['motion','Yield, rotation and release',
    'The strip retains a small extension after unloading. The free leaf swings from its initial velocity. The driven leaf breaks a retainer as it opens.',[
      ['Steel strip','Unloaded strip',null,25,0,0,1,true],
      ['Free hinge','Free leaf',null,1,.28,.38,.81,true],
      ['Latch release','Released latch',1200,1,.28,.38,.81,true]]],
];

// Paired backend recordings contain only the portable experiments.
recording: try {
  const {targetId} = await send('Target.createTarget',{url:'about:blank'});
  ({sessionId} = await send('Target.attachToTarget',{targetId,flatten:true}));
  await send('Emulation.setDeviceMetricsOverride',{width:1500,height:920,deviceScaleFactor:1,mobile:false});
  const file=pathToFileURL(html);
  if(!webgpu)file.search='?cpu=1';
  await send('Page.navigate',{url:file.href});
  for(let i=0;i<100;i++){
    // An inline recording can be many MB. Its controls exist before its
    // script has finished parsing, especially on the wall trajectory.
    if(await evaluate('document.readyState==="complete" && document.URL!=="about:blank" && document.querySelector("main")?.hidden===false'))break;
    await sleep(50);
  }
  if(existsSync(join(dir,'raw.json')) && await evaluate("!!document.querySelector('#fx')")){
    for(const [i,name] of ['left','right','tap','miss'].entries()){
      const valid=await evaluate(`(()=>{
        const byId=id=>document.getElementById(id);
        byId('run').selectedIndex=${i};
        byId('run').dispatchEvent(new Event('change'));
        if(byId('hit').disabled!==(${i}===3)||byId('split').disabled!==(${i}>=2))return false;
        const view=enabled=>{
          byId('fx').checked=enabled;
          byId('fx').dispatchEvent(new Event('change'));
          return byId('plan').innerHTML;
        };
        byId('end').click();
        const before=byId('time').textContent;
        const off=view(false),on=view(true);
        return before===byId('time').textContent && off.length>0 && (off!==on)===(${i}<2);
      })()`);
      if(!valid) throw Error('Invalid fracture effects replay '+name);
      await capture('chip-'+name);
    }
    break recording;
  }
  if(existsSync(join(dir,'moving.json'))){
    for(const [i,name] of ['left','gap','right'].entries()){
      const valid=await evaluate(`(()=>{
        const byId=id=>document.getElementById(id);
        byId('lane').selectedIndex=${i};
        byId('lane').dispatchEvent(new Event('change'));
        byId('start').click();
        const initial=byId('front').innerHTML;
        byId('cut').click();
        const crack=byId('front').innerHTML;
        byId('last').click();
        return initial.length>0 && initial!==crack && crack!==byId('front').innerHTML &&
          byId('results').textContent.includes(${i}===1?'Through the gap':'mJ removed');
      })()`);
      if(!valid) throw Error('Invalid moving sheet replay '+name);
      await capture('moving-'+name);
    }
    break recording;
  }
  if(existsSync(join(dir,'press.json'))){
    const valid=await evaluate(`(()=>{
      const read=id=>document.getElementById(id).textContent;
      const sample=id=>{
        document.getElementById(id).click();
        return [read('travel'),read('work'),read('support')];
      };
      const start=sample('start'), held=sample('hold'), low=sample('release'), end=sample('end');
      return start[1]==='0.0 J' && held[1]==='800.0 J' && held[1]===low[1] &&
        low[1]===end[1] && end[0]===held[0] && end[2]===held[2] && low[0]!==held[0];
    })()`);
    if(!valid) throw Error('Invalid press replay');
    await capture('press');
    break recording;
  }
  if(await evaluate("!!document.querySelector('svg.rig .loose')")){
    const valid=await evaluate(`(()=>{
      const pose=()=>document.querySelectorAll('.loose')[1].getAttribute('transform');
      $('#start').click();
      const initial=pose();
      $('#check').click();
      const tipped=pose();
      if($('output').textContent!=='36.0 ms'||initial===tipped)return false;
      $('#mirror').click();
      if(pose()===tipped)return false;
      $('#end').click();
      if($('output').textContent!=='40.0 ms')return false;
      $('#mirror').click();
      $('#check').click();
      return pose()===tipped && !document.querySelector('[transform*="NaN"]') &&
        document.querySelectorAll('.rig').length===2;
    })()`);
    if(!valid)throw Error('Invalid support edge replay');
    await capture('edge');
    break recording;
  }
  if(await evaluate("!!document.querySelector('#redirect')")){
    const valid=await evaluate(`(()=>{
      const read=id=>[...document.querySelectorAll('#'+id+' .end')].map(dot=>+dot.getAttribute('cx'));
      const values=id=>[...el(id).options].map(o=>o.value);
      const close=(a,b)=>Number.isFinite(a)&&Math.abs(a-b)<0.15;
      let count=0;
      for(const boost of values('boost'))for(const rounds of values('rounds'))for(const top of values('top')){
        el('rounds').value=rounds;
        el('top').value=top;
        el('boost').value=boost;
        el('boost').dispatchEvent(new Event('change',{bubbles:true}));
        const hit=read('hit'),miss=read('miss');
        const drift=21.75*boost;
        if(!close(hit[1],243+87-drift)||!close(hit[2]-hit[1],21.75)||
           !close(hit[1]-hit[0],21.75)||!close(miss[1],243+130.5-drift)||
           !close(miss[2]-miss[1],65.25)||!close(miss[1]-miss[0],21.75)||
           !el('hit').textContent.includes('144.00 J lost')||!el('miss').textContent.includes('108.00 J lost'))return false;
        count++;
      }
      for(const item of document.querySelectorAll('select'))item.selectedIndex=0;
      render();
      return count===16;
    })()`);
    if(!valid)throw Error('Incorrect three-body travel, gaps or work');
    await capture('contacts');
    break recording;
  }
  if(await evaluate("!!document.querySelector('#projection')")){
    const valid=await evaluate(`(()=>{
      const set=n=>{$('time').value=n;$('time').dispatchEvent(new Event('input'))};
      const circles=()=>Array.from($('chart').querySelectorAll('circle'),c=>+c.getAttribute('cx'));
      set(0);
      const start=circles();
      set(500);
      const end=circles();
      return start.length>=4 && start.every((v,i)=>Number.isFinite(v)&&v===start[i^1]) &&
        end.every(Number.isFinite) && end.some((v,i)=>v>start[i]) &&
        (!run.turning || (start.length===(run.pair?12:6) && end.some((v,i)=>v<start[i]))) &&
        $('clock').textContent===(run.turning?'2.500 ms':run.kmh===8?'11.500 ms':'2.000 ms') && $('chart').querySelectorAll('circle[fill="#ffb473"]').length===count;
    })()`);
    if(!valid)throw Error('Incorrect bumper projection');
    await capture('projection');
    break recording;
  }
  if(await evaluate("!!document.querySelector('#impact-work')")){
    for(const key of ['loss','zone','gain']){
      const valid=await evaluate(`(()=>{
        const missing='${key}'==='gain'?Math.max(...work)<=0:
          '${key}'==='zone'?!frames.some(f=>f.zone_count>0):false;
        if(el('${key}').disabled!==missing)return false;
        if(missing)return 'skip';
        el('${key}').click();
        const i=+seek.value-1;
        if('${key}'==='zone')return frames[i].zone_count>0 && frames.slice(0,i).every(f=>!f.zone_count);
        const target='${key}'==='gain'?Math.max(...work):Math.min(...work);
        return work[i]===target && el('delta').textContent.startsWith(joules(target));
      })()`);
      if(!valid)throw Error('Incorrect work marker '+key);
      if(valid!=='skip')await capture('impact-'+key);
    }
    if(!await evaluate(`(()=>{
      el('loss').click();
      const n=+seek.value;
      el(n===1?'next':'back').click();
      if(+seek.value!==(n===1?2:n-1))return false;
      el(n===1?'back':'next').click();
      return +seek.value===trough[1] && stride*frames.length===bytes.length;
    })()`))throw Error('Incorrect step selection');
    break recording;
  }
  if(await evaluate("!!document.querySelector('#cpu-queue')")){
    const valid=await evaluate(`(()=>{
      const cards=Array.from(document.querySelectorAll('article'));
      const nodes=Array.from(document.querySelectorAll('#dependencies [data-key]'));
      if(nodes.length!==cards.length)return false;
      const one=nodes.find(n=>n.dataset.key==='V1');
      one.dispatchEvent(new MouseEvent('mouseenter'));
      const active=nodes.filter(n=>!n.classList.contains('muted')).map(n=>n.dataset.key);
      one.dispatchEvent(new MouseEvent('mouseleave'));
      if(!active.includes('V8')||!active.includes('G2')||active.includes('B2')||
          nodes.some(n=>n.classList.contains('muted')))return false;
      return cards.length===19 && new Set(cards.map(c=>c.id)).size===19 &&
        cards.every(c=>c.querySelector('pre').textContent.includes('roadmap.py '+c.id)) &&
        Array.from(document.querySelectorAll('a[href^="#"]')).every(a=>document.querySelector(a.getAttribute('href')));
    })()`);
    if(!valid)throw Error('Missing assignment or prerequisite');
    await capture('work-queue');
    break recording;
  }
  if(await evaluate("!!document.querySelector('svg#sectors')")){
    for(const stage of ['start','split','loss','last']){
      const [world,sectors,marks,hits]=await evaluate(`(()=>{
        document.querySelector('#${stage}').click();
        return ['#world polygon','#sectors polygon','#sectors circle','#sectors circle[fill="#ffd579"]']
          .map(selector=>document.querySelectorAll(selector).length);
      })()`);
      if(sectors!==36 || (stage==='start' && world!==6) || (stage==='loss' && world!==4)
          || (stage==='last' && (marks!==3 || hits!==2)))throw Error('Missing tear evidence '+stage);
      await capture('sectors-'+stage);
    }
    break recording;
  }
  if (existsSync(join(dir,'aftermath.json'))) {
    for(const button of ['start','land','load','event','finish']){
      const readout=await evaluate(`(()=>{
        document.querySelector('#${button}').click();
        return [document.querySelectorAll('section svg').length,document.querySelector('#note').textContent];
      })()`);
      if(readout[0]!==2||(button==='event'&&!readout[1].includes('impulse')))
        throw Error('Missing aftermath state '+button);
      if(button==='load'||button==='event'||button==='finish')await capture('aftermath-'+button);
    }
    break recording;
  }
  if (existsSync(join(dir,'curb.json'))) {
    for(let i=0;i<4;i++){
      const hubs=await evaluate(`(()=>{
        document.querySelector('#trial').selectedIndex=${i};
        document.querySelector('#mode').selectedIndex=1;
        document.querySelector('#end').click();
        return Array.from(document.querySelectorAll('#hubs tr'),r=>
          [r.cells[1].textContent,parseFloat(r.cells[2].textContent),parseFloat(r.cells[3].textContent)]);
      })()`);
      if(hubs.length!==2||!hubs.every(([shaft,load,motor],k)=>
        load>0 && (i===k+1 ? shaft==='Cut' && motor===0 : shaft!=='Cut' && motor>0)))
        throw Error('Unexpected curb readout '+hubs);
      await capture('curb-'+i);
    }
    break recording;
  }
  if (existsSync(join(dir,'facade.json'))) {
    for(let i=0;i<3;i++){
      const valid=await evaluate(`(()=>{
        const mode=document.querySelector('#mode');
        mode.selectedIndex=${i};mode.dispatchEvent(new Event('change'));
        document.querySelector('#start').click();
        const start=document.querySelector('output').textContent;
        document.querySelector('#event').click();
        return document.querySelectorAll('section svg').length===3 &&
          start!==document.querySelector('output').textContent;
      })()`);
      if(!valid)throw Error('Missing facade event '+i);
      await capture('facade-'+i);
    }
    break recording;
  }
  if (existsSync(join(dir,'hub.json'))) {
    let coast;
    for(let i=0;i<3;i++)for(let j=0;j<3;j++){
      const hubs=await evaluate(`(()=>{
        const trial=document.querySelector('#trial'),mode=document.querySelector('#mode');
        trial.selectedIndex=${i};mode.selectedIndex=${j};
        mode.dispatchEvent(new Event('change'));
        return Array.from(document.querySelectorAll('#hubs tr'),row=>
          [parseFloat(row.cells[1].textContent),parseFloat(row.cells[2].textContent)]);
      })()`);
      if(j===0)coast=hubs;
      // The motor stops driving during braking. Test the separate brake
      // by comparing measured spin with the coast branch.
      if(hubs.length!==2||!hubs.every(([motor,spin],k)=>
        (j===1&&i!==k+1?motor>0:motor===0) && (j!==2||spin<coast[k][1])))
        throw Error('Unexpected hub readout '+hubs);
      if(j===1)await capture('hub-'+i);
    }
    break recording;
  }
  if (existsSync(join(dir,'offset.json'))) {
    for(const phase of [0,1]){
      const ok=await evaluate(`(()=>{
        const phase=document.getElementById('phase'),speed=document.getElementById('speed');
        phase.selectedIndex=${phase};
        phase.dispatchEvent(new Event('change'));
        for(let i=2;i>=0;i--){
          speed.selectedIndex=i;
          speed.dispatchEvent(new Event('change'));
          const sets=[...document.querySelectorAll('.set')].map(e=>Number(e.textContent));
          const dent=phase.selectedIndex===0 ? .75 : 0;
          if(sets.join()!==[dent,0,0,0,dent,0].join()||document.body.textContent.includes('NaN'))return false;
        }
        return true;
      })()`);
      if(!ok)throw Error('Check mirrored dent and timing controls');
      await capture('offset-'+phase);
    }
    break recording;
  }
  if (existsSync(join(dir,'strike.json'))) {
    for(const [i,j,set] of [[0,128,2.5],[1,32,0],[2,64,.5],[3,0,0],[4,16,0]]){
      const ok=await evaluate(`(()=>{
        const el=id=>document.getElementById(id);
        const sample=i=>el('steps').children[i].click();
        const val=id=>parseFloat(el(id).textContent);
        el('trials').children[${i}].click();
        sample(0);
        if(val('gain')!==0||val('reaction')!==0||val('dent')!==0)return false;
        sample(2);
        if(val('reaction')!==-${j}||(${i}===1&&val('dent')<=0)||(${i}===4&&val('dent')!==0))return false;
        sample(1);
        return val('reaction')===-${j}&&val('gain')===${j}&&val('dent')===${set}
          &&val('work')===0&&el('clock').textContent==='0.5 ms'&&!document.body.textContent.includes('NaN');
      })()`);
      if(!ok)throw Error('Check panel reaction '+i);
      await capture('strike-'+i);
    }
    break recording;
  }
  if (existsSync(join(dir,'rail.json'))) {
    for(const trial of ['Weak','Strong','Slow','Miss']){
      const ok=await evaluate(`(()=>{
        const el=id=>document.getElementById(id);
        [...el('runs').children].find(b=>b.textContent==='${trial}').click();
        const end=el('time').value;
        if(el('state').textContent!==('${trial}'==='Weak'?'Released':'Held'))return false;
        el('time').value=0;
        el('time').dispatchEvent(new Event('input'));
        if(el('clock').textContent!=='0 µs'||el('state').textContent!=='Held')return false;
        el('time').value=end;
        el('time').dispatchEvent(new Event('input'));
        return el('work').textContent.includes('J')&&!document.body.textContent.includes('NaN');
      })()`);
      if(!ok)throw Error('Check first impulse replay '+trial);
      if(trial==='Weak'||trial==='Strong')await capture('rail-'+trial);
    }
    break recording;
  }
  if (existsSync(join(dir,'panes.json'))) {
    const ok=await evaluate(`(()=>{
      const panels=[...document.querySelectorAll('article')];
      return panels.length===6 && panels.filter(card=>card.querySelectorAll("svg:nth-of-type(2) circle").length===6).length===2 && panels.every(card=>
        card.querySelectorAll('svg:first-of-type circle').length===4 && card.textContent.includes('Impulse')
        && card.textContent.includes('Point') && !card.innerHTML.includes('NaN'));
    })()`);
    if(!ok)throw Error('Check glazing sample cards');
    await capture('panes');
    break recording;
  }
  if (existsSync(join(dir,'rebound.json'))) {
    const valid=await evaluate(`(()=>{
      const select=(id,value)=>{
        const el=document.getElementById(id);
        el.value=value;
        el.dispatchEvent(new Event('change'));
      };
      for (const pressure of ['volume','spatial']) {
        select('pressure',pressure);
        for (const speed of [0,1]) {
          select('speed',speed);
          document.getElementById('peak').click();
          const peak=document.querySelector('article:last-child .distance').textContent;
          if(peak!==['1.667 mm','2.000 mm'][speed])return false;
        }
      }
      return document.querySelector('article:last-child h2').textContent==='Spatial pressure';
    })()`);
    if(!valid)throw Error('Check both speeds and pressure laws against free recoil');
    await capture('rebound');
    break recording;
  }
  if (existsSync(join(dir,'follow.json'))) {
    const valid=await evaluate(`(()=>{
      if(data.runs.length!==4)return false;
      for(let i=3;i>=0;i--){
        $('case').selectedIndex=i;
        $('case').dispatchEvent(new Event('change'));
        const r=run(),hit=r.frames.find(f=>f.hits.length);
        if(hit && (+$('step').value!==hit.step || !$('hits').textContent.startsWith(hit.hits.length+' offset')))return false;
        const head=r.frames.find(f=>f.front_hits.length);
        if($('front').disabled!==!head || $('cross').disabled!==!hit)return false;
        if(head){
          $('front').click();
          if(+$('step').value!==head.step || !$('hits').textContent.includes(head.front_hits.length+' at front'))return false;
        }
        $('impact').click();
        if($('prediction').textContent!==$('measured').textContent || +$('step').value!==r.first)return false;
        if(!$('model').textContent.includes(data.pressed?'V8-13':data.moving?'V8-2':'V8-1'))return false;
        const gains=r.frames.map((f,j)=>j?f.work-r.frames[j-1].work:0);
        const largest=Math.max(...gains);
        if(largest>0){
          $('gain').click();
          if(+$('step').value!==gains.indexOf(largest)||!$('delta').textContent.includes(largest.toFixed(5)))return false;
        }
        const groups=r.frames[+$('step').value].groups;
        if($('zone').disabled!==!groups.length)return false;
        if(groups.length){
          if($('zone').options.length!==groups.length)return false;
          if(groups[+$('zone').value].work!==Math.max(...groups.map(g=>g.work)))return false;
          for(const index of [0,groups.length-1]){
            $('zone').value=String(index);
            $('zone').dispatchEvent(new Event('change'));
            if(!$('increment').textContent.includes(groups[index].work.toFixed(5)))return false;
          }
        }
        seek(0);
        if(!$('zone').disabled || $('increment').textContent)return false;
        seek(36);
        if(!(parseFloat($('extra').textContent)>1))return false;
        crossing();
      }
      return true;
    })()`);
    if(!valid)throw Error('Check the additional rear impact, offset witnesses and change in rear set');
    await capture('rear-impact');
    await evaluate("$('gain').click()");
    await capture('peak-work');
    if(await evaluate("!$('front').disabled")){
      await evaluate("$('front').click()");
      await capture('front-crossing');
    }
    break recording;
  }
  if (existsSync(join(dir,'opening.json'))) {
    const valid=await evaluate(`(()=>{
      const el=id=>document.getElementById(id);
      const frame=()=>el('scene').toDataURL();
      el('start').click();
      const initial=frame();
      el('hit').click();
      if(el('time').textContent!=='2.0 ms' || !(parseFloat(el('load').textContent)>0))return false;
      el('end').click();
      return initial!==frame() && el('time').textContent==='12.0 ms' &&
        el('diff').textContent==='0' && el('cross').textContent==='0' &&
        ['left','right'].every(k=>/[1-9][0-9]* yielded/.test(el(k).textContent));
    })()`);
    if(!valid)throw Error('Check first contact, both yielded beam sets and the isolated comparison');
    await capture('opening');
    break recording;
  }
  if (existsSync(join(dir,'weighted.json'))) {
    const paired=join(dir,'paired.json');
    const measurements=existsSync(paired)?JSON.parse(readFileSync(paired,'utf8')):null;
    const valid=await evaluate(`(()=>{
      const lane=document.getElementById('lane');
      const dots=()=>[...document.querySelectorAll('.tip')].map(p=>['cx','cy'].map(k=>Number(p.getAttribute(k))));
      if(lane.options.length!==4)return false;
      for(let i=3;i>=0;i--){
        lane.selectedIndex=i;
        lane.dispatchEvent(new Event('change'));
        document.getElementById('start').click();
        const [a,b]=dots();
        if(a[0]!==b[0] || a[1]!==b[1])return false;
        document.getElementById('end').click();
        const [stock,trial]=dots();
        if(!(stock[0]>a[0] && trial[1]<b[1] && trial[0]<stock[0]))return false;
        if(!document.querySelector('#weighted strong').textContent.includes('outside'))return false;
      }
      const trial=document.getElementById('trial');
      const measured=${JSON.stringify(measurements)};
      if(measured){
        if(!trial || trial.options.length!==4 || measured.length!==4)return false;
        if(getComputedStyle(trial).color===getComputedStyle(trial).backgroundColor)return false;
        for(let i=3;i>=0;i--){
          trial.selectedIndex=i;
          trial.dispatchEvent(new Event('change'));
          const r=measured[i], nodes=document.querySelectorAll('#events circle');
          if(nodes.length!==2 || r.hits.length!==2 || r.reverse!==(i%2===1))return false;
          for(const [j,hit] of r.hits.entries()){
            if(hit.gap<=0 || Math.abs(nodes[j].parentNode.transform.baseVal[0].matrix.e-(40+480*hit.time/0.0005))>1e-4)return false;
          }
          const text=document.getElementById('delta').textContent;
          if(!text.includes((1e6*(r.alone-r.hits[1].impulse)).toFixed(2)+' µN·s less')
            || !text.includes((r.error*1e6).toFixed(3)+' µN·s'))return false;
        }
      }
      return document.getElementById('time').textContent==='3.0 ms'
        && document.getElementById('work').textContent.includes('nN·s');
    })()`);
    if(!valid)throw Error('Check the four measured glass sections and probe trajectories');
    await capture('windscreen');
    break recording;
  }
  if (existsSync(join(dir,'spatial.json'))) {
    const valid=await evaluate(`(()=>{
      const pick=t=>document.querySelector('[data-ms="'+t+'"]').click();
      const heights=()=>document.getElementById('edge').getAttribute('d').slice(1).split('L').map(p=>Number(p.split(',')[1]));
      pick(1);
      const [left,right]=heights();
      pick(3000);
      const [a,b]=heights();
      const load=parseFloat(document.getElementById('reaction').textContent);
      pick(100);
      return left>200 && right<200 && Math.abs(a-b)<0.01 && a>200 &&
        Math.abs(load-866.4192)<0.1 && document.getElementById('time').textContent==='100 ms' &&
        document.getElementById('curve').getTotalLength()>900 &&
        document.querySelectorAll('article').length===4;
    })()`);
    if(!valid)throw Error('Check the tilted release, supported weight and late settlement');
    await capture('rocking');
    break recording;
  }
  if (existsSync(join(dir,'taps.json'))) {
    const valid=await evaluate(`(()=>{
      const click=id=>document.getElementById(id).click();
      const heights=()=>[...document.querySelectorAll('circle')].map(c=>Number(c.getAttribute('cy')));
      click('start');
      const before=heights();
      click('touch');
      const touch=heights();
      click('end');
      const after=heights();
      return touch.length===4 && touch.every((y,i)=>before[i]<y && Math.abs(y-165)<0.001)
        && after.slice(0,3).every(y=>y<165) && after[3]>165
        && document.querySelector('tbody tr:last-child td:last-child').textContent==='1.1429'
        && document.querySelector('article:last-child tbody tr:last-child td:last-child').textContent==='0.0000';
    })()`);
    if(!valid)throw Error('Check pane contact, recoil and impulse readouts');
    await capture('taps');
    break recording;
  }
  if (existsSync(join(dir,'reload.json'))) {
    const valid=await evaluate(`(()=>{
      const el=id=>document.getElementById(id);
      const steps=[...document.querySelectorAll('#steps button:not(#play)')];
      if(steps.length<2)return false;
      for(const button of steps){
        button.click();
        const points=[...el('map').children];
        if(!points.length||button.getAttribute('aria-pressed')!=='true')return false;
        for(const dot of points){
          dot.focus();
          if(!el('selected').textContent.startsWith(dot.dataset.name+' · '))return false;
        }
        if(el('speed').rows.length!==4||el('work').rows.length!==3)return false;
      }
      steps.at(-1).click();
      return !document.body.textContent.includes('NaN');
    })()`);
    if(!valid)throw Error('Check reload playback and point selection');
    await capture('reload');
    break recording;
  }
  if (existsSync(join(dir,'strikes.json'))) {
    for (const lane of [0,1,2]) {
      const valid=await evaluate(`(()=>{
        const el=id=>document.getElementById(id);
        const labels=()=>Array.from(document.querySelectorAll('section header strong'),n=>n.textContent);
        el('lane').selectedIndex=${lane};
        el('lane').dispatchEvent(new Event('change'));
        el('release').click();
        if(labels().join('/')!=='Released/Released')return false;
        if(el('strike').disabled!==(${lane}===2))return false;
        document.querySelector('[data-k="180"]').click();
        const end=labels();
        if(end[0]!=='Through'||(${lane}===2?end[1]!=='Through':!end[1].startsWith('Contact at ')))return false;
        el('strike').click();
        return document.querySelectorAll('section svg circle').length>20 &&
          !/NaN|Infinity|undefined/.test(document.body.innerText) &&
          (${lane}===2||+el('time').value>160 && +el('time').value<180);
      })()`);
      if(!valid)throw Error('Second strike playback, lane '+lane);
      if(lane)await capture('glass-lane-'+lane);
    }
    break recording;
  }
  if (existsSync(join(dir,'two_buildings.json'))) {
    for (let i=0;i<5;i++) {
      const valid=await evaluate(`(()=>{
        const el=id=>document.getElementById(id), select=el('scene');
        select.selectedIndex=${i}; select.dispatchEvent(new Event('change'));
        const transfer=${i}===0||${i}===2;
        if(el('touch').disabled===transfer || el('break').disabled===transfer ||
           el('release').disabled!==(${i}===4))return false;
        el('start').click();
        if(+el('frame').value!==0)return false;
        if(transfer){
          const indices=['release','touch','break'].map(id=>{
            el(id).click();return +el('frame').value;
          });
          if(!indices.every((x,j)=>x>(indices[j-1]||0)))return false;
        }
        el('end').click();
        return document.querySelectorAll('#side polygon').length===40 &&
          document.querySelectorAll('#plan polygon').length===8 &&
          el('note').textContent.includes(transfer?'landing is clear':'blocks the route') &&
          !/NaN|Infinity|undefined/.test(document.body.innerText);
      })()`);
      if(!valid)throw Error('Two-building transfer or clearance replay '+i);
      if(i===0||i===1)await capture('street-route-'+i);
      if(i===0){
        await evaluate("document.querySelector('#touch').click()");
        await capture('street-contact');
      }
    }
    break recording;
  }
  if (existsSync(join(dir,'spread.json'))) {
    for(const i of [0,2,4]){
      const valid=await evaluate(`(()=>{
        const mode=document.querySelector('#level');
        mode.value=${i};mode.dispatchEvent(new Event('change'));
        const hit=document.querySelector('#hit');
        hit.click();
        return document.querySelectorAll('section svg').length===(${i}===4?1:2)
          && hit.disabled===(${i}===4)
          && (${i}===4 || document.querySelector('#note').textContent.includes('just hit'));
      })()`);
      if(!valid)throw Error('Cross-building contact replay '+i);
      await capture('spread-'+i);
      await evaluate("document.querySelector('#finish').click()");
      if(!i)await capture('spread-route');
    }
    break recording;
  }
  if (existsSync(join(dir,'panel.json'))) {
    for (let i=0;i<4;i++){
      const valid=await evaluate(`(()=>{
        trial.selectedIndex=${i};trial.dispatchEvent(new Event('change'));
        el('impact').click();
        if(+time.value!==1 || el('break').disabled!==[true,false,false,true][${i}])return false;
        el('break').click();
        if(!el('break').disabled && +time.value<=1)return false;
        el('overlay').click();el('overlay').click();el('end').click();
        return +time.value===1000 && parseInt(el('summary').textContent)===[4,0,1,4][${i}];
      })()`);
      if(!valid)throw Error('Wrong panel attachment history '+i);
      await capture('panel-'+i);
    }
    break recording;
  }
  if (existsSync(join(dir,'corner_mounts.json'))) {
    for(let i=0;i<14;i++){
      const valid=await evaluate(`(()=>{
        el('case').selectedIndex=${i};el('case').dispatchEvent(new Event('change'));
        const stages=[...el('stages').children];
        for(const camera of [1,2,0]){
          el('camera').selectedIndex=camera;el('camera').dispatchEvent(new Event('change'));
          for(const stage of stages){
            stage.click();
            if(!document.querySelector('svg').children.length || !el('status').textContent.includes('tensile links released'))return false;
          }
        }
        return el('case').selectedIndex===${i} && el('summary').textContent.length>0
          && +step.value===+step.max && +step.max>0;
      })()`);
      if(!valid)throw Error('Incomplete front corner trial '+i);
      if([3,5,7,9,13].includes(i))await capture('corner-'+i);
    }
    break recording;
  }
  if (existsSync(join(dir,'bumper_mounts.json'))) {
    for(let i=0;i<6;i++){
      const status=await evaluate(`(()=>{
        const mode=document.querySelector('#case'),step=document.querySelector('#step');
        mode.selectedIndex=${i};mode.dispatchEvent(new Event('change'));
        step.value=400;step.dispatchEvent(new Event('input'));
        return document.querySelector('#status').textContent;
      })()`);
      if(!status.includes('tensile links live')||(i===5&&!status.startsWith('0 tensile links live · 12 faces')))
        throw Error('Bumper replay '+status);
      if([0,3,5].includes(i))await capture('bumper-'+i);
    }
    break recording;
  }
  if (existsSync(join(dir,'sedan.json'))) {
    const counts=await evaluate('report.rows.map(row=>2*row.cars.length)');
    if(counts.length<6)throw Error('Missing sedan trials');
    for (let i=0;i<counts.length;i++){
      const rows=await evaluate(`(()=>{
        trial.value=${i}; time.value=300; trial.dispatchEvent(new Event('change'));
        return el('current').rows.length;
      })()`);
      if(rows!==counts[i])throw Error('Missing rail gauges');
      if(!await evaluate(`(()=>{
        const z=report.rows[trial.value].audit?.phases?.zones;
        if(!z)return true;
        for(const key of ['loss','gain']){
          const step=z[key+'_step'];
          if(el(key).disabled!==(step===null))return false;
          if(step!==null){
            el(key).click();
            if(+time.value!==step||!el('stepWork').textContent.includes(runs[trial.value].frames[step].response.zones.toFixed(3)+' J'))return false;
          }
        }
        time.value=300;time.dispatchEvent(new Event('input'));return true;
      })()`))throw Error('Contact phase controls');
      if(i<2)await capture('sedan-'+i);
    }
    if(counts.length>6){
      if(!await evaluate(`(()=>{
        trial.value=1;trial.dispatchEvent(new Event('change'));el('later').click();
        return +time.value===1500 && !el('ledger').hidden && el('tail').rows.length===3;
      })()`))throw Error('Missing post-crash separation data');
      await capture('sedan-late');
    }
    const peaks=await evaluate(`Array.from(document.querySelectorAll('#compare button'),(b,i)=>{
      b.click();
      const v=document.querySelectorAll('#compare output')[i].value;
      return v===mm(report.rows[i?1:0].cars[i===2?1:0].rail.peak)
        &&!el('comparison').hidden;
    })`);
    if(peaks.length!==3||!peaks.every(Boolean))throw Error('Peak gauges disagree with measurements');
    await capture('sedan-peaks');
    break recording;
  }
  if (existsSync(join(dir,'kit_mounts.json'))) {
    for(const i of [0,1])for(const j of [0,1,2]){
      const state=await evaluate(`(()=>{
        el('side').selectedIndex=${i}; el('mode').selectedIndex=${j};
        el('mode').dispatchEvent(new Event('change')); el('end').click();
        return el('status').textContent;
      })()`);
      if(!state.includes('links live')||(j===0&&!state.includes('11/11')))throw Error(state);
      if(!i)await capture('kit-'+j);
    }
    break recording;
  }
  if (existsSync(join(dir,'storeys.json'))) {
    for (const button of ['cut','upper','lower','base','finish','lean']){
      const count=await evaluate(`(()=>{
        if('${button}'==='lean'){
          $('#mode').value='lean';$('#mode').dispatchEvent(new Event('change'));
        }else $('#${button}').click();
        return document.querySelectorAll('section svg').length;
      })()`);
      if(count!==(button==='lean'?2:3))throw Error('Missing floor views '+count);
      await capture('storeys-'+button);
    }
    break recording;
  }
  if (existsSync(join(dir,'lintel-review.json'))) {
    const count=await evaluate('runs.length');
    for(let i=0;i<count;i++)for(const t of [600,2800]){
      const valid=await evaluate(`(()=>{
        $('#choices').children[${i}].click();
        const b=$('#cross${t}');
        b.click();
        const r=runs[selected].passages[${t===600?0:1}];
        const f=runs[selected].frames[+range.value];
        if(selected!==${i} || $('output').textContent!==f.step+' ms')return false;
        if(r.state==='blocked')return r.step===f.step && $('#result').textContent.startsWith('Blocked');
        if(!r.open)return b.textContent.includes('Route occupied') && f.blocked[Number(runs[selected].lane>0)].length>0;
        return f.step===r.start+200 && $('#result').textContent.toLowerCase().startsWith(r.state);
      })()`);
      if(!valid)throw Error('Check the diagnostic crossing and obstruction time');
      await capture('lintel-'+i+'-'+t);
    }
    break recording;
  }
  if (existsSync(join(dir,'walk.json'))) {
    const states=await evaluate('runs.map(r=>r.passages.map(p=>p.state))');
    if(states.length!==8)throw Error('Missing wall variants');
    for(let i=0;i<states.length;i++)for(const t of [600,2800]){
      const result=await evaluate(`(()=>{
        $('#choices').children[${i}].click(); $('#cross${t}').click();
        return $('#result').textContent;
      })()`);
      if(!result.toLowerCase().startsWith(states[i][+(t===2800)]))throw Error('Unexpected player state '+result);
      await capture('walk-'+i+'-'+t);
      if(t===2800){
        const overlap=await evaluate(`(()=>{
          if(!$('#peakPair').hidden){
            $('#peakPair').click();
            if(!$('#result').textContent.includes('Largest sampled overlap') ||
               !$('#rear').textContent.endsWith('mm overlap'))throw Error('Missing peak overlap');
            $('#start').click();
            if(!$('#rear').textContent.includes('mm'))throw Error('Pair lost while scrubbing');
            $('#peakPair').click();
          }
          if($('#overlap').hidden)return false;
          $('#overlap').click();
          if(!$('#result').textContent.includes('inside loose block'))throw Error('Missing overlap measurement');
          return true;
        })()`);
        if(overlap)await capture('overlap-'+i);
      }
    }
    break recording;
  }
  if (existsSync(join(dir,'crush.json'))) {
    for(const i of [0,1,2,3,4,5,6,7,8,9,10,11]){
      const state=await evaluate(`(()=>{
        trial.selectedIndex=${i};trial.dispatchEvent(new Event('change'));
        el('peak').click();const peak=+time.value;
        el('final').click();const end=+time.value;
        el('peak').click();
        return [peak,end,el('result').textContent,trial.options.length];
      })()`);
      if(!(state[0]>0&&state[0]<400&&state[1]===400&&state[3]===12) || /NaN/.test(state[2]))
        throw Error('Missing crush trace '+state);
      if([0,4,8].includes(i))await capture('crush-'+i);
    }
    break recording;
  }
  if (existsSync(join(dir,'attachments.json'))) {
    for(const i of [0,1]){
      const phases=await evaluate(`(()=>{
        const d=el('direction');d.selectedIndex=${i};d.dispatchEvent(new Event('change'));
        return Array.from(el('stages').children,b=>{b.click();return el('phase').textContent});
      })()`);
      if(phases.length!==8 || !phases[5].includes('Bolts released') || phases[7]!=='Free flight')
        throw Error('Missing attachment stages '+phases);
      for(const j of [2,3,7]){
        await evaluate(`el('stages').children[${j}].click()`);
        await capture('attachments-'+i+'-'+j);
      }
    }
    break recording;
  }
  if (existsSync(join(dir,'landing.json'))) {
    for(const i of [0,1]){
      for(const button of ['hit','event','finish']){
        const text=await evaluate(`(()=>{
          $('#size').value=${i}; $('#size').dispatchEvent(new Event('change'));
          $('#${button}').click();
          return $('output').textContent+' '+$('#note').textContent;
        })()`);
        if(!text.includes(button==='hit'?(i?'159.65':'201.94'):(i?'160.00':'202.26')))
          throw Error('Bad landing event '+text);
        await capture('landing-'+i+'-'+button);
      }
    }
    break recording;
  }
  if (existsSync(join(dir,'bays.json'))) {
    for(const [button,size,side] of [['start',0,0],['sag',0,0],['event',0,0],['finish',0,0],['finish',1,1]]){
      const read=await evaluate(`(()=>{
        $('#size').value=${size}; $('#side').value=${side}; choose();
        $('#${button}').click();
        return [...document.querySelectorAll('article')].map(el=>el.textContent)
      })()`);
      const mass=size?48:32, cut=['event','finish'].includes(button);
      if(read.length!==3 || read.some((label,i)=>!label.includes((i===2&&cut?mass:2*mass)+' kg held')) ||
          (button==='sag'&&!read[2].includes('155.5 nm')) ||
          (button==='finish'&&!read[2].includes('176.643 mm')))throw Error('Bad bay display '+read);
      await capture('bays-'+button+(side?'-mirror':''));
    }
    break recording;
  }
  if (existsSync(join(dir,'lanes.json'))) {
    for (const [i,button,state,name] of [
      [6,'start','Both paths blocked','start'],[6,'break','Partial support loss','first'],
      [6,'end','One path open','local'],[7,'end','One path open','mirror'],
      [4,'end','Both paths open','collapse'],[2,'end','Both paths blocked','obstructed']
    ]) {
      const result=await evaluate(`(()=>{
        const choices=document.querySelectorAll('#choices button');
        if(choices.length!==8)throw Error('Missing wall controls');
        choices[${i}].click();
        document.querySelector('#${button}').click();
        return document.querySelector('#result').textContent;
      })()`);
      if(button==='break'){
        if(!await evaluate("document.querySelector('output').textContent !== '0 ms' && !document.querySelector('#support').textContent.startsWith('0 ')"))
          throw Error('Missing break in wall');
      }else if(!result.includes(state))throw Error('Unexpected wall state '+result);
      await capture('wall-'+name);
    }
    break recording;
  }
  if (existsSync(join(dir,'withdrawal.json'))) {
    const sweep=existsSync(join(dir,'sweep.json'));
    if(sweep && !await evaluate('!!run.sweep && !document.querySelector("#proof").hidden && run.sweep.upper_m>0 && run.sweep.upper_m<=.001 && run.sweep.steps===run.sweep.settle+2000'))
      throw Error('Missing loaded bumper verification');
    for(const button of ['start','finish']){
      const gaps=await evaluate(`(()=>{
        document.querySelector('#${button}').click();
        return [...document.querySelectorAll('header b')].map(b=>Number(b.textContent.split(' ')[1]));
      })()`);
      if(gaps.length!==2||!(button==='start'?gaps[0]===gaps[1]&&gaps[0]>0&&(sweep||gaps[0]<=1):gaps[0]>gaps[1]+1))
        throw Error('Wrong withdrawal comparison '+gaps);
      await capture('withdrawal-'+button);
    }
    if(!await evaluate(`(()=>{
      for(const k of ['0','1','both']){
        const button=document.querySelector('[data-focus="'+k+'"]');
        button.click();
        if(button.getAttribute('aria-pressed')!=='true')return false;
      }
      return true;
    })()`))throw Error('Cannot focus on a sedan');
    for(const button of ['start','finish']){
      if(!await evaluate(`(()=>{
        document.querySelector('#${button}').click();
        document.querySelector('[data-focus="nose"]').click();
        return document.querySelector('#skin').getAttribute('aria-pressed')==='true' &&
          [...document.querySelectorAll('header b')].every(b=>b.textContent.includes('crossing pairs'));
      })()`))throw Error('Missing offset surface comparison');
      await capture('bumpers-'+button);
    }
    break recording;
  }
  if (existsSync(join(dir,'release.json'))) {
    for(const [button,states] of [['start','Held,Held,Held'],['event','Broken,Held,Held'],['finish','Broken,Held,Held']]){
      const visible=await evaluate(`document.getElementById("${button}").click();
        Array.from(document.querySelectorAll('article .state'),s=>s.textContent).join(',')`);
      if(visible!==states) throw Error('Unexpected supports after '+button+': '+visible);
      await capture('support-'+button);
    }
    break recording;
  }
  console.log(await evaluate('document.querySelector("#summary").textContent'));
  if(webgpu && !await evaluate('typeof SpecimenSurface!=="undefined"'))
    throw Error('This recording has no WebGPU surface');
  if (await evaluate('typeof SpecimenSurface!=="undefined"')) {
    await evaluate('SpecimenSurface.ready.then(()=>true)');
    const status=await evaluate('[SpecimenSurface.error,!!SpecimenSurface.gpu,$("#error").textContent]');
    console.log(webgpu?"Checking WebGPU surface":"Checking software preview");
    if(status[0]||webgpu!==status[1])throw Error(status[0]||'Requested renderer unavailable');
    if(webgpu){
      const info=await evaluate(`(()=>{
        const a=SpecimenSurface.gpu.adapterInfo;
        return a && [a.vendor,a.architecture,a.description,a.isFallbackAdapter];
      })()`);
      console.log('Replay adapter [vendor, architecture, description, fallback]',info);
      if(hardware&&(!info?.[0]||info[3]!==false||
          /swiftshader|llvmpipe|software/i.test(info.join(' '))))
        throw Error('Could not verify a hardware replay adapter');
    }
    if(process.env.RUBBLE_LAB_DIAGNOSTIC==='1'){
      if(await evaluate("data.cases.some(c=>c.scene.name==='Uniform sheet · hard left')")){
        console.log(await evaluate(`(()=>{
          choose(data.cases.findIndex(c=>c.scene.name==='Uniform sheet · hard left'));
          setMode('engineering');
          const largest=milestones.find(m=>m.label==='Largest loss');
          const zone=milestones.find(m=>m.label==='First rigid zone');
          const {frames}=scene;
          if(frames[0].contact){
            if(frames.some((f,j)=>f.step!==j||!Number.isFinite(f.contact.work_j)))throw Error('Contact trace incomplete');
            for(const [j,f] of frames.entries()){
              const row=f.contact.loss;
              if(!row)continue;
              // Reconstruct the incoming velocity from the two preceding
              // poses. Later impulses can change the outgoing velocity.
              const {normal,weights,ids,nodes,split}=row;
              if(j<2||ids.length!==4||![1,2,3].includes(split)||
                 ids.some((i,k)=>i!==nodes[k][0]*49+nodes[k][1])||
                 !(Math.abs(Math.hypot(...normal)-1)<1e-5)||
                 ![weights.slice(0,split),weights.slice(split)].every((w,i)=>
                   Math.abs(w.reduce((a,b)=>a+b,0)-(i?1:-1))<1e-5))
                throw Error('Bad contact geometry at '+j);
              const speed=ids.reduce((v,i,k)=>v+weights[k]*normal.reduce((s,n,a)=>
                s+2000*n*(frames[j-1].positions[i][a]-frames[j-2].positions[i][a]),0),0);
              // f32 position subtraction over 0.5 ms for this metre-scale fixture.
              if(!(Math.abs(speed-row.pre)<0.0005 && row.impulse>0 && row.work<0 &&
                 Math.abs(row.work-row.impulse*(speed+row.post+row.prior)/2)<row.impulse*0.00025))
                throw Error('Bad compression work at '+j);
            }
            const delta=frames.map((f,j)=>j?f.contact.work_j-frames[j-1].contact.work_j:0);
            if(Math.min(...delta)<0){
              largest.b.click();
              if(delta[index]!==Math.min(...delta)||$('#contact').hidden||!$('#stepWork').textContent.includes('J'))
                throw Error('Wrong contact loss event');
              const hit=frames[index].contact.loss;
              if(hit&&($('#pairWork').hidden||!$('#pairWork').textContent.includes(fmt(hit.impulse)+' N·s')))
                throw Error('Wrong compression loss marker');
            }
            if(frames.some(f=>f.contact.zones)){
              zone.b.click();
              if(index!==frames.findIndex(f=>f.contact.zones)||!$('#zones').classList.contains('warn'))
                throw Error('Wrong zone marker');
            }
            const last=frames.at(-1).contact.work_j;
            if(Math.abs(last-scene.checks.find(c=>c.label==='Total contact work').value)>1e-4)
              throw Error('Trace does not match final contact ledger');
          }
          return [scene.scene.name,scene.frames[index].step,$('#reading').textContent];
        })()`));
        if(await evaluate("milestones.some(m=>m.label==='Largest loss')")){
          await evaluate("milestones.find(m=>m.label==='Largest loss').b.click()");
          await capture('hard-left-loss');
        }
        if(await evaluate("milestones.some(m=>m.label==='Lip released')")){
          await evaluate(`(()=>{
            const first=milestones.find(m=>m.label==='Lip released');
            first.b.click();
            const patch=scene.frames[index].sheet, before=scene.frames[index-1].sheet;
            if(index!==first.j || !patch.sectors?.length || before.sectors?.length ||
               patch.sectors.some(s=>s.triangles.length!==6) ||
               Math.abs(patch.kept_mm2-before.kept_mm2)>.2 ||
               Math.abs(patch.contact_mm2-before.contact_mm2)>.2)
              throw Error('First released lip lost material or contact coverage');
          })()`);
          await capture('hard-left-first-lip');
        }
        await evaluate(`(()=>{
          seek(0);
          if(!$('#pairWork').hidden)throw Error('Stale compression loss marker');
          const first=milestones.find(m=>m.label==='Area lost');
          seek(first?.j??scene.frames.length-1);
        })()`);
        for(const label of ['Hard left','Hard right','Light right','Light left']){
          console.log(await evaluate(`(()=>{
            const step=scene.frames[index].step;
            [...document.querySelectorAll('#seamShots button')].find(b=>b.textContent==='${label}').click();
            if(scene.frames[index].step!==step || scene.scene.name!=='Uniform sheet · ${label.toLowerCase()}' ||
               !guide || $('#result').classList.contains('failed')===pass(scene))throw Error('Wrong uniform comparison');
            return [scene.scene.name,step,$('#reading').textContent];
          })()`));
          await capture(label.toLowerCase().replace(' ','-'));
          if(webgpu && !await evaluate('!!SpecimenSurface.gpu && !SpecimenSurface.error'))
            throw Error('Lost WebGPU surface during sheet comparison');
        }
        break recording;
      }
      const rim=await evaluate("data.cases.some(c=>c.scene.name==='Wall punch · left rim')");
      for(const name of rim?['Left rim','Right rim','Punch alone']:['Glazing']){
        const message=await evaluate(`(()=>{
          setMode('engineering');
          if(${rim}){
            if('${name}'==='Left rim')seek(110);
            const step=scene.frames[index].step;
            [...document.querySelectorAll('#seamShots button')].find(b=>b.textContent==='${name}').click();
            if(scene.frames[index].step!==step)throw Error('Step changed');
            const first=milestones.find(m=>m.label==='Outside budget');
            if(scene.checks.some(c=>c.label==='Later contact work'&&!c.pass)&&!first)throw Error('Missing first work violation');
            if(first)seek(first.j);
            else if(!pass(scene))seek(scene.frames.length-1);
          }else seek(scene.frames.length-1);
          if(!guide || SpecimenSurface.error || $('#result').classList.contains('failed')===pass(scene))
            throw Error('Unexpected diagnostic state '+scene.scene.name);
          return [scene.scene.name,$('#highlight').textContent,$('#reading').textContent];
        })()`);
        console.log(message);
        await capture(name.toLowerCase().replace(' ','-'));
        if(webgpu && !await evaluate('!!SpecimenSurface.gpu && !SpecimenSurface.error'))
          throw Error('Lost WebGPU surface during diagnostic capture');
      }
      break recording;
    }
    if(await evaluate('!!data.alternate')){
      for(const mode of ['realistic','engineering','beams']){
        await evaluate(`(()=>{
          setMode('${mode}');
          choose(data.cases.findIndex(c=>c.scene.name==='Tether · held'));
          seek(milestones.find(m=>m.label==='Peak').j);
          if($('#action').textContent!=='Connected'||scene.frames[index].broken.length)throw Error('Missing control');
        })()`);
        if(mode==='realistic')await capture('paired-held');
        await evaluate(`(()=>{
          choose(data.cases.findIndex(c=>c.scene.name==='Tether · released'));
          const at=scene.frames.findIndex(f=>f.broken.length);
          if(at<=0)throw Error('Missing release');
          seek(at+16);
          const buttons=document.querySelectorAll('#solvers button');
          const pose=()=>JSON.stringify([index,scene.scene.name,yaw,pitch,center,radius,scale]);
          const saved=pose();
          for(const b of [buttons[0],buttons[1],buttons[0],buttons[1]]){
            b.click();
            if(saved!==pose()||data.backend!==b.textContent||!pass(scene)||$('#action').textContent!=='Released'||!$('#plotKey').textContent.includes('prediction'))
              throw Error('Solver switch changed the view or lost the observation');
          }
          if(SpecimenSurface.error)throw Error(SpecimenSurface.error);
        })()`);
        await capture('paired-'+mode);
      }
      break recording;
    }
    await evaluate(`seek(milestones.find(m=>m.label==='Peak').j);
      window.pose=()=>JSON.stringify([index,yaw,pitch,scale,center,$('#gain').value,scene.frames[index]]);
      window.before=pose();`);
    for(const mode of ['realistic','engineering','beams']){
      await evaluate(`document.querySelector('[data-mode="${mode}"]').click();
        if(mode!=='${mode}'||pose()!==before)throw Error('View switch changed sample or camera');`);
      await capture(mode);
    }
    const initError=await evaluate('SpecimenSurface.error');
    if(initError)throw Error(initError);
    if(webgpu)console.log(await evaluate(`(async()=>{
      const out=await SpecimenSurface.gpu.read(),{v}=SpecimenSurface.mesh;
      let err=0,n=0;
      for(let i=0;i<v.vertexCount;i++){
        const p=out.slice(i*8,i*8+3);
        if(!p.every(Number.isFinite))throw Error('Invalid vertex '+i);
        if(!v.smooth[i]||v.bindCoords[3*i]!==0||v.bindCoords[3*i+1]!==0)continue;
        n++;
        const node=SpecimenSurface.points[v.bindNodes[3*i]];
        err=Math.max(err,Math.hypot(...p.map((x,j)=>x-node[j])));
      }
      if(!n||err>1e-5)throw Error('Wall skin failed '+n+' anchors, error '+err);
      return {anchors:n,maxErrorM:err};
    })()`));
    // Check every change of topology, including when scrubbing backwards.
    console.log(await evaluate(`(()=>{
      let count=0;
      for(const c of data.cases){
        let last;
        for(const f of c.frames){
          const key=JSON.stringify([f.broken,f.slack]);
          if(key===last)continue;
          last=key;count++;
          const {v,pose,faces}=SpecimenSurface.geometry(c,f);
          const points=pose(f.positions);
          if(v.bindNodes.some(n=>n>=points.length)||v.indices.some(i=>i>=v.vertexCount)||
             !SpecimenSurface.vertices(v,points).every(p=>p.every(Number.isFinite)))
            throw Error('Invalid binding in '+c.scene.name);
          for(const id of f.broken){
            const [a,b]=c.links[id];
            if(faces.some(t=>t.includes(a)&&t.includes(b)))throw Error('Bridged break in '+c.scene.name);
          }
        }
      }
      const seam=data.cases.find(c=>c.scene.name==='Tear · open seam');
      if(seam){
        const counts=[0,-1,0].map(i=>{choose(data.cases.indexOf(seam));setMode('realistic');
          seek(i===0?0:seam.frames.length-1);return SpecimenSurface.mesh.faces.length});
        if(counts.join()!=='6,4,6')throw Error('Seam topology '+counts);
      }
      return {topologies:count};
    })()`));
    // Use the viewer's own canvases at the same instant for the comparison.
    // Also check start and end after each model change, including broken seams.
    const sample = async (name,rows,w,h,columns,framing=null) => {
      const png=await evaluate(`(async()=>{
        const items=${JSON.stringify(rows)},w=${w},h=${h},columns=${columns};
        const framing=${JSON.stringify(framing)},rest=$('#rest').checked;
        if(framing)$('#rest').checked=false;
        const board=document.createElement('canvas');
        board.width=w*columns;board.height=(h+44)*Math.ceil(items.length/columns);
        const g=board.getContext('2d');
        g.fillStyle='#10272e';g.fillRect(0,0,board.width,board.height);
        const stage=$('#view'),original=stage.style.cssText;
        stage.style.width=w+'px';stage.style.height=h+'px';
        let i=0;
        for(const [title,exp,at,view] of items){
          const old=exp==='Earlier seam';
          const id=data.cases.findIndex(c=>c.scene.name===(old?'Tear · open seam':exp));
          if(id<0)throw Error(exp);
          if(old||scene!==data.cases[id]||i===0){setMode('beams');choose(id,old)}
          setMode(view);
          const sample=typeof at==='number'?at:milestones.find(m=>m.label===at)?.j;
          if(sample===undefined)throw Error('Missing event '+exp+' '+at);
          if(framing){
            yaw=framing.yaw||0;pitch=framing.pitch;scale=1;center=[0,0,framing.z];
            radius=Math.min(w,h)*.37*framing.span/w;
          }
          seek(sample);
          if(view!=='beams'){
            const {v}=SpecimenSurface.mesh;
            if(!v.vertexCount||!SpecimenSurface.points.flat().every(Number.isFinite))throw Error('Invalid mesh '+exp);
            if(SpecimenSurface.gpu){
              const out=await SpecimenSurface.gpu.read();
              if(out.length!==v.vertexCount*8||!out.every((x,i)=>i%4===3||Number.isFinite(x)))throw Error('Invalid output '+exp);
            }
            if(SpecimenSurface.error)throw Error(exp+' '+SpecimenSurface.error);
          }
          const left=i%columns*w,top=Math.floor(i/columns)*(h+44);
          g.fillStyle='#b0f5e6';g.font='600 '+(w<355?13:18)+'px system-ui';g.fillText(title,left+14,top+28);
          g.drawImage(stage,left+1,top+44,w-2,h);i++;
        }
        $('#rest').checked=rest;stage.style.cssText=original;setMode('beams');fit();
        return board.toDataURL().split(',')[1];
      })()`);
      writeFileSync(join(dir,name+'.png'),Buffer.from(png,'base64'));
      console.log(name+'.png');
    };
    await sample('modes',[['Realistic',wall,'Peak','realistic'],['Engineering',wall,'Peak','engineering'],
      ['Node-beam',wall,'Peak','beams']],580,390,3);
    const seam='Tear · open seam';
    if(await evaluate(`data.cases.some(c=>c.scene.name==='${seam}')`)){
      const j=await evaluate(`data.cases.find(c=>c.scene.name==='${seam}').frames.findIndex(f=>f.broken.length===3)`);
      if(j<1)throw Error('Seam did not fully release');
      if(await evaluate('!!data.previousSeam')){
        const shots=await evaluate('[...data.cases.filter(c=>c.frames[0].sheet),data.previousSeam]');
        for(const c of shots)checkGraph(c);
        console.log(await evaluate('('+checkSkins.toString()+')()'));
        const old=shots.at(-1),current=shots.find(c=>c.scene.name===seam);
        const stepMs=await evaluate('1000*data.step_s');
        const event=(c,n)=>c.frames.findIndex(f=>f.broken.length>=n);
        const row=(c,at,label)=>[(c===old?'Before':'After')+'  ·  '+label+'  ·  '+(c.frames[at].step*stepMs)+' ms',
          c===old?'Earlier seam':seam,at,'engineering'];
        const angle={span:1.03,pitch:.56,z:.055};
        const stages=['First break','Separated'].flatMap((label,i)=>
          [old,current].map(c=>row(c,event(c,i+2),label)));
        await sample('seam-comparison',stages,620,300,2,angle);
        await sample('seam-surface',stages.map(([title,exp,at])=>[title,exp,at,'realistic']),620,300,2,angle);
        await sample('seam-matched',[...new Set([event(old,2),event(current,3)])].flatMap(at=>
          [old,current].map(c=>row(c,at,'Matched time'))),620,300,2,angle);
        const shotNames=['Tear · left lip',seam,'Tear · right lip'];
        const hitStep=shots.find(c=>c.scene.name===shotNames[0]).checks.find(x=>x.label==='Impact').value;
        const arrivals=[hitStep,current.frames.at(-1).step].flatMap((step,i)=>shotNames.map((exp,k)=>{
          const c=shots.find(c=>c.scene.name===exp);
          const at=c.frames.findIndex(f=>f.step===step);
          const name=['Left lip','Gap','Right lip'][k];
          const outcome=k===1?'Passed through':Math.round(c.checks.find(x=>x.label==='Withdrawal').value)+' mm clear';
          const result=i?(c.checks.every(x=>x.pass)?outcome:name+' failed'):name;
          return [result+'  ·  '+(step*stepMs)+' ms',exp,at,'engineering'];
        }));
        await sample('lip-contact',arrivals,510,320,3,{span:1.61,pitch:1.18,z:0});
        await evaluate(`choose(data.cases.findIndex(c=>c.scene.name==='Tear · open seam'));
          seek(milestones.find(m=>m.label==='Separated').j);
          const startPose=pose();
          for(const i of [0,2,3,1]){
            document.querySelectorAll('#seamShots button')[i].click();
            if(scene.frames[index].step!==${j})throw Error('Lost tear step');
          }
          if(pose()!==startPose)throw Error('Tear comparison changed camera');`);
      }
      await sample('seam-views',[['Realistic',seam,j,'realistic'],['Engineering',seam,j,'engineering'],
        ['Node-beam',seam,j,'beams']],580,390,3,{span:1.06,pitch:.56,z:.055});
    }
    const all=await evaluate('data.cases.map(c=>c.scene.name)');
    const opening='Wall punch · opening';
    if(all.includes(opening)){
      const rig={span:1.16,pitch:.18,yaw:-1.33,z:-.16};
      await sample('wall-punch',['realistic','engineering'].flatMap(view=>
        ['Impact','Clear','End'].map(event=>[event+'  ·  '+view,opening,event,view])),520,400,3,rig);
      await sample('wall-control',[['Light strike','Wall punch · dent','End','realistic'],
        ['Opening',opening,'End','realistic'],['Contact faces',opening,'End','beams']],520,400,3,rig);
      await sample('wall-front',[['Light strike · rebound','Wall punch · dent','End','realistic'],
        ['Opening · punch behind wall',opening,'End','realistic'],['Opening · contact faces',opening,'End','engineering']],
        460,440,3,{span:.94,pitch:.12,yaw:-.55,z:0});
      await evaluate(`choose(data.cases.findIndex(c=>c.scene.name==='Wall punch · opening'));
        seek(milestones.find(m=>m.label==='Clear').j);
        const punchPose=pose();
        document.querySelector('#seamShots button').click();
        if(scene.scene.name!=='Wall punch · dent')throw Error('Missing punch control');
        document.querySelectorAll('#seamShots button')[1].click();
        if(pose()!==punchPose)throw Error('Lost punch pose');`);
    }
    if(all.includes('Warren truss')&&await evaluate('!!data.guides')){
      await sample('load-guide',[
        ['Increasing load','Warren truss',await evaluate('data.cases.find(c=>c.scene.name==="Warren truss").frames.findIndex(f=>f.step===2000)'),'realistic'],
        ['Peak sag','Warren truss','Peak','realistic'],
        ['After unloading','Warren truss','End','realistic']
      ],500,306,3);
      await evaluate(`setMode('realistic');
        const checkToggle=()=>{
          const before=pose(),hits=[];
          const ctx=$('#view').getContext('2d'),write=ctx.fillText;
          ctx.fillText=function(label,...args){hits.push(label);write.call(this,label,...args)};
          try{
            if(!$('#guideLabel').getClientRects().length)throw Error('Hidden Realistic guide');
            for(const on of [false,true]){
              hits.length=0;$('#annotate').click();
              if(guide.driver.label && hits.includes(guide.driver.label)!==on)throw Error('Load label toggle');
              if(hits.includes(guide.target.label)!==on||pose()!==before)throw Error('Target label or camera changed');
            }
          }finally{ctx.fillText=write}
        };
        checkToggle();setMode('beams');`);
    }
    if(await evaluate('!!data.cases[0].frames[0].input')){
      const examples=[
        ['truss-input','Warren truss',[[2000,'Raise',1],[4400,'Hold',1],[6800,'Lower',1],[8800,'Off',0]]],
        ['twist-input','Torsion tube',[[200,'Drive',1],[400,'Drive',1],[500,'Return',-1],[600,'Return',0]]],
        ['wall-input',wall,[[500,'Drive',1],[1100,'Hold',0],[1201,'Released',0],[-1,'Released',0]]]
      ];
      if(all.includes('Torsion tube · recovery'))
        examples.push(['springback','Torsion tube · recovery',[[460,'Hold',0],[600,'Return',-1],[701,'Released',0],[-1,'Released',0]]]);
      for(const [file,name,frames] of examples){
        await evaluate(`(()=>{
          const panel=document.createElement('section');
          panel.id='comparison';
          panel.style.cssText='position:absolute;top:0;left:0;right:0;z-index:10;background:#f2f5f5;display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:16px';
          document.body.append(panel);
          setMode('realistic');
          choose(data.cases.findIndex(c=>c.scene.name===${JSON.stringify(name)}));
          for(const [step,phase,dir] of ${JSON.stringify(frames)}){
            const j=step<0?scene.frames.length-1:scene.frames.findIndex(f=>f.step===step);
            if(j<0)throw Error('Missing sample '+step);
            seek(j);
            const input=scene.frames[index].input;
            if(input.phase!==phase || Actuation.direction(input)!==dir || $('#command').hidden)
              throw Error('Unexpected actuation at '+step);
            const detail=$('#actionDetail').textContent;
            if(phase==='Lower' && (!detail.includes('40 → 0 N over 2 s') || $('#inputValue').textContent!=='20 N down'))
              throw Error('Truss unloading should still point down at half load');
            if(phase==='Released' && ($('#inputValue').textContent!=='Free' || detail.includes('Grip reaction')))
              throw Error('Released centre still shows a grip command');
            if(input.kind==='Twist' && phase==='Return' && !dir && $('#action').textContent!=='Angle constrained')
              throw Error('A driven return must end with an angle constraint');
            const card=document.createElement('div');
            card.className='stage';panel.append(card);
            const title=document.createElement('div');
            title.style.cssText='padding:9px 15px;font-weight:600';
            title.textContent=scene.scene.name+'  /  '+$('#time').textContent;
            const info=$('#command').cloneNode(true);
            const copy=$('#view').cloneNode();
            card.append(title,info,copy);
            info.querySelector('canvas').getContext('2d').drawImage($('#commandPlot'),0,0);
            copy.style.height='auto';copy.getContext('2d').drawImage($('#view'),0,0);
          }
        })()`);
        const clip=await evaluate('document.querySelector("#comparison").getBoundingClientRect().toJSON()');
        const shot=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:true,
          clip:{x:clip.x,y:clip.y,width:clip.width,height:Math.ceil(clip.height),scale:1}});
        writeFileSync(join(dir,file+'.png'),Buffer.from(shot.data,'base64'));
        await evaluate('document.querySelector("#comparison").remove();setMode("beams")');
      }
    }
    for(const at of ['Start','End']){
      await sample('surfaces-'+at,all.map(exp=>[exp,exp,at,'realistic']),233,142,6);
    }
    const err=await evaluate('SpecimenSurface.error');
    if(err)throw Error(err);
  }
  if (await evaluate('!!data.guides')) {
    // Exercise each explanation and its linked measurement before capturing.
    await evaluate(`data.cases.forEach((c,i)=>{
      choose(i);
      if(!Number($('#rate').value) || !guide || $('#guide').hidden || !document.querySelector('tbody tr.key'))
        throw Error('Missing explanation for '+c.scene.name);
      // A check linked to the wrong end of a specimen can still be in range.
      // Compare the declared direction to the first significant recorded motion.
      const id=guide.driver.node, start=c.frames[0].positions[id];
      const motion=c.frames.map(f=>f.positions[id].map((x,k)=>x-start[k])).find(d=>Math.hypot(...d)>1e-5);
      if(guide.loadNodes){
        // The squeeze is balanced. Only gravity moves the wings until the pull.
        for(const [j,label,axis,amount] of [[80,'Squeeze',-1,2],[150,'Force off',-1,0],
            [190,'Pull apart',1,60],[300,'Force off',-1,0]]){
          seek(j);
          if(!$('#action').textContent.startsWith(label)||$('#inputValue').textContent!==amount+' N each'||
             !$('#actionDetail').textContent.includes('contact reaction')||
             Actuation.direction(c.frames[j].input)*c.frames[j].input.axis[2]!==Math.sign(amount)*axis)
            throw Error('Incorrect opposed load at step '+j);
        }
        if(c.frames.at(-1).positions[id][2]-start[2]<.022)throw Error('Missing outward travel');
      }else if(!motion || motion.reduce((sum,x,k)=>sum+x*guide.vector[k],0)<=0)
        throw Error('Check input direction for '+c.scene.name);
      seek(c.frames.length-1);
      if($('#stageName').textContent!=='End')throw Error('Wrong end event');
      if(c.scene.protocol?.kind==='Cycle'){
        if($('#recovery').hidden)throw Error('Missing recovery link');
        $('#recovery').click();
        if(scene.scene.protocol?.source!==c.scene.name)throw Error('Wrong release trial');
        const release=milestones.find(m=>m.label==='Release');
        if(!release)throw Error('Missing release event');
        seek(release.j);
        if($('#action').textContent!=='Free recovery'||$('#inputValue').textContent!=='Free'||!$('#plotKey').textContent.includes('predicted set'))throw Error('Incorrect release readout');
        seek(scene.frames.length-1);
        if($('#action').textContent!=='Residual deformation')throw Error('Missing final state');
        choose(i);
      }
      if(guide.compare){
        const name=guide.compare;
        $('#compare').click();
        if(scene.scene.name!==name)throw Error('Wrong comparison');
      }
    });
    choose(data.cases.findIndex(c=>c.scene.name==='Steel wall · dent'));
    $('aside').scrollTop=0;`);
    await capture('guide');
    await evaluate(`seek(milestones.find(m=>m.label==='Peak').j)`);
    await capture('guide-peak');
    await evaluate(`choose(data.cases.findIndex(c=>c.scene.name==='Tear · open seam'));
      $('aside button.active').scrollIntoView({block:'nearest'});window.scrollTo(0,0);`);
    await capture('guide-tear');
    await evaluate(`choose(data.cases.findIndex(c=>c.scene.name==='Steel wall · dent'));
      $('aside').scrollTop=0; $('#annotate').checked=false;`);
  }
  await evaluate(`document.querySelector('aside button.active').click();
    document.querySelector('#mesh').click();
    Array.from(document.querySelectorAll('#events button')).find(b=>b.textContent.startsWith('Peak')).click();
    yaw=-1.05; pitch=.28; scale=1.2; draw();`);
  await capture('lab');
  const names = new Set(await evaluate('data.cases.map(c=>c.scene.name)'));
  for (const [name,title,subtitle,specs] of boards) {
    if (names.size === 13 && specs.every(([id])=>!names.has(id))) {
      console.warn('Legacy recording, skipping '+name);
      continue;
    }
    const w=specs.length===2?697:458;
    await evaluate(`document.querySelector('#board')?.remove();
      document.querySelector('main').hidden=false;
      for(const id of ['#view','#plot']) $(id).style.width='${w}px';
      $('#view').style.height='420px';
      (${gallery.toString()})(...${JSON.stringify([title,subtitle,specs])})`);
    await capture(name);
  }
} finally {
  chrome.kill();
  await closed;
  rmSync(profile,{recursive:true,force:true,maxRetries:3});
}
