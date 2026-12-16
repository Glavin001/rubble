// Capture a lab run using one isolated, software-rendered Chrome session.
// From engine/ after recording: node tools/physics-lab/capture.mjs [out/physics-lab]
import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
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
const chrome = spawn(exe, [
  '--headless=new','--disable-gpu','--disable-background-networking','--no-first-run',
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

try {
  const {targetId} = await send('Target.createTarget',{url:'about:blank'});
  ({sessionId} = await send('Target.attachToTarget',{targetId,flatten:true}));
  await send('Emulation.setDeviceMetricsOverride',{width:1500,height:920,deviceScaleFactor:1,mobile:false});
  await send('Page.navigate',{url:pathToFileURL(html).href});
  for(let i=0;i<100;i++){
    if(await evaluate('document.querySelector("main")?.hidden===false'))break;
    await sleep(50);
  }
  console.log(await evaluate('document.querySelector("#summary").textContent'));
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
      if(!motion || motion.reduce((sum,x,k)=>sum+x*guide.vector[k],0)<=0)
        throw Error('Check input direction for '+c.scene.name);
      seek(c.frames.length-1);
      if($('#stageName').textContent!=='End')throw Error('Wrong end event');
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
