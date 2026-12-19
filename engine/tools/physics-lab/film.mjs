// nvm use && node tools/physics-lab/film.mjs out/example/index.html [--fps 24] [--frames 121]
// A replay exposes window.rubbleFilm = {count, show(index)}. The page draws
// its own labels. Advance by recorded sample, independent of capture speed.
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtempSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { setTimeout as sleep } from 'node:timers/promises';

const { positionals, values } = parseArgs({allowPositionals:true, options:{
  fps:{type:'string',default:'24'}, frames:{type:'string'},
  width:{type:'string',default:'1440'}, height:{type:'string',default:'900'},
}});
const file = resolve(positionals[0] ?? '.');
if (positionals.length !== 1 || !statSync(file).isFile())
  throw Error('Expected a local replay HTML path');
const dir = dirname(file);
const width = Number(values.width), height = Number(values.height);
const fps = Number(values.fps), limit = Number(values.frames ?? 100000);
if (![width,height].every(n=>Number.isInteger(n) && n>=2 && n<=8192 && !(n%2)) ||
    !(fps>0 && fps<=120) || !Number.isInteger(limit) || limit<3)
  throw Error('Use even dimensions through 8192, 0 < fps <= 120 and at least 3 frames');

// The lock also puts the browser and encoder in a bounded process group.
if (process.env.RUBBLE_GPU_LOCK !== '0') {
  const lock = fileURLToPath(new URL('../../scripts/with-gpu-lock.py', import.meta.url));
  const child = spawn('python3',[lock,'--limit','600','--','env','RUBBLE_GPU_LOCK=0',
    process.execPath,...process.argv.slice(1)],{stdio:'inherit'});
  for (const signal of ['SIGTERM','SIGINT']) process.on(signal,()=>child.kill(signal));
  const [code] = await once(child,'close');
  process.exit(code ?? 1);
}

const stage = mkdtempSync(join(dir,'.film-'));
const profile = mkdtempSync(join(tmpdir(),'rubble-film-'));
const exe = process.env.CHROME ?? (process.platform==='darwin'
  ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' : 'google-chrome');
const chrome = spawn(exe, [
  '--headless=new','--enable-unsafe-webgpu','--ignore-gpu-blocklist',
  ...(process.platform==='darwin'?['--use-angle=metal']:[]),
  '--disable-background-networking','--no-first-run','--no-default-browser-check',
  '--remote-debugging-pipe','--user-data-dir='+profile,'about:blank',
], {stdio:['ignore','ignore','ignore','pipe','pipe']});
const closed = new Promise(done=>chrome.once('close',done));
let pending='', id=0, sessionId, failure, encoder;
const queue = new Map();
function failed(e) {
  failure ??= e;
  for (const finish of queue.values()) finish({error:failure});
}
chrome.on('error',failed);
chrome.once('close',()=>failed(Error('Chrome exited before capture finished')));
chrome.stdio[3].on('error',failed);
chrome.stdio[4].setEncoding('utf8').on('data',chunk=>{
  pending+=chunk;
  for (let end; (end=pending.indexOf('\0'))!==-1;) {
    const msg=JSON.parse(pending.slice(0,end));
    pending=pending.slice(end+1);
    queue.get(msg.id)?.(msg);
    if (msg.method==='Runtime.exceptionThrown') failed(Error(msg.params.exceptionDetails.exception?.description ?? 'Page error'));
  }
});
function send(method,params={}) {
  if (failure) throw failure;
  const key=++id;
  return new Promise((done,reject)=>{
    const timer=setTimeout(()=>{queue.delete(key);reject(Error('Timeout '+method))},15000);
    queue.set(key,msg=>{
      clearTimeout(timer);
      queue.delete(key);
      if (msg.error) reject(Error(msg.error.message));
      else done(msg.result);
    });
    chrome.stdio[3].write(JSON.stringify({id:key,sessionId,method,params})+'\0');
  });
}
async function evaluate(expression) {
  const r=await send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true});
  if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
  return r.result.value;
}
try {
  const {gpu}=await send('SystemInfo.getInfo');
  const renderer=gpu.auxAttributes?.glRenderer;
  if (!renderer || /swiftshader|llvmpipe|software|lavapipe/i.test(renderer))
    throw Error('Hardware Chrome renderer required, got '+renderer);
  console.log(renderer);
  const {targetId}=await send('Target.createTarget',{url:'about:blank'});
  ({sessionId}=await send('Target.attachToTarget',{targetId,flatten:true}));
  await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:false});
  const result=await send('Page.navigate',{url:pathToFileURL(file).href});
  if (result.errorText) throw Error(result.errorText);
  const count=await evaluate(`(async()=>{
    for(let i=0;i<100;i++){
      if(window.filmError)throw Error(window.filmError);
      if(document.readyState==='complete' && typeof window.rubbleFilm?.show==='function'){
        await document.fonts.ready;
        return window.rubbleFilm.count;
      }
      await new Promise(r=>setTimeout(r,100));
    }
    throw Error('Missing window.rubbleFilm.show');
  })()`);
  if (!Number.isSafeInteger(count) || count<3) throw Error('Expected at least 3 recorded samples');
  const frames=Math.min(limit,count);
  if (values.frames===undefined && count>limit) throw Error('Specify --frames for a large recording');
  console.log('Capturing',frames,'of',count,'samples at',width,'×',height);
  const stills=new Map([[0,'start.png'],[Math.floor(frames/2),'middle.png'],[frames-1,'end.png']]);
  encoder=spawn(process.env.FFMPEG ?? 'ffmpeg', [
    '-loglevel','error','-f','image2pipe','-framerate',String(fps),'-vcodec','png','-i','pipe:0',
    '-an','-c:v','libx264','-preset','veryfast','-crf','16','-pix_fmt','yuv420p',
    '-movflags','+faststart',join(stage,'replay.mp4')
  ],{stdio:['pipe','ignore','inherit']});
  encoder.on('error',failed);
  encoder.stdin.on('error',failed);
  const encoded=new Promise(done=>encoder.once('close',done));
  for (let k=0;k<frames;k++) {
    const i=Math.round(k*(count-1)/(frames-1));
    await evaluate(`(async()=>{
      await window.rubbleFilm.show(${i});
      await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done())));
    })()`);
    const shot=await send('Page.captureScreenshot',{format:'png',optimizeForSpeed:true});
    const png=Buffer.from(shot.data,'base64');
    if (stills.has(k)) writeFileSync(join(stage,stills.get(k)),png);
    await new Promise((done,reject)=>encoder.stdin.write(png,e=>e?reject(e):done()));
  }
  encoder.stdin.end();
  if (await encoded!==0) throw failure ?? Error('ffmpeg failed');
  for(const name of [...stills.values(),'replay.mp4']) renameSync(join(stage,name),join(dir,name));
  console.log(join(dir,'replay.mp4'),frames/fps,'seconds');
} finally {
  encoder?.kill();
  chrome.kill();
  await Promise.race([closed,sleep(2000,null,{ref:false})]);
  if (chrome.exitCode===null && !chrome.signalCode) chrome.kill('SIGKILL');
  await closed;
  rmSync(profile,{recursive:true,force:true,maxRetries:3});
  rmSync(stage,{recursive:true,force:true,maxRetries:3});
}
