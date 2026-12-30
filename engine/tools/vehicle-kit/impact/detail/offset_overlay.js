// Keep video pixels, authored traces and live projections in one viewport.
// Coordinates are local to each half before the user's uniform registration.
function hoodInspector(el, runs, paint, jump) {
  const colors={real:'#ffbb69',visible:'#6affdd',live:'#c9a2ff'};
  const box=el('hoodInspector'),tools=el('hoodTools');
  const cornerLegend=el('cornerReport').querySelector('div').textContent;
  let corners=!!runs.fast.corners && location.hash==='#corner-94';
  let physics=false,points=false,markers=true,speed=false;
  const roles=[
    {id:'A',name:'Striker',stem:'striker',toggle:'showStriker',review:'reviewStriker',preferred:42},
    {id:'B',name:'Target',stem:'hood',toggle:'showHood',review:'reviewHood',preferred:94}
  ];
  function line(ctx,points,color,width,dash=false,closed=false){
    if(!points?.length)return;
    ctx.save();ctx.lineCap='round';ctx.lineJoin='round';
    ctx.beginPath();for(const p of points)ctx.lineTo(...p);
    if(closed)ctx.closePath();
    if(dash)ctx.setLineDash([width*2.4,width*1.8]);
    ctx.strokeStyle='#041120dc';ctx.lineWidth=width*1.85;ctx.stroke();
    ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();ctx.restore();
  }
  function dot(ctx,p,r,c){
    ctx.beginPath();ctx.arc(...p,r,0,2*Math.PI);ctx.fillStyle=c;ctx.fill();
    ctx.strokeStyle='#07121b';ctx.lineWidth=r*.35;ctx.stroke();
  }
  function overlay(ctx,run,camera,ms,side,w,h,zoom,paired){
    if(corners&&run.corners&&camera==='009'&&ms>=0&&ms<=170){
      compareCorners(ctx,run,ms,side,w,h,zoom);
      return;
    }
    for(const role of roles)if(role.active&&run[role.stem])
      hood(ctx,run[role.stem],role.id,camera,ms,side,w,h,zoom,paired);
    if(markers&&camera==='004'&&run.side&&ms>=0&&ms<=94){
      const track=run.side[side?'simulation':'reference'], frame=track[ms], start=track[0];
      const slope=(start.forward.y-start.door.y)/(start.forward.x-start.door.x);
      const pt=p=>[p.x-w/2,p.y-h/2];
      const a=pt(frame.door),b=pt(frame.forward),color=side?colors.visible:colors.real;
      line(ctx,[a,[b[0],a[1]+slope*(b[0]-a[0])]],'#fff',3/zoom,true);
      line(ctx,[a,b],color,3/zoom);
      for(const p of [a,b]){
        ctx.save();ctx.beginPath();ctx.arc(...p,14,0,2*Math.PI);
        ctx.strokeStyle=color;ctx.lineWidth=3/zoom;ctx.stroke();ctx.restore();
      }
    }
    if(markers&&camera==='009'&&run.motion)drawMarkers(ctx,run.motion,side,ms,zoom);
  }
  function compareCorners(ctx,run,ms,side,w,h,z){
    const source=side?'sim':'real', disks=run.motion[source].cars[1];
    const start=disks[20], now=disks[ms+20], k=1/z;
    const frame=run.hood.frames[ms+20], view=frame.views['009'];
    const original=run.hood.frames[20].views['009'];
    if(!start||!now||(!side&&!view.ref))return;
    const px=([x,y])=>[w*(x-.5),h*(y-.5)];
    const angle=(now.angle-start.angle)*Math.PI/180, c=Math.cos(angle), s=Math.sin(angle);
    const moved=([x,y])=>{
      const dx=x*w-start.x,dy=y*h-start.y;
      return [now.x+c*dx-s*dy-w/2,now.y+s*dx+c*dy-h/2];
    };
    const outline=v=>side?v.outline:v.ref.pts;
    const edge=v=>side?v.nodes.slice(0,2):[v.ref.pts[6],v.ref.pts[0]];
    const tape=side?view.tape:[view.ref.pts[8],view.ref.pts[3]];
    line(ctx,outline(original).map(moved),'#c2c9df',3*k,true,true);
    line(ctx,outline(view).map(px),side?colors.visible:colors.real,4*k,!side&&!view.ref.key,true);
    line(ctx,tape.map(px),'#fff',4*k);
    for(const p of tape)dot(ctx,px(p),5*k,'#fff');
    const section=run.sections?.[ms];
    if(section){
      const pts=(side?section.liveLine:section.realLine).map(px);
      line(ctx,pts,'#ffe561',5*k);
      for(const p of pts)dot(ctx,p,5*k,'#ffe561');
    }
    edge(view).forEach((p,i)=>{
      const a=moved(edge(original)[i]),b=px(p);
      line(ctx,[a,b],'#ff8db6',5*k);
      dot(ctx,a,7*k,'#162633');dot(ctx,b,7*k,'#ff8db6');
    });
  }
  function hood(ctx,track,id,camera,ms,side,w,h,zoom,paired){
    const frame=track.frames[ms+20], view=frame.views[camera], ref=view.ref;
    const scale=([x,y])=>[w*(x-.5),h*(y-.5)];
    const color=side?colors.visible:colors.real, k=1/zoom;
    const pts=(side?view.outline:ref?.pts)?.map(scale);
    if(!pts)return;
    if(side&&physics){
      const nodes=view.nodes.map(scale), ids=new Set();
      for(const t of frame.triangles){
        line(ctx,t.map(i=>nodes[i]),colors.live,1.25*k,false,true);
        for(const i of t)ids.add(i);
      }
      for(const i of ids)dot(ctx,nodes[i],3.3*k,colors.live);
    }
    line(ctx,pts,color,3.5*k,!side&&!ref.key,side||camera==='009');
    if(camera==='004'){
      dot(ctx,scale(side?view.crest.skin:view.crest.real),6*k,color);
    }
    if(camera!=='009')return;
    const meter=(segment,c,offset)=>{
      if(!segment)return;
      const ends=segment.map(scale).map(([x,y])=>[x,y+offset]);
      line(ctx,ends,c,5*k);
      for(const p of ends)dot(ctx,p,5*k,c);
    };
    const field=side?'visible':'real', bar=frame.section[field];
    meter(bar,color,0);
    if(side&&points&&frame.fixed)meter(frame.fixed.line,'#fff',0);
    if(paired&&bar){
      const sign=id==='A'?-1:1;
      const [ax,ay]=scale(bar[sign===1?1:0]);
      const centre=zoom>1?(markers ? .03 : .13)*w:0, bound=(w/2-86)*k;
      const cx=Math.max(centre-bound,Math.min(centre+bound,ax+sign*112*k));
      const cy=ay-sign*(markers?170:65)*k;
      line(ctx,[[ax,ay],[cx,cy]],color,3*k);
      ctx.save();ctx.translate(cx,cy);ctx.scale(k,k);
      ctx.fillStyle='#071421ed';ctx.beginPath();ctx.roundRect(-77,-26,154,52,12);ctx.fill();
      ctx.fillStyle=color;ctx.textAlign='center';ctx.font='bold 32px system-ui';
      ctx.fillText(id+'  '+Math.round(frame.percent[field])+'%',0,11);
      ctx.restore();
    }
    if(side&&physics)meter(frame.section.live,colors.live,9*k);
  }
  function plot(chart,track,ms){
    const c=chart.getContext('2d'), n=track.frames.length;
    const x=t=>68+(t+20)*695/(n-1), y=p=>140-p*1.08;
    c.clearRect(0,0,800,186);
    c.font='21px system-ui';c.fillStyle='#a9bbca';c.textAlign='right';
    for(const p of [0,50,100]){
      c.fillText(p+'%',58,y(p)+5);
      c.fillRect(68,y(p),695,.5);
    }
    c.textAlign='center';
    for(const t of [0,50,100,150,200,250,300])if(t<=n-21)c.fillText(t+' ms',x(t),175);
    const f=track.flags;
    let start=null, last;
    c.fillStyle='#ff92551c';
    for(const sample of track.frames){
      if(!sample.views['009'].ref?.key)continue;
      if(f.includes(sample.ms)){
        start??=sample.ms;last=sample.ms;
      }else if(start!==null){
        c.fillRect(x(start),10,x(last)-x(start),130);start=null;
      }
    }
    if(start!==null)c.fillRect(x(start),10,x(last)-x(start),130);
    for(const field of ['visible','live','real']){
      if(field==='live'&&!physics)continue;
      let pts=[];
      for(const sample of track.frames){
        const p=sample.percent[field];
        if(p==null){line(c,pts,colors[field],3,field!=='visible');pts=[];continue}
        pts.push([x(sample.ms),y(p)]);
      }
      line(c,pts,colors[field],field==='live'?2:3,field!=='visible');
    }
    for(const f of track.frames)if(f.views['009'].ref?.key&&f.percent.real!=null)
      dot(c,[x(f.ms),y(f.percent.real)],4,colors.real);
    line(c,[[x(ms),4],[x(ms),141]],'#eef6ff',2);
  }
  function drawMarkers(ctx,motion,side,ms,z){
    const color=side?colors.visible:colors.real;
    const point=p=>[p.x-576,p.y-384];
    for(const [i,track] of motion[side?'sim':'real'].cars.entries()){
      const p=track[ms+20];
      const path=track.slice(20,ms+21).filter(Boolean).map(point);
      line(ctx,path,color,4/z);
      if(path.length)dot(ctx,path[0],6/z,color);
      if(!p)continue;
      const [x,y]=point(p);
      ctx.save();ctx.translate(x,y);
      ctx.beginPath();ctx.arc(0,0,31,0,2*Math.PI);
      ctx.strokeStyle='#06131d';ctx.lineWidth=6/z;ctx.stroke();
      ctx.strokeStyle=color;ctx.lineWidth=3/z;ctx.stroke();
      dot(ctx,[0,0],4/z,color);
      ctx.scale(1/z,1/z);
      ctx.fillStyle='#06131d';ctx.beginPath();ctx.arc(0,-31*z-19,21,0,2*Math.PI);ctx.fill();
      ctx.fillStyle=color;ctx.textAlign='center';ctx.font='bold 28px system-ui';
      ctx.fillText(roles[i].id,0,-31*z-9);ctx.restore();
    }
  }

  const fields=['real','visible','live'];
  const pct=q=>q==null?'—':Math.round(q)+'%';
  function updateHood(role,run,key,camera,ms){
    const track=run[role.stem], {card,get}=role;
    el(role.toggle).hidden=!track;
    el(role.review).hidden=!track?.flags.length;
    card.hidden=!track||!role.active;
    if(card.hidden)return;
    const frame=track.frames[ms+20],ref=frame.views[camera].ref;
    get('data').href=key+'/'+role.stem+'.json';
    get('report').hidden=!track.flags.length;
    get('report').href=key+'/'+role.stem+'-review.md';
    const flagged=track.flags.includes(ms);
    get('flag').textContent=flagged?'⚑ Review +'+ms+' ms':
      track.flags.length?'⚑ '+track.flags.length+' keys':key==='new'?'Control':'';
    for(const field of fields)get(field).textContent=pct(frame.percent[field]);
    if(points&&camera==='009'&&ms>=0)get('visible').textContent+=' · fixed '+pct(frame.fixed?.pct);
    get('proxy').hidden=!physics;
    get('trace').textContent=ref?(ref.key?'Hand trace':'Interpolated'):'Beyond trace';
    const {visible,real}=frame.percent;
    const delta=Math.round(visible-real);
    get('gap').textContent=real==null||visible==null?'':(delta>0?'+':'')+delta+' pp vs film';
    plot(get('chart'),track,ms);
  }

  function plotMotion(role,i,motion,ms,end){
    const chart=role.motion.querySelector('canvas'), c=chart.getContext('2d');
    const field=speed?'mps':'m', unit=speed?' m/s':' m';
    const fmt=v=>v==null?'—':Number(v.toFixed(speed?1:2))+unit;
    const top=speed?36:6, min=speed?-4:(i?-.3:-.8);
    const x=t=>68+(t+20)*695/(end+20), y=v=>140-125*(v-min)/(top-min);
    c.clearRect(0,0,800,186);
    c.font='21px system-ui';c.fillStyle='#a9bbca';c.textAlign='right';
    for(const v of [0,top/2,top]){
      c.fillText(v,58,y(v)+6);c.fillRect(68,y(v),695,.6);
    }
    c.textAlign='center';
    for(const t of [0,50,100,150,200,250,300])if(t<=end)c.fillText(t+' ms',x(t),175);
    const brake=x(550-motion.zero/2);
    line(c,[[brake,4],[brake,142]],'#899ab2',1.6,true);
    for(const [key,color] of [['real',colors.real],['sim',colors.visible]]){
      const series=motion[key].cars[i];
      const pts=series.filter(p=>p?.[field]!=null).map(p=>[x(p.ms),y(p[field])]);
      line(c,pts,color,3.5);
      const value=series[ms+20]?.[field];
      if(value!=null)dot(c,[x(ms),y(value)],6,color);
      role.motion.querySelector('.'+key).textContent=(key==='sim'?'Rubble ':'Film ')+fmt(value);
    }
    const samples=motion.com;
    const j=samples.findIndex(p=>p.ms>=0), a=samples[j-1], b=samples[j];
    const z0=a.cars[i].z-a.ms*(b.cars[i].z-a.cars[i].z)/(b.ms-a.ms);
    const massValue=p=>speed?p.cars[i].mps:p.cars[i].z-z0;
    for(const p of samples)if(p.ms>=-20&&p.ms<=end)
      dot(c,[x(p.ms),y(massValue(p))],4.7,colors.live);
    const near=samples.reduce((a,b)=>Math.abs(a.ms-ms)<Math.abs(b.ms-ms)?a:b);
    role.motion.querySelector('small').textContent='Rubble centre of mass · '+fmt(massValue(near))+' at '+near.ms.toFixed(1)+' ms';
    line(c,[[x(ms),4],[x(ms),145]],'#eef6ff',2);
  }

  function milestones(key,motion){
    el('motionReview').hidden=key!=='fast';
    el('motionData').href=key+'/motion.json';
    el('mileTitle').textContent='B · Estimated target travel from zero'+(key==='new'?' · different speeds, control only':' · Rubble vs film');
    const row=el('mileTimes');row.replaceChildren();
    for(const cm of [5,10,25,50,100]){
      const pair=[motion.real.targetCm[cm],motion.sim.targetCm[cm]];
      if(pair.some(t=>t==null))continue;
      const group=document.createElement('div');group.style.flex='1';
      const caption=document.createElement('b');
      const dt=pair[0]-pair[1];
      caption.textContent=cm+' cm'+(key==='new'?'':dt?' · '+Math.abs(dt)+' ms '+(dt>0?'earlier':'later'):' · tied');
      group.append(caption);
      pair.forEach((t,i)=>{
        const button=document.createElement('button');
        button.textContent='+'+t+' ms';
        button.title=(i?'Rubble':'NHTSA')+' · '+cm+' cm';
        button.setAttribute('aria-label',(i?'Rubble':'Film')+' reaches '+cm+' cm at '+t+' ms');
        button.style.color=i?colors.visible:colors.real;
        button.onclick=()=>jump(t);
        group.append(button);
      });
      row.append(group);
    }
  }

  let lastMotion;
  function update(key,camera,ms){
    const run=runs[key], motion=run.motion;
    const cornerMode=!!(corners&&run.corners&&camera==='009'&&ms>=0&&ms<=170);
    for(const control of ['showStriker','showHood','showMotion','showPoints','showFaces'])
      el(control).hidden=cornerMode;
    el('cornerCheck').hidden=!run.corners||camera!=='009';
    el('cornerCheck').setAttribute('aria-pressed',String(corners));
    el('cornerReport').hidden=!cornerMode;
    el('sectionCheck').hidden=!cornerMode||!run.sections;
    if(cornerMode&&run.sections){
      el('sectionJump').hidden=ms===94;
      el('sectionJump').onclick=()=>focus(94);
    }
    if(cornerMode){
      const row=run.corners.find(v=>v.ms===ms);
      const pair=key=>[row.real,row.sim].map(c=>Math.round(c[key])+'%').join(' / ');
      el('cornerNumbers').textContent=row?
        'Film / Rubble · centre remaining '+pair('centreRemainingPct')+
        (run.sections?.[ms]?
            ' · struck side along heading '+Math.round(run.sections[ms].realPct)+'% / '+Math.round(run.sections[ms].livePct)+'% (live faces)':
            ' · horizontal section '+pair('scanRemainingPct')+' (live faces)'):
        'Between traced frames · projected guide only';
    }
    tools.hidden=!run.hood&&!run.striker&&!motion;
    const shown=roles.some(r=>r.active&&run[r.stem]);
    el('spanBox').hidden=!shown;
    box.hidden=!shown&&!(markers&&motion);
    el('showMotion').textContent=camera==='004'&&run.side?'Side markers':'Roof markers';
    if(markers&&camera==='004'&&run.side&&ms>=0&&ms<=94){
      el('cornerReport').hidden=false;
      el('cornerReport').querySelector('b').textContent='B · forward disk';
      const a=run.side.reference[ms].forward,b=run.side.simulation[ms].forward;
      const movement=p=>p.leftPx+' px left · '+Math.abs(p.downPx)+' px '+(p.downPx<0?'up':'down');
      el('cornerNumbers').textContent='Film '+movement(a)+' / Rubble '+movement(b);
      el('cornerReport').querySelector('div').textContent='White dashes keep the initial slope at the moving door marker. Coloured lines track both markers through +94 ms. Perspective, rotation and local damage all affect this view.';
    }else if(cornerMode){
      el('cornerReport').querySelector('b').textContent='Target B · roof-aligned hood';
      el('cornerReport').querySelector('div').textContent=cornerLegend;
    }
    el('showMotion').hidden=cornerMode||!motion;
    el('showPoints').hidden=cornerMode||camera!=='009'||!run.hood?.frames[20].fixed;
    el('roofBox').hidden=!markers||!motion;
    el('hoodHint').textContent=camera==='009'?'A strikes B · each hood starts at 100%':
      camera==='004'?'B is on the left · dots mark apparent peaks · plots stay overhead':
      'Visible seams only · plots stay overhead';
    roles.forEach((role,i)=>{
      updateHood(role,run,key,camera,ms);
      if(markers&&motion)plotMotion(role,i,motion,ms,run.film.count-21);
    });
    if(markers&&motion&&motion!==lastMotion){milestones(key,motion);lastMotion=motion}
  }
  function toggle(){
    for(const r of roles)el(r.toggle).setAttribute('aria-pressed',r.active);
    for(const [id,on] of [['showFaces',physics],['showPoints',points],['showMotion',markers],['velocity',speed],['travel',!speed]])
      el(id).setAttribute('aria-pressed',on);
    paint();
  }
  function focus(ms){
    for(const r of roles)r.active=true;
    jump(ms,true);toggle();
  }
  for(const role of roles){
    role.active=true;
    const card=role.card=el('hoodCard').content.firstElementChild.cloneNode(true);
    const get=role.get=cls=>card.querySelector('.'+cls);
    const name=role.id+' · '+role.name;
    get('role').textContent=name;
    card.querySelector('canvas').className='chart';
    el('hoodPlots').append(card);
    const motion=role.motion=document.createElement('article');
    motion.innerHTML='<div class="pair"><b></b><span class="real" style="color:#ffbb69"></span><span class="sim" style="color:#6affdd"></span></div><canvas width="800" height="186"></canvas><small style="color:#c9a2ff"></small>';
    motion.querySelector('b').textContent=name;
    el('roofPlots').append(motion);
    for(const chart of [get('chart'),motion.querySelector('canvas')]){
      chart.setAttribute('aria-label',name+(chart===get('chart')?' projected hood span':' roof motion')+' over time');
      chart.onclick=e=>{
        const b=chart.getBoundingClientRect();
        jump(Math.round(((e.clientX-b.left)/b.width*800-68)/695*(+el('clock').max+20))-20);
      };
    }
    el(role.toggle).onclick=()=>{
      role.active=!role.active;
      if(!roles.some(r=>r.active))physics=false;
      toggle();
    };
    const flags=runs.fast[role.stem]?.flags;
    if(flags?.length){
      const t=flags.includes(role.preferred)?role.preferred:flags[0];
      const button=el(role.review);
      button.hidden=false;button.textContent='⚑ '+role.id+' · +'+t+' ms';
      button.onclick=()=>focus(t);
    }
  }
  const section=runs.fast.sections?.[94];
  if(section){
    const tape=runs.fast.corners.find(row=>row.ms===section.ms);
    const row=(label,a,b,rangeA,rangeB)=>{
      const card=document.createElement('div');
      card.style.cssText='display:grid;gap:10px;grid-template-columns:minmax(80px,1fr) 2fr 2fr;align-items:center';
      const heading=document.createElement('b');heading.textContent=label;card.append(heading);
      for(const [name,n,range,color] of [['Film',a,rangeA,colors.real],['Rubble',b,rangeB,colors.visible]]){
        const cell=document.createElement('div');
        cell.style.color=color;
        cell.textContent=name+' '+Math.round(n)+'%'+(range?'  ('+range.map(Math.round).join('–')+'%)':'');
        const bar=document.createElement('div');
        bar.style.cssText='height:6px;border-radius:3px;margin-top:4px;background:linear-gradient(to right,currentColor '+n+'%,#283e55 '+n+'%)';
        cell.append(bar);card.append(cell);
      }
      el('sectionRows').append(card);
    };
    row('Centre tape',tape.real.centreRemainingPct,tape.sim.centreRemainingPct);
    row('Struck side',section.realPct,section.livePct,section.realRangePct,section.liveRangePct);
  }
  el('cornerCheck').onclick=()=>{
    corners=!corners;
    if(corners){
      if(+el('clock').value<0||+el('clock').value>170)focus(94);
      else toggle();
    }else toggle();
  };
  for(const id of ['showStriker','showHood','showMotion','showPoints','showFaces']){
    el(id).addEventListener('click',()=>{corners=false},{capture:true});
  }
  el('showPoints').onclick=()=>{points=!points;toggle()};
  el('showMotion').onclick=()=>{markers=!markers;toggle()};
  el('velocity').onclick=()=>{speed=true;toggle()};
  el('travel').onclick=()=>{speed=false;toggle()};
  el('showFaces').onclick=()=>{
    physics=!physics;
    if(physics&&!roles.some(r=>r.active))for(const r of roles)r.active=true;
    toggle();
  };
  return {overlay,update,focus,roofs:()=>markers,
    useCorners:on=>{corners=on&&!!runs.fast.corners}};
}
