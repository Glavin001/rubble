// Keep video pixels, authored traces and live projections in one viewport.
// Coordinates are local to each half before the user's uniform registration.
function hoodInspector(el, runs, paint, jump) {
  const colors={real:'#ffbb69',visible:'#6affdd',live:'#c9a2ff'};
  const box=el('hoodInspector'),tools=el('hoodTools'),chart=el('hoodChart');
  let active=true,physics=false;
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
  function overlay(ctx,track,camera,ms,side,w,h,zoom,paired){
    if(!active||!track)return;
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
    if(paired&&bar){
      const [x]=scale(bar[1]);
      const right=x/k < .5*w+(zoom > 1 ? .13*w*zoom : 0)-155;
      const sign=right?1:-1;
      const [ax,ay]=scale(bar[right?1:0]);
      const cx=ax+sign*91*k,cy=ay-40*k;
      line(ctx,[[ax,ay],[cx-sign*52*k,cy]],color,3*k);
      ctx.save();ctx.translate(cx,cy);ctx.scale(k,k);
      ctx.fillStyle='#071421ee';ctx.beginPath();ctx.roundRect(-54,-25,108,50,12);ctx.fill();
      ctx.fillStyle=color;ctx.textAlign='center';ctx.font='bold 33px system-ui';
      ctx.fillText(Math.round(frame.percent[field])+'%',0,12);
      ctx.restore();
    }
    if(side&&physics)meter(frame.section.live,colors.live,9*k);
  }
  function plot(track,ms){
    const c=chart.getContext('2d'), n=track.frames.length;
    const x=t=>68+(t+20)*1090/(n-1), y=p=>140-p*1.08;
    c.clearRect(0,0,1200,175);
    c.font='18px system-ui';c.fillStyle='#a9bbca';c.textAlign='right';
    for(const p of [0,50,100]){
      c.fillText(p+'%',58,y(p)+5);
      c.fillRect(68,y(p),1090,.5);
    }
    c.textAlign='center';
    for(const t of [0,50,94,150,200,250,300])if(t<=n-21)c.fillText(t+' ms',x(t),166);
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
  function update(key,camera,ms){
    const track=runs[key].track;
    tools.hidden=!track;box.hidden=!active||!track;
    const flags=runs.fast.track?.flags;
    el('reviewHood').hidden=!flags?.length;
    const focus=flags?.includes(94)?94:flags?.[0];
    if(focus!=null)el('reviewHood').textContent='⚑ Inspect mismatch · +'+focus+' ms';
    if(!track||!active)return;
    const frame=track.frames[ms+20], ref=frame.views['009'].ref;
    el('traceKind').textContent=ref?(ref.key?'Hand key':'Interpolated'):'Outside trace';
    el('hoodData').href=key+'/hood.json';
    el('hoodReview').hidden=!track.flags.length;
    el('hoodReview').href=key+'/hood-review.md';
    el('hoodFlag').hidden=!track.flags.length;
    el('hoodFlag').textContent=track.flags.includes(ms)?'Flagged key · +'+ms+' ms':
      'Review · +'+track.flags[0]+' to +'+track.flags.at(-1)+' ms';
    const pct=q=>q==null?'—':Math.round(q)+'%';
    for(const field of ['real','visible','live'])el('hood-'+field).textContent=pct(frame.percent[field]);
    el('hood-proxy').hidden=!physics;
    const delta=Math.round(frame.percent.visible-frame.percent.real);
    const gap=track.flags.includes(ms)?'Rubble retains '+delta+' percentage points more of the visible span here. ':'';
    const keyType=frame.views[camera].ref?.key?'Hand trace · ':frame.views[camera].ref?'Interpolated · ':'Beyond reference trace · ';
    el('hoodHint').textContent=keyType+(camera==='009'?gap+'The crossbars measure the impact side of the target hood relative to first contact.':
      camera==='004'?'The target is on the left. Dots mark the top of the traced lip and projected skin. The chart stays overhead.':
      'Only the visible leading seam is traced. Switch to overhead once the target leaves this crop.');
    plot(track,ms);
  }
  el('showHood').onclick=()=>{active=!active;if(!active)physics=false;toggle()};
  el('showFaces').onclick=()=>{physics=!physics;if(physics)active=true;toggle()};
  function toggle(){
    el('showHood').setAttribute('aria-pressed',active);
    el('showFaces').setAttribute('aria-pressed',physics);
    paint();
  }
  el('reviewHood').onclick=()=>{
    const flags=runs.fast.track?.flags;
    if(!flags?.length)return;
    active=true;physics=false;jump(flags.includes(94)?94:flags[0],true);toggle();
  };
  chart.onclick=e=>{
    const b=chart.getBoundingClientRect();
    jump(Math.round(((e.clientX-b.left)/b.width*1200-68)/1090*(+el('clock').max+20))-20);
  };
  return {overlay, update, focus94(){active=true;physics=false;jump(94,true);toggle()}};
}
