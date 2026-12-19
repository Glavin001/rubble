// The rig's command and the specimen's response share a time cursor. Never
// infer a force from the movement, the display gain, or a broken link.
const Actuation=(()=>{
  const fields={
    Force:['Applied force','N'],Travel:['Grip travel','mm'],Shortening:['Total shortening','mm'],
    Stroke:['Mean plate travel','mm'],Twist:['End rotation','°'],Swing:['Hinge angle','°'],Speed:['Launch speed','m/s']
  };
  const names={Raise:'Increasing force',Lower:'Easing off',Hold:'Holding',Off:'Force off',
    Drive:'Driving',Return:'Driving back',Released:'Released',Pulse:'Side pulse',Launch:'Launch',Free:'Free motion'};
  let phases,maximum;
  const span=t=>t>=1000?fmt(t/1000)+' s':fmt(t)+' ms';
  const number=v=>Number(v.toPrecision(4)).toString();
  const display=v=>v!==0&&Math.abs(v)<.0001?'≈ 0':number(v);
  function prepare(frames,mark){
    const enabled=!!frames[0].input;
    $('#command').hidden=!enabled;
    $('#live').hidden=enabled;
    if(!enabled)return;
    maximum=Math.max(...frames.map(f=>f.input.amount));
    phases=[];
    let part;
    frames.forEach((f,j)=>{
      const q=f.input,prev=frames[j-1]?.input;
      if(!part||prev.phase!==q.phase||q.phase==='Hold'&&q.kind==='Force'&&q.amount!==prev.amount){
        part={first:j,last:j};
        if(j&&q.phase==='Return'){
          mark(q.kind==='Twist'?'Max twist':'Turnaround',j-1,'The rig reverses on the next step.');
        }
        if(j&&j<frames.length-1&&['Hold','Lower','Off','Pulse'].includes(q.phase))
          mark(names[q.phase],j,'');
      }
      part.last=j;
      phases.push(part);
    });
  }
  function note(q,last){
    if(q.pulse)return 'The grips stay fixed during a '+number(Math.hypot(...q.pulse[1]))+' N sideways push for '+span(data.step_s*1000)+'.';
    if(q.kind==='Speed')return q.phase==='Launch'?'The rig sets the initial velocity once.':'No continued drive. Contact and internal forces can still change the motion.';
    if(q.phase==='Released'){
      if(q.kind==='Stroke')return 'All four corners are free. The rear supports stay fixed.';
      if(q.kind==='Shortening')return 'Both ends are free. The side braces remain attached.';
      return 'The centre was released in one step ('+span(data.step_s*1000)+'). The rim stays clamped.';
    }
    if(q.kind==='Force'){
      if(q.phase==='Off')return 'The applied force is zero. The specimen can still move.';
      if(q.phase==='Lower')return 'The force gets smaller without reversing.';
      if(last)return 'The run ends with the external force still applied.';
      return q.phase==='Hold'?'The load stays constant. The part is free to respond.':'The rig controls force. The part determines how far it moves.';
    }
    if(last)return q.kind==='Twist'?'The rig still sets the angle. Near-zero torque does not prove free springback.':
      'The rig still controls the final position. There is no free release.';
    if(q.phase==='Return')return q.kind==='Twist'?'The rig is untwisting the tube. All sections remain constrained.':
      'The rig is moving the grip back under control.';
    if(q.phase==='Hold')return 'The rig holds the position. The reaction can still change.';
    return q.kind==='Twist'?'The rig sets the twist. The torque is the measured resistance.':
      'The rig sets the travel. The specimen supplies the resistance.';
  }

  // This is a plot of command magnitude, with no interpolation across
  // release. A launch speed is only defined once, so show it as a point.
  function trace(frames,j){
    const {ctx:g,w,h}=surface('#commandPlot');
    const end=ms(frames.at(-1))||1;
    const x=i=>5+(w-10)*ms(frames[i])/end;
    const y=i=>h-7-(h-14)*frames[i].input.amount/(maximum||1);
    const active=i=>!['Free','Released'].includes(frames[i].input.phase);
    g.fillStyle='#487078';g.fillRect(5,h-7,w-10,1);
    const line=new Path2D();
    let last=0;
    for(let i=0;i<frames.length&&active(i);i++){
      line.lineTo(x(i),y(i));last=i;
      if(i&&phases[i]!==phases[i-1]){
        g.fillStyle='#b9d2d33d';g.fillRect(x(i),4,1,h-8);
      }
    }
    g.strokeStyle='#ffca70';g.lineWidth=1.8;g.stroke(line);
    line.lineTo(x(last),h-7);line.lineTo(x(0),h-7);
    g.fillStyle='#ffca7022';g.fill(line);
    if(!last){g.beginPath();g.arc(x(0),y(0),3,0,7);g.fillStyle='#ffca70';g.fill()}
    g.fillStyle='#fff9';g.fillRect(x(j)-.5,2,1,h-4);
    g.beginPath();g.arc(x(j),active(j)?y(j):h-7,4,0,7);
    g.fillStyle=active(j)?'#ffcf7c':'#b6dce4';g.fill();
  }
  function draw(frames,j){
    const f=frames[j],q=f.input;
    if(!q)return;
    const [field,unit]=fields[q.kind],{first,last}=phases[j];
    const final=j===frames.length-1,force=q.kind==='Force',speed=q.kind==='Speed';
    // A command that reaches its setpoint there belongs to the first
    // held sample. Include that endpoint in the ramp duration.
    const from=frames[Math.max(0,first-1)],next=frames[last+1];
    // A latch failure can interrupt a rising ramp with a smaller load.
    // That new hold is a separate command, outside the ramp.
    const reaches=next&&((next.input.phase==='Hold'&&q.phase!=='Hold'&&
      (q.phase!=='Raise'||next.input.amount>=frames[last].input.amount))||
      (next.input.phase==='Off'&&q.phase==='Lower'&&next.input.amount===0));
    const to=reaches?next:frames[last];
    const duration=ms(to)-ms(from);
    let action=names[q.phase];
    if(q.phase==='Hold')action=force?'Constant force':q.kind==='Twist'?'Angle held':'Position held';
    const recovery=scene.scene.protocol?.kind==='Springback';
    if(q.phase==='Released'&&recovery)action=final?'Residual deformation':'Free recovery';
    if(q.phase==='Drive'&&q.kind==='Twist')action='Twisting';
    if(q.phase==='Return'&&q.kind==='Twist')action='Turning back';
    if(final&&!force&&!speed&&q.phase!=='Released')action=q.kind==='Twist'?'Angle constrained':'Position constrained';
    const value=v=>display(v)+(unit==='°'?'':' ')+unit;
    let magnitude=value(speed?frames[0].input.amount:q.amount);
    if((speed||force)&&guide?.opposed)magnitude+=' each';
    if(q.phase==='Released')magnitude='Free';
    const axis=q.axis||guide?.vector;
    if(force&&q.amount&&axis&&!guide?.opposed){
      const i=axis.findIndex(v=>Math.abs(v)>.999);
      magnitude+=' '+(i<0?'oblique':[['left','right'],['down','up'],['−Z','+Z']][i][+(axis[i]>0)]);
    }
    txt('#inputTitle',field);
    txt('#inputValue',magnitude);
    txt('#responseTitle',scene.scene.signal);
    txt('#responseValue',display(f.value)+' '+scene.scene.unit);
    txt('#action',action);
    let detail=note(q,final);
    if(q.phase==='Free'&&scene.links.some(l=>l[2]==='Tether')){
      txt('#action',f.broken.length?'Released':'Connected');
      detail=f.broken.length?'The link has let go. The weights now coast apart.':
        'The rig is off. The stretched link pulls both weights inward.';
    }
    if(!final&&duration>0&&['Drive','Return','Raise','Lower'].includes(q.phase)){
      detail=number(from.input.amount)+' → '+value(to.input.amount)+' over '+span(duration)+'. '+detail;
    }else if(q.phase==='Hold'&&!final&&last>first){
      detail=span(ms(to)-ms(frames[first]))+' hold. '+detail;
    }
    if(force&&guide?.opposed&&q.reaction_n!=null){
      if(q.amount)txt('#action',(axis[2]<0?'Squeeze':'Pull apart')+' · '+action.toLowerCase());
      detail='Mean contact reaction · '+display(q.reaction_n)+' N. '+detail;
    }else if((q.reaction_n!=null||q.reaction_nm!=null)&&!q.pulse){
      const reaction=q.reaction_nm!=null?'Torque · '+display(q.reaction_nm)+' N·m':'Grip reaction · '+display(q.reaction_n)+' N';
      if(final)detail=reaction+'. The grip remains constrained.';
      else if(q.phase==='Hold')detail=(last>first?span(ms(to)-ms(frames[first]))+' hold. ':'The grip stays fixed. ')+reaction;
      else detail=number(from.input.amount)+' → '+value(to.input.amount)+' over '+span(duration)+'. '+reaction;
    }
    if(recovery&&q.phase==='Released'){
      const elapsed=ms(f)-ms(frames[first-1]);
      detail=span(elapsed)+' since release. Predicted final '+value(scene.scene.protocol.expected)+'. The drive is disconnected.';
    }
    if(q.phase==='Off'&&scene.scene.protocol?.kind==='Sudden')
      detail=value(from.input.amount)+' removed in one step ('+span(data.step_s*1000)+'). The truss is free to vibrate.';
    txt('#actionDetail',detail);
    trace(frames,j);
  }
  function direction(q){
    if(!q)return index===0?1:0;
    if(q.phase==='Launch')return 1;
    if(q.kind==='Force')return q.amount>0?1:0;
    if(index===scene.frames.length-1)return 0;
    return q.phase==='Drive'?1:q.phase==='Return'?-1:0;
  }
  return {prepare,draw,direction,ratio:q=>q?.kind==='Force'?Math.min(1,q.amount/(maximum||1)):1};
})();
