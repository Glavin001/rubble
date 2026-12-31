// Replay adapter. The lab never steps a solver while drawing. The vehicle
// renderer consumes its ordinary triangle bindings and position buffer.
const SpecimenSurface = (() => {
  const add=(a,b)=>a.map((v,i)=>v+b[i]), sub=(a,b)=>a.map((v,i)=>v-b[i]);
  const mul=(a,s)=>a.map(v=>v*s), dot=(a,b)=>a.reduce((v,x,i)=>v+x*b[i],0);
  const cross=([a,b,c],[x,y,z])=>[b*z-c*y,c*x-a*z,a*y-b*x];
  const len=v=>Math.hypot(...v), unit=v=>mul(v,1/(len(v)||1));
  const X=[1,0,0], Y=[0,1,0], Z=[0,0,1];
  const edge=(i,j)=>Math.min(i,j)+'/'+Math.max(i,j);
  // Material ids are the production showcase renderer's linear RGB finishes.
  const blue=[0,.018,.18,.42], teal=[0,.01,.27,.25], amber=[0,.92,.26,.025],
    alloy=[0,.42,.5,.55], graphite=[0,.06,.087,.115], black=[6,.03,.036,.04],
    chrome=[2,.55,.61,.69], glass=[1,.19,.45,.51], film=[0,.45,.17,.7];

  function liveFaces(scene,f){
    if(f.sheet)return f.sheet.paint.map(i=>scene.faces[i]);
    const dead=new Set(f.broken.map(i=>edge(...scene.links[i])));
    return scene.faces.filter(t=>t.every((a,i)=>!dead.has(edge(a,t[(i+1)%3]))));
  }

  function contactFaces(scene,f){
    // Collision can retire one step after the supporting link breaks.
    return f.sheet?f.sheet.contact.map(i=>scene.faces[i]):liveFaces(scene,f);
  }

  // A released sector has three measured vertices. Recover its material
  // coordinates from the corner, side midpoint and source centroid.
  function sectorRest(scene,face,k){
    const t=scene.faces[face].map(i=>scene.frames[0].positions[i]);
    const j=Math.floor(k/2), c=t[j], m=mul(add(c,t[(j+(k%2?2:1))%3]),.5);
    const mid=mul(add(t[0],add(t[1],t[2])),1/3);
    return k%2?[c,mid,m]:[c,m,mid];
  }

  function geometry(scene,f,divisions=8){
    const rest=scene.frames[0].positions.slice(), helpers=[];
    const v={positions:[],normals:[],bindNodes:[],bindCoords:[],bindNormal:[],bindRest:[],
      material:[],colors:[],indices:[],smooth:[]};
    const faces=liveFaces(scene,f),name=scene.scene.name;
    const wall=name.startsWith('Steel wall')&&rest.length===98, pane=/^(Glazing|Glass)/.test(name);
    const inactive=new Set([...f.broken,...(f.slack||[])]);
    const sides=new Map(),represented=new Set();
    const helper=fn=>{helpers.push(fn);rest.push(fn(rest));return rest.length-1};
    // Only visual frames use helper points. No hardware point enters contact,
    // measurements, mass properties, the telemetry or the solver.
    function vertex(ids,u,w,h,normal,mat,smooth=false){
      const [a,b,c]=ids.map(i=>rest[i]),e=sub(b,a),d=sub(c,a);
      const n=unit(cross(e,d)),t=unit(e),bit=cross(n,t);
      const pos=add(a,add(mul(e,u),add(mul(d,w),mul(n,h))));
      v.positions.push(...pos);v.normals.push(...normal);
      v.bindNodes.push(...ids);v.bindCoords.push(u,w,h);
      v.bindNormal.push(dot(normal,t),dot(normal,bit),dot(normal,n));
      v.bindRest.push(len(e),len(d));v.colors.push(...mat.slice(1));
      v.smooth.push(+smooth);return v.material.push(mat[0])-1;
    }
    // Subdivide in barycentric coordinates. The same production crease
    // envelope bends the paint between the physical sample points.
    function paint(t,mat,divisions){
      const [a,b,c]=t.map(i=>rest[i]),n=unit(cross(sub(b,a),sub(c,a)));
      const grid=[];
      for(let j=0;j<=divisions;j++){
        grid[j]=[];
        for(let i=0;i<=divisions-j;i++)
          grid[j].push(vertex(t,i/divisions,j/divisions,0,n,mat,divisions>1));
      }
      for(let j=0;j<divisions;j++)for(let i=0;i<divisions-j;i++){
        v.indices.push(grid[j][i],grid[j][i+1],grid[j+1][i]);
        if(i+j+1<divisions)v.indices.push(grid[j][i+1],grid[j+1][i+1],grid[j+1][i]);
      }
      for(let i=0;i<3;i++){
        const a=t[i],b=t[(i+1)%3],k=edge(a,b);
        represented.add(k);
        if(sides.has(k))sides.delete(k);else sides.set(k,[a,b]);
      }
    }
    const sectorNodes=[];
    for(const [index,patch] of (f.sheet?.sectors||[]).entries()){
      for(let k=0;k<6;k++){
        const ids=sectorRest(scene,patch.face,k).map((base,j)=>helper((p,frame,gain)=>{
          if(!frame)return base;
          const pt=frame.sheet.sectors[index].triangles[k][j];
          return add(base,mul(sub(pt,base),gain));
        }));
        sectorNodes.push(ids);
        faces.push(ids);
      }
    }
    for(const t of faces){
      const mat=pane?glass:name.startsWith('Punch')?amber:name.startsWith('Edges')&&t[0]>=3?amber:blue;
      // A single sheet has no exterior winding convention. Give a
      // static flat sample its painted side toward the front camera.
      const [a,b,c]=t.map(i=>rest[i]);
      const reverse=!wall&&a[2]===b[2]&&b[2]===c[2]&&cross(sub(b,a),sub(c,a))[2]<0;
      paint(reverse?[t[0],t[2],t[1]]:t,mat,wall?6:f.sheet?divisions:1);
    }
    const paintIndexCount=v.indices.length;
    // A local, right-handed basis per member. Length follows its two
    // actual endpoints. The transverse dimension is an illustrative section.
    function member(a,b,hint){
      const dir=unit(sub(rest[b],rest[a]));
      const ref=hint||(Math.abs(dir[2])<.9?Z:Y);
      const aux=helper(p=>{
        const axis=unit(sub(p[b],p[a]));
        const ref2=Math.abs(dot(axis,ref))>.999?(Math.abs(axis[0])<.95?X:Y):ref;
        return add(p[a],unit(cross(ref2,axis)));
      });
      const ids=[a,b,aux],t=dir,u=sub(rest[aux],rest[a]),n=cross(t,u);
      function shape(start,end,ring,mat){
        // Sample the long rails to keep occlusion local in the triangle preview.
        const sections=wall&&a>=98&&b>=98&&len(sub(rest[a],rest[b]))>.5?32:1;
        const point=(x,[y,z],normal)=>vertex(ids,x,y,z,normal,mat);
        const last=ring.length;
        for(let i=0;i<last;i++){
          const j=(i+1)%last, m=ring[i], q=ring[j];
          const norm=unit(add(mul(u,q[1]-m[1]),mul(n,m[0]-q[0])));
          let l=point(start,m,norm),r=point(start,q,norm);
          for(let k=1;k<=sections;k++){
            const x=start+(end-start)*k/sections,s=point(x,q,norm),d=point(x,m,norm);
            v.indices.push(l,r,s,l,s,d);l=d;r=s;
          }
        }
        for(const x of [start,end]){
          const rim=ring.map(yz=>point(x,yz,mul(t,x===start?-1:1)));
          if(x===start)rim.reverse();
          for(let i=2;i<last;i++)v.indices.push(rim[0],rim[i-1],rim[i]);
        }
      }
      return {
        bar(width,depth,mat,l=0,r=1){
          const y=width/2,z=depth/2,d=Math.min(y,z)*.23;
          shape(l,r,[[-y+d,-z],[y-d,-z],[y,-z+d],[y,z-d],[y-d,z],[-y+d,z],[-y,z-d],[-y,-z+d]],mat);
        },
        round(radius,mat,l=0,r=1,count=14){
          shape(l,r,Array.from({length:count},(_,i)=>{
            const angle=2*Math.PI*i/count;return [radius*Math.cos(angle),radius*Math.sin(angle)];
          }),mat);
        }
      };
    }
    function pin(id,size,axis=Z){
      const end=helper(p=>add(p[id],mul(axis,size)));
      const m=member(id,end);
      m.round(size,graphite,-.38,.3,16);m.round(size*.79,alloy,.31,.46,16);
      m.round(size*.56,chrome,.46,.8,6);m.round(size*.25,black,.8,.83,6);
    }
    if(wall){
      // Four frame rails bridge only the permanently gripped perimeter.
      const corners=[0,6,48,42];
      for(const [i,a] of corners.entries()){
        const b=corners[(i+1)%4];
        const base=id=>helper(p=>add(p[id],[0,0,-.03]));
        member(base(a),base(b)).bar(.049,.084,graphite,-.035,1.035);
        for(const id of [a,(a+b)/2]){
          const top=helper(p=>add(p[id],[0,0,.013]));
          pin(top,.014);
        }
      }
    }else{
      for(const [a,b] of sides.values()){
        // Edges between released halves are absent from the live face list.
        member(a,b).round(pane? .0024:.003,pane?teal:alloy,0,1,8);
      }
    }
    const roles=new Set(scene.links.map(l=>l[2])),seen=new Set();
    const regular=roles.has('Strut')||roles.has('Column')||roles.has('web');
    for(const [i,[a,b,role]] of scene.links.entries()){
      const id=edge(a,b);
      if(inactive.has(i)||seen.has(id)||wall||represented.has(id))continue;
      seen.add(id);
      if(['Sheet','Glass','Shard','shear','Tool','Wing','Leaf'].includes(role))continue;
      const m=member(a,b);
      if(role==='Tether')m.round(.003,amber);
      else if(role==='Fold')m.bar(.083,.006,blue);
      else if(role==='Probe'||role==='Witness')m.round(.004,role==='Probe'?amber:blue);
      else if(role==='Film')m.bar(.014,.002,film);
      else if(role==='Steel'||role==='Axial stock'){
        const pad=role==='Steel'? .025:.012;
        const finish=/Foam/.test(name)?amber:/Rubber/.test(name)?black:/Fascia/.test(name)?blue:alloy;
        m.bar(.02,role==='Steel'? .001:.002,finish);
        m.bar(pad*2.5,pad*1.4,graphite,-.11,0);
        m.bar(pad*2.5,pad*1.4,graphite,1,1.11);
        m.bar(pad*2.6,pad*1.5,amber,-.03,-.02);
        m.bar(pad*2.6,pad*1.5,amber,1.02,1.03);
      }else if(role==='crush chord'||role==='support'){
        m.bar(.047,.043,role==='support'?graphite:blue);
      }else if(role==='Weld')m.round(.006,alloy);
      else if(role==='Brace'||role==='hanger'||role==='Cross brace')m.round(.004,alloy);
      else if(regular||role==='Sheet tab')m.bar(regular? .033:.018,regular? .027:.007,role==='web'?alloy:blue);
      else{
        m.round(.006,role==='Clip'||role==='Latch'?amber:alloy);
        m.round(.011,graphite,.05,.12,8);m.round(.011,amber,.84,.97,6);
      }
    }
    if(roles.has('Leaf')){
      for(const i of [0,1])pin(i,.018,Y);
      if(roles.has('Latch'))pin(4,.013);
    }
    if(roles.has('Clip')){
      for(const i of [0,1,2]){
        const above=helper(p=>add(p[i],[0,.046,0]));
        member(i,above).bar(.052,.032,i===2?blue:graphite,-1,1);
      }
    }
    if(regular)for(let i=0;i<scene.frames[0].positions.length;i++)pin(i,.023);
    if(roles.has('Weld')){
      for(let i=2;i<scene.frames[0].positions.length;i++)member(i-2,i).bar(.011,.047,i%2?blue:alloy,-.025,1.025);
    }
    if(roles.has('Fold'))for(const i of f.grips)pin(i,.014,Y);
    if(roles.has('crush chord')){
      for(const i of [0,scene.frames[0].positions.length-4]){
        for(const [a,b] of [[0,1],[1,3],[3,2],[2,0]])member(i+a,i+b).bar(.048,.012,alloy,-.16,1.16);
      }
    }
    for(const tool of ['Probe','Witness']){
      if(!roles.has(tool)||name.startsWith('Edges'))continue;
      const ids=[...new Set(scene.links.filter(l=>l[2]===tool).flatMap(l=>l.slice(0,2)))];
      const nose=Math.min(...ids),base=ids.filter(i=>i!==nose);
      const centre=helper(p=>mul(base.reduce((s,i)=>add(s,p[i]),[0,0,0]),1/base.length));
      const m=member(nose,centre);
      m.round(.01,alloy,0,.5);m.round(.024,graphite,.48,.73);m.round(.036,tool==='Probe'?amber:blue,.72,1.06);
      m.round(.037,graphite,.81,.86);m.round(.031,alloy,1.06,1.09);
    }
    if(roles.has('Tether')){
      // Fixed-size collars on each mass stay with it when the link fails.
      for(const i of [0,1]){
        const axis=helper(p=>add(p[i],[i?-.04:.04,0,0]));
        const m=member(i,axis);
        m.round(.033,blue,-.58,.58,24);
        for(const t of [-.66,.58])m.round(.034,alloy,t,t+.08,24);
        m.round(.017,graphite,.66,.93);
        m.round(.010,amber,.93,1.10);
      }
    }else if(!scene.faces.length&&!regular&&!roles.has('Weld')&&!roles.has('crush chord')&&!roles.has('Axial stock')&&!roles.has('Steel')){
      for(let i=0;i<scene.frames[0].positions.length;i++)pin(i,.013);
    }
    const byNode=rest.map(()=>[]),normals=rest.map(()=>[0,0,0]);
    faces.forEach((t,i)=>{
      const [a,b,c]=t.map(j=>rest[j]),n=cross(sub(b,a),sub(c,a));
      for(const j of t){byNode[j].push(i);normals[j]=add(normals[j],n)}
    });
    const list=[],starts=[0];
    for(const ids of byNode){list.push(...ids);starts.push(list.length)}
    for(const k of ['positions','colors','normals','bindCoords','bindNormal','bindRest'])v[k]=new Float32Array(v[k]);
    for(const k of ['indices','bindNodes','smooth','material'])v[k]=new Uint32Array(v[k]);
    Object.assign(v,{nodeCount:rest.length,vertexCount:v.material.length,nodeRest:new Float32Array(rest.flat()),
      nodeRestNormal:new Float32Array(normals.flatMap(unit)),normalTris:new Uint32Array(faces.flat()),
      nodeTriStart:new Uint32Array(starts),nodeTriList:new Uint32Array(list),
      nodeBeamStart:new Uint32Array(rest.length+1),nodeBeamList:new Uint32Array(0),beamRest0:new Float32Array([1])});
    function pose(points,frame=f,gain=1){
      const p=points.slice();
      for(const fn of helpers)p.push(fn(p,frame,gain));
      return p;
    }
    return {v,pose,faces,sectorNodes,paintIndexCount};
  }
  // Reuse the shipped renderer unmodified. The recording embeds only these
  // trusted source modules, separately from user-supplied specimen data.
  async function renderer(canvas){
    if(!navigator.gpu || new URLSearchParams(location.search).has('cpu')) return null;
    const adapter=await navigator.gpu.requestAdapter();
    if(!adapter||adapter.limits.maxStorageBuffersPerShaderStage<9)return null;
    const sources=document.getElementById('lab-renderer').textContent;
    const urls=new Map();
    let api;
    if(sources.trim().startsWith('[')){
      const modules=JSON.parse(sources);
      for(const [name,src] of modules){
        const code=src.replace(/^(import .+?)from '\.\/([\w-]+\.mjs)'/gm,(_,prefix,dep)=>{
          if(!urls.has(dep))throw Error('Missing showcase dependency '+dep);
          return prefix+"from '"+urls.get(dep)+"'";
        });
        urls.set(name,URL.createObjectURL(new Blob([code],{type:'text/javascript'})));
      }
      try{api=await import(urls.get('showcase-car-render.mjs'))}
      finally{for(const url of urls.values())URL.revokeObjectURL(url)}
    }else api=await import('../../crates/engine-webgpu/showcase-car-render.mjs');
    const dev=await adapter.requestDevice({requiredLimits:{maxStorageBuffersPerShaderStage:Math.min(10,adapter.limits.maxStorageBuffersPerShaderStage)}}),format=navigator.gpu.getPreferredCanvasFormat();
    const context=canvas.getContext('webgpu');
    context.configure({device:dev,format,alphaMode:'premultiplied'});
    dev.addEventListener('uncapturederror',e=>fallback(e.error));
    dev.lost.then(info=>fallback(Error(info.message)));
    const cars=api.createShowcaseCarRenderer(dev,{format,facility:true,sampleCount:4});
    let model,id,pos,multi,depth;
    const storage=size=>dev.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
    // No synthetic plastic strain history or debris events. Broken links
    // change the live mesh. The lab records no per-beam plastic rest length.
    const rest=storage(16);
    function render(mesh,points,cam){
      if(model!==mesh){
        if(model){cars.removeCar(id);pos.destroy()}
        pos=storage(12*points.length);
        cars.setPositions(pos,rest);
        id=cars.addCar(mesh.v);
        model=mesh;
      }
      const {w,h,k,yaw,pitch,center}=cam;
      if(!depth||depth.width!==canvas.width||depth.height!==canvas.height){
        multi?.destroy();depth?.destroy();
        const texture=format=>dev.createTexture({size:[canvas.width,canvas.height],format,sampleCount:4,usage:GPUTextureUsage.RENDER_ATTACHMENT});
        depth=texture('depth24plus');multi=texture(format);
      }
      const c=Math.cos(yaw),s=Math.sin(yaw),u=Math.cos(pitch),v=Math.sin(pitch);
      const right=[c,0,s],up=[s*v,u,-c*v],front=[-s*u,v,c*u];
      const axes=[mul(right,2*k/w),mul(up,2*k/h),mul(front,-.1)];
      const vp=new Float32Array(16);
      axes.forEach((a,i)=>{
        a.forEach((x,j)=>vp[4*j+i]=x);
        vp[12+i]=-dot(a,center)+(i===2? .5:0);
      });
      vp[15]=1;
      dev.queue.writeBuffer(pos,0,new Float32Array(points.flat()));
      const encoder=dev.createCommandEncoder();
      cars.update(encoder,{dt:0,replay:true});
      const pass=encoder.beginRenderPass({
        colorAttachments:[{view:multi.createView(),resolveTarget:context.getCurrentTexture().createView(),
          loadOp:'clear',storeOp:'discard',clearValue:[0,0,0,0]}],
        depthStencilAttachment:{view:depth.createView(),depthLoadOp:'clear',depthStoreOp:'discard',depthClearValue:1}
      });
      cars.draw(pass,{viewProj:vp,eye:add(center,mul(front,1.7)),height:h,facility:false,light:unit([-.78,.55,.19])});
      pass.end();dev.queue.submit([encoder.finish()]);
    }
    // Optional capture assertion. Only read vertices when explicitly validating.
    async function read(){
      const {buffer,offset,size}=cars.outRange(id);
      const out=dev.createBuffer({size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
      const cmd=dev.createCommandEncoder();
      cmd.copyBufferToBuffer(buffer,offset,out,0,size);dev.queue.submit([cmd.finish()]);
      await out.mapAsync(GPUMapMode.READ);
      const values=new Float32Array(out.getMappedRange().slice(0));
      out.unmap();out.destroy();return values;
    }
    // Report the adapter that drew this recording. A second requestAdapter()
    // from the capture script could select a different device.
    return {render,read,adapterInfo:adapter.info};
  }

  // Triangle-frame fallback for viewers without WebGPU. Faceted lighting,
  // same recorded supports and topology, no production crease envelope.
  function vertices(v,points){
    const out=[];
    for(let i=0;i<v.vertexCount;i++){
      const j=3*i,a=points[v.bindNodes[j]],b=points[v.bindNodes[j+1]],c=points[v.bindNodes[j+2]];
      const d=sub(b,a),e=sub(c,a),h=v.bindCoords[j+2];
      const p=add(a,add(mul(d,v.bindCoords[j]),mul(e,v.bindCoords[j+1])));
      out.push(h?add(p,mul(unit(cross(d,e)),h)):p);
    }
    return out;
  }
  function software(ctx,mesh,points,cam){
    const v=mesh.v,P=vertices(v,points).map(cam.project).map(([x,y,z])=>[x,y,z*cam.k]),tri=[];
    for(let i=0;i<v.indices.length;i+=3){
      const a=v.indices[i],b=v.indices[i+1],c=v.indices[i+2];
      tri.push([a,b,c,P[a][2]+P[b][2]+P[c][2]]);
    }
    ctx.save();ctx.lineWidth=.65;ctx.lineJoin='round';
    for(const [i,j,k] of tri.sort((a,b)=>a[3]-b[3])){
      const a=P[i],b=P[j],c=P[k],n=unit(cross(sub(b,a),sub(c,a)));
      const intensity=.43+.74*Math.abs(dot(n,[.35,.8,.46]));
      const rgb=[0,1,2].map(m=>Math.min(255,Math.round(260*Math.sqrt(v.colors[3*i+m])*intensity)));
      ctx.fillStyle=ctx.strokeStyle='rgba('+rgb.join(',')+','+(v.material[i]===1? .5:1)+')';
      ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.lineTo(c[0],c[1]);ctx.closePath();
      ctx.fill();ctx.stroke();
    }
    ctx.restore();
  }
  let gpu,active,stamp,mesh,points,error;
  const canvas=document.createElement('canvas');
  function fallback(e){
    if(error)return;
    error=e.message||String(e);console.warn('Surface preview',error);gpu=null;requestAnimationFrame(draw);
  }
  const ready=renderer(canvas).then(r=>{if(!error)gpu=r}).catch(fallback);
  function paint(ctx,scene,f,positions,cam){
    const key=JSON.stringify([f.broken,f.slack,f.sheet?.paint]);
    if(scene!==active||stamp!==key){
      mesh=geometry(scene,f);active=scene;stamp=key;
    }
    points=mesh.pose(positions,f,cam.gain);
    const {w,h}=cam;
    const bg=ctx.createLinearGradient(0,0,0,h);
    bg.addColorStop(0,'#bbc9d1');bg.addColorStop(.64,'#eef1f2');bg.addColorStop(.65,'#d5dcdf');bg.addColorStop(1,'#b9c5ca');
    ctx.fillStyle=bg;ctx.fillRect(0,0,w,h);
    ctx.save();ctx.translate(w*.5,h*.894);ctx.scale(w*.27,h*.059);
    const shadow=ctx.createRadialGradient(0,0,0,0,0,1);
    shadow.addColorStop(0,'#16273550');shadow.addColorStop(1,'#18263000');ctx.fillStyle=shadow;ctx.fillRect(-1,-1,2,2);ctx.restore();
    if(gpu){
      try{
        if(canvas.width!==ctx.canvas.width)canvas.width=ctx.canvas.width;
        if(canvas.height!==ctx.canvas.height)canvas.height=ctx.canvas.height;
        gpu.render(mesh,points,cam);
        ctx.drawImage(canvas,0,0,w,h);
      }catch(e){fallback(e)}
    }
    if(!gpu)software(ctx,mesh,points,cam);
    return gpu?'Vehicle skin · WebGPU':'Triangle preview · CPU';
  }
  return {paint,ready,geometry,vertices,liveFaces,contactFaces,sectorRest,get gpu(){return gpu},get error(){return error},
    get mesh(){return mesh},get points(){return points}};
})();
