// Native Y-up coordinates throughout. The same geometry is used for the shaded view,
// part inspection and a small projected ground-shadow mask. No network assets.
const OrbitRenderer = (() => {
  // linear RGB, roughness, metal, clearcoat, light, alpha
  const finishes = {
    Drive:     [.87,.33,.042, .37,.25,0,0,1],
    Rail:      [.80,.093,.045, .4,.38,0,0,1],
    Cell:      [.042,.38,.40, .34,.34,0,0,1],
    Trim:      [.45,.47,.50, .58,.04,0,0,1],
    Steel:     [.095,.112,.134, .35,.60,0,0,1],
    Paint:     [.009,.105,.294, .25,.66,.61,0,1],
    Tyre:      [.013,.014,.017, .72,0,0,0,1],
    Glass:     [.012,.027,.037, .16,.12,.4,0,.64],
    Damaged:   [.21,.29,.33, .34,.12,.5,0,.76],
    Rear:      [.48,.003,.004, .16,.18,.69,0,1],
    Lamp:      [.11,.14,.17, .15,.73,.59,0,1],
    Alloy:     [.48,.53,.59, .25,.85,.26,0,1],
    Projector: [.69,.83,1, .18,.43,.73,.42,1],
    Black:     [.013,.017,.022, .38,.13,0,0,1],
    Vent:      [.072,.08,.095, .31,.55,0,0,1],
    Leather:   [.07,.063,.056, .63,0,0,0,1],
    Clay:      [.50,.54,.55, .54,.08,0,0,1]
  };
  // Diagnostic colors are keyed to the generated part names, never to damage.
  function section(p) {
    if (/^(lump_powertrain|lump_battery|lump_fuel|lump_steering)/.test(p.name)) return 'Drive';
    if (/^(crash_box|bumper_beam|front_rail|radiator_support|door_.*_beam|rail_root|rear_rail|upper_rail)/.test(p.name)) return 'Rail';
    if (/^(seat_|dashboard|steering_wheel|console|carpet|instrument_panel)/.test(p.name)) return 'Trim';
    if (/^(wheel_|rim_|hub_)/.test(p.name)) return p.mat;
    return 'Cell';
  }
  const vertex = `#version 300 es
    layout(location=0) in vec3 position;
    layout(location=1) in vec3 direction;
    uniform vec3 eye, cameraRight, cameraUp, forward;
    uniform vec2 lens, shadowCenter;
    uniform int pass;
    out vec3 point, normal;
    void main() {
      point=position;
      normal=direction;
      vec3 d = position-eye;
      float depth = dot(d,forward);
      // Near 0.01 m, far 100 m.
      gl_Position=vec4(vec2(dot(d,cameraRight),dot(d,cameraUp))*lens,
                       depth*1.00020002-.020002,depth);
      if(pass == 1){
        vec2 projected = position.xz - vec2(.17,.13)*position.y;
        gl_Position=vec4((projected-shadowCenter)/6.,0.,1.);
      }
    }`;
  const fragment = `#version 300 es
    precision highp float;
    precision highp int;
    in vec3 point, normal;
    uniform vec3 eye, barrierCenter, barrierHalf;
    uniform vec2 shadowCenter, yawCS;
    uniform vec4 base, quality;
    uniform int pass;
    uniform sampler2D shade;
    out vec4 color;

    const vec3 backdrop = vec3(.205,.254,.296);
    const vec3 white = vec3(.78,.83,.85);
    const vec3 yellow = vec3(1.,.46,.012);

    vec3 displayColor(vec3 c) {
      c = max(vec3(0.), c);
      vec3 mapped = (c*(2.51*c+.03))/(c*(2.43*c+.59)+.14);
      return pow(clamp(mapped,0.,1.),vec3(1./2.2));
    }
    float line(float d,float width,float blur) {
      return 1.-smoothstep(width-blur,width+blur,abs(d));
    }
    float gridLine(float x, float period, float width, float blur) {
      float d = mod(x+period*.5,period)-period*.5;
      return line(d,width,blur);
    }
    vec3 floorColor() {
      vec2 p = point.xz;
      float d = distance(point,eye);
      float blur = max(.001,length(fwidth(p))*.52);
      vec3 concrete = vec3(.152,.181,.207);
      vec3 surface = mix(concrete,vec3(.05,.065,.078),
                         max(gridLine(p.x+1.5,3.,.004,blur),gridLine(p.y,3.,.004,blur))*.47);
      float x = abs(p.x);
      surface = mix(surface,white,line(x-2.42,.030,blur)*.67);
      surface = mix(surface,yellow,line(x-2.54,.012,blur)*.90);
      float ticks = max(gridLine(p.y,.25,.008,blur)*line(x-2.33,.05,blur),
                        gridLine(p.y,1.25,.014,blur)*line(x-2.23,.15,blur));
      surface = mix(surface,white,ticks*.64);
      // Projected shadow of the current frame, feathered at three spatial scales.
      vec2 uv = (p-shadowCenter)/12.+.5;
      float mask = textureLod(shade,uv,2.).r*.24 + textureLod(shade,uv,3.8).r*.40
                 + textureLod(shade,uv,5.).r*.36;
      surface *= 1.-.865*mask;
      return mix(displayColor(surface*.8),backdrop,smoothstep(6.,25.,d));
    }
    vec3 obstacle(vec3 N) {
      vec3 q = point-barrierCenter;
      vec3 t = vec3(yawCS.x*q.x-yawCS.y*q.z, q.y, yawCS.y*q.x+yawCS.x*q.z);
      vec3 paint = vec3(.18,.208,.232);
      vec3 band = vec3(.025,.032,.044);
      if(max(barrierHalf.x,barrierHalf.z)<.30){
        paint = mix(yellow,band,step(.64,fract(point.y*5.+.32)));
      } else {
        bool edge = abs(t.x) > barrierHalf.x-.14 && t.z < .14-barrierHalf.z;
        if(edge) paint = mix(yellow,band,step(.5,fract(point.y/.32)));
        else if(t.z < .002-barrierHalf.z){
          float mark = line(point.y-1.24,.007,.002);
          mark = max(mark,gridLine(t.x,.2,.007,.002)*line(point.y-1.35,.051,.002));
          paint = mix(paint,white,mark);
        }
      }
      return paint*(.65+.42*max(0.,dot(N,normalize(vec3(.76,1.,.44)))));
    }
    // A broad overhead diffuser with twin longitudinal light strips and two side softboxes.
    // Reflections are a function of direction, independent of camera distance.
    vec3 studio(vec3 r,float rough) {
      float sky=smoothstep(-.34,.88,r.y);
      vec3 env = mix(vec3(.13,.145,.17),vec3(.55,.72,.91),sky);
      float blur=.032+rough*rough*.50;
      float ceiling = line(abs(r.x)-.50,.072,blur)*smoothstep(.18,.55,r.y);
      float side = line(r.y-.28,.072,blur)*smoothstep(.20,.65,abs(r.x));
      float end = line(r.y-.54,.15,blur)*smoothstep(.46,.85,abs(r.z));
      env += (ceiling*vec3(2.55,2.9,3.2)+side*vec3(2.1,2.4,2.9)+end*vec3(1.8,1.75,1.65))
           * (1.-rough)*(1.-rough);
      return env;
    }
    void main(){
      if(pass==1){color=vec4(1.);return;}
      if(pass==2){color=vec4(floorColor(),1.);return;}
      vec3 V=normalize(eye-point);
      vec3 n = normal*inversesqrt(max(dot(normal,normal),1.e-14));
      if(dot(n,V)<0.) n=-n;
      if(pass==3){color=vec4(displayColor(obstacle(n)),1.);return;}
      vec3 L=normalize(vec3(.53,1.,.38)), r=reflect(-V,n);
      float rough=base.w, metal=quality.x, coat=quality.y;
      float grazing = pow(1.-clamp(dot(V,n),0.,1.),5.);
      float diffuse=.38+.30*(n.y*.5+.5)+.74*max(dot(L,n),0.)+.29*max(dot(normalize(vec3(-.7,.4,-1.)),n),0.);
      float occlusion=.52+.48*smoothstep(-.01,.60,point.y);
      vec3 surface=base.rgb*diffuse*(1.-.55*metal);
      vec3 f0=mix(vec3(.04),base.rgb,metal);
      vec3 reflectance=mix(f0,vec3(.86),grazing);
      vec3 gloss = studio(r,rough)*reflectance*(1.-.68*rough);
      gloss += studio(r,.12)*coat*(.038+.22*grazing);
      gloss += pow(max(0.,dot(L,r)),mix(260.,8.,rough))*f0*(1.-rough)*2.;
      vec3 lit=(surface+gloss)*occlusion+base.rgb*quality.z;
      color=vec4(displayColor(lit),quality.w);
    }`;

  // Six independent faces keep the barrier edges sharp when the car is lit smoothly.
  function barrierMesh(box) {
    const p = [], n = [], idx = [];
    const c = Math.cos(box.yaw), s = Math.sin(box.yaw);
    const rotate = ([x,y,z]) => [c*x+s*z, y, c*z-s*x];
    for (let a = 0; a < 3; a++) for (const sign of [-1,1]) {
      const first = p.length / 3;
      for (const [i,j] of [[-1,-1],[1,-1],[1,1],[-1,1]]) {
        const v = [0,0,0];
        v[a] = sign;
        n.push(...rotate(v));
        v[(a+1)%3] = i*sign;
        v[(a+2)%3] = j;
        p.push(...rotate(v.map((x,k) => x*box.half[k])).map((x,k) => x+box.centre[k]));
      }
      idx.push(first,first+1,first+2,first,first+2,first+3);
    }
    return [p,n,idx];
  }

  function create(canvas) {
    const gl = canvas.getContext('webgl2', {alpha:false, antialias:true});
    if (!gl) throw new Error('WebGL 2 is unavailable in this browser.');
    function compile(type, source) {
      const stage = gl.createShader(type);
      gl.shaderSource(stage,source);
      gl.compileShader(stage);
      if (!gl.getShaderParameter(stage,gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(stage));
      return stage;
    }
    const program = gl.createProgram();
    gl.attachShader(program,compile(gl.VERTEX_SHADER,vertex));
    gl.attachShader(program,compile(gl.FRAGMENT_SHADER,fragment));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    const u = {};
    for (const name of 'eye cameraRight cameraUp forward lens shadowCenter pass base quality barrierCenter barrierHalf yawCS'.split(' ')) {
      u[name] = gl.getUniformLocation(program,name);
    }
    const shadow = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D,shadow);
    gl.texStorage2D(gl.TEXTURE_2D,10,gl.RGBA8,512,512);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
    const target = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER,target);
    gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,shadow,0);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)
      throw new Error('Could not initialize the shadow texture.');
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);
    gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);

    function mesh(positions, normals, indices) {
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const buffers = [gl.createBuffer(),gl.createBuffer(),gl.createBuffer()];
      const stream = typeof positions === 'number';
      for (const [i,a] of [positions,normals].entries()) {
        gl.bindBuffer(gl.ARRAY_BUFFER,buffers[i]);
        gl.bufferData(gl.ARRAY_BUFFER,stream ? a : new Float32Array(a),stream ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW);
        gl.vertexAttribPointer(i,3,gl.FLOAT,false,0,0);
        gl.enableVertexAttribArray(i);
      }
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,buffers[2]);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,indices instanceof Uint32Array ? indices : new Uint32Array(indices),gl.STATIC_DRAW);
      return {
        bind() { gl.bindVertexArray(vao); },
        draw(length=indices.length, offset=0) { gl.drawElements(gl.TRIANGLES,length,gl.UNSIGNED_INT,offset*4); },
        update(pos, norm) {
          for (const [i,data] of [pos,norm].entries()) {
            gl.bindBuffer(gl.ARRAY_BUFFER,buffers[i]);
            gl.bufferSubData(gl.ARRAY_BUFFER,0,data);
          }
        },
        dispose() { gl.deleteVertexArray(vao); buffers.forEach(b => gl.deleteBuffer(b)); }
      };
    }
    const floor = mesh([-60,-.001,-60, 60,-.001,-60,60,-.001,60,-60,-.001,60],
      [0,1,0,0,1,0,0,1,0,0,1,0],[0,2,1,0,3,2]);
    let car, barriers, opaque, glass, focus, dirty = true;

    function load(model) {
      car?.dispose();
      barriers?.forEach(({geometry}) => geometry.dispose());
      car = mesh(model.vertices*12, model.vertices*12, model.indices);
      barriers = model.boxes.map(box => ({box,geometry:mesh(...barrierMesh(box))}));
    }

    function pose(positions,normals,parts,center) {
      car.update(positions,normals);
      const translucent = p => p.mat === 'Glass' || p.spans?.every(span => span[8] < 1);
      opaque = parts.filter(p => !translucent(p));
      glass = parts.filter(translucent).map(p => ({...p,
        center: OrbitModel.bounds([p],positions).center}));
      focus = center;
      dirty = true;
    }

    function projectShadow(showBarrier) {
      gl.bindFramebuffer(gl.FRAMEBUFFER,target);
      gl.bindTexture(gl.TEXTURE_2D,null); // Never sample the target while drawing to it.
      gl.viewport(0,0,512,512);
      gl.clearColor(0,0,0,1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.disable(gl.DEPTH_TEST);
      gl.uniform1i(u.pass,1);
      gl.uniform2f(u.shadowCenter,focus[0],focus[2]);
      car.bind();
      for (const p of opaque) car.draw(p.length,p.offset);
      if (showBarrier) for (const {geometry} of barriers) { geometry.bind(); geometry.draw(); }
      gl.bindFramebuffer(gl.FRAMEBUFFER,null);
      gl.bindTexture(gl.TEXTURE_2D,shadow);
      gl.generateMipmap(gl.TEXTURE_2D);
      dirty = false;
    }

    function draw(camera, opts) {
      if (!focus) return;
      const {azimuth, elevation, range, target} = camera;
      const x = Math.sin(azimuth), z = Math.cos(azimuth);
      const h = Math.sin(elevation), d = Math.cos(elevation);
      const axis = [x*d, h, z*d];
      const eye = axis.map((n,i) => target[i]+n*range);
      if (opts.ground && dirty) projectShadow(opts.barrier);
      gl.viewport(0,0,canvas.width,canvas.height);
      gl.clearColor(.205,.254,.296,1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.uniform3fv(u.eye,eye);
      gl.uniform3f(u.cameraRight,z,0,-x);
      gl.uniform3f(u.cameraUp,-x*h,d,-z*h);
      gl.uniform3f(u.forward,-axis[0],-axis[1],-axis[2]);
      gl.uniform2f(u.lens,camera.focal*canvas.height/canvas.width,camera.focal);
      if (opts.ground && eye[1] > 0) {
        gl.uniform1i(u.pass,2); floor.bind(); floor.draw();
      }
      if (opts.barrier) {
        gl.uniform1i(u.pass,3);
        for (const {box,geometry} of barriers) {
          gl.uniform3fv(u.barrierCenter,box.centre);
          gl.uniform3fv(u.barrierHalf,box.half);
          gl.uniform2f(u.yawCS,Math.cos(box.yaw),Math.sin(box.yaw));
          geometry.bind(); geometry.draw();
        }
      }
      gl.uniform1i(u.pass,0);
      car.bind();
      function part(p) {
        const dark = p.lamp && opts.time >= p.damaged;
        if (p.spans && !opts.clay && !opts.cutaway) {
          let start = p.offset;
          for (const [size,r,g,b,rough,metal,coat,light,alpha] of p.spans) {
            // Older finish tables did not label emitters. A separate
            // projector is all emitter, a mixed housing also has chrome.
            const off = dark && (light > 0 || p.mat === 'Projector');
            if (off) gl.uniform4f(u.base,.013,.017,.022,.38);
            else gl.uniform4f(u.base,r,g,b,rough);
            gl.uniform4f(u.quality,metal,coat,off ? 0 : light,alpha);
            car.draw(size,start);
            start += size;
          }
          return;
        }
        const mode = p.mat === 'Glass' && opts.time >= p.damaged ? 'Damaged' :
          dark && (p.mat === 'Projector' || p.mat === 'Rear') ? 'Black' : p.mat;
        const f = finishes[opts.clay ? 'Clay' : opts.cutaway ? section(p) : mode];
        gl.uniform4f(u.base,f[0],f[1],f[2],f[3]);
        gl.uniform4f(u.quality,f[4],f[5],f[6],f[7]);
        car.draw(p.length,p.offset);
      }
      opaque.forEach(part);
      const depth = p => p.center[0]*axis[0]+p.center[1]*axis[1]+p.center[2]*axis[2];
      gl.enable(gl.BLEND);
      gl.depthMask(false);
      glass.sort((a,b) => depth(a)-depth(b)).forEach(part);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }
    return {load, pose, draw, invalidate() { dirty = true; }};
  }
  return {create};
})();
