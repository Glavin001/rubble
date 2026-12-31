// Draws a crash: the solver's metal, or the cars in their paint carried by it. WebGL 2, no library.
//
// The paint file (`paint` example of engine-crash-lab) ties each corner of the Kit's drawing to a
// triangle of the metal: where on it, and how far off. Every moment each triangle's turn since it
// was built is worked out here. How the paint shines goes by that turn evened out over neighbours
// that have turned alike, so that dents are round and folds stay sharp; where it is, by the turn
// evened out over all of them, so that what stands off the metal does not part over a fold. What
// stands far off hangs from the metal instead: it is tied to triangles of `hangers`, places on
// the drawing that each go where the metal round them goes. The rest is the graphics card's.

import { Torn, cuts } from './torn.js';
import { Litter } from './litter.js';

const LIGHT = `
uniform vec3 eye, sun; uniform highp sampler2DShadow shade0, shade1; uniform mat4 from0, from1;
float lit(highp sampler2DShadow map, mat4 from, vec3 p, float wide, float slack) {
  vec3 q = (from * vec4(p, 1.)).xyz * .5 + .5; if (q.x < 0. || q.y < 0. || q.x > 1. || q.y > 1.) return 1.;
  float a = 0., turn = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(.06711056, .00583715)))) * 6.283;
  for (int i = 0; i < 32; i++) { float r = sqrt((float(i) + .5) / 32.), t = float(i) * 2.4 + turn;
    a += texture(map, vec3(q.xy + wide * r * vec2(cos(t), sin(t)), q.z - slack * (1. + 2. * r))); }
  return a / 32.;
}
// The hall: a pale floor, grey walls and long lamps in the ceiling, as blurred as a surface is rough.
vec3 hall(vec3 d, float rough) {
  float soft = .03 + rough * .9, up = d.y;
  vec3 c = mix(vec3(.30, .30, .29), vec3(.17, .185, .20), smoothstep(-soft, soft, up));
  c = mix(c, vec3(.42, .45, .48), smoothstep(.0, .9 + soft, up) * .5);
  if (up > .02) {
    vec2 q = d.xz / up; float dim = 1. / (1. + rough * rough * 14.), w = .10 + soft * 1.6;
    float x = abs(abs(q.x) - 1.15), z = abs(q.y);
    c += vec3(5.2, 5.1, 4.9) * dim * (1. - smoothstep(.22 - w * .5, .22 + w, x)) * (1. - smoothstep(3.6 - w, 3.6 + w * 2., z)) * smoothstep(.02, .12, up);
  }
  return c;
}
vec3 ambient(vec3 n) { return mix(vec3(.24, .235, .22), vec3(.62, .65, .69), .5 + .5 * n.y) * .95; }
vec3 film(vec3 c) { c *= .92; return pow(clamp(c * (2.51 * c + .03) / (c * (2.43 * c + .59) + .14), 0., 1.), vec3(1. / 2.2)); }
// metal: how metallic; coat: how much lacquer.
vec3 surface(vec3 p, vec3 n, vec3 base, float metal, float rough, float coat) {
  vec3 v = normalize(eye - p), h = normalize(v + sun), r = reflect(-v, n);
  float nv = max(dot(n, v), .02), nl = max(dot(n, sun), 0.), nh = max(dot(n, h), 0.), vh = max(dot(v, h), 0.);
  // The steeper the light, the further off a surface has to look, or its own shadow lies on it in stripes.
  float open = lit(shade1, from1, p + n * (.02 + .08 * (1. - abs(n.y))), .035, .0012), bright = nl > 0. ? lit(shade0, from0, p + n * (.012 + .04 * (1. - nl)), .0016, .0004) : 0.;
  open = mix(.16, 1., open);
  float a = max(rough * rough, .003), k = a * .5, d = a / (3.1416 * pow(nh * nh * (a * a - 1.) + 1., 2.)) * a;
  vec3 f0 = mix(vec3(.04), base, metal), f = f0 + (1. - f0) * pow(1. - vh, 5.);
  vec3 spec = f * min(d, 60.) / (4. * (nl * (1. - k) + k) * (nv * (1. - k) + k)) * nl;
  vec3 fe = f0 + (max(vec3(1. - rough), f0) - f0) * pow(1. - nv, 5.);
  vec3 c = base * (1. - metal) * (ambient(n) * open + vec3(1.75, 1.7, 1.6) * nl * bright);
  c += spec * vec3(5., 4.9, 4.7) * bright + fe * hall(r, rough) * mix(.35, 1., open) * smoothstep(-.5, .1, r.y + open);
  if (coat > 0.) {
    float g = coat * (.04 + .96 * pow(1. - nv, 5.)), s = pow(nh, 900.) * 14. * nl * bright;
    c = c * (1. - g) + g * hall(r, .04) * mix(.3, 1., open) + coat * s * (.04 + .96 * pow(1. - vh, 5.)) * 20.;
  }
  return c;
}
vec3 heat(float t) { return t < .33 ? mix(vec3(.62, .64, .62), vec3(1., .74, .12), t / .33) : t < .66 ? mix(vec3(1., .74, .12), vec3(.86, .16, .04), (t - .33) / .33) : mix(vec3(.86, .16, .04), vec3(.22, .01, .05), (t - .66) / .34); }
`;
// Cracks in a windscreen: the edges of cells a few centimetres wide, and the haze between them.
const CRACKS = `
vec2 grain(vec2 p) { return fract(sin(vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)))) * 43758.5453); }
float cracks(vec2 p) {
  float all = .2;
  // Long ones, shorter ones between them, and a web of short ones in some places.
  for (int k = 0; k < 3; k++) {
    vec2 q = p * (k == 0 ? 5.5 : k == 1 ? 13. : 34.) + .05 * sin(p.yx * 61.), c = floor(q); float a = 9., b = 9.;
    for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) { vec2 o = c + vec2(i, j); float d = length(o + grain(o) - q); if (d < a) { b = a; a = d; } else b = min(b, d); }
    float thin = k == 0 ? .008 : k == 1 ? .018 : .05, wide = thin + .8 * max(fwidth(q.x), fwidth(q.y));
    float where = k == 0 ? 1. : smoothstep(k == 1 ? -.9 : -.25, k == 1 ? .2 : .75, sin(p.x * 7. + 1.3) * sin(p.y * 9. + .4) + .5 * sin(p.x * 17. - p.y * 13.));
    all += where * (1. - smoothstep(0., wide, b - a)) * min(1., 1.6 * thin / wide + .25);
  }
  return min(1., all);
}`;
const HEAD = '#version 300 es\nprecision highp float;precision highp int;precision highp sampler2D;\n';

// The paint: three corners of a triangle of metal carry each of its own.
const CARRY = `
in uint tri, skin; in vec2 on; in vec3 skinon; in vec3 off; in vec2 fold; in vec4 tint;
uniform sampler2D place, turn, swing, built, crease; uniform int first, fine; uniform float unit, round_; uniform mat4 m;
vec3 spin(vec4 q, vec3 v) { return v + 2. * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
ivec2 cell(int k) { return ivec2(k & 1023, k >> 10); }
vec3 here;
// Whether what this corner hangs from has been pulled apart, and where the corner was and is.
out float lost; out vec3 was, now;
// How much of the paint has come off there.
out float worn;
// A triangle's strain, and 2 more once it has cracked or 4 once it is gone (fallen to dice, or off as a piece): over 3 nothing is drawn,
// so that a triangle of the drawing that lies only half on what is gone is cut there.
vec3 carry(out vec3 n, out float strain) {
  vec3 w = vec3(1. - on.x - on.y, on), p = vec3(0.), a[3];
  vec3 own = vec3(fold, 1. - abs(fold.x) - abs(fold.y)); if (own.z < 0.) own.xy = (1. - abs(own.yx)) * vec2(own.x < 0. ? -1. : 1., own.y < 0. ? -1. : 1.);
  own = normalize(own); n = vec3(0.);
  int t = int(tri) * 3; here = vec3(0.); lost = 0.;
  for (int k = 0; k < 3; k++) { a[k] = texelFetch(built, cell(t + k), 0).xyz; here += a[k] * w[k]; }
  t += first * 3; was = here + off * unit * 32767.; worn = 0.;
  // Pulled apart, each corner stays whole with the side that it is closer to: one hanger alone and two that are still together, or three alone.
  float apart = texelFetch(place, cell(t), 0).w;
  if (apart < 0.) {
    lost = 1.; int j = int(-apart - .5); if (j > 2) j = w.x >= w.y && w.x >= w.z ? 0 : w.y >= w.z ? 1 : 2; else if (w[j] <= .5) { w[j] = 0.; w /= w.x + w.y + w.z; j = 3; }
    if (j < 3) w = vec3(j == 0, j == 1, j == 2);
  }
  vec3 mid = a[0] * w.x + a[1] * w.y + a[2] * w.z, arm = off * unit * 32767. + here - mid;
  for (int k = 0; k < 3; k++) {
    vec4 x = texelFetch(place, cell(t + k), 0), q = texelFetch(swing, cell(t + k), 0); strain = x.w;
    p += w[k] * (x.xyz + spin(q, arm + round_ * (mid - a[k]))); n += w[k] * spin(texelFetch(turn, cell(t + k), 0), own);
  }
  // The finer sheet over this triangle, if there is one and this is the skin: the three of its points round this corner.
  // What hangs has a place of its own on the metal for that.
  bool hangs = skin != 65535u; int own_ = fine > 0 && int(tint.a * 255. + .5) >> 5 == 4 ? int(texelFetch(crease, cell(first + int(hangs ? skin : tri)), 0).x) : 0;
  if (own_ > 0) {
    vec2 g = clamp(hangs ? skinon.xy : on, 0., 1.) * float(fine); ivec2 i = ivec2(min(floor(g), vec2(fine))); vec2 f = g - vec2(i); bool up = f.x + f.y > 1. && i.x + i.y + 2 <= fine;
    ivec2 at[3] = ivec2[3](up ? i + 1 : i, up ? i + ivec2(0, 1) : i + ivec2(1, 0), up ? i + ivec2(1, 0) : i + ivec2(0, 1));
    vec3 s = up ? vec3(f.x + f.y - 1., 1. - f.x, 1. - f.y) : vec3(1. - f.x - f.y, f), up_ = n, go = vec3(0.); n = vec3(0.); float much = 0.;
    for (int k = 0; k < 3; k++) { ivec2 a = at[k]; if (a.x + a.y > fine) a = i; int e = own_ + 3 * (a.x * (2 * fine + 3 - a.x) / 2 + a.y); vec4 x = texelFetch(crease, cell(e), 0); float off_ = floor(x.w * .5); worn += s[k] * off_ / 127.; go += s[k] * x.xyz; much += s[k] * (x.w - 2. * off_); n += s[k] * (hangs ? spin(texelFetch(crease, cell(e + 2), 0), up_) : spin(texelFetch(crease, cell(e + 1), 0), own)); }
    if (hangs) much *= skinon.z; worn *= much; p += much * go; n = mix(up_, n, much);
  }
  now = p; return p;
}`;
// Paint that has cracked off a crease, in flakes of a few millimetres: `worn` of it has. Where all has, 1 is bare metal and a half its primer round that.
const FLAKES = `
in float worn;
float speck(vec3 p) { return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453); }
float rough3(vec3 p) {
  vec3 c = floor(p), f = fract(p); f = f * f * (3. - 2. * f); float a[4];
  for (int k = 0; k < 4; k++) { vec3 o = c + vec3(0., k & 1, k >> 1); a[k] = mix(speck(o), speck(o + vec3(1., 0., 0.)), f.x); }
  return mix(mix(a[0], a[1], f.y), mix(a[2], a[3], f.y), f.z);
}
float flaked(vec3 p) {
  if (worn < .02) return 0.; float wide = length(fwidth(p)), n = 0., all = 0.;
  for (int k = 0; k < 3; k++) { float f = k == 0 ? 150. : k == 1 ? 390. : 1000., a = k == 0 ? .5 : k == 1 ? .32 : .18; n += a * mix(rough3(p * f), .5, smoothstep(.35, 1.2, wide * f)); }
  // As much of it as has come off, but closer to the crease than halfway to the next point.
  float off = 2. * worn - .2 - smoothstep(.2, .8, n), soft = .03 + .5 * fwidth(off);
  return .5 * smoothstep(-soft, soft, off) + .5 * smoothstep(-soft, soft, off - .1);
}`;
// Of what hangs over a gap only the triangles that would bridge it are left out: those more than twice as long some way as they were.
// `lost` is nought all over a triangle of which nothing is torn; beside one thinner than a pixel it may be anything, also less than nought.
const BRIDGE = `
in float lost; in vec3 was, now;
bool bridge() {
  vec3 a = dFdx(was), b = dFdy(was), c = dFdx(now), d = dFdy(now); if (lost == 0. && fwidth(lost) == 0.) return false;
  float A = dot(a, a), B = dot(a, b), C = dot(b, b), l = max(A * C - B * B, 1e-30), E = dot(c, c), F = dot(c, d), G = dot(d, d), t = .5 * (C * E - 2. * B * F + A * G) / l;
  return t + sqrt(max(t * t - (E * G - F * F) / l, 0.)) > 4.;
}`;

export class Scene {
  constructor(canvas) {
    const gl = this.gl = canvas.getContext('webgl2', { antialias: true, preserveDrawingBuffer: true });
    this.cv = canvas; this.round = .6;
    this.metal = this.program(`in vec3 p;in vec3 c;in float s;uniform mat4 m;out vec3 w,col,b;out float strain;
      void main(){w=p;col=c;strain=s;int k=gl_VertexID%3;b=vec3(k==0,k==1,k==2);gl_Position=m*vec4(p,1.);}`, LIGHT + `
      in vec3 w,col,b;in float strain;uniform float mesh,dents;out vec4 o;
      void main(){vec3 n=normalize(cross(dFdx(w),dFdy(w)));bool cracked=strain>1.5;vec3 base=mix(cracked?vec3(.62,.66,.66):col*col,heat(clamp(cracked?strain-2.:strain,0.,1.)),dents);if(!gl_FrontFacing&&dents<.5)base*=.55;
      vec3 c=surface(w,n,base,0.,.55,.15);vec3 e=b/fwidth(b);float line=1.-smoothstep(.6,1.5,min(e.x,min(e.y,e.z)));
      o=vec4(mix(film(c),vec3(.05),line*mesh*.75),1.);}`);
    this.floor = this.program(`in vec3 p;uniform mat4 m;out vec3 w;void main(){w=p;gl_Position=m*vec4(p,1.);}`, LIGHT + `
      in vec3 w;uniform vec3 mid;uniform float cell,size;out vec4 o;
      void main(){vec2 u=w.xz/cell,g=abs(fract(u-.5)-.5)/fwidth(u),t=abs(fract(u*.5)*2.-1.);float line=1.-min(min(g.x,g.y),1.);
      float open=mix(.1,1.,lit(shade1,from1,w+vec3(0.,.02,0.),.05,.0012)),bright=lit(shade0,from0,w+vec3(0.,.005,0.),.003,.0004);
      vec2 a=floor(w.xz*7.);float grain=fract(sin(dot(a,vec2(12.9898,78.233)))*43758.5)*.012;
      vec3 v=normalize(eye-w),c=(vec3(.215,.212,.20)+grain)*(ambient(vec3(0.,1.,0.))*open+vec3(1.75,1.7,1.6)*max(sun.y,0.)*bright);
      c=mix(c,c*.55,line*.7);c+=(.03+.5*pow(1.-max(v.y,0.),5.))*hall(reflect(-v,vec3(0.,1.,0.)),.45)*open;
      float far=1.-exp(-pow(length(w.xz-mid.xz)/size,2.));o=vec4(film(mix(c,vec3(.075,.078,.075),far)),1.);}`);
    const vert = CARRY + `uniform vec3 eye;uniform float under[16];out vec3 w,nn;flat out int look;out vec4 col;out float strain;out vec2 pane;
      void main(){w=carry(nn,strain);pane=vec2(here.x,here.y*2.);look=int(tint.a*255.+.5);int layer=look>>5;look&=31;col=vec4(tint.rgb,1.);gl_Position=m*vec4(w,1.);
      // Structure lies under the paint, trim on it, and the back of a sheet behind its front. The metal of two sheets never
      // crosses, but each drawing stands off its own: so the skin that is looked at from outside counts as a little closer than
      // it is (4), what is on it closer still (2), what is in it further (1), and a door's lining, from behind, much further (3).
      float deep=under[look]+(dot(nn,eye-w)<0.?(layer==3?.15:.01):(layer==4?-.02:0.))+(layer==1?(fine>0?.03:.01):layer==2?-.032:0.);if(deep!=0.){vec4 q=m*vec4(w+normalize(w-eye)*deep,1.);gl_Position.z=q.z/q.w*gl_Position.w;}}`;
    // Its back is seen where it faces away as a whole: a small triangle in a crease may have turned over alone.
    this.paint = this.program(vert, LIGHT + CRACKS + BRIDGE + FLAKES + `
      in vec3 w,nn;flat in int look;in vec4 col;in float strain;in vec2 pane;uniform vec4 colors[16],ways[16];uniform vec3 body;uniform float dents,clear;out vec4 o;
      void main(){vec3 n=normalize(nn),g=cross(dFdx(w),dFdy(w));if(strain>3.||bridge())discard;vec3 v=normalize(eye-w);if(dot(g,v)<0.)g=-g;bool back=dot(n,g)<0.&&dot(n,v)<0.;if(back)n=-n;
      vec4 c=colors[look]*col,k=ways[look];bool painted=k.w>1.5;if(painted){vec3 own=body.x<0.?c.rgb:body;c.rgb=back?own*.35:own;}
      if(clear>.5){float nv=abs(dot(n,v)),f=.045+.955*pow(1.-nv,5.);vec3 r=hall(reflect(-v,n),.03);float a=clamp(c.a+f,0.,.94);
        vec3 h=normalize(v+sun);o=vec4(film((r*f+c.rgb*c.a*ambient(n)+pow(max(dot(n,h),0.),900.)*6.)/a),a);
        float k=smoothstep(1.2,1.8,strain);if(k>0.){k*=cracks(pane);o=mix(o,vec4(film(vec3(.75,.80,.79)*(.35+ambient(n))),1.),k*.85);}return;}
      vec3 base=mix(c.rgb,heat(clamp(strain,0.,1.)),painted?dents:dents*.0);
      vec3 made=vec3(k.x*(1.-dents*float(painted)),k.y,painted?.9:k.z);float off=back||dents>.5?0.:flaked(was);
      if(off>0.){float bare=max(0.,2.*off-1.),half_=min(1.,2.*off);base=mix(mix(base,vec3(.20,.205,.20),half_),vec3(.50,.50,.49),bare);made=mix(mix(made,vec3(0.,.8,0.),half_),vec3(.95,.42,0.),bare);}
      o=vec4(film(surface(w,n,base,made.x,made.y,made.z)),1.);}`);
    this.dark = this.program(CARRY + `out float strain;void main(){vec3 n;gl_Position=m*vec4(carry(n,strain),1.);}`, BRIDGE + 'uniform vec3 id;in float strain;out vec4 o;void main(){if(strain>3.||bridge())discard;o=vec4(id,1.);}');
    this.dim = this.program(`in vec3 p;uniform mat4 m;void main(){gl_Position=m*vec4(p,1.);}`, 'void main(){}');
    this.dice = this.program(`in vec4 p;uniform mat4 m;uniform float tall;flat out float seed;out vec3 w;out float thin;
      void main(){w=p.xyz;seed=p.w;gl_Position=m*vec4(w,1.);float px=(.006+.006*fract(seed*91.7))*tall/gl_Position.w;thin=min(1.,px*px/2.);gl_PointSize=max(1.4,px);}`, LIGHT + `
      flat in float seed;in vec3 w;in float thin;out vec4 o;
      void main(){vec3 r=fract(seed*vec3(917.3,531.7,277.9));float t=r.x*6.283;vec2 c=mat2(cos(t),sin(t),-sin(t),cos(t))*(gl_PointCoord-.5);if(max(abs(c.x),abs(c.y))>.42)discard;
      vec3 n=normalize(r*2.-1.+vec3(0.,.4,0.)),v=normalize(eye-w);n*=sign(dot(n,v)+1e-4);float f=.08+.92*pow(1.-dot(n,v),3.);
      o=vec4(film(vec3(.30,.40,.37)*ambient(n)*mix(.4,1.,lit(shade1,from1,w+n*.01,.02,.0012))+f*hall(reflect(-v,n),.1)),thin);}`);
    this.litter = new Litter(this, LIGHT);
    this.maps = [4096, 384].map(n => this.map(n));
    this.buf = Object.fromEntries('pcsfd'.split('').map(k => [k, gl.createBuffer()]));
    this.vao = this.vertex(this.metal, [['p', 'p', 3], ['c', 'c', 3], ['s', 's', 1]]);
    this.vaoDim = this.vertex(this.dim, [['p', 'p', 3]]);
    this.vaoDice = this.vertex(this.dice, [['p', 'd', 4]]);
    this.vaoFloor = this.vertex(this.floor, [['p', 'f', 3]]);
  }
  program(v, f) {
    const gl = this.gl, p = gl.createProgram();
    for (const [t, s] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) {
      const o = gl.createShader(t); gl.shaderSource(o, HEAD + s); gl.compileShader(o);
      if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(o));
      gl.attachShader(p, o);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
    const at = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const u = gl.getActiveUniform(p, i).name; at[u.replace('[0]', '')] = gl.getUniformLocation(p, u) }
    return { p, at };
  }
  vertex({ p }, list) {
    const gl = this.gl, a = gl.createVertexArray(); gl.bindVertexArray(a);
    for (const [name, b, n] of list) { const k = gl.getAttribLocation(p, name); if (k < 0) continue; gl.bindBuffer(gl.ARRAY_BUFFER, this.buf[b]); gl.enableVertexAttribArray(k); gl.vertexAttribPointer(k, n, gl.FLOAT, false, 0, 0) }
    return a;
  }
  map(n) {
    const gl = this.gl, t = gl.createTexture(), f = gl.createFramebuffer(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, n, n);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE], [gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, t, 0); gl.drawBuffers([gl.NONE]); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { n, t, f };
  }
  numbers(rows) {
    const gl = this.gl, t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, 1024, rows);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    return { t, rows, v: new Float32Array(4096 * rows) };
  }
  fill(x) { const gl = this.gl; gl.bindTexture(gl.TEXTURE_2D, x.t); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 1024, x.rows, gl.RGBA, gl.FLOAT, x.v) }

  store(d) { const gl = this.gl, b = gl.createBuffer(); gl.bindVertexArray(null); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, d, gl.STATIC_DRAW); return b }
  /// The corners in `vb` as the triangles `ids`, for the paint and for its shadow.
  cloth(vb, ids, skins) {
    const gl = this.gl, ib = gl.createBuffer(), vao = {};
    for (const k of ['paint', 'dark']) {
      const a = vao[k] = gl.createVertexArray(); gl.bindVertexArray(a); gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
      if (k === 'paint') gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, ids, gl.DYNAMIC_DRAW);
      for (const [name, n, type, from] of [['on', 2, gl.UNSIGNED_SHORT, 2], ['off', 3, gl.SHORT, 6], ['fold', 2, gl.SHORT, 12], ['tint', 4, gl.UNSIGNED_BYTE, 16]]) {
        const l = gl.getAttribLocation(this[k].p, name); if (l < 0) continue; gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, n, type, true, 20, from);
      }
      const l = gl.getAttribLocation(this[k].p, 'tri'); gl.enableVertexAttribArray(l); gl.vertexAttribIPointer(l, 1, gl.UNSIGNED_SHORT, 20, 0);
      const s = gl.getAttribLocation(this[k].p, 'skin'), o = gl.getAttribLocation(this[k].p, 'skinon');
      if (skins) { gl.bindBuffer(gl.ARRAY_BUFFER, skins); gl.enableVertexAttribArray(s); gl.vertexAttribIPointer(s, 1, gl.UNSIGNED_SHORT, 8, 0); gl.enableVertexAttribArray(o); gl.vertexAttribPointer(o, 3, gl.UNSIGNED_SHORT, true, 8, 2) } else gl.vertexAttribI4ui(s, 65535, 0, 0, 0);
    }
    gl.bindVertexArray(null); return { vb, ib, vao };
  }
  /// Each car's own drawing, cut where its metal tears: the triangles there are, and after them the pieces.
  tear(torn) {
    const gl = this.gl, w = this.wear, more = [];
    if (this.cut) { gl.deleteBuffer(this.cut[0].vb); if (this.cut[0].skins) gl.deleteBuffer(this.cut[0].skins); for (const c of this.cut) { gl.deleteBuffer(c.ib); Object.values(c.vao).forEach(a => gl.deleteVertexArray(a)) } }
    this.cut = null; if (!this.cars.length || !torn.from.length) return;
    const all = this.cars.map(car => cuts(w, this.r, torn, car, w.h.corners + more.length, more)), corners = new Uint8Array(w.corners.length + 20 * more.length);
    corners.set(w.corners); more.forEach((b, k) => corners.set(b, w.corners.length + 20 * k)); const vb = this.store(corners); let skins = null;
    if (w.skins) { const all = new Uint8Array(w.skins.length + 8 * more.length).fill(255); all.set(w.skins); skins = this.store(all) }
    this.cut = all.map(cut => { const n = cut.reduce((n, c) => n + c.pieces.length, 0), ids = new Uint32Array(w.ids.length + n); ids.set(w.ids); return { ...this.cloth(vb, ids, skins), skins, cut, ids, n, done: 0 } });
  }
  /// The pieces there are at the time `T`, in place of what they are pieces of.
  rend(T) {
    const gl = this.gl, w = this.wear; if (!this.cut) return;
    for (const c of this.cut) {
      let n = 0; while (n < c.cut.length && c.cut[n].when <= T) n++; if (n === c.done) continue;
      let at = w.ids.length; c.cut.forEach(({ k, pieces }, j) => { const cut = j < n; for (let i = 0; i < 3; i++) c.ids[3 * k + i] = cut ? 0 : w.ids[3 * k + i]; pieces.forEach(i => c.ids[at++] = cut ? i : 0) });
      c.done = n; gl.bindVertexArray(null); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, c.ib); gl.bufferSubData(gl.ELEMENT_ARRAY_BUFFER, 0, c.ids);
    }
  }
  worn(c) { return this.cut?.[c] ?? this.wear }
  /// Everything of a car that is not clear.
  solid(c, k) { const gl = this.gl, w = this.worn(c); gl.bindVertexArray(w.vao[k]); gl.drawElements(gl.TRIANGLES, 3 * this.wear.h.solid, gl.UNSIGNED_INT, 0); if (w.n) gl.drawElements(gl.TRIANGLES, w.n, gl.UNSIGNED_INT, 4 * this.wear.ids.length) }

  /// The Kit's drawing, for cars built of the same metal as `bytes` was made for.
  dress(bytes) {
    const gl = this.gl, dv = new DataView(bytes), long = dv.getUint32(0, true), h = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 4, long)));
    let at = 4 + long; const take = (T, n) => { const a = new T(bytes, at, n); at += a.byteLength; return a };
    const points = take(Float32Array, 3 * h.points), tris = take(Uint32Array, 3 * h.tris), corners = take(Uint8Array, 20 * h.corners), ids = take(Uint32Array, 3 * (h.solid + h.clear)), skins = h.skins ? take(Uint8Array, 8 * h.corners) : null;
    const w = this.wear = { h, points, tris, corners, ids, skins }; Object.assign(w, this.cloth(this.store(corners), ids, skins && this.store(skins)));
    w.colors = new Float32Array(64); w.ways = new Float32Array(64); w.under = new Float32Array(16);
    h.looks.forEach((l, i) => { w.colors.set(l.color, 4 * i); w.ways.set([l.metallic, l.rough, l.coat, l.name === 'paint' ? 2 : 0], 4 * i); w.under[i] = l.name === 'metal_bare' ? .015 : 0 });
    const all = w.all = h.tris + h.whole.length + h.nets.length; w.built = this.numbers(Math.ceil(3 * all / 1024)); w.base = new Float32Array(9 * h.tris); w.area = new Float32Array(h.tris);
    for (let t = 0; t < h.tris; t++) {
      const c = [0, 1, 2].map(k => points.subarray(3 * tris[3 * t + k], 3 * tris[3 * t + k] + 3));
      c.forEach((p, k) => w.built.v.set(p, 4 * (3 * t + k))); w.area[t] = axes(c[0], c[1], c[2], w.base, 9 * t);
    }
    // What keeps its shape: the middle of the metal it is fixed to stands for a triangle.
    w.whole = h.whole.map((on, j) => {
      const was = new Float32Array(3 * on.length), mid = [0, 0, 0];
      on.forEach((c, i) => { for (let k = 0; k < 3; k++) mid[k] += (was[3 * i + k] = points[3 * tris[c] + k]) / on.length });
      for (let i = 0; i < was.length; i++) was[i] -= mid[i % 3];
      for (let k = 0; k < 3; k++) w.built.v.set(mid, 4 * (3 * (h.tris + j) + k));
      return { on, was };
    });
    // What hangs: where each hanger was, and of each triangle it follows which, where on it, and how much.
    const H = h.hangers.length, each = w.each = new Uint32Array(H + 1); h.hangers.forEach((g, j) => each[j + 1] = each[j] + (g.length - 3) / 4);
    const m = each[H], hang = w.hang = { tri: new Uint32Array(m), on: new Float32Array(3 * m), arm: new Float32Array(9 * m), share: new Float32Array(m), at: new Float32Array(7 * H), was: new Float32Array(3 * H) };
    h.hangers.forEach((g, j) => {
      hang.was.set(g.slice(0, 3), 3 * j);
      for (let e = each[j], k = 3; e < each[j + 1]; e++, k += 4) {
        const t = g[k], on = [1 - g[k + 1] - g[k + 2], g[k + 1], g[k + 2]]; hang.tri[e] = t; hang.share[e] = g[k + 3]; hang.on.set(on, 3 * e);
        for (let c = 0; c < 3; c++) for (let a = 0; a < 3; a++) hang.arm[9 * e + 3 * c + a] = g[a] - w.built.v[4 * (3 * t + c) + a];
      }
    });
    // How far off its metal each still follows it, and how long each side of a triangle of them may get (one over its square): metal is drawn out further
    // than trim before it tears.
    w.net = { nets: Uint32Array.from(h.nets.flat()), wide: Float32Array.from({ length: H }, (_, j) => .06 + .5 * Math.hypot(...hang.arm.subarray(9 * each[j], 9 * each[j] + 3))), most: Float32Array.from({ length: 3 * h.nets.length }, (_, i) => {
      const j = i / 3 | 0, k = i % 3, [a, b] = [h.nets[j][k], h.nets[j][(k + 1) % 3]], [more, by] = h.metal[j] ? [2.5, .1] : [1.6, .03];
      return (more * Math.hypot(...[0, 1, 2].map(c => hang.was[3 * a + c] - hang.was[3 * b + c])) + by) ** -2;
    }) };
    h.nets.forEach((net, j) => net.forEach((g, k) => { for (let a = 0; a < 3; a++) w.built.v[4 * (3 * (h.tris + h.whole.length + j) + k) + a] = hang.was[3 * g + a] }));
    this.fill(w.built);
    // The triangles round each point.
    w.start = new Uint32Array(h.points + 1); for (const i of tris) w.start[i + 1]++; for (let i = 0; i < h.points; i++) w.start[i + 1] += w.start[i];
    const next = w.start.slice(); w.around = new Uint32Array(tris.length); w.corner = new Uint32Array(tris.length); tris.forEach((i, k) => { w.corner[next[i]] = k; w.around[next[i]++] = k / 3 | 0 });
  }

  /// A recording: its triangles, their colours, and which are the first of each car.
  use(r, colors) {
    const gl = this.gl, n = r.tris.length; this.r = r; this.v = new Float32Array(3 * n); this.s = new Float32Array(n);
    for (const [b, d, how] of [['c', colors, gl.STATIC_DRAW], ['p', this.v, gl.DYNAMIC_DRAW], ['s', this.s, gl.DYNAMIC_DRAW]]) { gl.bindBuffer(gl.ARRAY_BUFFER, this.buf[b]); gl.bufferData(gl.ARRAY_BUFFER, d, how) }
    const w = this.wear, T = w && w.h.tris, cars = r.cars || [], torn = this.torn = new Torn(r), was = k => torn.root(r.tris[k]);
    // Dressed only if every car is built as the drawing's was.
    this.cars = w && cars.length && cars.every(c => { for (let k = 0; k < 3 * T; k += 97) if (was(3 * c + k) - was(3 * c) !== w.tris[k] - w.tris[0]) return false; return 3 * (c + T) <= n }) ? cars : [];
    this.clothed = 3 * (this.cars.length * (T || 0));
    for (const k of ['place', 'turn', 'swing']) { if (this[k]) gl.deleteTexture(this[k].t); this[k] = this.cars.length ? this.numbers(Math.ceil(3 * this.cars.length * w.all / 1024)) : null }
    // When each triangle of hangers was first seen torn (s).
    this.snapped = new Float64Array(this.cars.length * (w ? w.h.nets.length : 0)).fill(Infinity);
    this.tear(torn);
    // For each triangle of the cars where its finer sheet is told, and then those.
    if (this.crease) gl.deleteTexture(this.crease.t); this.crease = null; const f = this.folds = this.cars.length ? r.folded : null; if (!f) return;
    const all = this.cars.length * w.all, x = this.crease = this.numbers(Math.ceil((all + 1 + 3 * f.each * f.cells.length) / 1024)), of = c => { let k = this.cars.length - 1; while (k > 0 && this.cars[k] > c) k--; return k };
    f.of = Array.from(f.cells, of); f.cells.forEach((c, k) => { const i = f.of[k]; x.v[4 * (i * w.all + c - this.cars[i])] = all + 1 + 3 * f.each * k });
    f.turns = new Float32Array(4 * n / 3); f.built = new Float32Array(3 * n);
    this.cars.forEach(c => { for (let k = 0; k < 3 * T; k++) for (let a = 0; a < 3; a++) f.built[9 * c + 3 * k + a] = w.points[3 * w.tris[k] + a] });
  }
  /// The dice of the panes that have shattered: `n` of them, each at four of these numbers.
  strew(place, n) { const gl = this.gl; this.strewn = n; if (n) { gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.d); gl.bufferData(gl.ARRAY_BUFFER, place, gl.DYNAMIC_DRAW, 0, 4 * n) } }
  /// What else the crash scatters (debris.js), or nothing.
  scatter(debris, T) { this.litter.use(debris); this.litter.pose(T) }
  get dressed() { return this.cars?.length > 0 }

  /// Where every corner of the metal is at a `time`, and how strained: `v` and `s` are filled in.
  pose(painted, time) {
    const gl = this.gl; this.time = time;
    for (const [b, d] of [['p', this.v], ['s', this.s]]) { gl.bindBuffer(gl.ARRAY_BUFFER, this.buf[b]); gl.bufferSubData(gl.ARRAY_BUFFER, 0, d) }
    if (!painted || !this.dressed) return;
    this.rend(time);
    const w = this.wear, T = w.h.tris, now = this.now ??= new Float32Array(9), P = this.place.v, Q = this.turn.v, S = this.swing.v, A = w.all, q = w.q ??= new Float32Array(4 * T);
    this.cars.forEach((car, c) => {
      for (let t = 0; t < T; t++) {
        const o = 9 * (car + t), v = this.v; axes(v.subarray(o, o + 3), v.subarray(o + 3, o + 6), v.subarray(o + 6, o + 9), now, 0);
        turned(now, w.base, 9 * t, q, 4 * t);
        for (let k = 0; k < 3; k++) { const a = 4 * (3 * (c * A + t) + k); P[a] = v[o + 3 * k]; P[a + 1] = v[o + 3 * k + 1]; P[a + 2] = v[o + 3 * k + 2]; P[a + 3] = this.s[3 * (car + t)] }
      }
      for (let t = 0; t < T; t++) for (let k = 0; k < 3; k++) {
        const i = w.tris[3 * t + k], a = 4 * t; let x = 0, y = 0, z = 0, u = 0, X = 0, Y = 0, Z = 0, U = 0;
        // Those that are not torn from it, if the point tore.
        const own = this.r.tris[3 * (car + t) + k], torn = this.torn, tore = torn.hit.has(torn.root(own));
        for (let j = w.start[i]; j < w.start[i + 1]; j++) {
          const s = w.around[j], b = 4 * s, d = q[a] * q[b] + q[a + 1] * q[b + 1] + q[a + 2] * q[b + 2] + q[a + 3] * q[b + 3];
          if (!tore || torn.parted(own, this.r.tris[3 * car + w.corner[j]]) > time) { const f = w.area[s] * (d < 0 ? -1 : 1); X += f * q[b]; Y += f * q[b + 1]; Z += f * q[b + 2]; U += f * q[b + 3] }
          // All of it if turned within 30 degrees of this one, none beyond 70.
          let f = Math.min(1, Math.max(0, (Math.abs(d) - .819) / .147)); f = (s === t ? 1 : f) * w.area[s] * (d < 0 ? -1 : 1);
          x += f * q[b]; y += f * q[b + 1]; z += f * q[b + 2]; u += f * q[b + 3];
        }
        const l = 1 / (Math.sqrt(x * x + y * y + z * z + u * u) || 1), e = 4 * (3 * (c * A + t) + k); Q[e] = x * l; Q[e + 1] = y * l; Q[e + 2] = z * l; Q[e + 3] = u * l;
        const L = 1 / (Math.sqrt(X * X + Y * Y + Z * Z + U * U) || 1); S[e] = X * L; S[e + 1] = Y * L; S[e + 2] = Z * L; S[e + 3] = U * L;
      }
      this.folds?.turns.set(q, 4 * car);
      w.whole.forEach(({ on, was }, j) => {
        const mid = [0, 0, 0], v = this.v, from = 9 * car, m = new Float64Array(9);
        for (const i of on) for (let k = 0; k < 3; k++) mid[k] += v[from + 3 * i + k] / on.length;
        on.forEach((i, n) => { for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) m[3 * a + b] += was[3 * n + a] * (v[from + 3 * i + b] - mid[b]) });
        const q = best(m); for (let k = 0; k < 3; k++) { const e = 4 * (3 * (c * A + T + j) + k); P.set([...mid, 0], e); Q.set(q, e); S.set(q, e) }
      });
      this.hold(c * A, time);
    });
    this.fill(this.place); this.fill(this.turn); this.fill(this.swing);
    if (this.folds) { const f = this.folds; f.tell(this.v, f.built, f.turns, this.swing.v, (c, k) => 12 * (f.of[k] * w.all + c - this.cars[f.of[k]]), this.crease.v, 4 * (this.cars.length * w.all + 1)); this.fill(this.crease) }
  }
  /// Where the hangers of the car whose triangles start at `from` are, and so what hangs from them.
  hold(from, time) {
    const w = this.wear, { h, hang, each } = w, { tri, on, arm, share, at } = hang, P = this.place.v, Q = this.turn.v, S = this.swing.v, H = h.hangers.length, over = [0, 0, 0];
    for (let j = 0; j < H; j++) {
      let X = 0, Y = 0, Z = 0, a = 0, b = 0, c = 0, d = 0, all = 0, x0 = 0, y0 = 0, z0 = 0, most = 0;
      for (let e = each[j]; e < each[j + 1]; e++) {
        let px = 0, py = 0, pz = 0, qa = 0, qb = 0, qc = 0, qd = 0; const t = 4 * 3 * (from + tri[e]);
        for (let k = 0; k < 3; k++) {
          const f = on[3 * e + k], i = t + 4 * k, u = S[i], v = S[i + 1], r = S[i + 2], s = S[i + 3], p = arm[9 * e + 3 * k], q = arm[9 * e + 3 * k + 1], o = arm[9 * e + 3 * k + 2];
          const l = v * o - r * q + s * p, m = r * p - u * o + s * q, n = u * q - v * p + s * o;
          px += f * (P[i] + p + 2 * (v * n - r * m)); py += f * (P[i + 1] + q + 2 * (r * l - u * n)); pz += f * (P[i + 2] + o + 2 * (u * m - v * l));
          const g = qa * u + qb * v + qc * r + qd * s < 0 ? -f : f; qa += g * u; qb += g * v; qc += g * r; qd += g * s;
        }
        // Metal that would take it elsewhere than the closest does has come away: the more so, the less it counts.
        if (e === each[j]) { x0 = px; y0 = py; z0 = pz; most = w.net.wide[j] }
        const f = share[e] * Math.max(0, 1 - Math.sqrt((px - x0) * (px - x0) + (py - y0) * (py - y0) + (pz - z0) * (pz - z0)) / most), g = a * qa + b * qb + c * qc + d * qd < 0 ? -f : f;
        X += f * px; Y += f * py; Z += f * pz; all += f; a += g * qa; b += g * qb; c += g * qc; d += g * qd;
      }
      const l = 1 / (Math.sqrt(a * a + b * b + c * c + d * d) || 1), o = 7 * j; at[o] = X / all; at[o + 1] = Y / all; at[o + 2] = Z / all; at[o + 3] = a * l; at[o + 4] = b * l; at[o + 5] = c * l; at[o + 6] = d * l;
    }
    // What is drawn out this far has torn, and stays so: which of the three is alone then, or 3 if each is.
    const first = from + h.tris + h.whole.length, { nets, most: far } = w.net, tore = this.snapped, own = from / w.all * h.nets.length;
    for (let j = 0, N = h.nets.length; j < N; j++) {
      let whole = 0, n = 0, long = -1; const f = 3 * j;
      for (let k = 0; k < 3; k++) {
        const a = 7 * nets[f + k], b = 7 * nets[f + (k + 1) % 3], x = at[a] - at[b], y = at[a + 1] - at[b + 1], z = at[a + 2] - at[b + 2], l = over[k] = (x * x + y * y + z * z) * far[f + k];
        if (l > 1) n++; if (long < 0 || l > over[long]) long = k;
      }
      const i = own + j; if (n && time < tore[i]) tore[i] = time;
      // The side k goes from the corner k to the next. If one has gone, that end of it is alone which is pulled the more at the other; if two, the end they share.
      if (n || time >= tore[i]) { const to = (long + 1) % 3; whole = -1 - (n > 2 ? 3 : over[(long + 2) % 3] > over[to] ? long : to) }
      for (let k = 0; k < 3; k++) { const e = 4 * (3 * (first + j) + k), o = 7 * nets[f + k]; P[e] = at[o]; P[e + 1] = at[o + 1]; P[e + 2] = at[o + 2]; P[e + 3] = whole; for (let i = 0; i < 4; i++) Q[e + i] = S[e + i] = at[o + 3 + i] }
    }
  }

  /// The name of the part drawn at a pixel of the canvas, and which car's it is: every part once more, each in a colour of its own.
  at(see, x, y) {
    const gl = this.gl, { h } = this.wear, p = new Uint8Array(4);
    gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    this.cars.forEach((_, c) => {
      gl.bindVertexArray(this.worn(c).vao.dark);
      this.set(this.dark, { ...this.carried(c), m: see.m });
      h.meshes.reduce((from, [, to], k) => { const id = 1 + c * h.meshes.length + k; gl.uniform3f(this.dark.at.id, (id & 255) / 255, (id >> 8) / 255, 0); gl.drawElements(gl.TRIANGLES, 3 * (to - from), gl.UNSIGNED_INT, 12 * from); return to }, 0);
    });
    gl.readPixels(x, this.cv.height - 1 - y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, p);
    const id = p[0] + 256 * p[1] - 1, n = h.meshes.length; return id < 0 ? null : [h.meshes[id % n][0], id / n | 0];
  }

  set(p, list) {
    const gl = this.gl; gl.useProgram(p.p);
    for (const [k, v] of Object.entries(list)) {
      const u = p.at[k]; if (u === undefined) continue;
      if (v.t) { gl.activeTexture(gl.TEXTURE0 + v.unit); gl.bindTexture(gl.TEXTURE_2D, v.t); gl.uniform1i(u, v.unit) }
      else if (k === 'first' || k === 'fine') gl.uniform1i(u, v); else if (typeof v === 'number') gl.uniform1f(u, v);
      else if (k[0] !== 'u' && v.length === 16) gl.uniformMatrix4fv(u, false, v); else if (v.length === 64) gl.uniform4fv(u, v); else if (k === 'under') gl.uniform1fv(u, v); else gl.uniform3fv(u, v);
    }
    gl.activeTexture(gl.TEXTURE0);
  }
  carried(c) { return { place: { ...this.place, unit: 2 }, turn: { ...this.turn, unit: 3 }, swing: { ...this.swing, unit: 5 }, built: { ...this.wear.built, unit: 4 }, crease: { ...(this.crease ?? this.wear.built), unit: 6 }, fine: this.folds?.fine ?? 0, first: c * this.wear.all, unit: this.wear.h.unit, round_: this.round } }

  /// `see`: the view's matrix `m`, `eye`, `mid`, `size` of what is looked at, `low` floor; `opt`: painted, mesh, dents; `body`: each car's paint, or [-1, 0, 0] for the colours that are in its drawing.
  draw(see, opt, body) {
    const gl = this.gl, { cv } = this, on = opt.painted && this.dressed, n = this.r.tris.length, rest = on ? this.clothed : 0;
    const sun = unit([.42, .86, .35]), room = Math.max(3.2, see.size * .62), mid = see.mid;
    const from = [aim(sun, mid, room, [0, 1, 0]), aim([0, 1, 0], mid, room, [0, 0, 1])];
    gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.depthMask(true);
    this.maps.forEach((map, k) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, map.f); gl.viewport(0, 0, map.n, map.n); gl.clear(gl.DEPTH_BUFFER_BIT); gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1.5, 2);
      if (on) this.cars.forEach((_, c) => { this.set(this.dark, { ...this.carried(c), m: from[k] }); this.solid(c, 'dark') });
      gl.bindVertexArray(this.vaoDim); this.set(this.dim, { m: from[k] }); gl.drawArrays(gl.TRIANGLES, rest, n - rest); this.litter.shadow(from[k]); gl.disable(gl.POLYGON_OFFSET_FILL);
    });
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, cv.width, cv.height); gl.clearColor(.298, .305, .298, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const all = { m: see.m, eye: see.eye, sun, shade0: { ...this.maps[0], unit: 0 }, shade1: { ...this.maps[1], unit: 1 }, from0: from[0], from1: from[1], mesh: opt.mesh, dents: opt.dents };
    if (see.eye[1] > see.low) {
      const g = see.size * 8, [x, , z] = mid, y = see.low;
      gl.bindVertexArray(this.vaoFloor); gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.f); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([x - g, y, z - g, x + g, y, z - g, x - g, y, z + g, x + g, y, z + g]), gl.DYNAMIC_DRAW);
      this.set(this.floor, { ...all, mid, cell: see.size > 3 ? 1 : .1, size: see.size * 1.9 }); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
    gl.bindVertexArray(this.vao); this.set(this.metal, all); gl.drawArrays(gl.TRIANGLES, rest, n - rest); this.litter.draw(all, body);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    if (this.strewn) { gl.enable(gl.BLEND); gl.bindVertexArray(this.vaoDice); this.set(this.dice, { ...all, tall: cv.height / Math.tan(.25) / 2 }); gl.drawArrays(gl.POINTS, 0, this.strewn); gl.disable(gl.BLEND) }
    if (!on) return;
    const w = this.wear;
    const car = (c, clear) => this.set(this.paint, { ...all, ...this.carried(c), colors: w.colors, ways: w.ways, under: w.under, body: body[c % body.length], clear });
    this.cars.forEach((_, c) => { car(c, 0); this.solid(c, 'paint') });
    gl.enable(gl.BLEND); gl.depthMask(false);
    this.cars.forEach((_, c) => { car(c, 1); const own = this.worn(c); gl.bindVertexArray(own.vao.paint); if (!this.litter.clear(c, w.ids, w.h.solid, this.time, own.ib)) gl.drawElements(gl.TRIANGLES, 3 * w.h.clear, gl.UNSIGNED_INT, 12 * w.h.solid) });
    gl.depthMask(true); gl.disable(gl.BLEND);
  }
}

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const unit = a => { const l = Math.hypot(...a) || 1; return a.map(v => v / l) };

/// Flat light along `d` over a square of `r` round `mid`, as a column-major matrix.
function aim(d, mid, r, up) {
  const x = unit(cross(up, d)), y = cross(d, x), m = new Float32Array(16);
  [x, y, d.map(v => -v)].forEach((a, i) => { for (let c = 0; c < 3; c++) m[4 * c + i] = a[c] / (i < 2 ? r : 2 * r); m[12 + i] = -dot(a, mid) / (i < 2 ? r : 2 * r) });
  m[15] = 1; return m;
}

/// A triangle's own axes (along its first edge, across it, out of it), nine numbers from `at`; returns its area.
function axes(a, b, c, to, at) {
  let ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2]; const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
  let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx; const n = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1e-20, u = Math.sqrt(ux * ux + uy * uy + uz * uz) || 1e-20;
  nx /= n; ny /= n; nz /= n; ux /= u; uy /= u; uz /= u;
  to[at] = ux; to[at + 1] = uy; to[at + 2] = uz; to[at + 3] = ny * uz - nz * uy; to[at + 4] = nz * ux - nx * uz; to[at + 5] = nx * uy - ny * ux; to[at + 6] = nx; to[at + 7] = ny; to[at + 8] = nz;
  return .5 * n;
}
/// The turn from the axes `b` (from `k`) to the axes `a`, as a quaternion.
function turned(a, b, k, to, at) {
  const m = (i, j) => a[i] * b[k + j] + a[3 + i] * b[k + 3 + j] + a[6 + i] * b[k + 6 + j];
  const xx = m(0, 0), yy = m(1, 1), zz = m(2, 2), s = xx + yy + zz; let x, y, z, w;
  if (s > 0) { const r = Math.sqrt(1 + s) * 2; w = r / 4; x = (m(2, 1) - m(1, 2)) / r; y = (m(0, 2) - m(2, 0)) / r; z = (m(1, 0) - m(0, 1)) / r }
  else if (xx > yy && xx > zz) { const r = Math.sqrt(1 + xx - yy - zz) * 2; x = r / 4; w = (m(2, 1) - m(1, 2)) / r; y = (m(0, 1) + m(1, 0)) / r; z = (m(0, 2) + m(2, 0)) / r }
  else if (yy > zz) { const r = Math.sqrt(1 + yy - xx - zz) * 2; y = r / 4; w = (m(0, 2) - m(2, 0)) / r; x = (m(0, 1) + m(1, 0)) / r; z = (m(1, 2) + m(2, 1)) / r }
  else { const r = Math.sqrt(1 + zz - xx - yy) * 2; z = r / 4; w = (m(1, 0) - m(0, 1)) / r; x = (m(0, 2) + m(2, 0)) / r; y = (m(1, 2) + m(2, 1)) / r }
  to[at] = x; to[at + 1] = y; to[at + 2] = z; to[at + 3] = w;
}
/// The turn that brings one set of points closest to another, from the sums of their products `m` (Horn's quaternion).
function best(m) {
  const [a, b, c, d, e, f, g, h, i] = m, n = [[a - e - i, b + d, g + c, f - h], [b + d, e - a - i, f + h, g - c], [g + c, f + h, i - a - e, b - d], [f - h, g - c, b - d, a + e + i]];
  const up = Math.max(...n.map(r => r.reduce((s, x) => s + Math.abs(x), 0))) || 1; let q = [.01, .02, .03, 1];
  for (let k = 0; k < 300; k++) q = unit4(n.map((r, j) => r[0] * q[0] + r[1] * q[1] + r[2] * q[2] + r[3] * q[3] + up * q[j]));
  return q;
}
function unit4(q) { const l = Math.hypot(q[0], q[1], q[2], q[3]); return [q[0] / l, q[1] / l, q[2] / l, q[3] / l] }
