// A virtual test hall in metres. The sky pass and specular rays hit the
// same ceiling, walls and overhead lights. All return linear radiance.
// The walls are scenery only. The lab's actual obstacle and ground remain
// the physical surfaces, even if an experiment travels outside the hall.
export const HALL_WGSL = /* wgsl */ `
const HALL_HALF = vec2f(23., 62.);
const HALL_HEIGHT = 8.2;
const HALL_SLAB = vec3f(.165, .169, .175);

// The fourth component selects the floor (-1), ceiling (1), or a wall
// facing along X (0) or Z (2). For an overhead inspection camera there
// is no roof between the viewer and the experiment.
fn hallHit(origin: vec3f, d: vec3f) -> vec4f {
  let bounded = clamp(origin.xz, -HALL_HALF + 6., HALL_HALF - 6.);
  let extent = (HALL_HALF - bounded * sign(d.xz)) / max(abs(d.xz), vec2f(.00001));
  let tWall = min(extent.x, extent.y);
  let up = d.y >= 0.;
  let y = max(origin.y, .0001);
  let tPlane = select(y, max(.1, HALL_HEIGHT - y), up) / max(abs(d.y), .00001);
  let p = vec3f(bounded.x, y, bounded.y) + d * min(tWall, tPlane);
  return vec4f(p, select(select(2., 0., extent.x < extent.y), select(-1., 1., up), tPlane < tWall));
}

fn hallBand(x: f32, halfWidth: f32, blur: f32) -> f32 {
  return (1. - smoothstep(halfWidth - blur, halfWidth + blur, abs(x))) * min(1., halfWidth / blur);
}
fn hallLight(hit: vec4f, rough: f32) -> vec3f {
  // Rough surfaces integrate over the light and neighbouring cladding.
  let blur = rough * rough;
  if (hit.w == 1.) {
    let w = .09 + 7. * blur;
    let cell = abs(fract(hit.xz / vec2f(4.6, 12.) + .5) - .5) * vec2f(4.6, 12.);
    let rail = hallBand(cell.y - 5.84, .16, w);
    let strip = hallBand(cell.x, .44, w) * hallBand(cell.y, 5.55, w);
    let c = vec3f(.086, .102, .126) * (1. - .6 * rail)
      + vec3f(.15) * (1. - smoothstep(.4, 1.7, cell.x));
    return c + vec3f(3.9, 3.86, 3.8) * strip;
  }
  let u = select(hit.x, hit.z, hit.w == 0.);
  let h = hit.y;
  let w = .10 + 12. * blur;
  let bay = abs(fract(u / 6. + .5) - .5) * 6.;
  let column = hallBand(bay - 3., .125, w);
  let panel = hallBand(fract(h * .8 + .5) - .5, .011, w);
  let skirting = smoothstep(.32, .32 + w, h);
  let band = hallBand(h - 1.18, .22, w);
  let light = hallBand(h - 4.85, .46, w) * hallBand(bay, 2.81, w);
  let falloff = .74 + .26 * (1. - smoothstep(1.6, 3., bay));
  var c = mix(vec3f(.07, .086, .105), vec3f(.235, .255, .282), skirting);
  c *= (1. - .46 * column) * (1. - .24 * panel) * falloff;
  c = mix(c, vec3f(.049, .074, .101), band);
  c *= .36 + .64 * smoothstep(0., 1.1, h);
  c += vec3f(.12, .125, .14) * (1. - smoothstep(.4, 2., abs(h - 4.85)));
  return c + vec3f(2.05, 2.16, 2.32) * light;
}
fn hallReflection(origin: vec3f, d: vec3f, rough: f32) -> vec3f {
  let hit = hallHit(origin, d);
  var c = HALL_SLAB;
  if (hit.w < 0.) {
    let t = max(origin.y, 0.) / max(-d.y, .001);
    c *= 1. - .88 * exp(-1.6 * t);
  } else {
    c = hallLight(hit, rough);
  }
  return mix(c, vec3f(.29, .31, .34), smoothstep(.18, .72, rough));
}
fn hallDiffuse(origin: vec3f, n: vec3f) -> vec3f {
  let t = max(origin.y, 0.) / max(-n.y, .05);
  let ground = HALL_SLAB * (1. - .9 * exp(-1.6 * t));
  let walls = vec3f(.35, .37, .41) + vec3f(.24, .23, .21) * max(n.y, 0.);
  return mix(ground, walls, smoothstep(-.85, .06, n.y));
}
`;

// Fine concrete texture and expansion joints are visible on direct rays.
// Callers supply the footprint from an unconditional derivative.
export const FLOOR_WGSL = /* wgsl */ `
fn hallGrain(cell: vec2f) -> f32 {
  var p = fract(cell.xyx * vec3f(.1031, .1030, .0973));
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z) - .5;
}
fn hallNoise(p: vec2f) -> f32 {
  let a = floor(p);
  let f = fract(p);
  let w = f * f * (3. - 2. * f);
  return mix(mix(hallGrain(a), hallGrain(a + vec2f(1, 0)), w.x),
    mix(hallGrain(a + vec2f(0, 1)), hallGrain(a + vec2f(1, 1)), w.x), w.y);
}
fn hallFloor(p: vec2f, pixel: f32, visibility: f32) -> vec3f {
  let joints = abs(fract(p / 4.25) - .5) * 4.25;
  let joint = hallBand(min(joints.x, joints.y), .006, max(.002, pixel));
  let speck = 1. - smoothstep(.003, .013, pixel);
  let wear = hallNoise(p * 2.85);
  let grain = hallNoise(p * .62) * .19 + hallNoise(p * 12.) * .095 +
    hallNoise(p * 121.) * .26 * speck + wear * .075;
  let edge = min(HALL_HALF.x - abs(p.x), HALL_HALF.y - abs(p.y));
  let ao = .55 + .45 * smoothstep(0., 1.9, abs(edge));
  let wash = .97 + .05 * cos(1.366 * p.x);
  // Two station lines with 20 cm ticks every metre, starting
  // at world Z = 0. Wear varies in slab space and the detail filters out
  // as the marks become narrower than a pixel.
  let w = max(.003, pixel);
  let x = abs(p.x);
  let line = hallBand(x - 1.85, .022, w);
  let station = hallBand(fract(p.y + .5) - .5, .022, w);
  let tick = station * hallBand(x - 1.976, .10, w);
  let paint = max(line, tick) * (.73 + .34 * wear);
  let slab = mix(HALL_SLAB, vec3f(.51, .475, .39), paint);
  return slab * (wash + grain - .36 * joint) * ao * (.5 + .5 * visibility);
}
// Same film curve as the shared showcase vehicle shader.
fn hallDisplay(c: vec3f) -> vec3f {
  let x = c * .8;
  let m = clamp((x * (2.51 * x + .03)) / (x * (2.43 * x + .59) + .14), vec3f(0.), vec3f(1.));
  return pow(m, vec3f(1. / 2.2));
}
`;
