// Positions are sampled after continuous contact. Only write to the private
// rendering buffer. Wheel, beam damage and tear inputs stay at World cadence.
export function filmNodes(sample, step) {
  return sample.cars.map(({ n }, car) => {
    const xyz = step.cars[car].after;
    const draw = new Float32Array(n.slice(0, -4));
    if (!xyz.length || xyz.length * 4 !== draw.length || !xyz.every(Number.isFinite))
      throw Error('Film needs every node from the same paired step');
    for (let i = 0; i < xyz.length; i++)
      draw[12 * Math.floor(i / 3) + i % 3] = xyz[i] - n[n.length - 4 + i % 3];
    return draw;
  });
}

// Adhesive survey tape in undeformed panel coordinates (metres). Only paint
// gets it, before the usual wear, primer, tear and lighting passes.
export const SURVEY_WGSL = /* wgsl */ `
fn surveyPaint(p: vec3f, base: vec3f, px: f32) -> vec3f {
  let top = abs(p.x) < .64 && p.y > .76;
  let flank = abs(p.x) > .77 && p.y < 1.02;
  if (!top && !flank) { return base; }
  let u = p.z;
  let v = select(p.y - .835, p.x, top);
  let w = max(.0005, px * .65);
  let bar = 1. - smoothstep(.017 - w, .017 + w, abs(v));
  let period = select(.16, .10, top);
  let gold = vec3f(.96,.76,.09);
  let black = vec3f(.008,.009,.011);
  let stripe = mix(black, gold, smoothstep(-w, w, (abs(fract(u / period) - .5) - .25) * period));
  var c = mix(base, stripe, bar);
  let roof = top && p.y > 1.24;
  let x = select(select(round(u / .65) * .65, select(-.085, .36, u > .13), top), -1.60, roof);
  let r = select(select(.060,.078,top),.185,roof);
  let disk = 1. - smoothstep(r - w, r + w, length(vec2f(u - x, v)));
  let quad = smoothstep(-w, w, u-x) - smoothstep(-w, w, v);
  return mix(c, mix(gold, black, abs(quad)), disk);
}
`;
