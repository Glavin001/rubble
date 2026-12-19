// Check the artifact a visitor receives, independently of the recorder's output files.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { Script } from 'node:vm';

const site = process.argv[2];
assert(site, 'Usage: node check-site.mjs SITE_DIRECTORY');
assert.match(readFileSync(join(site, 'index.html'), 'utf8'), /href="\.\/physics-lab\/"/);
const page = readFileSync(join(site, 'physics-lab', 'index.html'), 'utf8');
assert.doesNotMatch(page, /<script\b[^>]*\bsrc=/i, 'The replay must embed its scripts');
for (const [, source] of page.matchAll(/<script>([\s\S]*?)<\/script>/g)) {
  new Script(source); // Parse without executing browser code.
}

function embedded(id) {
  const tag = `<script type="application/json" id="${id}">`;
  const start = page.indexOf(tag);
  assert(start >= 0, `Missing embedded ${id}`);
  return JSON.parse(page.slice(start + tag.length, page.indexOf('</script>', start)));
}

const renderer = new Map(embedded('lab-renderer'));
assert(renderer.get('showcase-car-render.mjs')?.length, 'Missing vehicle skin renderer');
const { cases, guides } = embedded('data');
assert(cases.length > 0, 'No experiments recorded');
let count = 0;
for (const { scene: { name }, frames, checks } of cases) {
  assert(guides[name], `Missing guide for ${name}`);
  assert(frames.length > 1, `No replay for ${name}`);
  assert(checks.length && checks.every(check => check.pass === true), `Invalid results for ${name}`);
  count += checks.length;
}
console.log(`Physics Lab ready with ${cases.length} experiments and ${count} passing checks`);
