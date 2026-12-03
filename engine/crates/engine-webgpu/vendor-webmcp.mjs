// Copies the pinned WebMCP polyfill (package.json, @w3c/webmcp-polyfill) into generated/webmcp,
// where sandbox-agent.mjs imports it when the browser has no document.modelContext of its own.
// The site is static and has no bundler, and pages load nothing from a CDN at run time: these
// are the package's own ES module files, served as is (they import only each other).
//
//   npm ci && node vendor-webmcp.mjs      (engine/scripts/build-web.sh runs both)
import { cpSync, mkdirSync, rmSync, existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const pkg = join(here, 'node_modules', '@w3c', 'webmcp-polyfill');
const out = join(here, 'generated', 'webmcp');
if (!existsSync(pkg)) throw new Error('node_modules/@w3c/webmcp-polyfill is missing: run `npm ci` in engine/crates/engine-webgpu first');

// The ES module build: index.js exports installWebMCP(); auto.js installs on import. The
// standalone dist/polyfill.js (an IIFE for a script tag) is not needed.
const FILES = ['index.js', 'events.js', 'frames.js', 'tool.js', 'auto.js'];

rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
for (const f of FILES) cpSync(join(pkg, 'dist', f), join(out, f));
cpSync(join(pkg, 'LICENSE'), join(out, 'LICENSE'));
console.log(`@w3c/webmcp-polyfill ${JSON.parse(readFileSync(join(pkg, 'package.json'), 'utf8')).version} → ${out}`);
