#!/usr/bin/env node
// Starts the workspace's own crates over in a cargo target dir and leaves every
// third-party crate's artifacts where they are:
//
//   node engine/scripts/trim-cargo-target.mjs TARGET_DIR ENGINE_DIR [--dry-run]
//
// Cargo never deletes an artifact. When a crate's dependencies or features change, its
// outputs get a new hash in their names and the old ones stay. For this workspace the
// bulk of that is its own crates' (measured on a 3.2 GB dir: 1.4 GB, 1.2 GB of it
// engine-webgpu's, whose libraries embed the shaders and whose build script writes them
// out again). Which of a crate's variants a build still uses cannot be told from the
// files (two feature sets of one crate are both current and are rebuilt at different
// times; a rule by age deleted a current one when tried), so every variant of the
// workspace's packages goes, in every profile directory: the same files as
// `cargo clean -p` for each of them. The next build compiles the workspace's crates
// again on warm third-party crates, which is what a build after a change to engine-webgpu
// does anyway.
//
// build-web.sh runs it when the build cache's target dir is over its cap in a run that
// builds only some of the site's parts; a run of every part deletes exactly what it did
// not use instead (gc-cargo-target.mjs). It used to
// delete the whole dir there, and a build from nothing no longer fits Vercel's 45
// minutes. (From cargo 1.9x to 2026-12 it matched nothing: cargo's new layout keeps each
// unit in build/PACKAGE/HASH/, and this script only knew deps/NAME-HASH.)
import fs from 'node:fs';
import path from 'node:path';

const [target, engine, flag] = process.argv.slice(2);
if (!target || !engine) {
  console.error('usage: trim-cargo-target.mjs TARGET_DIR ENGINE_DIR [--dry-run]');
  process.exit(2);
}
const dry = flag === '--dry-run';

// The workspace's package names, with `_` for `-` (cargo uses both spellings in names).
const names = new Set();
for (const dir of [engine, path.join(engine, 'crates'), path.join(engine, 'stress-oracle'), path.join(engine, 'stress-oracle', 'crates')]) {
  let entries = [];
  try { entries = fs.readdirSync(dir, { withFileTypes: true }); } catch { continue; }
  for (const manifest of [path.join(dir, 'Cargo.toml'), ...entries.filter((e) => e.isDirectory()).map((e) => path.join(dir, e.name, 'Cargo.toml'))]) {
    let text;
    try { text = fs.readFileSync(manifest, 'utf8'); } catch { continue; }
    const m = /^\[package\][^[]*?^name\s*=\s*"([^"]+)"/ms.exec(text);
    if (m) names.add(m[1].replace(/-/g, '_'));
  }
}
if (names.size === 0) {
  console.error(`trim-cargo-target: no packages found under ${engine}`);
  process.exit(2);
}

function size(p) {
  const st = fs.lstatSync(p);
  if (!st.isDirectory()) return st.size;
  let bytes = 0;
  for (const e of fs.readdirSync(p)) bytes += size(path.join(p, e));
  return bytes;
}

// The profile directories: any directory at most four levels down (a target triple's, the
// host lane's web-host/ inside the target dir) that has a `deps` (cargo before 1.9x) or
// a `build` directory.
const INSIDE = ['deps', 'build', 'incremental', '.fingerprint', 'examples'];
function profiles(dir, depth) {
  const out = [];
  let entries = [];
  try { entries = fs.readdirSync(dir, { withFileTypes: true }); } catch { return out; }
  if (entries.some((e) => e.isDirectory() && (e.name === 'deps' || e.name === 'build'))) out.push(dir);
  if (depth > 0) {
    for (const e of entries) {
      if (e.isDirectory() && !INSIDE.includes(e.name)) out.push(...profiles(path.join(dir, e.name), depth - 1));
    }
  }
  return out;
}

// The layouts:
// - cargo's current one: every unit in `build/PACKAGE/HASH/` (its fingerprint, its outputs
//   and a build script's OUT_DIR), so a workspace package is one directory;
// - the older one: `deps/libNAME-HASH.rlib`, `deps/NAME-HASH.d`, `.fingerprint/NAME-HASH/`,
//   `build/NAME-HASH/` (a build script and its OUT_DIR).
const ARTIFACT = /^(?:lib)?(.+)-[0-9a-f]{16}(?:\..+)?$/;
let freed = 0, removed = 0, seen = 0;
const remove = (p) => {
  freed += size(p);
  removed += 1;
  if (!dry) fs.rmSync(p, { recursive: true, force: true });
};
for (const profile of profiles(target, 4)) {
  seen += 1;
  for (const sub of ['deps', '.fingerprint', 'build']) {
    let entries = [];
    try { entries = fs.readdirSync(path.join(profile, sub), { withFileTypes: true }); } catch { continue; }
    for (const e of entries) {
      const m = ARTIFACT.exec(e.name);
      const name = (m ? m[1] : sub === 'build' && e.isDirectory() ? e.name : '').replace(/-/g, '_');
      if (name && names.has(name)) remove(path.join(profile, sub, e.name));
    }
  }
}
if (seen === 0) {
  console.log(`    (no profile directory found in ${target}: its layout is new to this script)`);
  for (const e of fs.readdirSync(target)) console.log(`      ${e}`);
}
console.log(`    ${dry ? 'would free' : 'freed'} ${(freed / 1e6).toFixed(0)} MB: ${removed} artifacts of the workspace's ${names.size} packages in ${seen} profile directories (third-party crates kept)`);
