#!/usr/bin/env node
// Deletes what a build did not use from cargo target dirs, by marking before the build
// and sweeping after it:
//
//   node engine/scripts/gc-cargo-target.mjs mark  TARGET_DIR STATE_FILE
//   (the build: every cargo command that uses TARGET_DIR)
//   node engine/scripts/gc-cargo-target.mjs sweep TARGET_DIR STATE_FILE [--dry-run]
//
// Cargo never deletes an artifact it stops using (a dependency's old version, a crate's
// old feature set, another profile's), so a target dir kept between builds only grows:
// the site's Vercel cache was 10.5 GB of target for 3.6 GB in use (2026-11-30).
//
// Cargo keeps each unit (a crate built one way) in PROFILE/build/PACKAGE/HASH/, and on
// every build reads the fingerprint of every unit in the build's graph, fresh or not
// (fingerprint/lib-NAME and the like: the hash it compares). `mark` sets every
// fingerprint file's access time to 1970; Linux's default relatime then records the next
// read. `sweep` deletes the unit directories none of whose fingerprint files were read
// or written since the mark: units this build did not use. It also deletes the older
// cargo layout's deps/, .fingerprint/ and build/NAME-HASH/ directories, which this cargo
// no longer reads.
//
// The sweep is only right after a build that ran everything its target dir is for
// (build-web.sh: every part). `mark` checks that this filesystem records reads (a
// noatime mount does not); if it does not, `sweep` deletes nothing.
import fs from 'node:fs';
import path from 'node:path';

const [mode, target, state, flag] = process.argv.slice(2);
if (!['mark', 'sweep'].includes(mode) || !target || !state) {
  console.error('usage: gc-cargo-target.mjs mark|sweep TARGET_DIR STATE_FILE [--dry-run]');
  process.exit(2);
}
const dry = flag === '--dry-run';

const ls = (dir) => {
  try { return fs.readdirSync(dir, { withFileTypes: true }); } catch { return []; }
};
// The profile directories (release/, wasm32-unknown-unknown/release/, a nested target
// dir's): any directory at most four levels down that has a build/ or deps/.
const INSIDE = ['deps', 'build', 'incremental', '.fingerprint', 'examples'];
function profiles(dir, depth) {
  const entries = ls(dir);
  const out = entries.some((e) => e.isDirectory() && (e.name === 'build' || e.name === 'deps')) ? [dir] : [];
  if (depth > 0) {
    for (const e of entries) {
      if (e.isDirectory() && !INSIDE.includes(e.name)) out.push(...profiles(path.join(dir, e.name), depth - 1));
    }
  }
  return out;
}
const HASH = /^[0-9a-f]{16}$/;
const OLD = /-[0-9a-f]{16}$/;
// Every unit directory (build/PACKAGE/HASH) and every directory of the older layout.
function scan() {
  const units = [], old = [];
  for (const profile of profiles(target, 4)) {
    for (const sub of ['deps', '.fingerprint']) {
      if (fs.existsSync(path.join(profile, sub))) old.push(path.join(profile, sub));
    }
    for (const pkg of ls(path.join(profile, 'build'))) {
      if (!pkg.isDirectory()) continue;
      const dir = path.join(profile, 'build', pkg.name);
      if (OLD.test(pkg.name)) { old.push(dir); continue; }
      for (const h of ls(dir)) {
        if (h.isDirectory() && HASH.test(h.name)) units.push(path.join(dir, h.name));
      }
    }
  }
  return { units, old };
}
const prints = (unit) => ls(path.join(unit, 'fingerprint')).filter((e) => e.isFile()).map((e) => path.join(unit, 'fingerprint', e.name));
function size(p) {
  let st;
  try { st = fs.lstatSync(p); } catch { return 0; }
  if (!st.isDirectory()) return st.size;
  let bytes = 0;
  for (const e of fs.readdirSync(p)) bytes += size(path.join(p, e));
  return bytes;
}

if (mode === 'mark') {
  const { units } = scan();
  let marked = 0, probe = null;
  for (const unit of units) {
    for (const f of prints(unit)) {
      const { mtime } = fs.statSync(f);
      fs.utimesSync(f, new Date(0), mtime);
      marked += 1;
      probe ??= f;
    }
  }
  // Does a read move the access time here? (Not on a noatime mount.)
  let reads = false;
  if (probe) {
    fs.readFileSync(probe);
    reads = fs.statSync(probe).atimeMs > 0;
    const { mtime } = fs.statSync(probe);
    fs.utimesSync(probe, new Date(0), mtime);
  }
  fs.writeFileSync(state, JSON.stringify({ at: Date.now(), reads }));
  console.log(`    marked ${marked} fingerprint files of ${units.length} units${reads ? '' : ' (this filesystem does not record reads: the sweep will delete nothing)'}`);
} else {
  let st;
  try { st = JSON.parse(fs.readFileSync(state, 'utf8')); } catch { st = null; }
  if (!st?.reads) {
    console.log('    (no usable mark: nothing deleted)');
    process.exit(0);
  }
  // A second of slack: some filesystems keep coarse times.
  const since = st.at - 1000;
  const { units, old } = scan();
  const unused = units.filter((u) => !prints(u).some((f) => {
    const s = fs.statSync(f);
    return s.atimeMs >= since || s.mtimeMs >= since;
  }));
  if (units.length && unused.length === units.length) {
    console.log('    (no unit was read since the mark: nothing deleted)');
    process.exit(0);
  }
  let freed = 0;
  for (const p of [...unused, ...old]) {
    freed += size(p);
    if (!dry) fs.rmSync(p, { recursive: true, force: true });
  }
  // Package directories left empty.
  if (!dry) {
    for (const profile of profiles(target, 4)) {
      for (const pkg of ls(path.join(profile, 'build'))) {
        const dir = path.join(profile, 'build', pkg.name);
        if (pkg.isDirectory() && ls(dir).length === 0) fs.rmdirSync(dir);
      }
    }
  }
  console.log(`    ${dry ? 'would delete' : 'deleted'} ${unused.length} of ${units.length} units this build did not use${old.length ? ` and ${old.length} directories of cargo's older layout` : ''}: ${(freed / 1e6).toFixed(0)} MB`);
}
