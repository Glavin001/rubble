#!/usr/bin/env node
// Gives every tracked file whose content is unchanged since the previous build the
// modification time it had in that build, so that cargo reuses the cached artifacts
// of the workspace's own crates:
//
//   node engine/scripts/restore-mtimes.mjs REPO_ROOT MANIFEST
//
// Cargo decides whether a path crate (and a build script's rerun-if-changed) is up to
// date by comparing its sources' modification times with its cached outputs. A fresh
// clone (Vercel's every build) gives every file the clone's time, so every workspace
// crate looked edited and the whole workspace compiled again on every build, however
// warm the cache: 15 of a 16-minute build (2026-11-30).
//
// MANIFEST (kept in the build cache with the target dirs) records each tracked file's
// blob hash and modification time, and each tracked directory's list of entries and
// modification time, as of the previous build's start. A file whose blob is the same
// gets its recorded time back; a changed or new file gets the time now, so cargo
// rebuilds exactly the crates whose sources changed. A directory gets its recorded time
// back only when its entries are the same (cargo's rerun-if-changed on a directory takes
// the newest time under it, the directories' own included: a deleted file shows only
// there). Exact: a time comes back only to the content it was recorded with, and a
// cached artifact newer than it was built from that content (each change of content
// gets a new, later time, and the manifest and the target dirs are kept together).
//
// Files the worktree has changed against the index are left alone and not recorded (the
// index's blob is not their content). Symlinks and submodules are left alone.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { execFileSync } from 'node:child_process';

const [root, manifestPath] = process.argv.slice(2);
if (!root || !manifestPath) {
  console.error('usage: restore-mtimes.mjs REPO_ROOT MANIFEST');
  process.exit(2);
}
const git = (...args) => execFileSync('git', ['-C', root, ...args], { maxBuffer: 1 << 28 }).toString();

try {
  execFileSync('git', ['-C', root, 'update-index', '-q', '--refresh'], { stdio: 'ignore' });
} catch {
  // (Exits 1 when files differ from the index: diff-files below lists them.)
}
const dirty = new Set(git('diff-files', '--name-only', '-z').split('\0').filter(Boolean));

// path -> blob hash, for the regular files the worktree has as the index does.
const files = new Map();
for (const line of git('ls-files', '-s', '-z').split('\0')) {
  if (!line) continue;
  const tab = line.indexOf('\t');
  const [mode, hash, stage] = line.slice(0, tab).split(' ');
  const p = line.slice(tab + 1);
  if (stage !== '0' || !(mode === '100644' || mode === '100755') || dirty.has(p)) continue;
  files.set(p, hash);
}

// Each directory holding tracked files -> a hash of its tracked entries (files and
// subdirectories; the worktree's untracked files are not part of it).
const entries = new Map();
for (const p of files.keys()) {
  let child = p;
  let dir = path.posix.dirname(p);
  for (;;) {
    if (!entries.has(dir)) entries.set(dir, new Set());
    const names = entries.get(dir);
    const name = path.posix.basename(child);
    const seen = names.has(name);
    names.add(name);
    if (seen || dir === '.') break;
    child = dir;
    dir = path.posix.dirname(dir);
  }
}
entries.delete('.');
const dirs = new Map();
for (const [dir, names] of entries) {
  dirs.set(dir, crypto.createHash('sha1').update([...names].sort().join('\0')).digest('hex').slice(0, 16));
}

let old = { files: {}, dirs: {} };
try {
  old = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
} catch {
  // No manifest yet (the cache's first build): every file keeps its time.
}

const abs = (p) => path.join(root, p);
// A time as recorded: nanoseconds since the epoch, as a decimal string.
const mtimeOf = (p) => fs.statSync(abs(p), { bigint: true }).mtimeNs.toString();
const setMtime = (p, ns) => {
  const t = Number(BigInt(ns)) / 1e9;
  fs.utimesSync(abs(p), t, t);
};

// A changed or new file gets the time now: newer than any cached artifact, however the
// cache was restored (a clone can be older than the cache restore that follows it).
const now = Date.now() / 1000;
let restored = 0, kept = 0;
for (const [p, hash] of files) {
  const rec = old.files?.[p];
  try {
    if (rec && rec[0] === hash) {
      setMtime(p, rec[1]);
      restored += 1;
    } else {
      fs.utimesSync(abs(p), now, now);
      kept += 1;
    }
  } catch {
    // (Missing from the worktree, e.g. a sparse checkout: left alone.)
  }
}
// Directories last (setting a file's time leaves its directory's alone), deepest first.
let dirsRestored = 0;
for (const dir of [...dirs.keys()].sort((a, b) => b.length - a.length)) {
  const rec = old.dirs?.[dir];
  try {
    if (rec && rec[0] === dirs.get(dir)) {
      setMtime(dir, rec[1]);
      dirsRestored += 1;
    } else {
      fs.utimesSync(abs(dir), now, now);
    }
  } catch {
    // (As above.)
  }
}

const next = { version: 1, files: {}, dirs: {} };
for (const [p, hash] of files) {
  try { next.files[p] = [hash, mtimeOf(p)]; } catch { /* missing: not recorded */ }
}
for (const [dir, h] of dirs) {
  try { next.dirs[dir] = [h, mtimeOf(dir)]; } catch { /* as above */ }
}
fs.mkdirSync(path.dirname(manifestPath), { recursive: true });
fs.writeFileSync(`${manifestPath}.tmp`, JSON.stringify(next));
fs.renameSync(`${manifestPath}.tmp`, manifestPath);
const named = dirty.size && dirty.size <= 5 ? ` (${[...dirty].join(', ')})` : '';
console.log(`    source times: ${restored} files and ${dirsRestored} directories as in the previous build, ${kept} files changed or new${dirty.size ? `, ${dirty.size} changed in the worktree left alone${named}` : ''}`);
