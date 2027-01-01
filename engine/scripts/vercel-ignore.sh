#!/usr/bin/env bash
# Vercel's Ignored Build Step (vercel.json ignoreCommand): exit 0 skips the build, 1 builds.
# It runs when a queued build starts.
#
# 1. Skip a commit that is no longer the head of its branch. Vercel builds one deployment
#    at a time, so building superseded commits only delays the newest. If the head cannot
#    be read, build.
# 2. Skip when nothing the site is built from changed since the previous deployment. The
#    site builds stress-oracle's stress-web (and the crates and shaders it uses), so only
#    stress-oracle's findings, reference data, tests and examples are left out, and the CPU
#    crash solver with its tools: pages show only its recordings (tools/crash-replay/site.sh).

ref="${VERCEL_GIT_COMMIT_REF:-}"
sha="${VERCEL_GIT_COMMIT_SHA:-}"
if [[ -n "$ref" && -n "$sha" ]]; then
  head="$(timeout 20 git ls-remote origin "refs/heads/$ref" 2>/dev/null | cut -f1)"
  if [[ -n "$head" && "$head" != "$sha" ]]; then
    echo "Skipping ${sha:0:7}: $ref is now at ${head:0:7}"
    exit 0
  fi
fi

#    Without a previous deployment (a branch's first push), build: HEAD^ would compare the
#    last commit alone, and a push ending in a docs-only commit was skipped whole.
prev="${VERCEL_GIT_PREVIOUS_SHA:-}"
[[ -n "$prev" ]] || exit 1
git cat-file -e "$prev^{commit}" 2>/dev/null || exit 1
git diff --quiet "$prev" HEAD -- engine vercel.json ':(exclude)engine/docs' ':(exclude)engine/*.md' \
  ':(exclude)engine/stress-oracle/findings' ':(exclude)engine/stress-oracle/reference' \
  ':(exclude,glob)engine/stress-oracle/crates/*/tests/**' ':(exclude,glob)engine/stress-oracle/crates/*/examples/**' \
  ':(exclude)engine/crates/engine-crash' ':(exclude)engine/crates/engine-crash-lab' \
  ':(exclude,glob)engine/tools/crash-replay/*.py' ':(exclude,glob)engine/tools/crash-replay/*.mjs' \
  ':(exclude)engine/tools/crash-study'
