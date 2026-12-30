#!/usr/bin/env bash
# Vercel's Ignored Build Step (vercel.json ignoreCommand): exit 0 skips the build, 1 builds.
# It runs when a queued build starts.
#
# 1. Skip a commit that is no longer the head of its branch, when the head will get a
#    deployment of its own. Vercel builds one deployment at a time, so building superseded
#    commits only delays the newest. Deployments are requested by
#    .github/workflows/vercel-deploy.yml, only for pushes that change the site's inputs:
#    when the pushes after this commit changed none of them, no newer deployment is coming
#    and this one is built. If the head cannot be read or fetched, build.
# 2. Skip when nothing the site is built from changed since the previous deployment. The
#    site builds stress-oracle's stress-web (and the crates and shaders it uses), so only
#    stress-oracle's findings, reference data, tests and examples are left out.
#    The same paths are the workflow's `paths` filter: change both together.

# Exit 0 when nothing the site is built from differs between the two commits.
site_unchanged() {
  git diff --quiet "$1" "$2" -- engine vercel.json ':(exclude)engine/docs' ':(exclude)engine/*.md' \
    ':(exclude)engine/stress-oracle/findings' ':(exclude)engine/stress-oracle/reference' \
    ':(exclude,glob)engine/stress-oracle/crates/*/tests/**' ':(exclude,glob)engine/stress-oracle/crates/*/examples/**'
}

ref="${VERCEL_GIT_COMMIT_REF:-}"
sha="${VERCEL_GIT_COMMIT_SHA:-}"
if [[ -n "$ref" && -n "$sha" ]]; then
  head="$(timeout 20 git ls-remote origin "refs/heads/$ref" 2>/dev/null | cut -f1)"
  if [[ -n "$head" && "$head" != "$sha" ]] \
    && timeout 120 git fetch --quiet --depth=1 origin "$head" 2>/dev/null \
    && ! site_unchanged "$sha" "$head"; then
    echo "Skipping ${sha:0:7}: $ref is now at ${head:0:7}, which gets its own deployment"
    exit 0
  fi
fi

#    Without a previous deployment (a branch's first push), build: HEAD^ would compare the
#    last commit alone, and a push ending in a docs-only commit was skipped whole.
prev="${VERCEL_GIT_PREVIOUS_SHA:-}"
[[ -n "$prev" ]] || exit 1
git cat-file -e "$prev^{commit}" 2>/dev/null || exit 1
site_unchanged "$prev" HEAD
