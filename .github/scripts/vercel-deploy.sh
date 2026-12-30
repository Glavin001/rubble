#!/usr/bin/env bash
# Ask Vercel for one deployment of a branch's head (.github/workflows/vercel-deploy.yml).
# Vercel builds it from Git with vercel.json, as its own Git integration did; the
# integration's automatic deployments are off (vercel.json git.deploymentEnabled) because
# every push made one, and those the Ignored Build Step skipped still counted towards the
# plan's deployments a day.
#
# usage: VERCEL_TOKEN=... vercel-deploy.sh BRANCH
# DRY_RUN=1 prints the request and sends nothing.
set -euo pipefail

branch="${1:?usage: vercel-deploy.sh BRANCH}"
repository="${GITHUB_REPOSITORY:?}"
team="${VERCEL_TEAM_SLUG:-glavin001s-projects}"
project="${VERCEL_PROJECT:-rubble}"
production="${VERCEL_PRODUCTION_BRANCH:-main}"

# The branch's head now, not the commit that started this run: a later push that changed
# nothing the site uses starts no run of its own, and its commit is the one to show.
sha="$(git ls-remote "https://github.com/$repository" "refs/heads/$branch" | cut -f1)"
if [[ -z "$sha" ]]; then
  echo "No branch $branch on $repository any more: nothing to deploy."
  exit 0
fi

body="$(jq -n --arg project "$project" --arg org "${repository%%/*}" --arg repo "${repository#*/}" \
  --arg ref "$branch" --arg sha "$sha" --arg production "$production" \
  '{name: $project, project: $project,
    gitSource: {type: "github", org: $org, repo: $repo, ref: $ref, sha: $sha}}
   + (if $ref == $production then {target: "production"} else {} end)')"

if [[ -n "${DRY_RUN:-}" ]]; then
  echo "$body"
  exit 0
fi
if [[ -z "${VERCEL_TOKEN:-}" ]]; then
  echo "::error::The repository secret VERCEL_TOKEN is not set: no deployment was requested (CONTRIBUTING.md, Continuous integration)."
  exit 1
fi

response="$(mktemp)"
status="$(curl -sS -o "$response" -w '%{http_code}' -X POST \
  "https://api.vercel.com/v13/deployments?slug=$team" \
  -H "Authorization: Bearer $VERCEL_TOKEN" -H 'Content-Type: application/json' -d "$body")"
if [[ "$status" != 2* ]]; then
  echo "::error::Vercel refused the deployment of $branch at ${sha:0:7} (HTTP $status): $(jq -r '.error.message // .' "$response" 2>/dev/null || cat "$response")"
  exit 1
fi
summary="$(jq -r --arg branch "$branch" --arg sha "${sha:0:7}" \
  '"Vercel deployment of \($branch) at \($sha): https://\(.url) (\(.inspectorUrl // .id))"' "$response")"
echo "$summary"
echo "$summary" >> "${GITHUB_STEP_SUMMARY:-/dev/null}"
