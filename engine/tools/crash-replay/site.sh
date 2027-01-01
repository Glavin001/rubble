#!/usr/bin/env bash
# The recorded crash tests for the site: site.sh FOLDER puts this page and its recordings there.
#
# The recordings are too large for Git. They are archives on the repository's `crash-recordings`
# release, and recordings.sha256 says which ones and what must be in them. `tests.py archive` makes
# new ones and that file. Without that file the site has no recordings, and crash-tests.html shows none.
#
# ARCHIVES=FOLDER: where the newest are kept (and looked for first), else they are fetched each time.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
to="$1"
from="https://github.com/Glavin001/rubble/releases/download/crash-recordings"
sum() { if command -v sha256sum >/dev/null 2>&1; then sha256sum; else shasum -a 256; fi | cut -d' ' -f1; }

if [[ ! -f "$here/recordings.sha256" ]]; then
  echo "    no crash recordings: there is no tools/crash-replay/recordings.sha256"
  exit 0
fi
kept="${ARCHIVES:-$(mktemp -d)}"
mkdir -p "$kept" "$to"
while read -r want name; do
  if [[ ! -f "$kept/$name" ]] || [[ "$(sum < "$kept/$name")" != "$want" ]]; then
    curl -fsSL --retry 5 --retry-all-errors --retry-delay 2 -o "$kept/$name.tmp" "$from/$name" || {
      echo "error: cannot fetch the crash recordings, $from/$name" >&2
      exit 1
    }
    got="$(sum < "$kept/$name.tmp")"
    if [[ "$got" != "$want" ]]; then
      echo "error: $name is not the archive that recordings.sha256 names: $got" >&2
      exit 1
    fi
    mv "$kept/$name.tmp" "$kept/$name"
  fi
  tar -xzf "$kept/$name" -C "$to"
done < "$here/recordings.sha256"
# Older ones are not needed any more.
for old in "$kept"/crash-tests-*.tar.gz; do
  grep -qF "$(basename "$old")" "$here/recordings.sha256" || rm -f "$old"
done
sed 's/<title>Crash replays/<title>Crash tests/' "$here/index.html" > "$to/index.html"
cp "$here"/{scene,folds,glass,torn,debris,litter}.js "$to/"
