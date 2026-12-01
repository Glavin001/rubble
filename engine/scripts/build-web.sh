#!/usr/bin/env bash
# Builds the WebGPU demos into one static site: the demo scenes (demo.html), the vehicle
# demo (vehicle.html), soft-body vehicles (softbody.html: the soft AVBD solver), the crash lab (crash-lab.html: the explicit 2 kHz solver), heightfield terrain (terrain.html), the meteor impact (impact.html), the meteor run (showcase.html), Broadside (broadside.html), the timber yard (timber.html), the large-maps city (city.html), the motion demo (motion.html:
# CCD, characters, bullets), the fracture lab (fracture/), the generated vehicle models viewer (models/), the live vehicle designer (vehicle-designer.html), Rubble's generated sedan
# (__mods/<design>_new for every registered vehicle design, made by running its generator) and a landing page (index.html).
# The one command Vercel, CI and local builds use. Runs on Linux and macOS; no GPU needed.
#
#   bash engine/scripts/build-web.sh            # output: engine/web-dist/
#   OUT=/tmp/site bash engine/scripts/build-web.sh
#
# Needs Rust (the version engine/rust-toolchain.toml pins, with the wasm32 target) and Git LFS assets. slangc
# and wasm-pack are used from PATH (or $SLANGC) when present, otherwise the pinned
# releases are downloaded into $RUBBLE_TOOLS (default ~/.cache/rubble-tools; with a
# build cache, inside it).
#
# RUBBLE_BUILD_CACHE=<dir> keeps work between builds: cargo's target dirs (both
# workspaces), the source files' modification times (restore-mtimes.mjs: without them
# a fresh clone compiles every workspace crate again), slangc's outputs (whole and per
# compile), the downloaded tools, the generated vehicles, the vibe-city packs and the
# Asyncify builds, each keyed by its inputs so a hit is the same bytes. On Vercel it is
# node_modules/.cache/rubble-build: Vercel's static builder keeps every **/node_modules/**
# between builds (and a branch's first build starts from production's cache).
#
# RUBBLE_WEB_PARTS="<part> ..." builds only those parts (default: all four, which is what
# Vercel and local builds do). CI builds kernels, world and stress in three parallel
# jobs, merges their engine-webgpu/generated/ folders and then builds the site part
# (.github/workflows/ci.yml): the same commands, the same site.
#   kernels  WGSL kernels, vehicle presets and vehicle wasm (wgsl_export)
#   world    vehicle-designer wasm, world wasm and the world wasm's Asyncify build
#   stress   fracture scene wasm, stress-solver wasm and its Asyncify build
#   site     scene snapshots, the generated sedan, scene packs, the assembled site
#            (needs the other three parts' outputs in engine-webgpu/generated/)
#
# Building kernels, world and stress in one run, the work goes in two lanes at once, each
# with its own cargo target dir (cargo holds a target dir's lock for a whole build). The
# split follows what the builds can share: the fracture and world wasm have serde_json's
# float_roundtrip (stress-ref asks for it) and the vehicle, designer and rigger wasm do not,
# so no crate is built for both (a feature set is part of a crate's build; the features
# that can be aligned are, in the workspace Cargo.toml).
#   wasm  the fracture wasm, the world wasm (which contains it), then the stress-solver
#         wasm (its own workspace and profile: placed here to even the lanes out)
#   host  wgsl_export, the vehicle, designer and rigger wasm, then the site's host tools
#         (scene_export, the vehicle generator)
# Each lane's lines are prefixed with its name. The world wasm waits for wgsl_export, so
# slangc runs once and the world's build reads the kernels from the Slang cache.
# RUBBLE_WEB_LANES=1 builds one step after another instead.
set -euo pipefail

# RUBBLE_WEB_PROFILE=fast: a local build to iterate on. The engine's wasm and host tools
# build with the `fast` profile (no link-time optimisation, incremental) and no wasm-opt,
# and the world wasm gets no Asyncify build (pages that need it, Safari's, need a release
# build). A Rust edit rebuilds the world wasm in about 5 s instead of 44, and the world
# wasm reads its kernels at run time from generated/kernels/, so a kernel edit needs no
# wasm rebuild at all: `cargo run --profile fast -p engine-webgpu --bin kernels --
# --copy-to crates/engine-webgpu/generated/kernels` and a reload
# (engine/docs/measurements/build-time.md). The physics is the same; the host code runs
# slower than in release, so never measure with it. Default release: Vercel and CI.
WEB_PROFILE="${RUBBLE_WEB_PROFILE:-release}"
case "$WEB_PROFILE" in
  release) PROFILE_ARGS=(--release); WASM_PACK_PROFILE=(--release) ;;
  fast) PROFILE_ARGS=(--profile fast); WASM_PACK_PROFILE=(--profile fast --no-opt) ;;
  *) echo "RUBBLE_WEB_PROFILE: release or fast, not '$WEB_PROFILE'" >&2; exit 1 ;;
esac
export RUBBLE_WEB_PROFILE="$WEB_PROFILE"

PARTS=" ${RUBBLE_WEB_PARTS:-kernels world stress site} "
for web_part in $PARTS; do
  case "$web_part" in
    kernels | world | stress | site) ;;
    *) echo "RUBBLE_WEB_PARTS: unknown part '$web_part' (kernels, world, stress, site)" >&2; exit 1 ;;
  esac
done
# part NAME: whether this run builds that part.
part() { [[ "$PARTS" == *" $1 "* ]]; }

WASM_PACK_VERSION=0.14.0
# Binaryen's wasm-opt makes the stress solver's Asyncify build (browsers without JSPI).
BINARYEN_VERSION=123

ENGINE="$(cd "$(dirname "$0")/.." && pwd)"
WEB="$ENGINE/crates/engine-webgpu"
OUT="${OUT:-$ENGINE/web-dist}"
# step NAME: start a timed step; the summary at the end lists each step's seconds.
STEP_NAME=""
STEP_START=$SECONDS
STEP_TIMES=()
step() {
  if [[ -n "$STEP_NAME" ]]; then
    STEP_TIMES+=("$(printf '%5ds  %s' $((SECONDS - STEP_START)) "$STEP_NAME")")
  fi
  STEP_NAME="$1"
  STEP_START=$SECONDS
  if [[ -n "$1" ]]; then echo "==> $1"; fi
}
# The summary a build (or a lane) ends with.
step_times() {
  step ""
  echo "==> ${1:-Step times} (total ${SECONDS}s)"
  if ((${#STEP_TIMES[@]})); then printf '%s\n' "${STEP_TIMES[@]}"; fi
  STEP_TIMES=()
}

CACHE="${RUBBLE_BUILD_CACHE:-}"
if [[ -z "$CACHE" && -n "${VERCEL:-}" ]]; then CACHE="$ENGINE/../node_modules/.cache/rubble-build"; fi
if [[ -n "$CACHE" ]]; then
  mkdir -p "$CACHE"
  CACHE="$(cd "$CACHE" && pwd)"
  export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$CACHE/cargo-target}"
  # The downloaded tools too (slangc, wasm-pack, Binaryen): on Vercel nothing else stays.
  TOOLS="${RUBBLE_TOOLS:-$CACHE/tools}"
  # slangc's outputs: whole (engine-webgpu's build script, one entry for the current
  # slang/ tree) and per compile (engine-slang-build), so a kernel edit compiles only the
  # modules it reaches. The per-compile cache trims itself to its cap (oldest first).
  export RUBBLE_SLANG_CACHE="$CACHE/slang"
  export RUBBLE_SLANG_OBJ_CACHE="${RUBBLE_SLANG_OBJ_CACHE:-$CACHE/slang-obj}"
  export RUBBLE_SLANG_OBJ_CACHE_GIB="${RUBBLE_SLANG_OBJ_CACHE_GIB:-1}"
fi
TOOLS="${TOOLS:-${RUBBLE_TOOLS:-$HOME/.cache/rubble-tools}}"
# The cargo target dirs: the wasm lane's (and a build in one lane's) and the host lane's.
TARGET="${CARGO_TARGET_DIR:-$ENGINE/target}"
HOST_TARGET="$TARGET/web-host"

# Two lanes when this run builds the three compiling parts (see the header).
LANES=0
if part kernels && part world && part stress && [[ "${RUBBLE_WEB_LANES:-2}" != 1 ]]; then LANES=1; fi

if [[ -f "$HOME/.cargo/env" ]]; then
  # shellcheck source=/dev/null
  . "$HOME/.cargo/env"
fi
step "Tools (wasm32 target, slangc, wasm-pack, Binaryen)"
# From engine/: its rust-toolchain.toml (a pinned stable) is the one the build uses. The
# repo root's pins a nightly with rustc-dev, which a rustup call there would install.
cd "$ENGINE"
# The pinned toolchain, installed if missing (older rustups do not install it on their own).
pinned="$(sed -n 's/^channel *= *"\(.*\)"/\1/p' rust-toolchain.toml)"
if [[ -n "$pinned" ]] && ! rustup run "$pinned" rustc -V >/dev/null 2>&1; then
  rustup toolchain install "$pinned" --profile minimal --target wasm32-unknown-unknown
fi
if ! rustup target list --installed 2>/dev/null | grep -q wasm32-unknown-unknown; then
  echo "==> rustup target add wasm32-unknown-unknown"
  rustup target add wasm32-unknown-unknown
fi

if [[ -n "$CACHE" ]]; then
  # Nothing in a target dir is used by another compiler: when the toolchain changes,
  # start the target dirs over rather than carry the old one's artifacts in the cache.
  rustc_version="$(rustc -vV)"
  if [[ -f "$CACHE/rustc-version" && "$(cat "$CACHE/rustc-version")" != "$rustc_version" ]]; then
    echo "==> The toolchain changed ($(head -1 "$CACHE/rustc-version") -> $(rustc -V)): starting the cargo target dirs over"
    rm -rf "$TARGET"
  fi
  printf '%s\n' "$rustc_version" > "$CACHE/rustc-version"
  # Cargo never deletes an artifact it no longer uses (a dependency's old version, a
  # crate's old feature set). Past the cap (about twice what this build uses), and when
  # this run builds every part: mark the units now and delete, at the end, those the build
  # did not use (gc-cargo-target.mjs). A run of some parts cannot tell what the others
  # use: it starts the workspace's own crates over instead (trim-cargo-target.mjs).
  CAP_MB="${RUBBLE_TARGET_CAP_MB:-8000}"
  GC_STATE=""
  if [[ -d "$TARGET" ]] && (( $(du -sm "$TARGET" | cut -f1) > CAP_MB )); then
    echo "==> $TARGET is over ${CAP_MB} MB ($(du -sm "$TARGET" | cut -f1) MB)"
    if ! command -v node >/dev/null 2>&1; then
      echo "    (no node to run gc-cargo-target.mjs: left as it is)"
    elif part kernels && part world && part stress && part site; then
      GC_STATE="$CACHE/gc-state.json"
      node "$ENGINE/scripts/gc-cargo-target.mjs" mark "$TARGET" "$GC_STATE"
    else
      node "$ENGINE/scripts/trim-cargo-target.mjs" "$TARGET" "$ENGINE"
      echo "    now $(du -sm "$TARGET" | cut -f1) MB"
    fi
  fi
  # A fresh clone gives every source file the clone's time, and cargo would take every
  # workspace crate for edited: give the files that did not change the times they had in
  # the previous build (restore-mtimes.mjs).
  if command -v node >/dev/null 2>&1 && git -C "$ENGINE" rev-parse --show-toplevel >/dev/null 2>&1; then
    node "$ENGINE/scripts/restore-mtimes.mjs" "$(git -C "$ENGINE" rev-parse --show-toplevel)" "$CACHE/mtimes.json"
  else
    echo "    (no node or no git checkout: the source files keep their times)"
  fi
  echo "==> Build cache: $CACHE"
fi

os="$(uname -s)"
arch="$(uname -m)"
# fetch_tgz URL DIR: download a release archive and unpack it into DIR. To a file first,
# with retries: GitHub's release downloads fail now and then (an HTTP 618 failed a Vercel
# build, 2026-12-01), and a retry cannot restart a stream tar has half read.
fetch_tgz() {
  local tgz
  tgz="$(mktemp)"
  curl -fsSL --retry 5 --retry-all-errors --retry-delay 2 -o "$tgz" "$1"
  mkdir -p "$2"
  tar -xzf "$tgz" -C "$2"
  rm -f "$tgz"
}

# slangc: Slang → SPIR-V for wgsl_export (and the build scripts of the WebGPU crates).
# The site part compiles neither kernels nor wasm.
if part kernels || part world || part stress; then
  . "$ENGINE/scripts/slangc.sh"
fi

# wasm-pack: the vehicle and fracture wasm modules.
if { part kernels || part world || part stress; } && ! command -v wasm-pack >/dev/null 2>&1; then
  case "$os-$arch" in
    Linux-x86_64) target="x86_64-unknown-linux-musl" ;;
    Linux-aarch64) target="aarch64-unknown-linux-musl" ;;
    Darwin-arm64) target="aarch64-apple-darwin" ;;
    Darwin-x86_64) target="x86_64-apple-darwin" ;;
    *) echo "no wasm-pack release for $os-$arch; cargo install wasm-pack" >&2; exit 1 ;;
  esac
  name="wasm-pack-v$WASM_PACK_VERSION-$target"
  if [[ ! -x "$TOOLS/$name/wasm-pack" ]]; then
    echo "==> Downloading $name"
    mkdir -p "$TOOLS"
    fetch_tgz "https://github.com/wasm-bindgen/wasm-pack/releases/download/v$WASM_PACK_VERSION/$name.tar.gz" "$TOOLS"
  fi
  export PATH="$TOOLS/$name:$PATH"
fi
# wasm-pack's own download cache (the wasm-bindgen CLI): kept with the build cache, and
# one per lane (two wasm-packs would download into one at once).
if [[ -z "${WASM_PACK_CACHE:-}" ]] && [[ -n "$CACHE" || $LANES == 1 ]]; then
  export WASM_PACK_CACHE="$TOOLS/wasm-pack-cache"
fi

# Binaryen's wasm-opt (the Asyncify builds), downloaded here rather than by a lane.
if part world || part stress; then
  case "$os-$arch" in
    Darwin-arm64) binaryen_target=arm64-macos ;;
    Darwin-x86_64) binaryen_target=x86_64-macos ;;
    Linux-x86_64) binaryen_target=x86_64-linux ;;
    Linux-aarch64) binaryen_target=aarch64-linux ;;
    *) echo "no Binaryen release for $os-$arch: install wasm-opt $BINARYEN_VERSION" >&2; exit 1 ;;
  esac
  WASM_OPT="$TOOLS/binaryen-version_$BINARYEN_VERSION/bin/wasm-opt"
  if [[ ! -x "$WASM_OPT" ]]; then
    echo "==> Downloading Binaryen $BINARYEN_VERSION"
    mkdir -p "$TOOLS"
    fetch_tgz "https://github.com/WebAssembly/binaryen/releases/download/version_$BINARYEN_VERSION/binaryen-version_$BINARYEN_VERSION-$binaryen_target.tar.gz" "$TOOLS"
  fi
fi

# The fracture lab's assets are in Git LFS; pointer files would load as broken GLBs.
for glb in "$WEB"/fracture/assets/*.glb; do
  if head -c 40 "$glb" | grep -q "git-lfs"; then
    echo "$glb is a Git LFS pointer: enable Git LFS (git lfs pull, or the host's LFS setting)" >&2
    exit 1
  fi
done

# cached NAME KEY DIR CMD...: with a build cache, a kept DIR for (NAME, KEY) is copied
# back instead of running CMD; otherwise CMD runs and DIR is kept for next time.
cached() {
  local name="$1" key="$2" dir="$3"
  shift 3
  local entry="$CACHE/$name/$key"
  if [[ -n "$CACHE" && -d "$entry" ]]; then
    echo "    (cached: $name $key)"
    rm -rf "$dir"
    mkdir -p "$(dirname "$dir")"
    cp -R "$entry" "$dir"
    return
  fi
  "$@"
  if [[ -n "$CACHE" ]]; then
    rm -rf "$CACHE/$name"
    mkdir -p "$CACHE/$name"
    cp -R "$dir" "$entry.tmp"
    mv "$entry.tmp" "$entry"
  fi
}
# A short content hash of stdin.
key() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum; else shasum -a 256; fi | cut -c1-16
}

STRESS_WASM="$WEB/generated/stress-web/stress_web_bg.wasm"
WORLD_WASM="$WEB/generated/world-wasm/engine_world_wasm_bg.wasm"
# The features rustc's wasm32 target emits, all in Safari 15+ (nothing newer may appear).
ASYNCIFY_ARGS=(--enable-bulk-memory --enable-sign-ext --enable-mutable-globals
  --enable-nontrapping-float-to-int --enable-multivalue --enable-reference-types --asyncify
  --pass-arg=asyncify-imports@rubble-gpu-wait.yield_to_browser '--pass-arg=asyncify-removelist@*externref*' -O2)

# ---- The steps. Each builds into $CARGO_TARGET_DIR as its lane (or the one run) sets it.

kernels_wgsl() {
  step "WGSL kernels and vehicle presets (wgsl_export)"
  # Without the `gpu` feature: the exporter only needs the WGSL tables, not native wgpu.
  # (The vehicle wasm it would build is built by vehicle_wasm below.)
  RUBBLE_WGSL_EXPORT_VEHICLE_WASM=0 cargo run "${PROFILE_ARGS[@]}" -p engine-webgpu --no-default-features --bin wgsl_export
  # (A release build embeds them: no kernels/ folder ships, not even a fast build's.)
  rm -rf "$WEB/generated/kernels"
  if [[ "$WEB_PROFILE" == fast ]]; then
    # The fast build's world wasm reads its kernels at run time from generated/kernels/
    # (engine-webgpu kernel_store): the native store for the current sources, copied. A
    # kernel edit for the pages is then this step and a reload, no wasm rebuild.
    cargo run -q --profile fast -p engine-webgpu --bin kernels -- --copy-to "$WEB/generated/kernels" >/dev/null
  fi
}
vehicle_wasm() {
  step "Vehicle wasm (engine-vehicle-wasm: vehicle.mjs's packer and VehicleHost)"
  wasm-pack build crates/engine-vehicle-wasm "${WASM_PACK_PROFILE[@]}" --target web \
    --out-dir ../engine-webgpu/generated/vehicle_wasm
}
fracture_wasm() {
  step "Fracture scene wasm (the unit tests; the page loads it inside the world wasm)"
  wasm-pack build crates/engine-fracture-wasm "${WASM_PACK_PROFILE[@]}" --target web \
    --out-dir ../engine-webgpu/generated/fracture-wasm --no-typescript
}
designer_wasm() {
  step "Vehicle designer and rigger wasm (engine-vehiclegen-wasm, engine-vehiclerig-wasm)"
  # the vehicle generator (engine-vehiclegen) for the vehicle designer page
  wasm-pack build crates/engine-vehiclegen-wasm "${WASM_PACK_PROFILE[@]}" --target web \
    --out-dir ../engine-webgpu/generated/vehiclegen-wasm --no-typescript
  # the vehicle rigger (engine-vehiclerig-wasm): the lab's Design panel rigs an edited design
  wasm-pack build crates/engine-vehiclerig-wasm "${WASM_PACK_PROFILE[@]}" --target web \
    --out-dir ../engine-webgpu/generated/vehiclerig-wasm --no-typescript
}
world_wasm() {
  step "World wasm (engine-world-wasm: the pages' physics host, the fracture lab's scenes, Broadside)"
  # (The fast build's world wasm reads its kernels from generated/kernels/ at run time.)
  local world_kernels=embed
  [[ "$WEB_PROFILE" == fast ]] && world_kernels=runtime
  RUBBLE_KERNELS=$world_kernels CARGO_PROFILE_RELEASE_DEBUG=0 wasm-pack build crates/engine-world-wasm "${WASM_PACK_PROFILE[@]}" --target web \
    --out-dir ../engine-webgpu/generated/world-wasm
}
stress_wasm() {
  step "Stress-solver wasm (the Fracture lab's blast_parity, load path and local impact modes)"
  CARGO_PROFILE_RELEASE_DEBUG=0 wasm-pack build stress-oracle/crates/stress-web --release --target web \
    --out-dir ../../../crates/engine-webgpu/generated/stress-web --no-typescript
}
# The solver waits on GPU maps through the import rubble-gpu-wait.yield_to_browser
# (engine-gpu-wait). Chrome suspends the stack there with JSPI; elsewhere this build's
# Asyncify unwinds it (fracture/gpu-wait.mjs). Only that import may unwind. Indirect calls
# are followed (the blast_parity world reaches its waits through trait objects). Asyncify
# cannot instrument externref, which only wasm-bindgen's shims use (`* externref shim`,
# `__externref_*`): they call into JavaScript and never wait, so they are left out.
stress_asyncify() {
  step "Stress-solver wasm, Asyncify build (browsers without JSPI: Safari)"
  STRESS_ASYNCIFY="$(mktemp -d)/asyncify"
  asyncify() {
    mkdir -p "$STRESS_ASYNCIFY"
    "$WASM_OPT" "$STRESS_WASM" "${ASYNCIFY_ARGS[@]}" -o "$STRESS_ASYNCIFY/stress_web_bg.asyncify.wasm"
  }
  cached asyncify "$( (cat "$STRESS_WASM"; echo "$BINARYEN_VERSION ${ASYNCIFY_ARGS[*]}") | key)" \
    "$STRESS_ASYNCIFY" asyncify
  cp "$STRESS_ASYNCIFY/stress_web_bg.asyncify.wasm" "${STRESS_WASM%.wasm}.asyncify.wasm"
}
# Broadside's world wasm waits on the GPU the same way: its Asyncify build too.
world_asyncify() {
  if [[ "$WEB_PROFILE" == fast ]]; then
    # (No Asyncify build in a fast build: an older one would not match the new wasm.)
    rm -f "${WORLD_WASM%.wasm}.asyncify.wasm"
    return
  fi
  step "World wasm, Asyncify build (browsers without JSPI: Safari)"
  WORLD_ASYNCIFY="$(mktemp -d)/asyncify"
  world_asyncify_run() {
    mkdir -p "$WORLD_ASYNCIFY"
    "$WASM_OPT" "$WORLD_WASM" "${ASYNCIFY_ARGS[@]}" -o "$WORLD_ASYNCIFY/engine_world_wasm_bg.asyncify.wasm"
  }
  cached world-asyncify "$( (cat "$WORLD_WASM"; echo "$BINARYEN_VERSION ${ASYNCIFY_ARGS[*]}") | key)" \
    "$WORLD_ASYNCIFY" world_asyncify_run
  cp "$WORLD_ASYNCIFY/engine_world_wasm_bg.asyncify.wasm" "${WORLD_WASM%.wasm}.asyncify.wasm"
}
scene_snapshots() {
  step "Scene snapshots (scene_export, host build)"
  cargo run "${PROFILE_ARGS[@]}" -p engine-scenes --no-default-features --bin scene_export
}
# Rubble's generated vehicles are built here from their code (engine-vehiclegen's registry,
# engine-softbody-lab's rigger: the vehicle_gen_rig example), never committed: one BeamNG mod
# folder per design, __mods/<design>_new (JBeam, .pc, .glb, .rskin and files.json; the sedan
# is __mods/sedan_new), and __mods/designs.json (name, title, folder, pc) which the vehicle
# lab lists its "Vehicles" choices from. They go into $MODS_TMP, the assembly's source.
generated_vehicles() {
  step "Generated vehicles (the generator and rigger, run: every registered design)"
  # The designs are built in memory from the generator's own parameters: the output
  # depends only on these crates' sources, the lock file, the compiler and the profile.
  # Keyed here, before any cargo, so that a hit compiles nothing.
  local mods_key
  mods_key="$( ( (git ls-files -z crates/engine-vehiclegen crates/engine-softbody \
    crates/engine-softbody-authoring crates/engine-vehicle crates/engine-schema Cargo.toml \
    Cargo.lock rust-toolchain.toml \
    ':(exclude,glob)crates/*/tests/**' ':(exclude,glob)crates/*/examples/**'
    printf '%s\0' crates/engine-softbody-lab/examples/vehicle_gen_rig.rs) | sort -z | xargs -0 cat
    rustc --version; echo "$WEB_PROFILE") | key)"
  gen_vehicles() {
    cargo build "${PROFILE_ARGS[@]}" -q -p engine-softbody-lab --example vehicle_gen_rig
    local rig="${CARGO_TARGET_DIR:-$ENGINE/target}/$WEB_PROFILE/examples/vehicle_gen_rig"
    local designs
    designs=($("$rig" --list))
    rm -rf "$MODS_TMP"
    mkdir -p "$MODS_TMP"
    "$rig" --list-json > "$MODS_TMP/designs.json"
    # A design takes about 18 s on one core: as many at once as there are cores (each
    # writes only its own folder). Any one failing fails the step.
    local slots pids=() design
    slots="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)"
    for design in "${designs[@]}"; do
      while (( $(jobs -rp | wc -l) >= slots )); do sleep 0.2; done
      "$rig" "$design" --out "$MODS_TMP/${design}_new" &
      pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
  }
  cached mods "$mods_key" "$MODS_TMP" gen_vehicles
}

# ---- What runs, in one run or in two lanes.

MODS_LINK=""
MODS_TMP=""
if part site; then
  # A local $OUT/__mods that is a link to one's own mods folder (which may hold community
  # cars, local only) is kept as it is and used instead of generating the vehicles.
  if [[ -L "$OUT/__mods" ]]; then
    MODS_LINK="$(readlink "$OUT/__mods")"
  else
    MODS_TMP="$(mktemp -d)/mods"
  fi
  # (The per-design entries of an older build-web.sh: one entry for all designs now.)
  if [[ -n "$CACHE" ]]; then rm -rf "$CACHE"/mod-*; fi
fi
site_host() {
  scene_snapshots
  if [[ -n "$MODS_LINK" ]]; then
    echo "    $OUT/__mods links to $MODS_LINK: using that local folder (the vehicles are not generated)"
  else
    generated_vehicles
  fi
}

if [[ $LANES == 1 ]]; then
  SYNC="$(mktemp -d)"
  # The host lane: wgsl_export first (it fills the Slang cache the world wasm reads).
  lane_host() {
    kernels_wgsl
    touch "$SYNC/kernels"
    vehicle_wasm
    designer_wasm
    if part site; then site_host; fi
    step_times "host lane: step times"
  }
  lane_wasm() {
    fracture_wasm
    step "Waiting for wgsl_export (the world wasm reads the kernels it compiled)"
    while [[ ! -e "$SYNC/kernels" ]]; do
      if ! kill -0 "$HOST_PID" 2>/dev/null; then
        echo "error: the host lane ended before wgsl_export finished" >&2
        exit 1
      fi
      sleep 1
    done
    world_wasm
    world_asyncify
    stress_wasm
    stress_asyncify
    step_times "wasm lane: step times"
  }
  step "Two lanes: wasm ($TARGET) and host ($HOST_TARGET)"
  (
    export CARGO_TARGET_DIR="$HOST_TARGET"
    if [[ -n "${WASM_PACK_CACHE:-}" ]]; then export WASM_PACK_CACHE="$WASM_PACK_CACHE-host"; fi
    STEP_NAME=""
    lane_host
  ) 2>&1 | sed -u 's/^/[host] /' &
  HOST_PID=$!
  (
    export CARGO_TARGET_DIR="$TARGET"
    STEP_NAME=""
    lane_wasm
  ) 2>&1 | sed -u 's/^/[wasm] /' &
  WASM_PID=$!
  failed=0
  wait "$WASM_PID" || failed=1
  wait "$HOST_PID" || failed=1
  if [[ $failed == 1 ]]; then
    echo "error: a lane failed (its lines above)" >&2
    exit 1
  fi
else
  if part kernels; then
    kernels_wgsl
    vehicle_wasm
  fi
  if part stress; then fracture_wasm; fi
  if part world; then
    designer_wasm
    world_wasm
  fi
  if part stress; then
    stress_wasm
    stress_asyncify
  fi
  if part world; then world_asyncify; fi
  if part site; then site_host; fi
fi

if ! part site; then
  step_times
  exit 0
fi
# The site takes engine-webgpu/generated/ as it is: the other parts' outputs must be
# there (built above, or by the runs that built those parts).
world_asyncify_file=world-wasm/engine_world_wasm_bg.asyncify.wasm
[[ "$WEB_PROFILE" == fast ]] && world_asyncify_file=""
for f in wgsl/manifest.json vehicle_wasm fracture-wasm vehiclegen-wasm vehiclerig-wasm \
  "${WORLD_WASM#"$WEB/generated/"}" $world_asyncify_file \
  "${STRESS_WASM#"$WEB/generated/"}" stress-web/stress_web_bg.asyncify.wasm; do
  if [[ ! -e "$WEB/generated/$f" ]]; then
    echo "error: generated/$f is missing: build the part that makes it (RUBBLE_WEB_PARTS)" >&2
    exit 1
  fi
done

step "vibe-city scene packs (engine/scenes/vibe-city, bun)"
if command -v bun >/dev/null 2>&1; then BUN=(bun); else BUN=(npx --yes bun@1.2.4); fi
VIBE="$ENGINE/scenes/vibe-city"
vibe_city() { (cd "$VIBE" && "${BUN[@]}" install --frozen-lockfile && "${BUN[@]}" run export.ts); }
# The export is deterministic (seeded Math.random) and reads only its tracked files and
# the packages bun.lock pins.
vibe_key="$( (cd "$VIBE" && git ls-files -z | sort -z | xargs -0 cat; "${BUN[@]}" --version) | key)"
cached vibe-city "$vibe_key" "$WEB/generated/vibe-city" vibe_city
step "Dune buggy render mesh (engine/scenes/dune-buggy, bun)"
(cd "$ENGINE/scenes/dune-buggy" && "${BUN[@]}" install --frozen-lockfile && "${BUN[@]}" run bake-mesh.mjs)

step "three.js, the pages' renderer (pinned in engine-webgpu/package.json, vendored)"
(cd "$WEB" && npm ci --ignore-scripts --no-audit --no-fund --loglevel=error && node vendor-three.mjs)

step "Assembling $OUT"
rm -rf "$OUT"
mkdir -p "$OUT"
if [[ -n "$MODS_LINK" ]]; then
  ln -s "$MODS_LINK" "$OUT/__mods"
else
  mkdir -p "$OUT/__mods"
  cp "$MODS_TMP/designs.json" "$OUT/__mods/designs.json"
  for dir in "$MODS_TMP"/*_new; do
    design="$(basename "$dir")"
    mv "$dir" "$OUT/__mods/$design"
    # Every file the folder's files.json lists must be in it (the loader fetches each).
    for f in $(tr ',' '\n' < "$OUT/__mods/$design/files.json" | tr -d '[]"'); do
      if [[ ! -f "$OUT/__mods/$design/$f" ]]; then
        echo "error: __mods/$design/files.json lists $f, which the export does not contain" >&2
        exit 1
      fi
    done
  done
fi
cp "$WEB"/index.html "$WEB"/play.html "$WEB"/demo.html "$WEB"/vehicle.html "$WEB"/softbody.html "$WEB"/crash-lab.html "$WEB"/motion.html "$WEB"/terrain.html "$WEB"/impact.html "$WEB"/showcase.html "$WEB"/broadside.html "$WEB"/timber.html "$WEB"/city.html "$WEB"/one-world.html "$WEB"/brick-ring-drive.html "$WEB"/vehicle-lab.html "$WEB"/explicit-world.html "$WEB"/crash-orbit.html "$WEB"/showcase-car.html "$WEB"/vehicle-designer.html "$WEB"/three.html "$OUT"/
cp "$WEB"/*.mjs "$OUT"/
cp -R "$WEB"/generated "$OUT"/generated
cp -R "$WEB"/fracture "$OUT"/fracture
# the vehicle lab's scripted scenarios (vehicle-lab.html?script=<name>)
cp -R "$WEB"/vehicle-lab-scripts "$OUT"/vehicle-lab-scripts
# the vehicle-gen model viewer, with the generated vehicles' .glb files and thumbnails
mkdir -p "$OUT"/models/vehicles
cp "$ENGINE"/tools/vehicle-gen/viewer/index.html "$OUT"/models/index.html
cp "$ENGINE"/scenes/vehicles/index.json "$OUT"/models/vehicles/index.json
for v in "$ENGINE"/scenes/vehicles/*/; do
  n="$(basename "$v")"
  [[ -f "$v/$n.glb" ]] || continue
  mkdir -p "$OUT/models/vehicles/$n/renders"
  cp "$v/$n.glb" "$OUT/models/vehicles/$n/"
  if [[ -f "$v/renders/${n}_front34.jpg" ]]; then cp "$v/renders/${n}_front34.jpg" "$OUT/models/vehicles/$n/renders/"; fi
done
rm -f "$OUT"/vendor-three.mjs
find "$OUT" \( -name '*.test.mjs' -o -name '.gitignore' -o -name '*-check.mjs' \) -delete
rm -rf "$OUT"/generated/*/.gitignore "$OUT"/generated/*/package.json
# Every page the landing page links to must be in the site.
missing=0
for page in $(grep -oE 'href="\./[^"?#]+\.html' "$OUT"/index.html | sed 's#href="\./##' | sort -u); do
  if [[ ! -f "$OUT/$page" ]]; then echo "error: index.html links $page, which the site does not contain" >&2; missing=1; fi
done
[[ $missing == 0 ]] || exit 1
echo "==> Done: $OUT ($(du -sh "$OUT" | cut -f1))"

if [[ -n "${GC_STATE:-}" ]]; then
  step "Deleting what this build did not use from the cargo target dirs"
  node "$ENGINE/scripts/gc-cargo-target.mjs" sweep "$TARGET" "$GC_STATE"
  rm -f "$GC_STATE"
  echo "    now $(du -sm "$TARGET" | cut -f1) MB"
fi
if [[ -n "$CACHE" ]]; then echo "==> Build cache: $(du -sh "$CACHE" | cut -f1)"; fi
step_times
