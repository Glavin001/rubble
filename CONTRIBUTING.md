# Contributing to Rubble

Thanks for working on Rubble. This guide covers the repository, how to build
and test it, and the rules every change follows. For using the engine from a
game or simulation, see the [README](README.md) and
[engine/docs/public-api.md](engine/docs/public-api.md).

## Working on destruction fidelity

Check the [branch checklist](engine/docs/handoff/physics-integration.md) and [current assignment](ROADMAP.md#start-here), then use the
[CPU scorecard](ROADMAP.md#cpu-scorecard) and
[CPU workflow and worked command](engine/docs/destruction-validation.md#cpu-workflow).
Use the [acceptance guide](engine/docs/v1-acceptance.md) to freeze a failure,
independent prediction, controls and stopping condition. GPU implementation,
parity and timing are deferred for this phase.
For buildings, start with the [recorded scenes](engine/docs/demo-scenarios.md)
and [destruction scorecard](engine/docs/measurements/destruction-scorecard.md).
For vehicles, follow [how we develop vehicle destruction](engine/docs/destruction-validation.md).
Choose a [capability and evidence gap](engine/docs/physics-lab-checklist.md), then
[run or add a Physics Lab experiment](engine/docs/physics-lab.md). Define a measurable
prediction and a stopping condition before tuning a vehicle.

For release claims, [prove scale](engine/docs/v1-release.md#proving-scale) in the live scene.
Tie the active workload, visible damage and peak step time to the same run.
When evidence changes a release decision, update the roadmap row and its track total
in the same PR. Link the result and name the remaining gap.

## Ground rules

These apply to every change, by people and by coding agents alike
([AGENTS.md](AGENTS.md) has the full text).

- **Scale:** judge performance at 10,000+ active rigid bodies.
- **Physics quality is not traded for speed.** Make lossless optimizations
  (the same results with less work). Don't simplify collision shapes, drop
  contacts or solver iterations, coarsen timesteps, loosen tolerances or skip
  work whose result could differ. If a limit is genuinely wanted, make it an
  explicit engine-wide setting that fails with a clear error when exceeded,
  or fix the data at its source (for example, re-export from Shardwright).
- **Destruction is forward-only.** Fracture is decided before or within a
  step, never by re-simulating one: no save-and-restore of the rigid engine
  and no correction pass. The correction pass (`GpuWorld::correct_frame`)
  exists only as a measurement behind `STRESS_CORRECTION_LIMIT=1`; don't
  enable it in a profile or in production code.
- **Grow with flags, don't delete paths.** New behaviour is opt-in, and a
  world that doesn't use a feature must produce byte-identical results.
- **One source.** GPU code is Slang, host logic is Rust, and JavaScript stays
  a thin layer with no duplicated logic.
- **`inspiration/` is reference only.** It is gitignored and absent in CI and
  fresh clones. Read it to understand an algorithm, then write our own tests
  from its definition and physical invariants. Never import it or record its
  outputs.
- **Node:** the version is pinned in `.nvmrc`; run `nvm use` before any
  `node` or `npm` command.
- **Benchmarks run one at a time.** Only one engine, page or server on the
  GPU while measuring.

## Working on the public API

The game-facing API is the `rubble` crate
([engine/crates/engine-world](engine/crates/engine-world)) and its C ABI
([engine/crates/engine-ffi](engine/crates/engine-ffi/README.md)). The design,
the cross-engine review it comes from and the phase plan are in
[engine/docs/public-api.md](engine/docs/public-api.md) and
[engine/docs/api-review.md](engine/docs/api-review.md).

- **Lossless first.** Each feature lands with a test showing bodies stay
  byte-identical (`bytemuck::cast_slice(download_bodies())`) when it is unused,
  and when its output is read-only (see `tests/outputs.rs` and
  `tests/queries.rs`).
- **Run GPU tests one at a time:**

  ```bash
  cd engine
  cargo test --release -p engine-world -p engine-ffi -- --test-threads=1
  ```

- **The C header is generated.** After changing the ABI, regenerate
  `include/rubble.h` and commit it; `tests/header.rs` fails when it is stale:

  ```bash
  cd engine
  RUBBLE_FFI_BLESS=1 cargo test --release -p engine-ffi
  ```

- **Coordinates:** every new ABI field that carries a vector, rotation or
  length goes through `src/coords.rs` with the right class (polar vector,
  pseudovector, rotation, length), and gets a round-trip test.
- **The quick start compiles:** the README example is
  `engine/crates/engine-world-lab/examples/quickstart.rs`; keep them in sync.
- **Format only your files.** Parts of the tree aren't `rustfmt`-clean, so
  run `rustfmt <your files>` rather than `cargo fmt` across the workspace.

## Repository layout

| Path | What | Docs |
|------|------|------|
| `engine/` | **The engine.** Slang AVBD solver for Metal, WebGPU (wgpu and the browser) and CUDA; convex hulls, D6 joints, vehicles, fracture lab, sleeping. Its own Cargo workspace | [engine/README.md](engine/README.md), [engine/DECISIONS.md](engine/DECISIONS.md) |
| `engine/crates/engine-webgpu/` | Browser demos: `demo.html` (scenes and joints), `vehicle.html`, `fracture/` (fracture lab) | [README](engine/crates/engine-webgpu/README.md) |
| `engine/stress-oracle/` | Destruction stress solver: the CPU f64 reference (`stress-ref`), the GPU solver (`stress-gpu`) and its coupling to the engine (`stress-rubble`), viewers and benchmarks. Its own Cargo workspace | [README](engine/stress-oracle/README.md), [improvement tracker](engine/docs/stress-solver-tracker.md) |
| `apps/reference-studio/` | **Reference Studio**: a local React app (its own `package.json`, `npm run dev`) to collect crash reference images, trace them and compare with Rubble; its maths is the engine's Rust | [README](apps/reference-studio/README.md) |
| `bench/` | Cross-engine rigid-body benchmark (rubble, three-avbd, rapier, PhysX) | [bench/README.md](bench/README.md) |
| `crates/`, `web/` | **Legacy.** The original wgpu rigid-body crates (2D/3D), WASM build and web demos: the root Cargo workspace | [below](#legacy-wgpu-crates-crates-web) |

## Building from source

Install **[Git LFS](https://git-lfs.com/)** before cloning (`git lfs install`), or run
`git lfs pull` after. The fracture-lab assets (`engine/crates/engine-webgpu/fracture/assets/*.glb`,
about 118 MB) are stored in LFS; without it they are small pointer files and the fracture
lab, its tests and the fracture viewer cannot load them. CI rejects new files over 5 MB
that are not in LFS.

You also need Rust stable, `slangc` (the pinned version is in
[engine/TOOLCHAIN.md](engine/TOOLCHAIN.md)), and for the browser demos the
`wasm32-unknown-unknown` target. The web build below downloads the pinned `slangc` and
`wasm-pack` itself when they are not installed.

### Browser demos (WebGPU)

From the repository root, build the site (the same build as Vercel and CI; Linux or
macOS, no GPU needed) and serve it:

```bash
bash engine/scripts/build-web.sh
```

```bash
python3 -m http.server 8080 -d engine/web-dist
```

To iterate on a page, a kernel or the engine, build with the fast profile: the world
wasm then rebuilds in about 5 s after an edit instead of 44 (no link-time optimisation,
no wasm-opt, no Safari Asyncify build). The physics is the same; the host code runs
slower, so measure performance with a release build only
([engine/docs/build-architecture.md](engine/docs/build-architecture.md)):

```bash
RUBBLE_WEB_PROFILE=fast RUBBLE_WEB_PARTS="kernels world" bash engine/scripts/build-web.sh
```

That build's world wasm reads its kernels at run time from `generated/kernels/`, so after
a kernel edit this is all the pages need (then reload):

```bash
cd engine && cargo run --profile fast -p engine-webgpu --bin kernels -- --copy-to crates/engine-webgpu/generated/kernels
```

Then open `http://localhost:8080/` in a WebGPU browser (Chrome or Edge on desktop). The
build runs `wgsl_export` (Slang kernels to WGSL, the vehicle wasm), the fracture-lab
wasm and `scene_export` (the Rust-built scenes as GPU snapshots), then copies the pages
into `engine/web-dist/`. `demo.html` takes `?scene=`: `ring110k`, `wall`, `joints`,
`ragdolls10k`, `legacyPyramid`, `legacyGrid10k`, and the rest of its scene menu.

### Local BeamNG vehicles (`__mods/`)

The default vehicle is Rubble’s **Vehicle Kit midsize sedan** (`kit_midsize`).
`engine/scripts/build-web.sh` generates and verifies its configuration, physics and
weighted mesh under `__mods/kit_midsize_new`. With a local `web-dist/__mods` symlink,
populate the linked folder first. From `engine/` run
`cargo run --locked --profile fast -p engine-softbody-lab --example vehicle_gen_rig -- kit_midsize --out "$PWD/web-dist/__mods/kit_midsize_new"`.
Missing kit assets stop the run. See [CPU trials and films](engine/docs/integration-baselines.md).

Converted community vehicles are optional local comparisons. Use `?car=etk` on
`brick-ring-drive.html` or `one-world.html`, or select a local folder on `crash-lab.html`
or `showcase-car.html`. Keep these files in the ignored `engine/crates/engine-webgpu/__mods/`
folder. Never commit or deploy community content.

To make one locally, point `community_cache` at an unpacked BeamNG `vehicles` folder
(the vehicle's folder and `common/` side by side, for example unzipped from your own
copy of the game's `content/vehicles/<vehicle>.zip` and `common.zip`):

```bash
cd engine
cargo run --release -p engine-softbody-lab --example community_cache -- \
  <vehicles-dir> etkk all crates/engine-webgpu/__mods/etkk_tex size=1024 label="ETK K-series"
```

That writes the folder the pages load (`__mods/etkk_tex`, configuration `etkk/kc6.pc`),
its `files.json`, and `__mods/index.json` (the `crash-lab.html` menu). Only data files
are copied (JBeam, `.pc`, Collada meshes, materials, downscaled textures); nothing in a
mod runs. `git status` must never show anything under `__mods/`.

### Legacy scenes on the new engine

[`engine-scenes/src/legacy.rs`](engine/crates/engine-scenes/src/legacy.rs) rebuilds the
legacy web demo's 3D scenes (Empty, Ground, Dynamic Friction, Static Friction, Pyramid,
Stack, Stack Ratio, Scatter, Scatter Boxes, Grid Boxes, Slanted Grid, 10k Grid) body for
body: the same sizes, masses, positions, velocities and per-body friction, legacy
gravity (−9.81) and 12 iterations. Legacy's random scenes used an unseeded RNG; the port
uses a fixed seed. They are the `legacy ·` entries in `demo.html`, and natively:

```bash
(cd engine && cargo run -p engine-scenes --release --bin demo_viewer -- "10k Grid")
```

`100k Grid` (`?scene=legacyGrid100k`) is the 10k grid scaled to 100,000 cubes
(50 × 40 × 50). It isn't in the legacy demo; it uses the same cubes and spacing at the
10,000+ body scale the engine targets.

### Native (macOS / Metal)

```bash
cd engine
cargo test -p engine-metal --release -- --test-threads=1
cargo run -p engine-scenes --release --bin demo_viewer -- "Wall Smash (2k)"
cargo run -p engine-viewer --release --bin fracture_viewer -- grid --shoot
cargo run -p engine-viewer --release --bin world_viewer   # the timber yard: click to fire
```

The stress solver's viewer, from `engine/stress-oracle`:

```bash
cd engine/stress-oracle
cargo run -p stress-rubble --release --bin destruction-view -- --scene house_ram
```

See [engine/README.md](engine/README.md) for every test, bench and viewer, and
[engine/crates/engine-webgpu/README.md](engine/crates/engine-webgpu/README.md) for the
WebGPU regression checks.

## Legacy wgpu crates (`crates/`, `web/`)

The original wgpu rigid-body engine (2D and 3D), with its WASM build, Vite web demos and
native viewer. The new engine in `engine/` replaces it; it is kept for reference and
comparison. The root workspace commands below build and test it; its CI jobs are in
[.github/workflows/legacy.yml](.github/workflows/legacy.yml) and run only when started
by hand (Actions → Legacy CI). Its web demo is no longer deployed.

### Prerequisites

1. Install **Rust stable** with [rustup](https://rustup.rs/) (matches CI).
2. For **GPU tests**, you need a stack wgpu can use (see Linux or macOS below). For **rust-GPU shader work**, `rust-toolchain.toml` pins nightly; everyday `cargo check`, tests, `fmt`, and `clippy` use **stable** like CI.

#### Linux (Vulkan / lavapipe)

For software Vulkan (e.g. headless or no discrete GPU), aligned with CI:

1. Install Mesa Vulkan drivers and X11/keyboard libraries needed by the native viewer:

```bash
sudo apt-get update
sudo apt-get install -y mesa-vulkan-drivers libxkbcommon-x11-0 libxcb-xkb1
```

2. If you need lavapipe explicitly, set the ICD and backend:

```bash
LVP_ICD=$(find /usr/share/vulkan/icd.d -name 'lvp_icd*' 2>/dev/null | head -1)
[ -n "$LVP_ICD" ] && export VK_ICD_FILENAMES="$LVP_ICD"
export WGPU_BACKEND=vulkan
```

#### macOS

1. Usually no extra drivers. To force Metal:

```bash
export WGPU_BACKEND=metal
```

### Build

From the repository root:

1. Build the workspace:

```bash
cargo build --workspace
```

2. Same check CI runs:

```bash
cargo check --workspace --all-targets
```

### Tests

1. Install [cargo-nextest](https://nexte.st/) once:

```bash
cargo install cargo-nextest --locked
```

2. Run tests. Set `WGPU_BACKEND` as in the Linux or macOS sections (`vulkan` with lavapipe on Linux, `metal` on macOS if needed):

```bash
cargo nextest run --workspace --profile ci
```

3. Run the heavy physics bug-hunt lane. This executes the ignored long-horizon sweep and chaos tests:

```bash
cargo nextest run --workspace --profile heavy --run-ignored ignored-only
```

4. Run the current known-failure scenarios explicitly. These are skipped by default in the normal lane, but they still live in-tree and can be re-run to track progress:

```bash
RUBBLE_RUN_KNOWN_FAILURES=1 cargo nextest run --workspace --profile ci
```

5. Without nextest:

```bash
cargo test --workspace
```

6. Optional host-side Rust coverage for the default lane:

```bash
cargo install cargo-llvm-cov --locked
cargo llvm-cov --workspace --lcov --output-path target/llvm-cov/lcov.info
```

Coverage reports measure Rust-side orchestration and control flow. They do not directly measure WGSL or SPIR-V shader execution, so keep treating the invariant tests as the source of truth for GPU correctness.

### Format and Clippy

1. Add components once:

```bash
rustup component add rustfmt clippy
```

2. Check formatting:

```bash
cargo fmt --all -- --check
```

3. Run Clippy:

```bash
cargo clippy --workspace --all-targets -- -D warnings
```

On Linux, CI installs `mesa-vulkan-drivers` for Clippy as well so GPU-linked crates behave like the test job.

### Native Viewer

The `rubble-viewer` crate provides a native desktop window (winit + wgpu) for real-time physics visualization — no browser or WASM needed.

```bash
cargo run -p rubble-viewer --example demo_3d --release
cargo run -p rubble-viewer --example demo_2d --release
```

Controls (3D): left-drag to orbit, right-drag to pan, scroll to zoom. Controls (2D): left-drag to pan, scroll to zoom.

See [crates/rubble-viewer/examples/](crates/rubble-viewer/examples/) for the demo source.

### Web and WASM (optional)

The legacy web build is **[web/build.sh](web/build.sh)** (`npm ci` plus `npm run build:all`); the manual Legacy CI workflow uses it. Granular steps live in [web/package.json](web/package.json) (`wasm`, `build`, `build:all`). **wasm-pack** comes from that package’s [devDependencies](web/package.json), not `cargo install`.

1. Install **Node 20** (same major version as CI).

2. Add the WebAssembly Rust target:

```bash
rustup target add wasm32-unknown-unknown
```

3. From the **repository root**, build (installs npm deps and runs the WASM + Vite pipeline):

```bash
./web/build.sh
```

For a quick rebuild after you already have `web/node_modules` (skips a full `npm ci`):

```bash
npm --prefix web run build:all
```

4. Other useful commands from the repository root:

| Goal | Command |
|------|---------|
| Dev server | `npm --prefix web run dev` |
| WASM only | `npm --prefix web run wasm` |
| Typecheck only | `npm --prefix web run typecheck` |
| E2E (install browsers once, then tests) | `npm --prefix web run playwright:install` then `npm --prefix web test` |

Use `cd web` and the same `npm run …` names if you prefer not to use `--prefix web`.

#### Chrome WebGPU without a GPU

On headless Linux or machines without a discrete GPU, Chrome ships a bundled
SwiftShader Vulkan driver that can emulate WebGPU in software. Launch Chrome
with these extra flags to enable it:

```bash
google-chrome \
  --enable-unsafe-webgpu \
  --enable-features=Vulkan \
  --use-vulkan=swiftshader \
  --use-angle=swiftshader \
  --disable-vulkan-fallback-to-gl-for-testing \
  --disable-gpu-sandbox
```

The Playwright E2E config (`web/playwright.config.ts`) already includes these
flags, so `npm --prefix web test` works without extra setup.

> **Note:** E2E tests serve from `web/dist/`. Run `./web/build.sh` (or
> `npm --prefix web run build:all`) before the first `npm --prefix web test`.

## CI at a glance

[.github/workflows/ci.yml](.github/workflows/ci.yml), on pushes to `main` and on pull
requests:

| Job | What runs |
|-----|-----------|
| Slang kernels | Compiles the Slang kernels once (`cargo check` of `engine-webgpu` runs its build script) into the cache the Linux jobs below read; only a cache lookup when the kernels did not change |
| Web demos, build kernels / world / stress | Three parallel jobs, one per part of [engine/scripts/build-web.sh](engine/scripts/build-web.sh) (`RUBBLE_WEB_PARTS`): the WGSL kernels and vehicle wasm; the vehicle-designer and world wasm; the fracture and stress-solver wasm |
| Web demos (build + JS tests) | Takes the three parts, builds the `site` part (scene snapshots, the generated sedan, scene packs: the same site as the Vercel build), then the JS tests of the WebGPU host, vehicle and fracture modules; uploads the site |
| Engine host tests, … (7 jobs) | [.github/scripts/host-tests.sh](.github/scripts/host-tests.sh): `cargo test` without a GPU. One job for `engine-schema`, `engine-exec`, `engine-scenes` (host build), `engine-vehicle`, `engine-fracture` and `engine-vehiclegen`; six shards of `engine-softbody` ([host-test-shards.py](.github/scripts/host-test-shards.py) reads its targets from `cargo metadata`, so a new test is in a shard without being listed) |
| Engine host tests (no GPU) | Joins the seven jobs' logs and checks them against [engine/tests-expected-failures.txt](engine/tests-expected-failures.txt) ([expected-failures.py](.github/scripts/expected-failures.py)): the one check to require |
| C library (macos / linux / windows) | [.github/actions/c-library](.github/actions/c-library/action.yml) runs [engine/scripts/build-ffi.sh](engine/scripts/build-ffi.sh): builds and packages `engine-ffi`, checks the header, links `examples/hello.c` and runs it (Metal on macOS, lavapipe on Linux; linked only on Windows); uploads `rubble-<os>` |
| Large files | [.github/scripts/check-large-files.sh](.github/scripts/check-large-files.sh): no raw file over 5 MB, every `*.glb` an LFS pointer |

A new push to a pull request cancels that pull request's run still in progress; runs on
`main` and manual runs are never cancelled. Every job has a timeout. Measured on GitHub's
runners (2026-11-16): with nothing under `engine/slang` changed every job ends within 8
minutes and the whole run in about 9; after a kernel change `slangc` runs once on Linux
(about 6 minutes, then the web builds and the Linux C library) and once each in the macOS
and Windows C library jobs, which then take 10-12.5 minutes, and the run about 14.
Only `main` saves the Rust dependency caches (pull requests restore them), and
[cache-cleanup.yml](.github/workflows/cache-cleanup.yml) deletes a closed pull request's
caches and superseded ones: the repository's caches share a 10 GB limit.
[engine-cuda.yml](.github/workflows/engine-cuda.yml) builds `engine-cuda` and runs its
GPU tests on Modal when the kernels or that crate change.

GPU tests (Metal, wgpu, the stress solver) need a real adapter and run locally; see
[engine/README.md](engine/README.md). CI does no performance testing: software GPUs
don't predict real ones. The legacy workspace's jobs are in
[legacy.yml](.github/workflows/legacy.yml), manual only.

Vercel builds the same site from [vercel.json](vercel.json): production from `main`
([rubble-tau.vercel.app](https://rubble-tau.vercel.app)) and a preview for every pull
request. A build takes 31–33 minutes after a change to the engine's crates (the cache keeps
third-party crates; [engine/docs/measurements/build-time.md](engine/docs/measurements/build-time.md)). Pushes that change nothing the site uses
(docs, the stress solver, the legacy crates) skip the build (`ignoreCommand`). The project
needs **Git LFS enabled** (Project Settings → Git) so the fracture assets are real files;
that setting can't live in `vercel.json`.
