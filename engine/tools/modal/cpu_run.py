"""The CPU reference solver (`stress-ref`) on Modal's CPUs: one scene a container, all at
once, results kept by content.

The reference is pure CPU and deterministic, so nothing here needs a GPU or this
machine: the destruction scorecard's reference outcomes (engine/docs/world-on-cuda.md,
"the accuracy side") are made here and cached. A result is keyed by the bytes of the
`stress-ref` crate and the run's arguments; it is computed once.

Usage from the repo root (`modal.sh` runs the pinned Modal CLI in Docker):

    # once, and after this file changes: the functions the runs go on in
    engine/tools/modal/modal.sh deploy engine/tools/modal/cpu_run.py
    # start every scene's run and return at once (seconds locally; the runs go on)
    engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::submit --scenes b2_cantilever,b4_support_loss_sudden
    engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::submit --scenes @standing
    # what is done, what is still running; write the finished observations under
    # engine/stress-oracle/reference/modal/<key>/
    engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::collect

`--args "--mode explicit --feature softening=off"` passes options to `stress-ref run`
(part of the result's key). `--sets` lists the named scene sets.

`stress_bench`'s own regimes (its `shots`, `standing`, `accuracy` and `realtime` sets: scenes built in
code, not in stress-ref's catalogue) run the same way through `stress_bench_oracle`
(crates/stress-rubble/examples/stress_bench_oracle.rs: `stress_bench --solver oracle` on
stress-ref alone, so it builds here with no GPU crate and no Slang), one regime a
container:

    engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::submit --bench shots
    engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::submit --bench shots --scenes wall_shot_spall,plate_weight
    engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::collect

Its records (the bench's JSON line under `"line"`, for
engine/stress-oracle/scripts/destruction_score.py) go under
engine/stress-oracle/reference/modal/bench-<key>/<set>__<regime>__<args>.json; the key
covers stress-ref, the example and the files it compiles in, and the house pack. `--args`
are the bench's (`--seconds 1 --config realtime`; default its own: 0.25 s, realtime).

Cost: 2 cores and 2 GiB a scene, about $0.00003 a second; the catalogue's scenes take
0.5 s to 2 minutes each, `house_1story_ram`-sized ones about 11 minutes.
"""

import hashlib
import io
import json
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

import modal

ENGINE = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")
CRATE = "stress-oracle/crates/stress-ref"

app = modal.App("rubble-stress-ref")

image = (
    modal.Image.from_registry("ubuntu:22.04", add_python="3.12")
    .apt_install("curl", "ca-certificates", "build-essential")
    .env({"CARGO_HOME": "/opt/cargo", "RUSTUP_HOME": "/opt/rustup"})
    .run_commands("curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable")
)
# /store/bin/<key>/stress-ref, /store/results/<key>/<run>.json, /store/runs/<key>/<run>.started
store = modal.Volume.from_name("rubble-stress-ref", create_if_missing=True)

# Scene sets of the scorecard, by what they test (stress-ref's own catalogue:
# `stress-ref gen-scenes`).
SETS = {
    "standing": [
        "b2_cantilever",
        "b4_support_loss_sudden",
        "b4_support_loss_gradual",
        "b8_frame_sudden",
        "b8_frame_gradual",
        "s_overhang_thin",
        "s_overhang_thick",
        "s_supports_one_by_one",
        "s_arch",
        "s_arch_keystone_removed",
        "s_house_settlement",
        "s_floor_drop",
    ],
    "impact": [
        "b5_wall_impact_v02",
        "b5_wall_impact_v10",
        "b5_wall_impact_v40",
        "b6_spall",
        "b9_panel_low",
        "b9_panel_high",
        "s_house_car",
        "s_car_brick",
    ],
    "blast": ["s_blast_two_walls", "s_house_blast"],
}

# The workspace the crate builds in alone (the repository's has members that need the
# engine's crates).
WORKSPACE = """[workspace]
resolver = "2"
members = ["crates/stress-ref"]

[workspace.package]
edition = "2021"
license = "MIT"
publish = false

[profile.release]
debug = 1
"""


def crate_archive() -> tuple[bytes, str]:
    """The crate's source and the workspace's lock file as a tar.gz, and its key. (Read
    from the directory, not from git: the Modal CLI's container has no repository.)"""
    root = ENGINE / CRATE
    names = [f"{CRATE}/{p.relative_to(root).as_posix()}" for p in root.rglob("*") if p.is_file() and "target" not in p.relative_to(root).parts and not p.name.startswith(".")]
    names = sorted(names + ["stress-oracle/Cargo.lock"])
    digest = hashlib.sha256()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name in names:
            data = (ENGINE / name).read_bytes()
            digest.update(name.encode() + b"\0" + data)
            info = tarfile.TarInfo(name.removeprefix("stress-oracle/"))
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue(), digest.hexdigest()[:16]


# stress_bench's sets (crates/stress-rubble/src/bench_sets.rs), by regime.
BENCH_SETS = {
    "shots": ["wall_shot_spall", "wall_shot_perforate", "wall_row_shot", "plate_weight", "house_idle"],
    "realtime": ["house_idle", "wall_ram", "wall_ram_late", "wall_row2_late", "wall_ram_late2", "wall_row2_late2", "house_ram", "b5_v20"],
}
BENCH_SETS["accuracy"] = BENCH_SETS["realtime"] + ["b5_v10", "b5_v15", "b5_v30", "b5_v40", "b8_sudden", "b4_sudden", "house_car", "floor_drop"]
# The destruction scorecard's standing loads (`scenes::standing`; it runs them with
# `--args "--seconds 1"`).
BENCH_SETS["standing"] = ["plate_weight_a10", "plate_weight_a05", "plate_idle_a10", "plate_idle_a05", "overhang_thin", "overhang_thick", "arch", "floor_drop_1m"]
# The destruction scorecard's impact scenes (`scenes::impacts`: sphere strikers started
# more than a frame's travel away; it runs them with `--args "--seconds 0.5"`).
BENCH_SETS["impacts"] = ["wall_ball_ram", "wall_row2_ball", "b5_ball_v10", "b5_ball_v15", "b5_ball_v20", "b5_ball_v30", "b5_ball_v40", "house_ball_ram", "house_ball_v60", "house_heavy_ram_v5", "tall_wall_ball_v25", "tall_wall_ball_v75", "wall_glance45_v60"]
# The lost-support group: scheduled removals of chunks and supports and scene loads, each
# scene at its own duration (`lost_supports::lost_supports`; `--seconds` does not apply).
BENCH_SETS["lost_supports"] = ["b4_support_loss_sudden", "b4_support_loss_gradual", "b8_frame_sudden", "b8_frame_gradual", "s_arch_keystone_removed", "s_supports_one_by_one", "s_house_settlement", "house_car_ball"]

# What `stress_bench_oracle` compiles: its source, the three modules it includes, and the
# pack `scenes::house` reads (`packs_dir()`: two up from the crate's manifest).
BENCH_FILES = [
    "stress-oracle/crates/stress-rubble/examples/stress_bench_oracle.rs",
    "stress-oracle/crates/stress-rubble/src/bench_sets.rs",
    "stress-oracle/crates/stress-rubble/src/scenes.rs",
    "stress-oracle/crates/stress-rubble/src/lost_supports.rs",
    "stress-oracle/packs/house-1story.json",
]
# Its manifest here: stress-ref and serde_json only (no GPU crate), at the crate's own
# directory so `CARGO_MANIFEST_DIR` and the pack path are the repository's.
BENCH_MANIFEST = """[package]
name = "stress-bench-oracle"
version = "0.1.0"
edition.workspace = true
license.workspace = true
publish.workspace = true
autobins = false
autoexamples = false
autotests = false
autobenches = false

[dependencies]
stress-ref = { path = "../stress-ref" }
serde_json = "1"

[[bin]]
name = "stress_bench_oracle"
path = "examples/stress_bench_oracle.rs"
"""


def bench_archive() -> tuple[bytes, str]:
    """`crate_archive`'s files, the bench's, and its manifest (as crates/stress-rubble/
    Cargo.toml) as a tar.xz (under Modal's 512 KiB
    inline argument: a larger one goes through a blob upload), and its key."""
    root = ENGINE / CRATE
    names = [f"{CRATE}/{p.relative_to(root).as_posix()}" for p in root.rglob("*") if p.is_file() and "target" not in p.relative_to(root).parts and not p.name.startswith(".")]
    names = sorted(names + ["stress-oracle/Cargo.lock"] + BENCH_FILES)
    digest = hashlib.sha256(BENCH_MANIFEST.encode() + b"\0")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:xz", preset=9) as tar:
        for name in names:
            data = (ENGINE / name).read_bytes()
            digest.update(name.encode() + b"\0" + data)
            info = tarfile.TarInfo(name.removeprefix("stress-oracle/"))
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        manifest = BENCH_MANIFEST.encode()
        info = tarfile.TarInfo("crates/stress-rubble/Cargo.toml")
        info.size = len(manifest)
        tar.addfile(info, io.BytesIO(manifest))
    return buffer.getvalue(), "bench-" + digest.hexdigest()[:16]


def run_key(scene: str, args: str) -> str:
    tag = hashlib.sha256(args.encode()).hexdigest()[:8] if args else "default"
    return f"{scene}__{tag}"


@app.function(image=image, volumes={"/store": store}, cpu=8, memory=8192, timeout=1500)
def build(archive: bytes, key: str) -> str:
    """`stress-ref` built from `archive`, kept at /store/bin/<key>."""
    out = Path(f"/store/bin/{key}/stress-ref")
    if out.is_file():
        return "kept"
    work = Path("/tmp/build")
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        tar.extractall(work)
    (work / "Cargo.toml").write_text(WORKSPACE)
    t0 = time.time()
    subprocess.run(["/opt/cargo/bin/cargo", "build", "--release", "-p", "stress-ref", "--bin", "stress-ref"], cwd=work, check=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((work / "target/release/stress-ref").read_bytes())
    out.chmod(0o755)
    store.commit()
    return f"built in {time.time() - t0:.0f} s"


@app.function(image=image, volumes={"/store": store}, cpu=2, memory=2048, timeout=3600)
def run(key: str, scene: str, args: str) -> str:
    """One scene through `stress-ref run`; the observation and how it was made, kept at
    /store/results/<key>/<run>.json."""
    name = run_key(scene, args)
    result = Path(f"/store/results/{key}/{name}.json")
    store.reload()
    if result.is_file():
        return "kept"
    binary = f"/store/bin/{key}/stress-ref"
    scenes = Path("/tmp/scenes")
    subprocess.run([binary, "gen-scenes", str(scenes)], check=True, capture_output=True)
    # The benchmarks, then the showcases (`scenes/showcases/`).
    found = sorted(scenes.rglob(f"{scene}.json"))
    failed = Path(f"/store/results/{key}/{name}.failed")

    def fail(why: str) -> str:
        failed.parent.mkdir(parents=True, exist_ok=True)
        failed.write_text(why)
        store.commit()
        return f"failed: {why[:200]}"

    if not found:
        known = sorted(p.stem for p in scenes.rglob("*.json"))
        return fail(f"{scene}: not in the catalogue ({', '.join(known)})")
    source = found[0]
    out = Path("/tmp/observation.json")
    t0 = time.time()
    done = subprocess.run([binary, "run", str(source), "--out", str(out), *args.split()], capture_output=True, text=True)
    seconds = time.time() - t0
    if done.returncode != 0:
        return fail(f"{scene}: stress-ref run exited {done.returncode} after {seconds:.0f} s:\n{done.stderr[-4000:]}")
    if failed.is_file():
        failed.unlink()
    record = {
        "scene": scene,
        "args": args,
        "stress_ref": key,
        "seconds": round(seconds, 2),
        "cores": 2,
        "log": done.stderr[-2000:],
        "observation": json.loads(out.read_text()),
    }
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps(record, indent=1))
    store.commit()
    return f"{seconds:.1f} s"


@app.function(image=image, volumes={"/store": store}, cpu=8, memory=8192, timeout=1500)
def build_bench(archive: bytes, key: str) -> str:
    """`stress_bench_oracle` built from `archive` (`bench_archive`), kept at /store/bin/<key>."""
    out = Path(f"/store/bin/{key}/stress_bench_oracle")
    if out.is_file():
        return "kept"
    work = Path("/tmp/build-bench")
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:xz") as tar:
        tar.extractall(work)
    (work / "Cargo.toml").write_text(WORKSPACE.replace('members = ["crates/stress-ref"]', 'members = ["crates/stress-ref", "crates/stress-rubble"]'))
    t0 = time.time()
    subprocess.run(["/opt/cargo/bin/cargo", "build", "--release", "-p", "stress-bench-oracle", "--bin", "stress_bench_oracle"], cwd=work, check=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((work / "target/release/stress_bench_oracle").read_bytes())
    out.chmod(0o755)
    # The packs it reads at run time, from where it was compiled (`scenes::packs_dir`).
    shutil.copytree(work / "packs", out.parent / "packs")
    store.commit()
    return f"built in {time.time() - t0:.0f} s"


@app.function(image=image, volumes={"/store": store}, cpu=2, memory=2048, timeout=3600)
def run_bench(key: str, bench_set: str, regime: str, args: str) -> str:
    """One regime of a `stress_bench` set through `stress_bench_oracle`; its JSON line and
    how it was made, kept at /store/results/<key>/<set>__<run>.json."""
    name = f"{bench_set}__{run_key(regime, args)}"
    result = Path(f"/store/results/{key}/{name}.json")
    failed = result.with_suffix(".failed")
    store.reload()
    if result.is_file():
        return "kept"

    def fail(why: str) -> str:
        failed.parent.mkdir(parents=True, exist_ok=True)
        failed.write_text(why)
        store.commit()
        return f"failed: {why[:200]}"

    binary = f"/store/bin/{key}/stress_bench_oracle"
    # `scenes::packs_dir()` is the build's path, compiled in (crates/stress-rubble/../../
    # packs: the crate's directory must exist for the `..`): the packs back there.
    Path("/tmp/build-bench/crates/stress-rubble").mkdir(parents=True, exist_ok=True)
    shutil.copytree(f"/store/bin/{key}/packs", "/tmp/build-bench/packs", dirs_exist_ok=True)
    t0 = time.time()
    done = subprocess.run([binary, "--set", bench_set, "--only", regime, *args.split()], capture_output=True, text=True)
    seconds = time.time() - t0
    lines = [json.loads(l) for l in done.stdout.splitlines() if l.startswith("{")]
    if done.returncode != 0 or len(lines) != 1 or "failed" in lines[0]:
        return fail(f"{bench_set}/{regime}: exited {done.returncode} after {seconds:.0f} s, {len(lines)} lines:\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
    if failed.is_file():
        failed.unlink()
    record = {"set": bench_set, "regime": regime, "args": args, "stress_bench_oracle": key, "seconds": round(seconds, 2), "cores": 2, "log": done.stderr[-2000:], "line": lines[0]}
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps(record, indent=1))
    store.commit()
    return f"{seconds:.1f} s"


@app.function(image=image, volumes={"/store": store}, cpu=8, memory=8192, timeout=1500)
def build_demand(archive: bytes, key: str) -> str:
    """stress-ref's `strike_demand` example (the strike's twin against the reference, bond
    by bond: engine/stress-oracle/findings/load-path-strike-overbreak.md) built from
    `archive` (`bench_archive`: it compiles in the bench's scene modules), kept at
    /store/bin/<key>."""
    out = Path(f"/store/bin/{key}/strike_demand")
    if out.is_file():
        return "kept"
    work = Path("/tmp/build-bench")
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:xz") as tar:
        tar.extractall(work)
    (work / "Cargo.toml").write_text(WORKSPACE.replace('members = ["crates/stress-ref"]', 'members = ["crates/stress-ref", "crates/stress-rubble"]'))
    t0 = time.time()
    subprocess.run(["/opt/cargo/bin/cargo", "build", "--release", "-p", "stress-ref", "--example", "strike_demand"], cwd=work, check=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((work / "target/release/examples/strike_demand").read_bytes())
    out.chmod(0o755)
    shutil.copytree(work / "packs", out.parent / "packs", dirs_exist_ok=True)
    store.commit()
    return f"built in {time.time() - t0:.0f} s"


@app.function(image=image, volumes={"/store": store}, cpu=2, memory=4096, timeout=10800)
def run_demand(key: str, scene: str, args: str) -> str:
    """One scene through `strike_demand` (the reference's run, bond by bond); its printed
    summary, bonds.csv, force.csv and chunks.csv, kept at /store/results/<key>/<run>.json."""
    name = run_key(scene, args)
    result = Path(f"/store/results/{key}/{name}.json")
    failed = result.with_suffix(".failed")
    store.reload()
    if result.is_file():
        return "kept"
    binary = f"/store/bin/{key}/strike_demand"
    # `scenes::packs_dir()`: crates/stress-ref/../../packs of the build's directory.
    Path("/tmp/build-bench/crates/stress-ref").mkdir(parents=True, exist_ok=True)
    shutil.copytree(f"/store/bin/{key}/packs", "/tmp/build-bench/packs", dirs_exist_ok=True)
    out = Path("/tmp/demand")
    t0 = time.time()
    done = subprocess.run([binary, scene, "--out", str(out), *args.split()], capture_output=True, text=True)
    seconds = time.time() - t0
    if done.returncode != 0:
        failed.parent.mkdir(parents=True, exist_ok=True)
        failed.write_text(f"{scene}: exited {done.returncode} after {seconds:.0f} s:\n{done.stdout[-2000:]}\n{done.stderr[-4000:]}")
        store.commit()
        return "failed"
    if failed.is_file():
        failed.unlink()
    record = {"scene": scene, "args": args, "strike_demand": key, "seconds": round(seconds, 2), "cores": 2, "stdout": done.stdout, "bonds_csv": (out / "bonds.csv").read_text(), "force_csv": (out / "force.csv").read_text(), "chunks_csv": (out / "chunks.csv").read_text() if (out / "chunks.csv").is_file() else ""}
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps(record))
    store.commit()
    return f"{seconds:.1f} s"


@app.function(image=image, volumes={"/store": store}, timeout=120)
def results(key: str) -> dict[str, str]:
    """Every finished run of `key`: name -> its record's text."""
    store.reload()
    folder = Path(f"/store/results/{key}")
    if not folder.is_dir():
        return {}
    done = {p.stem: p.read_text() for p in sorted(folder.glob("*.json"))}
    done.update({f"{p.stem}.failed": p.read_text() for p in sorted(folder.glob("*.failed"))})
    return done


def deployed(name: str):
    try:
        f = modal.Function.from_name("rubble-stress-ref", name)
        f.hydrate()
        return f
    except modal.exception.NotFoundError:
        raise SystemExit("cpu_run: not deployed: engine/tools/modal/modal.sh deploy engine/tools/modal/cpu_run.py") from None


def expand(scenes: str) -> list[str]:
    out = []
    for item in scenes.split(","):
        item = item.strip()
        if item.startswith("@"):
            if item[1:] not in SETS:
                raise SystemExit(f"cpu_run: no scene set {item} (sets: {', '.join(SETS)})")
            out += SETS[item[1:]]
        elif item:
            out.append(item)
    return out


@app.local_entrypoint()
def submit(scenes: str = "", args: str = "", sets: bool = False, bench: str = "", demand: bool = False):
    """Start each scene's run and return: the runs go on without this command. With
    `--bench SET`: that `stress_bench` set's regimes (`--scenes` picks some). With
    `--demand`: each scene (of the bench's shots or impacts) through stress-ref's
    `strike_demand` example, `--args` its options (`--frames 30 --seconds 0.5`)."""
    if demand:
        archive, key = bench_archive()
        key = "demand-" + key.removeprefix("bench-")
        print(f"cpu_run: strike_demand {key}: {deployed('build_demand').remote(archive, key)}")
        for scene in expand(scenes):
            call = deployed("run_demand").spawn(key, scene, args)
            print(f"cpu_run: {run_key(scene, args)} started ({call.object_id})")
        return
    if sets:
        for name, members in SETS.items():
            print(f"@{name}: {', '.join(members)}")
        for name, members in BENCH_SETS.items():
            print(f"--bench {name}: {', '.join(members)}")
        return
    if bench:
        if bench not in BENCH_SETS:
            raise SystemExit(f"cpu_run: no bench set {bench} (sets: {', '.join(BENCH_SETS)})")
        regimes = [r.strip() for r in scenes.split(",") if r.strip()] or BENCH_SETS[bench]
        unknown = [r for r in regimes if r not in BENCH_SETS[bench]]
        if unknown:
            raise SystemExit(f"cpu_run: not in --bench {bench}: {', '.join(unknown)}")
        archive, key = bench_archive()
        print(f"cpu_run: stress_bench_oracle {key} ({len(archive) / 1e6:.2f} MB of source): {deployed('build_bench').remote(archive, key)}")
        for regime in regimes:
            call = deployed("run_bench").spawn(key, bench, regime, args)
            print(f"cpu_run: {bench}__{run_key(regime, args)} started ({call.object_id})")
        print(f"cpu_run: {len(regimes)} runs started; `cpu_run.py::collect` writes the finished ones")
        return
    names = expand(scenes)
    if not names:
        raise SystemExit("cpu_run: --scenes NAME[,NAME...] or @SET (--sets lists them)")
    archive, key = crate_archive()
    # The deployed functions: a run started from them goes on after this command ends.
    print(f"cpu_run: stress-ref {key} ({len(archive) / 1e6:.2f} MB of source): {deployed('build').remote(archive, key)}")
    for scene in names:
        call = deployed("run").spawn(key, scene, args)
        print(f"cpu_run: {run_key(scene, args)} started ({call.object_id})")
    print(f"cpu_run: {len(names)} runs started; `cpu_run.py::collect` writes the finished ones")


@app.local_entrypoint()
def collect(out: str = "", key: str = ""):
    """Write every finished observation of this checkout's `stress-ref` under
    engine/stress-oracle/reference/modal/<key>/, and every finished bench run of its
    `stress_bench_oracle` under .../bench-<key>/ (or under `--out DIR`)."""
    keys = [key] if key else [crate_archive()[1], bench_archive()[1], "demand-" + bench_archive()[1].removeprefix("bench-")]
    for key in keys:
        done = deployed("results").remote(key)
        folder = (Path(out) if out else ENGINE / "stress-oracle/reference/modal") / key
        folder.mkdir(parents=True, exist_ok=True)
        failures = 0
        for name, text in done.items():
            if name.endswith(".failed"):
                failures += 1
                print(f"cpu_run: {name}: {text.splitlines()[0][:200]}")
                continue
            (folder / f"{name}.json").write_text(text)
            record = json.loads(text)
            print(f"cpu_run: {name}: {record['seconds']} s")
        print(f"cpu_run: {len(done) - failures} results of {key} in {folder}; {failures} failed")
