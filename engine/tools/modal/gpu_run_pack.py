"""Build side of gpu_run.sh: runs inside the x86_64 build container (no GPU, no login).

    python3 gpu_run_pack.py OUT_DIR [--data PATH]... -- <cargo selection>

Builds the selection with cargo (release), plus engine-webgpu's `gpu_adapter` probe,
strips the executables and writes OUT_DIR/archive.tar.gz holding only:

* bin/<name>        the stripped executables (cargo's hash suffix dropped), and World's
                    CUDA kernels (bin/kernels.cudalib; a prebuilt executable's own beside
                    it as <name>.cudalib: engine-cuda-device's library.rs looks there),
* data/<abs path>   the small run-time files they read, at the absolute paths the
                    binaries have baked in (/repo/..., and their build scripts'
                    generated WGSL under the target dir), plus OUT/stage/** (files
                    from outside the repo that gpu_run.sh staged, e.g. the sedan's
                    JBeam export at /scenarios/kit_midsize_new),
* manifest.json     what to run, in which directory, and with what.

No source tree, no credentials: the data list is explicit (DATA below, the target
table TARGET_DATA, and --data paths, each checked for size).
"""

from __future__ import annotations

import gzip
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path("/repo")
ENGINE = REPO / "engine"
# Always shipped (repo-relative; small text scenario files the tests and tools read).
DATA = [
    "engine/docs/explicit-beams-acceptance/vehicles",
    "engine/crates/engine-webgpu/vehicle-lab-scripts",
    # engine-world's destruction tests (crush, strike_prediction, lab_api, stress_block).
    "engine/crates/engine-webgpu/fracture/packs",
    "engine/stress-oracle/packs",
]
# Shipped when that target is selected: explicit_loop_cap checks the kernel sources'
# loop caps, so it reads them.
TARGET_DATA = {
    # explicit_loop_cap's census reads the kernel sources and what they include
    # (../physics/strict.slang): the Slang text, about 2 MB.
    "explicit_loop_cap": ["engine/slang/kernels", "engine/slang/physics"],
    # The one fracture asset small enough to ship (4.7 MB); the others (veneer-house,
    # galleon-stern, timber-yard: 52-170 MB) are not shipped, see README.
    **{t: ["engine/crates/engine-webgpu/fracture/assets/masonry-arch.glb"]
       for t in ("equivalence", "threshold", "destruction", "quickstart")},
}
# Directories under a build script's OUT_DIR the binaries read at run time
# (engine_webgpu::EXPLICIT_BEAMS_WGSL_DIR).
OUT_DIR_DATA = ["wgsl"]
MAX_DATA_BYTES = 32 << 20
DATA_SUFFIXES = {".truck", ".jbeam", ".pc", ".json", ".slang", ".wgsl", ".txt", ".csv", ".toml"}


def cargo_json(args: list[str]) -> list[dict]:
    env = {**os.environ, "CARGO_TERM_COLOR": "always"}
    import time
    t0 = time.time()
    p = subprocess.run(
        ["cargo", *args, "--release", "--message-format=json-render-diagnostics"],
        cwd=ENGINE, env=env, stdout=subprocess.PIPE, text=True,
    )
    msgs = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
    if p.returncode != 0:
        raise SystemExit(f"cargo {' '.join(args)} failed ({p.returncode})")
    print(f"gpu_run_pack: cargo {' '.join(args[:3])} {time.time() - t0:.1f} s", file=sys.stderr)
    return msgs


def split_selection(sel: list[str]) -> tuple[list[str], list[str]]:
    """cargo args, run args (after an inner `--`)."""
    if "--" in sel:
        i = sel.index("--")
        return sel[:i], sel[i + 1:]
    return sel, []


def main() -> None:
    argv = sys.argv[1:]
    out = Path(argv.pop(0))
    extra: list[str] = []
    prebuilt: list[tuple[str, str]] = []
    list_tests = False
    while argv and argv[0] != "--":
        flag = argv.pop(0)
        if flag == "--data":
            extra.append(argv.pop(0))
        elif flag == "--exe":
            name, _, path = argv.pop(0).partition("=")
            prebuilt.append((name, path))
        elif flag == "--list-tests":
            list_tests = True
        else:
            raise SystemExit(f"unknown option {flag}")
    if not argv:
        raise SystemExit("usage: gpu_run_pack.py OUT [--data P]... -- <cargo selection>")
    cargo_args, run_args = split_selection(argv[1:])
    if not cargo_args:
        raise SystemExit("empty cargo selection")
    is_test = any(a in ("--test", "--tests", "--lib", "--bench", "--benches", "--doc") for a in cargo_args)
    cmd = (["test", "--no-run"] if is_test else ["build"]) + cargo_args

    # The CUDA route (engine-cuda, or a crate with its `cuda` feature: device code built here
    # by nvcc, nothing compiled on the GPU host) needs no Vulkan adapter probe.
    named = " ".join(cargo_args).replace("--features=", "--features ").split("--features ")[1:]
    cuda = "engine-cuda" in cargo_args or any("cuda" in [f.split("/")[-1] for f in n.split()[0].split(",")] for n in named)
    probe = [] if cuda else cargo_json(["build", "-p", "engine-webgpu", "--bin", "gpu_adapter"])
    msgs = probe + cargo_json(cmd)
    exes: list[dict] = []
    out_dirs: list[Path] = []
    seen = set()
    for m in msgs:
        if m.get("reason") == "build-script-executed" and m.get("out_dir"):
            out_dirs.append(Path(m["out_dir"]))
        if m.get("reason") != "compiler-artifact" or not m.get("executable"):
            continue
        exe = Path(m["executable"])
        if exe in seen:
            continue
        seen.add(exe)
        kind = m["target"]["kind"][0]
        name = m["target"]["name"]
        pkg_dir = Path(m["manifest_path"]).parent
        # A tree reached through /repo (Modal's builder links it from /work/<key>/repo):
        # the test's working directory is the crate's under /repo, where its data lands.
        real = REPO.resolve()
        if real != REPO and pkg_dir.is_relative_to(real):
            pkg_dir = REPO / pkg_dir.relative_to(real)
        is_probe = name == "gpu_adapter"
        if is_probe and "gpu_adapter" not in " ".join(cargo_args):
            role = "probe"
        else:
            role = "run"
        if role == "run" and kind == "lib":
            continue
        # `cargo test --no-run` also builds the package's bins (integration tests may
        # run them): only the test harnesses are the selection.
        if role == "run" and is_test and not m["profile"].get("test"):
            continue
        exes.append({
            "path": exe, "name": name, "kind": "test" if m["profile"].get("test") else kind,
            "cwd": str(pkg_dir if m["profile"].get("test") else ENGINE), "role": role,
        })
    runs = [e for e in exes if e["role"] == "run"]
    if not runs:
        raise SystemExit("the selection built no executables (did you pass --test/--example/--bin?)")
    # Prebuilt executables shipped beside the selection, not run by it (the two-build
    # A/B's base and head, built from other commits).
    for name, path in prebuilt:
        if not Path(path).is_file():
            raise SystemExit(f"--exe {name}={path}: no such file")
        exes.append({"path": path, "name": name, "kind": "example", "cwd": str(ENGINE), "role": "extra"})
    if list_tests:
        # `--fanout-tests`: each test harness's test names (libtest lists them without
        # running anything or opening a device), with the run args' filter applied.
        filt = [a for a in run_args if not a.startswith("-")][:1]
        # A cross build (the arm64 image) runs the x86_64 test binary through Rosetta
        # with the cross toolchain's libraries.
        list_env = dict(os.environ)
        if os.environ.get("RUBBLE_X86_LIBS"):
            list_env["LD_LIBRARY_PATH"] = os.environ["RUBBLE_X86_LIBS"]
        for e in runs:
            if e["kind"] != "test":
                continue
            p = subprocess.run([str(e["path"]), "--list", "--format", "terse", *filt],
                               cwd=e["cwd"], capture_output=True, text=True, env=list_env)
            names = [l[: -len(": test")] for l in p.stdout.splitlines() if l.endswith(": test")]
            if p.returncode == 0 and names:
                e["tests"] = names
            print(f"{e['name']}: {len(names)} test(s) to fan out"
                  + ("" if p.returncode == 0 else f" (listing failed, exit {p.returncode}: runs whole)"),
                  file=sys.stderr)

    files: dict[str, Path] = {}

    def add_tree(p: Path, suffixes: set[str] | None) -> None:
        if p.is_file():
            files[str(p)] = p
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and (suffixes is None or f.suffix in suffixes):
                    files[str(f)] = f
        else:
            raise SystemExit(f"data path {p} does not exist")

    for rel in DATA:
        add_tree(REPO / rel, DATA_SUFFIXES)
    for e in runs:
        for rel in TARGET_DATA.get(e["name"], []):
            add_tree(REPO / rel, DATA_SUFFIXES)
    user_bytes = sum(f.stat().st_size for f in files.values())
    for od in out_dirs:
        for sub in OUT_DIR_DATA:
            if (od / sub).is_dir():
                add_tree(od / sub, None)
    generated = sum(f.stat().st_size for f in files.values()) - user_bytes
    for p in extra:
        add_tree(REPO / p, None)
    # Files from outside the repo (gpu_run.sh copies them to OUT/stage/<container path>).
    stage = out / "stage"
    staged: dict[str, Path] = {}
    if stage.is_dir():
        for f in sorted(stage.rglob("*")):
            if f.is_file():
                staged["/" + str(f.relative_to(stage))] = f
    total = sum(f.stat().st_size for f in [*files.values(), *staged.values()])
    # The cap is on what is not build output (the generated WGSL, ~60 MB of text that
    # compresses about 10x, is read at run time by the kernel variants and A/B paths).
    if total - generated > MAX_DATA_BYTES:
        raise SystemExit(
            f"data is {(total - generated) / 1e6:.1f} MB, over the {MAX_DATA_BYTES >> 20} MB cap"
        )

    out.mkdir(parents=True, exist_ok=True)
    # The kernel version: every generated explicit-beams WGSL module (the slow ones for
    # the driver); gpu_run.py keys "seen on this driver" markers on it.
    import hashlib
    # By module name (an engine-world build has engine-webgpu's WGSL in two build
    # directories, the same files): every selection of one source tree hashes alike.
    modules = {}
    for key in sorted(files):
        if "/out/wgsl/" in key and Path(key).name.startswith("explicit_"):
            modules[Path(key).name] = hashlib.sha256(files[key].read_bytes()).hexdigest()
    h = hashlib.sha256()
    for name, digest in sorted(modules.items()):
        h.update(f"{name} {digest}\n".encode())
    manifest = {"run_args": run_args, "cargo": cargo_args, "exes": [], "data_bytes": total,
                "kernel_hash": "" if cuda else h.hexdigest()[:16], "route": "cuda" if cuda else "vulkan"}
    # Byte-reproducible (no timestamps or owners): an unchanged build has the same SHA-256,
    # so gpu_run.py uploads nothing for it.
    def norm(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
        return info

    buf = io.BytesIO()
    # (GPU_RUN_PACK_GZIP: remote_build.py packs at 1, the archive never leaving Modal.)
    level = int(os.environ.get("GPU_RUN_PACK_GZIP", "6"))
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=level) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for e in exes:
                stripped = out / f"{e['name']}.{e['kind']}"
                # Debug info off, symbols kept (panics' backtraces name functions).
                subprocess.run([os.environ.get("STRIP", "strip"), "--strip-debug", "-o", str(stripped), str(e["path"])], check=True)
                arc = f"bin/{stripped.name}"
                tar.add(stripped, arcname=arc, filter=norm)
                stripped.unlink()
                manifest["exes"].append({k: e[k] for k in ("name", "kind", "cwd", "role")}
                                        | {"file": arc} | ({"tests": e["tests"]} if "tests" in e else {}))
                if Path(f"{e['path']}.cudalib").is_file():
                    tar.add(f"{e['path']}.cudalib", arcname=f"{arc}.cudalib", filter=norm)
            for od in out_dirs:
                if (od / "kernels.cudalib").is_file():
                    tar.add(od / "kernels.cudalib", arcname="bin/kernels.cudalib", filter=norm)
            for key, f in sorted([*files.items(), *staged.items()]):
                tar.add(f, arcname="data" + key, filter=norm)
            blob = json.dumps(manifest, indent=1).encode()
            info = tarfile.TarInfo("manifest.json")
            info.size = len(blob)
            tar.addfile(info, io.BytesIO(blob))
    (out / "archive.tar.gz").write_bytes(buf.getvalue())
    names = ", ".join(f"{e['name']} ({e['kind']})" for e in runs)
    if manifest["kernel_hash"]:
        print(f"kernel version {manifest['kernel_hash']}", file=sys.stderr)
    print(f"packed {names}; {len(files) + len(staged)} data files ({total / 1e6:.1f} MB, {generated / 1e6:.1f} MB of it generated WGSL); "
          f"archive {len(buf.getvalue()) / 1e6:.1f} MB", file=sys.stderr)


if __name__ == "__main__":
    main()
