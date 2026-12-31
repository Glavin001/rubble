"""World's shared tests on a Modal GPU, through CUDA or in headless Chrome: platform_tests.sh.

The tests, how they are run and the check of the device are tools/platform-tests' own, the same
on any machine; this only brings them to a container. The programs and the files the tests read
are the image's last layers, which Modal keeps by content, so only what changed is uploaded.
"""
import ctypes
import os
import subprocess
import sys
import time

import modal

ENGINE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
THERE = "/rubble/engine"
CHROME = "https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb"
# What the tests read of the repository (chrome.py SERVED), and the programs of each platform.
FILES = ["tools/platform-tests", "crates/engine-gpu/tests", "crates/engine-world/tests", "crates/engine-webgpu/fracture", "stress-oracle/packs"]
PROGRAMS = {"cuda": "out/cuda-tests", "chrome": "out/web-tests"}
CAPS = {"cuda": 1800, "chrome": 600}
CPUS, MEMORY_GIB = 8, 24

app = modal.App("rubble-platform-tests")
base = modal.Image.from_registry("debian:bookworm-slim", add_python="3.12")
# (nvcc's programs link glibc 2.35's; bookworm has 2.36. Chrome: the loader and what NVIDIA's
# Vulkan driver opens, README "Under the hood"; no Mesa.)
images = {
    "cuda": base,
    "chrome": base.run_commands(
        "apt-get update && apt-get install -y --no-install-recommends ca-certificates curl libvulkan1 libegl1 libgl1 libx11-6 libxext6"
        f" && curl -fsSL -o /tmp/chrome.deb {CHROME} && apt-get install -y --no-install-recommends /tmp/chrome.deb"
        " && rm -rf /tmp/chrome.deb /var/lib/apt/lists/*"
    ),
}
if modal.is_local():
    for platform, programs in PROGRAMS.items():
        for path in [*FILES, programs]:
            if os.path.isdir(os.path.join(ENGINE, path)):
                images[platform] = images[platform].add_local_dir(os.path.join(ENGINE, path), f"{THERE}/{path}")


def vulkan_driver():
    """Whether NVIDIA's Vulkan driver is here: Chrome has no other way to the GPU."""
    try:
        ctypes.CDLL("libGLX_nvidia.so.0")
        print("NVIDIA's Vulkan driver (libGLX_nvidia.so.0): here", flush=True)
    except OSError as e:
        print(f"NVIDIA's Vulkan driver is NOT in this container ({e}). Modal gives containers the driver's\n"
              "graphics part on its Enterprise plan only (README, \"Chrome WebGPU\"), so Chrome will find no GPU:", flush=True)


def tests(platform, built_at, args):
    start = time.time()
    # (A program finds its files where it was built.)
    if not os.path.exists(built_at):
        os.makedirs(os.path.dirname(built_at), exist_ok=True)
        os.symlink(THERE, built_at)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True)
    print(f"nvidia-smi: {(smi.stdout or smi.stderr).strip()}", flush=True)
    programs = f"{THERE}/{PROGRAMS[platform]}"
    what = [programs]
    if platform == "chrome":
        vulkan_driver()
        args = ["--gpu", "nvidia", *args]
    else:
        what = sorted(os.path.join(programs, p) for p in os.listdir(programs) if not p.endswith(".cudalib"))
        args = ["--jobs", "7", "--timeout", "1500", *args]
    # (The tests' own directory, as cargo runs them.)
    code = subprocess.run([sys.executable, f"{THERE}/tools/platform-tests/runner.py", "--platform", platform, "--out", "/tmp/out", *args, *what], cwd=f"{THERE}/crates/engine-world").returncode
    print(f"container: {time.time() - start:.0f} s", flush=True)
    return code


options = dict(gpu="T4", cpu=CPUS, memory=MEMORY_GIB * 1024, retries=0, single_use_containers=True)


@app.function(image=images["cuda"], timeout=CAPS["cuda"], **options)
def cuda(built_at, args):
    return tests("cuda", built_at, args)


@app.function(image=images["chrome"], timeout=CAPS["chrome"], **options)
def chrome(built_at, args):
    return tests("chrome", built_at, args)


# (Only `*args`: Modal then passes the command line on as it is.)
@app.local_entrypoint()
def main(*args):
    platform, built_at, *args = args
    asked = {}
    for name in ("--on", "--cap"):
        if name in args:
            at = args.index(name)
            asked[name] = args[at + 1]
            del args[at : at + 2]
    fn = {"cuda": cuda, "chrome": chrome}[platform]
    sys.exit(fn.with_options(gpu=asked.get("--on", "T4"), timeout=int(asked.get("--cap", CAPS[platform]))).remote(built_at, args))
