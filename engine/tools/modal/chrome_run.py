"""World's shared tests and timed scenes in headless Chrome on a Modal GPU: chrome_run.sh.

The page, its tests and the check of the device are tools/platform-tests' own (run.sh chrome,
which runs the same on any machine); this only brings them to a container. The build and the
files the tests read are part of the image's last layers, which Modal keeps by content, so only
what changed is uploaded.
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
# What tools/platform-tests serves of the repository (chrome.py SERVED) and is read.
FILES = ["out/web-tests", "tools/platform-tests", "crates/engine-gpu/tests", "crates/engine-world/tests", "crates/engine-webgpu/fracture", "stress-oracle/packs"]
CPUS, MEMORY_GIB = 4, 16

app = modal.App("rubble-chrome-webgpu")
# The loader and what NVIDIA's Vulkan driver opens (README "Under the hood"); no Mesa.
image = modal.Image.from_registry("debian:bookworm-slim", add_python="3.12").run_commands(
    "apt-get update && apt-get install -y --no-install-recommends ca-certificates curl libvulkan1 libegl1 libgl1 libx11-6 libxext6"
    f" && curl -fsSL -o /tmp/chrome.deb {CHROME} && apt-get install -y --no-install-recommends /tmp/chrome.deb"
    " && rm -rf /tmp/chrome.deb /var/lib/apt/lists/*"
)
if modal.is_local():
    for path in FILES:
        image = image.add_local_dir(os.path.join(ENGINE, path), f"{THERE}/{path}")


def driver():
    """The GPU, and whether NVIDIA's Vulkan driver is here: Chrome has no other way to it."""
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True)
    print(f"nvidia-smi: {(smi.stdout or smi.stderr).strip()}", flush=True)
    try:
        ctypes.CDLL("libGLX_nvidia.so.0")
        print("NVIDIA's Vulkan driver (libGLX_nvidia.so.0): here", flush=True)
    except OSError as e:
        print(f"NVIDIA's Vulkan driver is NOT in this container ({e}). Modal gives containers the driver's\n"
              "graphics part on its Enterprise plan only (README, \"Chrome WebGPU\"), so Chrome will find no GPU:", flush=True)


@app.function(image=image, gpu="T4", cpu=CPUS, memory=MEMORY_GIB * 1024, timeout=600, retries=0, single_use_containers=True)
def run(args):
    start = time.time()
    driver()
    code = subprocess.run([sys.executable, "tools/platform-tests/runner.py", "--platform", "chrome", "--gpu", "nvidia", "--out", "/tmp/out", *args, "out/web-tests"], cwd=THERE).returncode
    print(f"container: {time.time() - start:.0f} s", flush=True)
    return code


@app.local_entrypoint()
def main(*args):
    args = list(args)
    options = {}
    for name in ("--on", "--cap"):
        if name in args:
            at = args.index(name)
            options[name] = args[at + 1]
            del args[at : at + 2]
    fn = run.with_options(gpu=options.get("--on", "T4"), timeout=int(options.get("--cap", 600)))
    sys.exit(fn.remote(args))
