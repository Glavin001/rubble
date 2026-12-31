#!/usr/bin/env python3
"""Runs World's shared tests on one platform, and says what passed, failed and was skipped.

    runner.py --platform cuda|metal|vulkan|gpu|software|chrome PROGRAM... [--only REGEX]
              [--jobs N] [--out DIR] [--timeout SECS] [--gpu gpu|nvidia|software] [--timed SCENES]
              [--steps N] [--shard K/N] [--virtual]

PROGRAM is a built test program (`cargo test -p engine-world --test platforms --no-run`), or
for chrome the folder of the same tests built for a page (chrome.py).
Every test runs in a process of its own with RUBBLE_GPU=PLATFORM, so that one that aborts
takes no other with it, and each says the device it ran on: a run that finds two devices, or a
software renderer where a GPU was asked for, fails.

On chrome RUBBLE_GPU is --gpu: `gpu` (the default) takes any real GPU, `nvidia` only an NVIDIA
one. Chrome is asked for its device before anything else, and a run that gets another stops
there with an error. `software` is only for working on this harness without a GPU: its summary
says it proves nothing about one. --timed a,b also builds and steps those scenes, each in a
new Chrome with no cache and then again with it: the difference is what a first load compiles.

What the platform skips is skips.txt beside this file, each with its reason; every other
test runs. `#[ignore]`d tests (measurements and fingerprints, run by hand on every platform)
are counted. --virtual: the machine is a virtual one (GitHub's Macs), whose GPU lacks
more; `PLATFORM-virtual` lines of skips.txt count too, and a run that then finds a real
device fails, as it skipped too much.

Writes DIR/summary.txt (one line a test) and each test's output. Exits 1 on any failure.
"""
import argparse
import atexit
import concurrent.futures as cf
import os
import re
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


# A process that outlives a kill waits in the GPU's driver: the GPU no longer answers. After
# WEDGED of them in a row the rest is not run, and counts as failed.
STUCK = "timeout, then stuck in the GPU's driver"
WEDGED = 2


def skips(platforms):
    out = []
    for n, line in enumerate(open(os.path.join(HERE, "skips.txt")), 1):
        if line.startswith("#") or not line.strip():
            continue
        parts = [p.strip() for p in line.split(" | ")]
        if len(parts) != 3 or not all(parts):
            sys.exit(f"skips.txt:{n}: expected `platform | test | reason`")
        if parts[0] in platforms:
            out.append((re.compile(parts[1]), parts[2]))
    return out


class Program:
    """A native test program."""

    def __init__(self, program, platform):
        self.program, self.env = os.path.abspath(program), dict(os.environ, RUBBLE_GPU=platform)

    def listed(self, by_hand=False):
        args = [self.program, "--list"] + (["--ignored"] if by_hand else [])
        text = subprocess.run(args, capture_output=True, text=True, check=True).stdout
        return [line[: -len(": test")] for line in text.splitlines() if line.endswith(": test")]

    def run(self, test, log, timeout):
        with open(log, "w") as f:
            p = subprocess.Popen([self.program, "--exact", test, "--nocapture"], stdout=f, stderr=subprocess.STDOUT, env=self.env)
            try:
                return p.wait(timeout)
            except subprocess.TimeoutExpired:
                pass
            if sys.platform == "darwin":  # where every thread of it is
                f.write("\nrunner: past its time; its threads:\n")
                f.flush()
                try:
                    subprocess.run(["sample", str(p.pid), "2"], stdout=f, stderr=subprocess.STDOUT, timeout=60)
                except (OSError, subprocess.TimeoutExpired) as e:
                    f.write(f"runner: no sample: {e}\n")
            p.kill()
            try:
                p.wait(30)
                return "timeout"
            except subprocess.TimeoutExpired:
                return STUCK


def timed(host, scenes, steps, out, timeout, say):
    """Each scene built and stepped live in Chrome, first with no cache, then with it."""
    ok = True
    for scene in scenes:
        profile = os.path.join(host.profiles, f"timed-{scene}")
        for load in ("first load, nothing cached", "second load, kernels cached"):
            log = os.path.join(out, f"timed.{scene}.{load.split()[0]}.txt")
            code, _ = host.page("timed", log, timeout, {"RUBBLE_SCENE": scene, "RUBBLE_STEPS": steps}, profile)
            ok &= code == 0
            say(f"timed {scene}, {load}" + ("" if code == 0 else f": FAIL [{code}]"))
            for line in open(log).read().strip().splitlines():
                say(f"    {line}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("programs", nargs="+")
    ap.add_argument("--platform", required=True)
    ap.add_argument("--only", default=".")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "out", "platform-tests"))
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--gpu", choices=["gpu", "nvidia", "software"], default="gpu", help="chrome only")
    ap.add_argument("--timed", default="", help="chrome only: scenes (play presets) to time")
    ap.add_argument("--steps", type=int, default=300, help="chrome only: how many steps of each")
    ap.add_argument("--shard", default="1/1", help="K/N: every Nth test, from the Kth (1 to N)")
    ap.add_argument("--virtual", action="store_true")
    a = ap.parse_args()
    out = os.path.join(a.out, a.platform)
    os.makedirs(out, exist_ok=True)
    if a.platform == "chrome":
        import chrome

        programs = [chrome.Chrome(p, a.gpu) for p in a.programs]
        for p in programs:
            atexit.register(p.close)
            p.complete()

        def stop(*_):
            for p in programs:
                p.close()
            os._exit(1)

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        print(programs[0].device(out), flush=True)
    else:
        programs = [Program(p, a.platform) for p in a.programs]
    skip = skips([a.platform] + ([a.platform + "-virtual"] if a.virtual else []))
    todo, skipped, ignored = [], [], 0
    for program in programs:
        by_hand = set(program.listed(True))
        for t in program.listed():
            if not re.search(a.only, t):
                continue
            why = next((r for p, r in skip if p.fullmatch(t)), None)
            if t in by_hand:
                ignored += 1
            elif why:
                skipped.append((t, why))
            else:
                todo.append((program, t))
    shard, shards = map(int, a.shard.split("/"))
    if not 1 <= shard <= shards:
        sys.exit(f"--shard {a.shard}: K/N with K from 1 to N")
    todo = todo[shard - 1 :: shards]
    summary = open(os.path.join(out, "summary.txt"), "w")

    def say(line):
        print(line, flush=True)
        summary.write(line + "\n")
        summary.flush()

    stuck = 0

    def run(job):
        nonlocal stuck
        program, test = job
        start = time.time()
        if stuck >= WEDGED:
            return test, "not run", 0.0, None, f"the GPU no longer answers ({stuck} tests stuck in a row)"
        log = os.path.join(out, test.replace("::", ".") + ".txt")
        code = program.run(test, log, a.timeout)
        stuck = stuck + 1 if code == STUCK else 0
        text = open(log, errors="replace").read()
        device = re.search(r"^rubble: running on (.*)$", text, re.M)
        why = next((l for l in text.splitlines() if "panicked at" in l or l.startswith("wgpu error")), "") if code else ""
        if code and why:
            at = text.index(why) + len(why)
            why = why.split("panicked at ")[-1] + " " + text[at:].strip().split("\n")[0]
        elif code:
            before = [l for l in text.split("\nrunner: past its time")[0].splitlines() if l.strip()]
            why = f"its last lines: {' / '.join(before[-2:])}" if before else "it printed nothing"
        outside = re.search(r"^rubble: out of range: .*$", text, re.M)
        if outside and not code:
            code, why = "index", outside.group(0)
        return test, code, time.time() - start, device.group(1) if device else None, why

    failed, devices = 0, {}
    slow = not timed(programs[0], a.timed.split(","), a.steps, out, a.timeout, say) if a.timed else False
    with cf.ThreadPoolExecutor(a.jobs) as pool:
        for done in cf.as_completed([pool.submit(run, job) for job in todo]):
            test, code, secs, device, why = done.result()
            if device:
                devices[device] = devices.get(device, 0) + 1
            failed += code != 0
            say(f"{'pass' if code == 0 else 'FAIL'} {test} {secs:.1f} s" + (f" [{code}] {why[:300]}" if code else ""))
    for t, why in skipped:
        say(f"skip {t}: {why}")
    for d, n in devices.items():
        say(f"device: {d} ({n} tests)")
    software = "software" in (a.platform, a.gpu)
    bad_device = len(devices) > 1 or (not software and any("not a GPU" in d for d in devices))
    if a.virtual and any("virtual" not in d.lower() for d in devices):
        bad_device = True
        say("FAIL: --virtual, but this is a real device: run it without")
    elif bad_device:
        say("FAIL: these tests did not all run on the one device that was asked for")
    if a.platform == "chrome" and software:
        say("SOFTWARE RENDERER: this run checks the harness and proves nothing about a GPU")
    say(f"{a.platform}: {len(todo) - failed} passed, {failed} failed, {len(skipped)} skipped, {ignored} run by hand only")
    sys.exit(1 if failed or bad_device or slow or not (todo or a.timed) else 0)


if __name__ == "__main__":
    main()
