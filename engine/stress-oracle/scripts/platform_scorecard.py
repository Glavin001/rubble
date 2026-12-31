#!/usr/bin/env python3
"""The destruction scorecard and the held-out hits on one platform, scored against the reference.

    platform_scorecard.py --platform cuda|metal|vulkan|gpu|software|chrome --out DIR BENCH
        [--repeats 5] [--jobs 2] [--sets shots,standing,...] [--only REGEX] [--shard K/N]
        [--timeout SECS] [-- STRESS_BENCH ARGS]

BENCH is the built `stress_bench` (`cargo build --release -p stress-rubble --example
stress_bench` in stress-oracle; `--features cuda` for NVIDIA). In Chrome BENCH is the same
program's page (`tools/platform-tests/run.sh chrome --build-only`'s folder). The scenes are the reference's
own (docs/measurements/destruction-scorecard/reference: one file a scene), so a scene that is
scored is a scene that is run. Each runs in a process of its own with RUBBLE_GPU=PLATFORM,
`--repeats` times with the start nudged by one part in 2^23 (`--nudge`): the spread that
platform_agreement.py compares two platforms by.

Writes DIR/PLATFORM.jsonl (every line, with its device), PLATFORM.md and PLATFORM.json (the
score; the held-out hits apart as PLATFORM-holdouts). Exits 1 when a scene did not finish.
"""
import argparse
import concurrent.futures as cf
import glob
import os
import queue
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = os.path.join(HERE, "../../tools/platform-tests/chrome.py")
REFERENCE = os.path.join(HERE, "../../docs/measurements/destruction-scorecard/reference")
# What each set runs for (the reference's records were made with the same).
SECONDS = {"shots": [], "standing": ["--seconds", "1"], "impacts": ["--seconds", "0.5"], "lost_supports": [], "holdouts": ["--seconds", "0.5"]}
CONFIG = ["--config", "load_path", "--impact-response", "window"]


def main():
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        at = argv.index("--")
        argv, extra = argv[:at], argv[at + 1 :]
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("--platform", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--sets", default=",".join(SECONDS))
    ap.add_argument("--only", default=".")
    ap.add_argument("--shard", default="1/1")
    ap.add_argument("--timeout", type=float, default=1200)
    a = ap.parse_args(argv)
    shard, shards = map(int, a.shard.split("/"))
    sets = a.sets.split(",")
    scenes = []
    for s in sets:
        for f in sorted(glob.glob(os.path.join(REFERENCE, f"{s}__*.json"))):
            name = os.path.basename(f).split("__")[1]
            if re.search(a.only, name):
                scenes.append((s, name, f))
    scenes = scenes[shard - 1 :: shards]
    if not scenes:
        sys.exit("no scene of that name in the reference")
    logs = os.path.join(a.out, a.platform)
    os.makedirs(logs, exist_ok=True)
    env = dict(os.environ, RUBBLE_GPU=a.platform)
    bench = [os.path.abspath(a.bench)]
    # (In Chrome the scenes run one after another in a job share its compiled kernels.)
    profiles = queue.Queue()
    for k in range(a.jobs):
        profiles.put(os.path.join(logs, f"profile-{k}"))

    def run(job):
        s, name, _ = job
        start = time.time()
        part, err = os.path.join(logs, name + ".jsonl"), os.path.join(logs, name + ".err")
        profile = profiles.get()
        program = [sys.executable, CHROME, "--files", logs, "--profile", profile, "--timeout", str(a.timeout), *bench, "stress_bench"] if a.platform == "chrome" else bench
        cmd = [*program, "--solver", "fracture-gpu", "--set", s, "--only", name, "--repeats", str(a.repeats), "--nudge", *SECONDS[s], *CONFIG, *extra]
        with open(part, "w") as o, open(err, "w") as e:
            try:
                code = subprocess.run(cmd, stdout=o, stderr=e, stdin=subprocess.DEVNULL, env=env, timeout=a.timeout + 60 * (a.platform == "chrome")).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        profiles.put(profile)
        lines = [l for l in open(part) if l.startswith("{")]
        return s, name, code, len(lines), time.time() - start

    bad = 0
    with cf.ThreadPoolExecutor(a.jobs) as pool:
        for done in cf.as_completed([pool.submit(run, j) for j in scenes]):
            s, name, code, lines, secs = done.result()
            ok = code == 0 and lines >= a.repeats
            bad += not ok
            print(f"{'ran ' if ok else 'FAIL'} {s} {name}: {lines} of {a.repeats} runs, {secs:.0f} s" + ("" if ok else f" [{code}]"), flush=True)
    score(a, logs, scenes, "", [s for s in sets if s != "holdouts"])
    score(a, logs, scenes, "-holdouts", [s for s in sets if s == "holdouts"])
    sys.exit(1 if bad else 0)


def score(a, logs, scenes, suffix, sets):
    mine = [(name, f) for s, name, f in scenes if s in sets]
    if not mine:
        return
    out = os.path.join(a.out, a.platform + suffix)
    with open(out + ".jsonl", "w") as o:
        for name, _ in mine:
            o.writelines(l for l in open(os.path.join(logs, name + ".jsonl")) if l.startswith("{"))
    cmd = [sys.executable, os.path.join(HERE, "destruction_score.py"), "--reference", *[f for _, f in mine], "--run", f"{a.platform}={out}.jsonl", "--md", out + ".md", "--json", out + ".json"]
    subprocess.run(cmd, stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
