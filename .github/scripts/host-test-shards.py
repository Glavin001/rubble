#!/usr/bin/env python3
"""Splits one package's `cargo test` over parallel CI jobs without leaving anything out.

Usage (from engine/): host-test-shards.py PACKAGE[,PACKAGE...] SHARD TOTAL

Prints what shard SHARD (1-based) of TOTAL runs, one line per target:
  <package> test <cargo arg>   an argument of `cargo test` (--lib, --bin=NAME, --test=NAME)
  <package> example <NAME>     an example to `cargo check` (a plain `cargo test` builds
                               examples and runs nothing; checking them finds the same
                               compile errors without generating and linking code)
  <package> doc                this shard also runs the package's doc tests

The targets come from `cargo metadata`, so a new test file or example is in a shard
without anyone listing it, and the shards together are exactly what
`cargo test -p PACKAGE ...` builds and runs. Only the balance between shards depends
on the seconds below.
"""
import json
import subprocess
import sys

packages, shard, total = sys.argv[1].split(","), int(sys.argv[2]), int(sys.argv[3])
assert 1 <= shard <= total, "SHARD is 1..TOTAL"

# Seconds a test binary ran on a GitHub runner: the slower of runs 51090796783 and the one
# before it (2026-12-22, all six shards); the others ran under 10 s each. Runners differ by
# about 40 %. Add a test here when it grows past about 10 s: a missing line counts 2 s, and
# its shard then runs past the job's limit.
RUN_SECONDS = {
    # 1,129 and 1,205 s on two runners; still running after 1,360 s on a slow one, where its
    # shard was cancelled at the job's 40 minutes.
    ("engine-softbody-authoring", "test", "gen_sedan_paint"): 1360,
    ("engine-softbody-authoring", "test", "continuous_contact_pressed"): 905,
    ("engine-softbody-authoring", "test", "continuous_contact_hard"): 897,
    ("engine-softbody-authoring", "test", "continuous_contact"): 427,
    ("engine-softbody-authoring", "test", "continuous_backs_apart"): 480,
    # 1,037 s in run 52704682683 (2026-12-30), with velocity contact as it was then.
    ("engine-softbody-authoring", "test", "velocity_contact_shifts"): 1040,
    ("engine-softbody-authoring", "test", "sedan_crush"): 234,
    ("engine-softbody-authoring", "test", "showcase_car"): 227,
    ("engine-softbody-authoring", "test", "kit_bumper"): 224,
    ("engine-softbody-authoring", "test", "kit_unstruck"): 212,
    ("engine-softbody-lab", "test", "crash_fleet_digests"): 183,
    # These four judge every shipped kit design: what two took on 2026-12-31, and half as much again for a third.
    ("engine-softbody-authoring", "test", "kit_press"): 480,
    ("engine-softbody-authoring", "test", "kit_breakaway"): 180,
    ("engine-softbody-authoring", "test", "kit_low_bar"): 170,
    ("engine-softbody-authoring", "test", "kit_designs"): 160,
    ("engine-softbody-authoring", "test", "crash_invariants"): 117,
    ("engine-softbody-authoring", "test", "every_design"): 102,
    ("engine-softbody-authoring", "test", "generated_vehicle_lint"): 96,
    ("engine-softbody-authoring", "test", "skin_lint"): 94,
    ("engine-softbody-authoring", "test", "sedan_energy"): 92,
    ("engine-softbody-authoring", "test", "gen_sedan_contact"): 84,
    ("engine-softbody-authoring", "test", "gen3_rig"): 83,
    ("engine-softbody-authoring", "test", "fe_import_faults"): 79,
    ("engine-softbody-authoring", "test", "fe_import_skin"): 79,
    ("engine-softbody-authoring", "test", "continuous_contact_velocity"): 78,
    ("engine-softbody-authoring", "test", "fe_import_reduce"): 72,
    ("engine-softbody-authoring", "test", "crash_zones"): 71,
    ("engine-softbody-authoring", "test", "showcase_skin_integrity"): 43,
    ("engine-softbody-authoring", "test", "paint_binds_skin"): 40,
    ("engine-softbody-authoring", "test", "host"): 33,
    ("engine-softbody-authoring", "test", "fe_import_bind"): 26,
    ("engine-softbody-lab", "test", "fe_bind_wall"): 25,
    ("engine-softbody-authoring", "test", "fe_import_front"): 24,
    ("engine-softbody-authoring", "test", "fe_import_rules"): 24,
    ("engine-softbody-authoring", "test", "raycast_wheel_visual"): 23,
    ("engine-softbody-authoring", "test", "fe_import_skin_fit"): 22,
    ("engine-softbody-authoring", "lib", "engine_softbody_authoring"): 21,
    ("engine-softbody-authoring", "test", "half_wall_entry"): 18,
    ("engine-softbody-authoring", "test", "rig_export"): 18,
    ("engine-softbody-authoring", "test", "explicit_drive"): 17,
    ("engine-softbody-authoring", "test", "sedan_jello"): 17,
    ("engine-softbody-lab", "test", "crash_scenario_data"): 17,
    ("engine-softbody-authoring", "test", "energy_ledger"): 15,
    ("engine-softbody-authoring", "test", "suv4x4_rest"): 14,
    ("engine-softbody-lab", "test", "crash_series_rate"): 11,
    ("engine-softbody-authoring", "test", "box_trailer"): 11,
    ("engine-softbody-authoring", "test", "collision_skin_open_edges"): 11,
}
DEFAULT_RUN_SECONDS = 2
# Compiling and linking one target (release, thin LTO), on four cores: an estimate
# from the whole build (about 130 targets in 19.6 min).
BUILD_SECONDS = 9
# Checking one example (no code generation, no link).
CHECK_SECONDS = 2

meta = json.loads(
    subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
)
units = []  # (seconds, output line)
docs = []
for package in packages:
    pkgs = [p for p in meta["packages"] if p["name"] == package]
    assert len(pkgs) == 1, f"package {package} not in the workspace"
    doc = False
    for t in pkgs[0]["targets"]:
        kind, name = t["kind"][0], t["name"]
        assert not t.get("required-features"), (
            f"{name}: a target with required-features needs its own rule here"
        )
        if kind in ("lib", "rlib", "cdylib", "staticlib", "dylib", "proc-macro"):
            doc = doc or t.get("doctest", False)
            if t["test"]:
                units.append((BUILD_SECONDS + RUN_SECONDS.get((package, "lib", name), DEFAULT_RUN_SECONDS), f"{package} test --lib"))
        elif kind == "bin":
            if t["test"]:
                units.append((BUILD_SECONDS + RUN_SECONDS.get((package, "bin", name), DEFAULT_RUN_SECONDS), f"{package} test --bin={name}"))
        elif kind == "test":
            if t["test"]:
                units.append((BUILD_SECONDS + RUN_SECONDS.get((package, "test", name), DEFAULT_RUN_SECONDS), f"{package} test --test={name}"))
        elif kind == "example":
            # A plain `cargo test` runs an example's tests only with `test = true`.
            assert not t["test"], f"example {name} has test = true: it needs its own rule here"
            units.append((CHECK_SECONDS, f"{package} example {name}"))
        elif kind in ("bench", "custom-build"):
            pass  # `cargo test` builds no benches; the build script is not a target to pick
        else:
            raise SystemExit(f"{name}: unknown target kind {kind}")
    if doc:
        docs.append(package)

# Longest first into the lightest shard: deterministic, so every job of a run agrees.
loads = [0] * total
mine = []
for seconds, line in sorted(units, key=lambda u: (-u[0], u[1])):
    i = loads.index(min(loads))
    loads[i] += seconds
    if i == shard - 1:
        mine.append(line)
print(f"shard {shard}/{total}: {len(mine)} of {len(units)} targets, about {loads[shard - 1]} s of {sum(loads)} s", file=sys.stderr)
for line in mine:
    print(line)
# The doc tests go with the first shard.
if shard == 1:
    for package in docs:
        print(f"{package} doc")
