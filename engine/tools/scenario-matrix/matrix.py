#!/usr/bin/env python3
"""The scenario matrix (run through run.sh, which builds and takes the GPU lock).

Each row is a saved state of a use case (one soft vehicle driving, tumbling, into a wall;
piles of 2, 8 and 32; car against car; car into rigid bricks and under falling rocks; car
into a node-beam barrier; a loaded truss alone). A row replays its state with the switch
under test on and off (`vehicle_lab --from-fixture FILE --ab-switch SWITCH`: one process,
one state, the same build), compares every state word and times each frame apart.

    matrix.py --make [ROW ...]          save the states into out/scenario-matrix/kit_midsize/
    matrix.py SWITCH [ROW ...]          the A/B table and the verdict
    matrix.py --baseline [ROW ...]      each row's ms a frame against its target
    matrix.py --world [ROW ...]         the World's own cost a step (the rigid step, the
        coupling's passes, the host): each row's scene run in the World up to its moment,
        then `--end-world` (N World steps, then the same explicit steps as frames alone from
        the same state); fails a row where the World adds more than WORLD_MS. The rows with
        a scenario file by default (the mountain rows drive for seconds first: name them).
    matrix.py --rows ARGS...            the row names ARGS pick (for the Modal runner)
    matrix.py --make-world [ROW ...]    each row's World at its moment as a portable World
        (out/scenario-matrix/kit_midsize/world/ROW.wfx) for the CUDA replay of --world (engine-cuda's
        world_replay; run.sh --world --cuda). The row's scene run to its moment: no saved
        state needed. WORLD_INPUTS (default 30) steps of drive inputs recorded with it.
    matrix.py --make-portable [ROW ...] each row's saved state as a portable fixture
        (out/scenario-matrix/kit_midsize/portable/ROW.pfx) for the CUDA replay (REPLAY_BIN=explicit_replay
        runs the rows on it: tools/modal/gpu_run.sh --matrix-cuda -- SWITCH [ROW ...])
    matrix.py --two-builds [ROW ...]    two builds against each other on CUDA (BASE_BIN and
        REPLAY_BIN, explicit_replay --run): each row's fixture replayed by one build's
        process, then the other's, PROCS (default 3) times in alternating order; the median
        process each, the base's spread as the noise, the end states word by word (a changed
        layout: the bindings both have). ALLOW_DIFF=1 reports state differences without
        failing (a change that reorders arithmetic). run.sh --cuda --base REF [--head REF].
        COUNTERS=1: then each row's kernels under Nsight Compute, both builds (time, registers,
        occupancy, SM and DRAM throughput, L1 and L2 hit rates; COUNTER_METRICS, COUNTER_TOP).
    matrix.py --nsight SWITCH|--baseline|--two-builds [ROW ...]   each row under Nsight
        Systems and Nsight Compute, no timing (nsight.py; PROFILE=1 on run.sh --cuda runs it
        in containers of its own after the timed A/B).
    matrix.py --end-state DIR [ROW ...] each row's state after END_FRAMES (default 20)
        frames from its moment, into DIR/ROW.fx (one build's; a host refactor's gate)
    matrix.py --compare-end A B [ROW ...]  two builds' end states, every state word:
        PASS only if each row is bit for bit (a host change the A/B cannot see, since
        it changes both halves alike)
Options (environment): EXTRA (more vehicle_lab options for the replays, e.g. "--wheels-bodies 1"), FRAMES (default 10) frames a half, ROUNDS (default 3) the halves in turn, PROFILE_SPLIT=1 (each row's
`--ab-profile`: the frame by dispatch kind, isolated passes; slower), PROFILE_SPLIT=wall (`--ab-wall`:
by dispatch class in wall time, RUBBLE_WALL_CLASSES; docs/profiling-metal.md "Wall split"), THRESHOLD (% slower that fails,
default below), WARM_MS (default 150: the GPU warmed from the state before the timed halves), LAB_BIN,
CAR, STATES (the states' directory), RETRIES (default 2: a row past the threshold runs again,
the median run decides), WORST=1 (each row's worst frame of either side beside its line), BIT_EXACT (default 1: the rows run with bit-exact results, the
engine-wide setting that is off by default since 2026-11-19, so that the verdict is bit for
bit; 0 runs them in the fast setting). --world: WORLD_STEPS (default 20) steps each way, WORLD_MS (default
2.5) the most the World may add a step, WORLD_ARGS extra lab arguments.

The switch `bitexact` is bit-exact results themselves (on: strict arithmetic; off: the
fast setting). Its two sides are not bit for bit by design, so its rows are judged by
tolerance instead (TOL_MM, default 1000: the largest node distance between the sides
after the frames, a blow-up detector only: a crash amplifies last bits to centimetres and
a torn piece to decimetres within 10 frames; TOL_BROKEN, default 2, plus 1 % of the
broken beams: their difference; every position
finite), and a row fails as slower when the fast side (off) is slower than the strict one.
The tolerances come from the fast setting's own spread: vehicle-perf-first-principles.md
§8.40.
"""
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.abspath(os.path.join(HERE, "..", ".."))
SCENES = os.path.join(HERE, "scenes")
STATES = os.environ.get("STATES", os.path.join(ENGINE, "out", "scenario-matrix", "kit_midsize"))
BIN = os.environ.get("LAB_BIN", os.path.join(ENGINE, "target", "fast", "examples", "vehicle_lab"))
# CUDA: engine-cuda's explicit_replay replays each row from its portable fixture
# (STATES/portable/ROW.pfx, `--make-portable`) in place of vehicle_lab (gpu_run.sh
# --matrix-cuda sets it on Modal).
REPLAY = os.environ.get("REPLAY_BIN")
# Two builds (`--two-builds`): the base's explicit_replay, compared with REPLAY_BIN (the
# head) process by process (gpu_run.sh --base REF builds and ships both).
BASE = os.environ.get("BASE_BIN")
# The Vehicle Kit midsize sedan from the current code (AGENTS.md: the car every benchmark uses):
# cargo run --release -p engine-softbody-lab --example vehicle_gen_rig -- kit_midsize --out out/gen/kit_midsize_new
CAR = os.environ.get("CAR", os.path.join(ENGINE, "out", "gen", "kit_midsize_new"))
# Where a row's "vehicles" names its designs' mod folders (<design>_new).
MODS = os.environ.get("MODS", os.path.join(ENGINE, "out", "gen"))
FRAMES = int(os.environ.get("FRAMES", "10"))
ROUNDS = int(os.environ.get("ROUNDS", "3"))
# A row past the threshold runs RETRIES more times; the median run decides.
RETRIES = int(os.environ.get("RETRIES", "2"))
# A row is slower when its on-frame median is more than this much over its off-frame
# median, and more than NOISE_MS: calibrated from the same-vs-same spread (perf=0, the
# switch that changes nothing; scenario-matrix.md "Noise").
THRESHOLD = float(os.environ.get("THRESHOLD", "5"))
NOISE_MS = float(os.environ.get("NOISE_MS", "0.05"))
BIT_EXACT = os.environ.get("BIT_EXACT", "1")
TOL_MM = float(os.environ.get("TOL_MM", "1000"))
TOL_BROKEN = int(os.environ.get("TOL_BROKEN", "2"))
PHYSICAL = re.compile(r"A/B physical: largest node difference ([\d.]+) mm .*broken beams on (\d+) / off (\d+); "
                      r"kinetic energy on ([\d.]+) / off ([\d.]+) J; finite (true|false)")

# (row, soft bodies in it, scenario file or None for the mountain, extra lab args, the
# moment saved (s), what it is). The mountain rows are the lab's multi-car run (the
# fast-check fixtures' moments).
ROWS = [
    ("drive", 1, "drive.json", [], 1.0, "one car driving on flat ground, 60 km/h, throttle on"),
    ("tumble", 1, None, ["--cars", "1"], 2.5, "one car in free flight, tumbling down the mountain"),
    ("wall", 1, "wall.json", [], 0.1, "one car into a rigid wall at 56 km/h, mid-crush"),
    ("pile2", 2, None, ["--cars", "2"], 3.7, "2 cars, first collisions on the mountain"),
    ("pile8", 8, None, ["--cars", "8"], 8.0, "8 cars piling up on the mountain"),
    ("pile32", 32, None, ["--cars", "32"], 4.0, "32 cars piling up on the mountain"),
    ("headon", 2, "headon.json", ["--cars", "2"], 0.7, "2 cars head-on, 50 km/h each, mid-crush"),
    ("side", 2, "side.json", [], 1.0, "a car at 50 km/h into a parked car's side"),
    ("bricks", 1, "bricks.json", [], 0.7, "a car at 40 km/h into a wall of 60 rigid bricks"),
    ("rocks", 1, "rocks.json", [], 1.0, "4 rigid rocks (0.5 to 1 t) falling on a parked car"),
    ("barrier", 2, "barrier.json", [], 0.65, "a car at 50 km/h into a node-beam steel barrier"),
    ("truss", 1, "truss.json", ["--car", os.path.join(SCENES, "truss.truck")], 2.0,
     "a node-beam bridge truss sagging under 6 t, no vehicle"),
]


def apart(n):
    """n cars driving side by side 8 m apart on flat ground, never touching."""
    return {"scene": "flat", "cars": n, "surface": True,
            "others": [{"x": 8 * k, "z": 0, "angle": 0, "kmh": 60} for k in range(1, n)],
            "restart": {"start": {"kmh": 60}}, "events": []}


def clash(n):
    """n / 2 head-on pairs, 8 m apart sideways, every pair meeting in the same steps."""
    others = [{"x": 8 * k, "z": 0, "angle": 0, "kmh": 50} for k in range(1, n // 2)]
    others += [{"x": 8 * k, "z": 20, "angle": 180, "kmh": 50} for k in range(n // 2)]
    return {"scene": "flat", "cars": n, "surface": True, "others": others,
            "restart": {"start": {"kmh": 50}}, "events": []}


def mountain(n):
    return {"scene": "mountain", "cars": n, "surface": True, "mountain": {"terrain": "ledges", "rockslide": False}}


def derby(n):
    return {"scene": "derby", "cars": n, "surface": True}


# The goal's rows (20 soft cars in real time at full fidelity: surface contact on in
# every one). A scenario here is a dict, written to STATES/scenes/ROW.json when the row
# runs. `run.sh --make goal` and `--baseline goal` name them all; the default rows above
# are the gate and stay as they are.
GOAL = (
    [(f"apart{n}", n, apart(n), [], 1.0, f"{n} cars driving apart on flat ground (scaling, no contact)")
     for n in (1, 2, 4, 8, 16, 20, 32)]
    # The cars' own step alone (docs/measurements/own-step-scaling.md): the apart rows with
    # surface contact off, n identical kit_midsize cars 8 m apart, never touching.
    + [(f"own{n}", n, dict(apart(n), surface=False), [], 1.0, f"{n} cars driving apart, surface off (own-step scaling)")
       for n in (1, 2, 4, 8, 16, 32)]
    + [(f"clash{n}", n, clash(n), [], 0.7, f"{n // 2} head-on pairs at 50 km/h each, all mid-crush at once (scaling, in contact)")
       for n in (2, 4, 8, 16, 20, 32)]
    + [(f"mountain20_t{t}", 20, mountain(20), [], float(t), f"20 cars down the mountain's ledges, t = {t} s")
       for t in (2, 4, 7, 12, 20)]
    + [(f"derby20_t{t}", 20, derby(20), [], float(t), f"20 cars in the derby arena with its 86 props, t = {t} s")
       for t in (2, 5, 10)]
    + [
        ("pole", 1, {"scene": "flat", "surface": True, "restart": {"crash": {"kind": "pole", "kmh": 50}}, "events": []},
         [], 0.1, "one car into a fixed 0.15 m pole at 50 km/h, mid-crush"),
        ("wall_s", 1, {"scene": "flat", "surface": True, "restart": {"crash": {"kind": "wall", "kmh": 56}}, "events": []},
         [], 0.1, "the wall row with surface contact on"),
        ("bricks_s", 1, {"scene": "flat", "surface": True, "restart": {"start": {"kmh": 40}},
                         "events": [{"t": 0, "obstacle": {"kind": "bricks", "ahead": 5, "cols": 6, "rows": 5, "deep": 2}}]},
         [], 0.7, "the bricks row with surface contact on"),
        ("pile8_s", 8, mountain(8), [], 8.0, "8 cars piling up on the mountain's ledges, surface contact on"),
        # Historical sample times from 20 s runs of the previous sedan (perf doc §8.60): the
        # saved moment a little before the worst vehicle step, so the timed frames span it.
        ("derby20_peak", 20, derby(20), [], 13.5, "the derby's worst vehicle step of a 20 s run (t 13.58), 20 cars"),
        ("mountain20_peak", 20, mountain(20), [], 14.95, "the mountain's worst whole step of a 20 s run (t 15.02), 20 cars"),
        ("mountain20_t6", 20, mountain(20), [], 6.2, "the mountain's worst vehicle step of a 20 s run (t 6.27), 20 cars"),
        # The page's 20-car mountain (surface off) at t 25.42, in the 270-300 ms steps an
        # owner past its pair list's room took before the fix (docs/measurements/
        # mountain20-spikes.md): made with BIT_EXACT=0 (the page's trajectory; the replay is
        # bit-exact as every row's): `BIT_EXACT=0 run.sh --make mountain20_late`.
        ("mountain20_late", 20, None, ["--cars", "20", "--terrain", "ledges", "--surface", "0"], 25.42,
         "20 cars on the ledges at t 25.4, a torn triangle 360 m long across the pile (surface off)"),
        # The vehicle lab's own one-car mountain (the Chrome gate's lab1-lock scene: ledges,
        # surface off, one kit_midsize), made as mountain20_late is (BIT_EXACT=0, the page's
        # trajectory): in the air at t 2, resting on the ledges with self hits every step at t 6
        # (docs/measurements/wide-floor.md, "Where the switches act").
        ("lab1_t2", 1, None, ["--cars", "1", "--terrain", "ledges", "--surface", "0"], 2.0,
         "the lab's one car on the mountain's ledges, in the air (t 2, surface off)"),
        ("lab1_t6", 1, None, ["--cars", "1", "--terrain", "ledges", "--surface", "0"], 6.0,
         "the lab's one car resting on the ledges, self hits every step (t 6, surface off)"),
        # The lab page's 8-car mountain (surface off), made as mountain20_late (BIT_EXACT=0, the
        # page's trajectory: `BIT_EXACT=0 run.sh --make lab8_t13 lab8_t18`). At t 14 car 4 tears:
        # nine collision triangles 25-35 m across, three with no kill beam (PERF2_FLEET_GIANT_LIST).
        ("lab8_t13", 8, None, ["--cars", "8", "--terrain", "ledges", "--surface", "0"], 13.0,
         "the lab's 8 cars on the ledges at t 13, before a car tears (surface off)"),
        ("lab8_t18", 8, None, ["--cars", "8", "--terrain", "ledges", "--surface", "0"], 18.0,
         "the lab's 8 cars on the ledges at t 18, a torn car's triangles 25-35 m long (surface off)"),
        # Later moments of the same run (made as lab8_t13): Chrome's frame grows +3 ms from t 16.5
        # and +5.5 ms by t 19.5 over its t 9-16 plateau (docs/measurements/lab8-late.md).
        ("lab8_t2", 8, None, ["--cars", "8", "--terrain", "ledges", "--surface", "0"], 2.0,
         "the lab's 8 cars on the ledges at t 2, apart before their first contact (surface off)"),
        ("lab8_t16", 8, None, ["--cars", "8", "--terrain", "ledges", "--surface", "0"], 16.0,
         "the lab's 8 cars on the ledges at t 16, the end of Chrome's mid-run plateau (surface off)"),
        ("lab8_t20", 8, None, ["--cars", "8", "--terrain", "ledges", "--surface", "0"], 20.0,
         "the lab's 8 cars on the ledges at t 20, Chrome's late climb (surface off)"),
        ("lab8_t26", 8, None, ["--cars", "8", "--terrain", "ledges", "--surface", "0"], 26.0,
         "the lab's 8 cars on the ledges at t 26, three torn cars spread over 300-400 m (surface off)"),
        # Capture with car=kit_midsize. The timing evidence is for the legacy sedan.
        # The lab page's own frame-locked states (vehicle-lab-record.mjs --probe --locked --abSaveAll; the
        # page's layout matches the native lab's with surface off), around Chrome's t 16-17 climb
        # (docs/measurements/lab8-late.md): copy cars8_tT.00L.fx to STATES/lab8p_tT.fx.
        ("lab8p_t14", 8, None, ["--cars", "8", "--terrain", "ledges", "--surface", "0"], 14.0,
         "the lab page's own frame-locked state at t 14 (8 kit_midsize cars, ledges, surface off)"),
        ("lab8p_t15", 8, None, ["--cars", "8", "--terrain", "ledges", "--surface", "0"], 15.0,
         "the lab page's own frame-locked state at t 15 (8 kit_midsize cars, ledges, surface off)"),
        ("lab8p_t16", 8, None, ["--cars", "8", "--terrain", "ledges", "--surface", "0"], 16.0,
         "the lab page's own frame-locked state at t 16 (8 kit_midsize cars, ledges, surface off)"),
        ("lab8p_t16_5", 8, None, ["--cars", "8", "--terrain", "ledges", "--surface", "0"], 16.5,
         "the lab page's own frame-locked state at t 16.5 (8 kit_midsize cars, ledges, surface off)"),
        ("lab8p_t17", 8, None, ["--cars", "8", "--terrain", "ledges", "--surface", "0"], 17.0,
         "the lab page's own frame-locked state at t 17 (8 kit_midsize cars, ledges, surface off)"),
        ("lab8p_t17_5", 8, None, ["--cars", "8", "--terrain", "ledges", "--surface", "0"], 17.5,
         "the lab page's own frame-locked state at t 17.5 (8 kit_midsize cars, ledges, surface off)"),
        ("lab8p_t18", 8, None, ["--cars", "8", "--terrain", "ledges", "--surface", "0"], 18.0,
         "the lab page's own frame-locked state at t 18 (8 kit_midsize cars, ledges, surface off)"),
        ("lab8p_t19", 8, None, ["--cars", "8", "--terrain", "ledges", "--surface", "0"], 19.0,
         "the lab page's own frame-locked state at t 19 (8 kit_midsize cars, ledges, surface off)"),
        ("lab8p_t20", 8, None, ["--cars", "8", "--terrain", "ledges", "--surface", "0"], 20.0,
         "the lab page's own frame-locked state at t 20 (8 kit_midsize cars, ledges, surface off)"),
    ]
    # The scheduled sample steps come from the legacy generated sedan
    # (docs/measurements/ring-impact-wide.md). Check actual contact in BR_LOG
    # on the stock kit before interpreting these as a peak or a beam failure.
    + [
        ("ring_impact", 1, None, [], 6.75, "Vehicle Kit midsize sedan, brick ring, step 405"),
        ("ring_impact_411", 1, None, [], 6.85, "Vehicle Kit midsize sedan, brick ring, step 411"),
    ]
)
# Use brick_ring_drive_probe for each step K separately. Each save advances
# the World by 30 steps for its inputs, so saving at 405 skips 411 in that run.
# Keep any legacy BR_CAR=gen comparisons outside the kit fixture directory.
RING_ROWS = {"ring_impact": 405, "ring_impact_411": 411}


def skip_ring(rows, what):
    """The rows a vehicle_lab command can make (the ring's are the probe's: say so)."""
    for r in rows:
        if r[0] in RING_ROWS:
            step = RING_ROWS[r[0]]
            output = "out/ring-impact/kit_midsize"
            print(f"{r[0]}: use brick_ring_drive_probe instead of {what} with "
                  f"BR_CAR=kit_midsize BR_AUTO=1 BR_SLEEP=1 BR_BALL=0 BR_LOG=1 BR_DENSITY=100 "
                  f"BR_RUNUP=100 BR_SECS=8 BR_SAVE={step} BR_SAVE_DIR={output}. "
                  f"Copy {output}/ring_{step}.pfx to {portable_file(r)} "
                  f"and {output}/ring_{step}.wfx to {world_file(r)}.")
    return [r for r in rows if r[0] not in RING_ROWS]
# Edge vehicle contact on (docs/contact-design.md; off by default, so not in the default
# gate): the car-to-car rows' scenes. Named one by one (`run.sh SWITCH headon_e side_e`).
EDGE = [
    ("headon_e", 2, "headon.json", ["--cars", "2", "--edge", "1"], 0.7, "the headon row with edge contact on"),
    ("side_e", 2, "side.json", ["--edge", "1"], 1.0, "the side row with edge contact on"),
    ("pile8_e", 8, None, ["--cars", "8", "--edge", "1"], 8.0, "the pile8 row with edge contact on"),
]
ROWS_ALL = ROWS + GOAL + EDGE


def target_ms(bodies):
    """The owner's targets: one soft body 1 ms a frame (worst), 8 bodies in contact 3 ms;
    between and past them a straight line through both (an extrapolation, marked ~)."""
    return 1.0 + (bodies - 1) * 2.0 / 7.0, bodies in (1, 8)


def lab_args(row):
    name, _, scenario, extra, _, _ = row
    if name in RING_ROWS:
        raise SystemExit(f"{name} requires a brick_ring_drive_probe fixture, not vehicle_lab")
    args = [BIN, "--mode", "gpu", "--measure", "mountain-perf", "--rockslide", "0",
            "--self-split", "1", "--timing", "step", "--bit-exact", BIT_EXACT]
    if "--car" not in extra:
        args += ["--car", CAR]
    if "--cars" not in extra:
        args += ["--cars", "1"]
    if isinstance(scenario, dict):
        import json
        # An optional "vehicles" (a list of design names or mod folders, or "a,b,c"): the
        # row's cars take turns through them (vehicle_lab --vehicles; car k of type k % n),
        # designs from MODS (default out/gen/<design>_new). Without it the row's cars are
        # all CAR, as before. The saved states (--make, A/B replays) assume one type, so a
        # mixed row runs its scene live (no fixture).
        scenario = dict(scenario)
        vehicles = scenario.pop("vehicles", None)
        if vehicles:
            args += ["--vehicles", vehicles if isinstance(vehicles, str) else ",".join(vehicles),
                     "--mods", MODS]
        os.makedirs(os.path.join(STATES, "scenes"), exist_ok=True)
        path = os.path.join(STATES, "scenes", name + ".json")
        with open(path, "w") as f:
            json.dump(scenario, f)
        args += ["--scenario", path]
    elif scenario:
        args += ["--scenario", os.path.join(SCENES, scenario)]
    return args + extra


def state_file(row):
    return os.path.join(STATES, row[0] + ".fx")


def portable_file(row):
    return os.path.join(STATES, "portable", row[0] + ".pfx")


def world_file(row):
    return os.path.join(STATES, "world", row[0] + ".wfx")


def check_vehicle(row):
    """Fail before fixture generation, leaving existing states untouched."""
    if "--car" in row[3]:  # non-vehicle fixture such as the bridge truss
        return
    from pathlib import Path
    sys.path.insert(0, os.path.join(ENGINE, "tools", "acceptance"))
    try:
        from stock_vehicle import verify
        verify(Path(ENGINE, CAR))
    except (ValueError, OSError) as err:
        sys.exit(f"Invalid Vehicle Kit midsize export: {err}. Re-export kit_midsize with vehicle_gen_rig.")
    finally:
        sys.path.pop(0)


def make_world(rows):
    """Each row's World at its moment as a portable World (STATES/world/ROW.wfx: the
    rigid scene, the coupling's carried state, the vehicles' portable state and the drive
    inputs of the WORLD_INPUTS steps after it; vehicle_lab --save-world) for the CUDA
    replay (engine-cuda's world_replay, run.sh --world --cuda). Needs no saved state: the
    row's scene is run to its moment, as --world does."""
    os.makedirs(os.path.join(STATES, "world"), exist_ok=True)
    n = os.environ.get("WORLD_INPUTS", "30")
    failed = False
    for row in rows:
        check_vehicle(row)
        cmd = lab_args(row)
        i = cmd.index("--timing")
        del cmd[i:i + 2]
        cmd += ["--secs", f"{row[4]:.2f}", "--save-world", world_file(row), "--world-steps", n]
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=ENGINE)
        line = next((l for l in p.stdout.splitlines() if l.startswith("world portable ")), None)
        if p.returncode != 0 or line is None:
            failed = True
            print(f"{row[0]}: FAILED\n" + "\n".join((p.stdout + p.stderr).splitlines()[-8:]))
        else:
            print(f"{row[0]}: {line}")
    return 1 if failed else 0


def make_portable(rows):
    """Each row's saved state as a portable fixture (every binding, the layout, the
    planner, the host's paths), for a host with no World: the CUDA replay."""
    os.makedirs(os.path.join(STATES, "portable"), exist_ok=True)
    bad = []
    for row in rows:
        cmd = lab_args(row) + ["--from-fixture", state_file(row), "--save-portable", portable_file(row)]
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=ENGINE)
        line = next((l for l in p.stdout.splitlines() if l.startswith("portable ")), None)
        if p.returncode != 0 or line is None:
            bad.append(row[0])
            print(f"FAIL {row[0]}: exit {p.returncode}")
            print("\n".join((p.stdout + p.stderr).splitlines()[-8:]))
            continue
        print(f"{row[0]:<8} {line}")
    return 0 if not bad else 1


def pick(names):
    if not names:
        return ROWS
    # (`goal`: every goal row; `all`: both lists. An exact name wins over a substring,
    # so `pile8` is not also `pile8_s`.)
    rows = []
    for n in names:
        exact = [r for r in ROWS_ALL if r[0] == n]
        rows += (GOAL if n == "goal" else ROWS_ALL if n == "all" else exact
                 or [r for r in ROWS_ALL if n in r[0]])
    rows = [r for k, r in enumerate(rows) if r not in rows[:k]]
    if not rows:
        sys.exit(f"no row matches {names}; rows: {', '.join(r[0] for r in ROWS_ALL)}")
    return rows


def make(rows):
    os.makedirs(STATES, exist_ok=True)
    for row in rows:
        check_vehicle(row)
        t0 = time.time()
        d = os.path.join(STATES, row[0] + ".d")
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
        at = row[4]
        cmd = lab_args(row) + ["--ab", str(at), "--ab-switch", "perf=0", "--ab-frames", "1",
                               "--save-fixtures", d, "--secs", f"{at + 0.1:.2f}"]
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=ENGINE)
        saved = [f for f in os.listdir(d) if f.endswith(".fx")]
        if p.returncode != 0 or len(saved) != 1:
            print(f"FAIL {row[0]}: exit {p.returncode}, {saved}")
            print("\n".join(p.stdout.splitlines()[-8:] + p.stderr.splitlines()[-8:]))
            continue
        os.replace(os.path.join(d, saved[0]), state_file(row))
        os.rmdir(d)
        print(f"saved {row[0]:<8} {saved[0]} ({os.path.getsize(state_file(row)) / 1e6:.1f} MB, {time.time() - t0:.0f} s)")


BEST = re.compile(r"frames \((on|off)\): best of \d+ rounds a frame, mean ([\d.]+) ms")
FRAME = re.compile(r"frames \((on|off)\): median ([\d.]+) ms, min ([\d.]+), max ([\d.]+)")


def replay(row, switch):
    if REPLAY:
        cmd = [REPLAY, "--fixture", portable_file(row), "--ab-switch", switch, "--ab-frames", str(FRAMES)]
    else:
        cmd = lab_args(row) + ["--from-fixture", state_file(row), "--ab-switch", switch,
                               "--ab-frames", str(FRAMES)] + os.environ.get("EXTRA", "").split()
    if os.environ.get("PROFILE_SPLIT") == "1":
        cmd.append("--ab-profile")
    elif os.environ.get("PROFILE_SPLIT") == "wall":
        cmd.append("--ab-wall")
    t0 = time.time()
    # (The GPU warmed for WARM_MS from the state first: a small row's first half otherwise
    # runs at the idle clock; scenario-matrix.md "Noise".)
    # (And the halves in turn ROUNDS times, on, off, on, off, ..., frames pooled by half.)
    env = dict(os.environ, AB_WARM_MS=os.environ.get("WARM_MS", "150"), AB_ROUNDS=str(ROUNDS))
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ENGINE, env=env)
    out = p.stdout + p.stderr
    # (HOIST_STATS=1: the kept candidates' counters each half printed, passed on.)
    for line in out.splitlines():
        if "hoist stats" in line or "kept candidates (" in line:
            print(f"{row[0]}: {line.strip()}", flush=True)
    med = {m.group(1): (float(m.group(2)), float(m.group(3)), float(m.group(4))) for m in FRAME.finditer(out)}
    # The number compared: each frame's fastest round, their mean (the median of every
    # frame when there is one round).
    for m in BEST.finditer(out):
        if m.group(1) in med:
            med[m.group(1)] = (float(m.group(2)),) + med[m.group(1)][1:]
    verdict = re.search(r"A/B at t [\d.]+: .*state bit for bit: (true|false)", out)
    bfb = verdict is not None and verdict.group(1) == "true"
    phys = PHYSICAL.search(out)
    tol = None
    if phys:
        mm, b_on, b_off, finite = float(phys.group(1)), int(phys.group(2)), int(phys.group(3)), phys.group(6) == "true"
        tol = {"mm": mm, "broken": (b_on, b_off), "ke": (float(phys.group(4)), float(phys.group(5))),
               "pass": finite and mm <= TOL_MM and abs(b_on - b_off) <= TOL_BROKEN + b_on // 100}
    if switch == "bitexact":
        # (Not bit for bit by design: the tolerance decides.)
        bfb = tol is not None and tol["pass"]
    return {"on": med.get("on"), "off": med.get("off"), "bfb": bfb and p.returncode == 0,
            "secs": time.time() - t0, "out": out, "ok": verdict is not None, "tol": tol}


RUN = re.compile(r"run at t [\d.]+: ([\d.]+) ms/frame")


def read_state(path):
    """An end state `explicit_replay --run --save-state` wrote: [(name, words bytes)]."""
    out, b, i = [], open(path, "rb").read(), 0
    while i < len(b):
        j = b.index(0, i)
        name = b[i:j].decode()
        n = int.from_bytes(b[j + 1:j + 5], "little")
        out.append((name, b[j + 5:j + 5 + 4 * n]))
        i = j + 5 + 4 * n
    return out


def compare_states(a, b):
    """(bit for bit, note). The same layout: every word. A changed layout (an architecture
    change): the bindings both builds have by name and size, and which they are."""
    if [(n, len(w)) for n, w in a] == [(n, len(w)) for n, w in b]:
        bad = [n for (n, x), (_, y) in zip(a, b) if x != y]
        return not bad, ("differ: " + ", ".join(bad)) if bad else ""
    bmap = dict(b)
    common = [(n, w) for n, w in a if n in bmap and len(bmap[n]) == len(w)]
    same = [n for n, w in common if bmap[n] == w]
    return False, (f"layout differs: {len(common)} of {len(a)} bindings comparable, "
                   f"{len(same)} equal ({', '.join(n for n, _ in common if n not in same) or 'none differ'})")


def run_build(binary, row, state_out):
    """One process of one build on the row's fixture: (ms a frame, end state path or
    None when that build predates `--run`: then its no-op A/B's mean, no state)."""
    cmd = [binary, "--fixture", portable_file(row), "--run", "--ab-frames", str(FRAMES), "--save-state", state_out]
    env = dict(os.environ, AB_WARM_MS=os.environ.get("WARM_MS", "150"), AB_ROUNDS=str(ROUNDS))
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ENGINE, env=env)
    out = p.stdout + p.stderr
    m = RUN.search(out)
    if m and p.returncode == 0:
        return float(m.group(1)), state_out, out
    best = [float(x.group(2)) for x in BEST.finditer(out)]
    if best:
        return sum(best) / len(best), None, out
    return None, None, out


# COUNTERS=1 (two builds): NVIDIA's hardware counters for each kernel, both builds, after
# the timing (Nsight Compute replays every launch several times: never inside a timed
# run). Clocks are not locked (Modal's sandbox refuses it), so the counters explain where
# time goes; the timed A/B above judges speed. COUNTER_METRICS replaces the list.
COUNTER_METRICS = os.environ.get("COUNTER_METRICS", ",".join([
    "gpu__time_duration.sum",
    "launch__registers_per_thread",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__t_sector_hit_rate.pct",
    "lts__t_sector_hit_rate.pct",
    "smsp__inst_executed.sum",
]))


def ncu_path():
    import glob
    import shutil
    return shutil.which("ncu") or next(iter(sorted(glob.glob("/opt/nvidia/nsight-compute/*/ncu")
                                                   + glob.glob("/usr/local/cuda*/bin/ncu"))), None)


def kernel_counters(binary, row):
    """One build's kernels on the row's fixture: {kernel: {metric: value summed (time,
    instructions) or time-weighted mean (the rest)}, 'calls': n}, per frame. Two frames are
    profiled (`--run --ab-frames 1`: the module-loading frame and the timed one, the same
    work), so the sums are halved."""
    import csv
    import io
    ncu = ncu_path()
    if not ncu:
        return None, "no ncu in this image (COUNTERS=1 runs on gpu_run's counters image)"
    # (--replay-mode application: the whole replay runs once per counter pass instead of
    # every launch saving and restoring the GPU's memory; valid because a replay is bit
    # for bit deterministic. --cache-control none: caches stay as the frame left them, so
    # hit rates are the frame's, not a flushed cache's.)
    cmd = [ncu, "--clock-control", "none", "--cache-control", "none", "--replay-mode", "application",
           "--csv", "--page", "raw", "--metrics", COUNTER_METRICS,
           binary, "--fixture", portable_file(row), "--run", "--ab-frames", "1"]
    env = dict(os.environ, AB_WARM_MS="0", AB_ROUNDS="1")
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ENGINE, env=env)
    lines = [l for l in p.stdout.splitlines() if l.startswith('"')]
    if len(lines) < 3:
        return None, "ncu: " + " | ".join((p.stdout + p.stderr).strip().splitlines()[-4:])
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    head, data = rows[0], rows[2:]  # rows[1]: units
    col = {n: i for i, n in enumerate(head)}
    out = {}
    frames = 2.0
    for r in data:
        name = r[col["Kernel Name"]].split("(")[0]
        k = out.setdefault(name, {"calls": 0.0, "_w": 0.0})
        k["calls"] += 1 / frames
        try:
            t = float(r[col["gpu__time_duration.sum"]].replace(",", ""))
        except (KeyError, ValueError):
            t = 0.0
        k["_w"] += t
        for m in COUNTER_METRICS.split(","):
            if m not in col:
                continue
            try:
                v = float(r[col[m]].replace(",", ""))
            except ValueError:
                continue
            if m.endswith(".sum"):
                k[m] = k.get(m, 0.0) + v / frames
            else:
                k[m] = k.get(m, 0.0) + v * t  # time-weighted, divided below
    for k in out.values():
        w = k.pop("_w")
        for m in list(k):
            if m != "calls" and not m.endswith(".sum"):
                k[m] = k[m] / w if w else 0.0
    return out, ""


def print_counters(base, head):
    """Each kernel's frame time base and head (ns from ncu, shown in µs), then the head's
    counters with the base's in brackets where they moved."""
    names = sorted(set(base) | set(head), key=lambda n: -max(head.get(n, {}).get("gpu__time_duration.sum", 0),
                                                             base.get(n, {}).get("gpu__time_duration.sum", 0)))
    tb = sum(k.get("gpu__time_duration.sum", 0) for k in base.values()) / 1e3
    th = sum(k.get("gpu__time_duration.sum", 0) for k in head.values()) / 1e3
    print(f"    counters (Nsight Compute, clocks unlocked; a frame): kernels {th:.0f} µs head, {tb:.0f} µs base")
    print(f"    {'kernel':<44} {'calls':>5} {'base µs':>8} {'head µs':>8} {'delta':>7} {'regs':>7} {'occ %':>11} "
          f"{'SM %':>11} {'DRAM %':>11} {'L1 hit':>11} {'L2 hit':>11}")
    def cell(m, fmt="{:.0f}"):
        h, b = head_k.get(m), base_k.get(m)
        if h is None and b is None:
            return "-"
        if h is None:
            return "(" + fmt.format(b) + ")"
        if b is None or abs(h - b) < 0.5:
            return fmt.format(h)
        return fmt.format(h) + " (" + fmt.format(b) + ")"
    for n in names[:int(os.environ.get("COUNTER_TOP", "12"))]:
        head_k, base_k = head.get(n, {}), base.get(n, {})
        hb = base_k.get("gpu__time_duration.sum", 0) / 1e3
        hh = head_k.get("gpu__time_duration.sum", 0) / 1e3
        d = f"{100.0 * (hh - hb) / hb:+.0f}%" if hb else "new"
        calls = head_k.get("calls", base_k.get("calls", 0))
        print(f"    {n[:44]:<44} {calls:>5.0f} {hb:>8.1f} {hh:>8.1f} {d:>7} "
              f"{cell('launch__registers_per_thread'):>7} {cell('sm__warps_active.avg.pct_of_peak_sustained_active'):>11} "
              f"{cell('sm__throughput.avg.pct_of_peak_sustained_elapsed'):>11} "
              f"{cell('dram__throughput.avg.pct_of_peak_sustained_elapsed'):>11} "
              f"{cell('l1tex__t_sector_hit_rate.pct'):>11} {cell('lts__t_sector_hit_rate.pct'):>11}")


# explicit_replay --run's peak line (print_peak).
PEAK = re.compile(r"run peak: worst ([\d.]+) ms")


def two_builds(rows):
    """The A/B of two builds (BASE_BIN against REPLAY_BIN; gpu_run.sh --base REF): each row's
    fixture replayed by one build's process, then the other's, PROCS times, the order
    alternating (A B, B A, ...). A build's time is the median of its processes; the base's
    own spread between processes is printed as that row's noise. The end states: every
    word, base against head; each build against itself too (a nondeterministic build is
    no reference)."""
    import tempfile
    procs = int(os.environ.get("PROCS", "3"))
    allow_diff = os.environ.get("ALLOW_DIFF") == "1"
    tmp = tempfile.mkdtemp(prefix="two-builds-")
    print(f"scenario matrix: two builds, base against head ({procs} processes each, alternating; {ROUNDS} x {FRAMES} "
          f"frames of 34 steps a process, each frame's best round, mean ms a frame; the median process; slower fails "
          f"past {THRESHOLD:g} % and {NOISE_MS:g} ms{'; state differences allowed' if allow_diff else ''})")
    print(f"{'row':<8} {'bit4bit':>7} {'head ms':>8} {'base ms':>8} {'delta':>8}  {'':<6} {'noise':>6} {'run s':>5}  what")
    t_all = time.time()
    bad = []
    for row in rows:
        t0 = time.time()
        times = {"base": [], "head": []}
        worst = {"base": [], "head": []}
        states = {"base": [], "head": []}
        outs = []
        for i in range(procs):
            order = [("base", BASE), ("head", REPLAY)] if i % 2 == 0 else [("head", REPLAY), ("base", BASE)]
            for side, binary in order:
                ms, st, out = run_build(binary, row, os.path.join(tmp, f"{row[0]}.{side}{i}.st"))
                outs.append(f"[{side} #{i}] " + out[-600:])
                if ms is not None:
                    times[side].append(ms)
                    w = PEAK.search(out)
                    if w:
                        worst[side].append(float(w.group(1)))
                if st:
                    states[side].append(read_state(st))
        secs = time.time() - t0
        if not times["base"] or not times["head"]:
            bad.append(row[0])
            print(f"{row[0]:<8} FAILED to run ({secs:.1f} s)")
            print("\n".join("    " + l for l in "\n".join(outs).splitlines()[-12:]))
            continue
        med = lambda v: sorted(v)[len(v) // 2]
        head, base = med(times["head"]), med(times["base"])
        noise = 100.0 * (max(times["base"]) - min(times["base"])) / base
        delta = 100.0 * (head - base) / base
        notes = []
        if states["base"] and states["head"]:
            same, why = compare_states(states["base"][0], states["head"][0])
            for side in ("base", "head"):
                if any(s != states[side][0] for s in states[side][1:]):
                    same, why = False, why + f"; {side} differs between its own processes"
            bfb = "yes" if same else "NO"
            if why:
                notes.append(why)
        else:
            same, bfb = True, "n/a"
            notes.append("no end state: the base predates explicit_replay --run")
        slower = delta > THRESHOLD and head - base > NOISE_MS
        flag = "SLOWER" if slower else ("faster" if delta < -THRESHOLD and base - head > NOISE_MS else "")
        if slower or (not same and not allow_diff):
            bad.append(row[0])
        # WORST=1: each build's worst frame (each frame's best round), its processes' median.
        peak = ""
        if os.environ.get("WORST") == "1" and worst["base"] and worst["head"]:
            peak = f" [worst frame head {med(worst['head']):.3f} / base {med(worst['base']):.3f} ms]"
        print(f"{row[0]:<8} {bfb:>7} {head:>8.3f} {base:>8.3f} {delta:>+7.1f}%  {flag:<6} {noise:>5.1f}% {secs:>5.1f}  {row[5]}{peak}")
        for n in notes:
            print("    " + n)
        if os.environ.get("COUNTERS") == "1":
            cb, why_b = kernel_counters(BASE, row)
            ch, why_h = kernel_counters(REPLAY, row)
            if cb is None or ch is None:
                print("    counters: " + (why_b or why_h))
            else:
                print_counters(cb, ch)
    verdict = "PASS" if not bad else "FAIL (" + ", ".join(bad) + ")"
    print(f"verdict: {verdict}; {len(rows)} rows in {time.time() - t_all:.1f} s")
    return 0 if not bad else 1


WORLD = re.compile(r"end world: \d+ steps, World step ([\d.]+) ms, frame alone ([\d.]+) ms, the World adds (-?[\d.]+) ms")


def world(rows):
    """The World's own cost a step on each row (`vehicle_lab --end-world`)."""
    n = os.environ.get("WORLD_STEPS", "20")
    limit = float(os.environ.get("WORLD_MS", "2.5"))
    extra = os.environ.get("WORLD_ARGS", "").split()
    print(f"scenario matrix, the World's own cost: each row's scene to its moment, then 3 rounds of {n} World steps "
          f"and the same explicit steps as frames alone (medians, wall ms); fails past {limit:g} ms")
    print(f"{'row':<8} {'step ms':>8} {'frame ms':>9} {'World ms':>9} {'':<6} {'run s':>5}  what")
    t_all = time.time()
    bad = []
    for row in rows:
        t0 = time.time()
        cmd = lab_args(row)
        # (No GPU timestamps: wall time only, as a page waits for it.)
        i = cmd.index("--timing")
        del cmd[i:i + 2]
        cmd += ["--secs", f"{row[4]:.2f}", "--end-world", n] + extra
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=ENGINE)
        out = p.stdout + p.stderr
        m = WORLD.search(out)
        secs = time.time() - t0
        if p.returncode != 0 or not m:
            bad.append(row[0])
            print(f"{row[0]:<8} FAILED to run ({secs:.1f} s)")
            print("\n".join("    " + l for l in out.splitlines()[-10:]))
            continue
        step, frame, adds = (float(m.group(k)) for k in (1, 2, 3))
        over = adds > limit
        if over:
            bad.append(row[0])
        print(f"{row[0]:<8} {step:>8.3f} {frame:>9.3f} {adds:>+9.3f} {'OVER' if over else '':<6} {secs:>5.1f}  {row[5]}")
    verdict = "PASS" if not bad else "FAIL (" + ", ".join(bad) + ")"
    print(f"verdict: {verdict}; {len(rows)} rows in {time.time() - t_all:.1f} s")
    return 0 if not bad else 1


def end_state(out_dir, rows):
    """Each row's state after END_FRAMES (default 20) frames of 34 steps from its saved
    moment, saved as OUT_DIR/ROW.fx: one build's end states, for --compare-end against
    another build's (a host change that changes both halves of the A/B alike, which the
    A/B cannot see)."""
    n = os.environ.get("END_FRAMES", "20")
    os.makedirs(out_dir, exist_ok=True)
    bad = []
    for row in rows:
        t0 = time.time()
        d = os.path.join(out_dir, row[0] + ".d")
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
        cmd = lab_args(row) + ["--from-fixture", state_file(row), "--ab-switch", "perf=0",
                               "--ab-frames", "1", "--save-fixtures", d]
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=ENGINE, env=dict(os.environ, AB_PRE=n))
        saved = [f for f in os.listdir(d) if f.endswith(".fx")]
        if p.returncode != 0 or len(saved) != 1:
            bad.append(row[0])
            print(f"FAIL {row[0]}: exit {p.returncode}, {saved}")
            print("\n".join((p.stdout + p.stderr).splitlines()[-8:]))
            continue
        os.replace(os.path.join(d, saved[0]), os.path.join(out_dir, row[0] + ".fx"))
        os.rmdir(d)
        print(f"end state {row[0]:<8} after {n} frames ({time.time() - t0:.1f} s)")
    return 0 if not bad else 1


def compare_end(a_dir, b_dir, rows):
    """Every state word of each row's end state in A_DIR against B_DIR's (the A/B's
    masking), and the host state (piece labels, retired nodes) as bytes."""
    bad = []
    for row in rows:
        a, b = os.path.join(a_dir, row[0] + ".fx"), os.path.join(b_dir, row[0] + ".fx")
        if not (os.path.isfile(a) and os.path.isfile(b)):
            bad.append(row[0])
            print(f"{row[0]:<8} MISSING ({a if not os.path.isfile(a) else b})")
            continue
        cmd = lab_args(row) + ["--from-fixture", a, "--compare-fixture", b]
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=ENGINE)
        out = p.stdout + p.stderr
        host = re.search(r"host state the same: (true|false)", out)
        same = p.returncode == 0 and "state bit for bit: true" in out and host is not None and host.group(1) == "true"
        if not same:
            bad.append(row[0])
        print(f"{row[0]:<8} {'bit for bit' if same else 'DIFFERS'}")
        if not same:
            for l in out.splitlines():
                if "differ" in l or "Error" in l or "panicked" in l or "host state" in l:
                    print("    " + l.strip())
    print(f"verdict: {'PASS' if not bad else 'FAIL (' + ', '.join(bad) + ')'}; {len(rows)} rows")
    return 0 if not bad else 1


def nsight(args):
    """`--nsight SWITCH|--baseline|--two-builds [ROW ...]`: each row under Nsight Systems
    and Nsight Compute (nsight.py), into NSIGHT_OUT/ROW/. No timing: gpu_run.py runs it
    in a container of its own after the timed A/B (PROFILE=1 on run.sh --cuda). Profiles
    the switch's on half (PROFILE_SIDE=off: the off half) or the two-build head
    (PROFILE_BUILD=base: the base)."""
    import nsight
    out_root = os.environ.get("NSIGHT_OUT", os.path.join(ENGINE, "out", "modal-profile", "local"))
    two = args[:1] == ["--two-builds"]
    switch = "perf=0" if args[:1] in (["--baseline"], ["--two-builds"]) else args[0]
    rows = pick(args[1:])
    if not REPLAY:
        sys.exit("--nsight runs on CUDA (REPLAY_BIN): run.sh --cuda with PROFILE=1")
    os.environ.setdefault("NSIGHT_CWD", ENGINE)
    env = dict(os.environ, AB_WARM_MS="0", AB_ROUNDS="1")
    bad = []
    for row in rows:
        if two:
            base = os.environ.get("PROFILE_BUILD") == "base"
            binary = BASE if base else REPLAY
            cmd = [binary, "--fixture", portable_file(row), "--run", "--ab-frames", "1"]
            what, side, at = "two builds", "base" if base else "head", 0
        else:
            off = os.environ.get("PROFILE_SIDE") == "off"
            cmd = [REPLAY, "--fixture", portable_file(row), "--ab-switch", switch, "--ab-frames", "1"]
            what, side, at = f"--ab-switch {switch}", f"switch {'off' if off else 'on'}", 2 if off else 0
        s = nsight.profile_row(row[0], cmd, env, os.path.join(out_root, row[0]), what, side, at,
                               os.path.join(out_root, "hardware.md"))
        nsight.print_table(s)
        if s.get("error"):
            bad.append(row[0])
    return 1 if bad else 0


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    if args[0] == "--nsight":
        return nsight(args[1:])
    if args[0] == "--make-portable":
        return make_portable(skip_ring(pick(args[1:]), "--make-portable"))
    if args[0] == "--make-world":
        return make_world(skip_ring(pick(args[1:]), "--make-world") if args[1:] else [r for r in ROWS if r[2]])
    if args[0] == "--end-state" and len(args) >= 2:
        return end_state(args[1], pick(args[2:]))
    if args[0] == "--compare-end" and len(args) >= 3:
        return compare_end(args[1], args[2], pick(args[3:]))
    if args[0] == "--rows":
        # The rows the rest of the arguments pick (SWITCH | --baseline | --make, then
        # names): the Modal runner gives each its own container.
        if len(args) < 2:
            sys.exit("matrix.py --rows SWITCH|--baseline|--make [ROW ...]")
        print(" ".join(r[0] for r in pick(args[2:])))
        return 0
    if args[0] == "--make":
        make(skip_ring(pick(args[1:]), "--make"))
        return 0
    if args[0] == "--world":
        return world(pick(args[1:]) if args[1:] else [r for r in ROWS if r[2]])
    if args[0] == "--two-builds":
        if not (REPLAY and BASE):
            sys.exit("--two-builds needs REPLAY_BIN (head) and BASE_BIN (base): "
                     "run.sh --cuda --base REF [--head REF] [ROW ...]")
        rows = pick(args[1:])
        missing = [r[0] for r in rows if not os.path.isfile(portable_file(r))]
        if missing:
            sys.exit(f"no portable fixture for {', '.join(missing)} in {STATES}: matrix.py --make-portable")
        return two_builds(rows)
    baseline = args[0] == "--baseline"
    switch = "perf=0" if baseline else args[0]
    rows = pick(args[1:])
    missing = [r[0] for r in rows if not os.path.isfile(portable_file(r) if REPLAY else state_file(r))]
    if missing:
        sys.exit(f"no saved state for {', '.join(missing)} in {STATES}: run.sh --make"
                 + (" then matrix.py --make-portable" if REPLAY else ""))
    t_all = time.time()
    bad = []
    if baseline:
        print(f"scenario matrix baseline ({ROUNDS} x {FRAMES} frames of 34 steps, each frame's best round, mean ms a frame; {os.path.basename(CAR)})")
        print(f"{'row':<14} {'bodies':>6} {'ms/frame':>9} {'worst':>8} {'target':>7} {'':>6} {'run s':>5}  what")
    else:
        if switch == "bitexact":
            print(f"(bitexact: 'on' is bit-exact, 'off' the fast setting; 'bit4bit' is the tolerance verdict: <= {TOL_MM:g} mm, <= {TOL_BROKEN} + 1 % broken beams' difference, finite; the scene-calibrated tolerance is tests/fast_arithmetic_gpu.rs)")
        print(f"scenario matrix: --ab-switch {switch} ({ROUNDS} x {FRAMES} frames of 34 steps each way in turn, each frame's best round, mean ms a frame; slower fails past {THRESHOLD:g} % and {NOISE_MS:g} ms)")
        print(f"{'row':<8} {'bit4bit':>7} {'on ms':>8} {'off ms':>8} {'delta':>8}  {'':<6} {'run s':>5}  what")
    for row in rows:
        r = replay(row, switch)
        if not r["ok"] or r["on"] is None or r["off"] is None:
            bad.append(row[0])
            print(f"{row[0]:<8} FAILED to run ({r['secs']:.1f} s)")
            print("\n".join("    " + l for l in r["out"].splitlines()[-24:]))
            continue
        on, off = r["on"][0], r["off"][0]
        if baseline:
            # (Both halves run the same path: the faster is the row's time.)
            ms = min(on, off)
            tgt, stated = target_ms(row[1])
            mark = "ok" if ms <= tgt else "over"
            # (The worst frame of either half's rounds, the smaller: a run is judged by its peak.)
            worst = min(r["on"][2], r["off"][2])
            print(f"{row[0]:<14} {row[1]:>6} {ms:>9.3f} {worst:>8.3f} {('' if stated else '~') + format(tgt, '.2f'):>7} {mark:>6} {r['secs']:>5.1f}  {row[5]}")
            continue
        delta = 100.0 * (on - off) / off
        past = lambda on, off: 100.0 * (on - off) / off > THRESHOLD and on - off > NOISE_MS
        if switch == "bitexact":
            # (The fast side is "off": it must not be slower than the strict one.)
            past = lambda on, off: 100.0 * (off - on) / on > THRESHOLD and off - on > NOISE_MS
        note = ""
        if r["bfb"] and past(on, off) and RETRIES > 0:
            # A row past the threshold is run again RETRIES times: the median run (by its
            # delta) decides. A lone slow run is the machine; a change is slow every time.
            runs = [(on, off, r["secs"])]
            for _ in range(RETRIES):
                q = replay(row, switch)
                if q["ok"] and q["on"] and q["off"] and q["bfb"]:
                    runs.append((q["on"][0], q["off"][0], q["secs"]))
            runs.sort(key=lambda x: x[0] / x[1])
            on, off, _ = runs[len(runs) // 2]
            delta = 100.0 * (on - off) / off
            note = f" ({len(runs)} runs: " + ", ".join(f"{100.0 * (a - b) / b:+.1f}%" for a, b, _ in runs) + ")"
            r["secs"] = sum(x[2] for x in runs)
        if os.environ.get("WORST") == "1":
            note += f" [worst frame on {r['on'][2]:.3f} / off {r['off'][2]:.3f} ms]"
        slower = past(on, off)
        flag = "SLOWER" if slower else ("faster" if delta < -THRESHOLD and off - on > NOISE_MS else "")
        if not r["bfb"] or slower:
            bad.append(row[0])
        if switch == "bitexact" and flag == "faster":
            flag = ""
        if switch == "bitexact" and delta > THRESHOLD and on - off > NOISE_MS:
            flag = "faster"
        print(f"{row[0]:<8} {('yes' if r['bfb'] else 'NO'):>7} {on:>8.3f} {off:>8.3f} {delta:>+7.1f}%  {flag:<6} {r['secs']:>5.1f}  {row[5]}{note}")
        if r.get("tol"):
            t = r["tol"]
            print(f"         tolerance: largest node difference {t['mm']:.3f} mm, broken beams {t['broken'][0]} / {t['broken'][1]}, kinetic energy {t['ke'][0]:.1f} / {t['ke'][1]:.1f} J")
        if not r["bfb"]:
            for l in r["out"].splitlines():
                if "differ" in l or "Error" in l or "panicked" in l:
                    print("    " + l.strip())
        if os.environ.get("SHOW_HALVES") == "1":
            # (What each half ran: the replay's `half on|off:` lines, switches and frame kind.)
            for l in r["out"].splitlines():
                if "half on:" in l or "half off:" in l:
                    print("    " + l.strip())
        if os.environ.get("PROFILE_SPLIT") in ("1", "wall"):
            for l in r["out"].splitlines():
                if re.search(r"profile at|wall split|^\s{5}(class|kind)\s|^\s{5}\S.*\d+\.\d+%$|untimed frame|self split profile|isolated-pass times", l):
                    print("    " + l.rstrip())
    wall = time.time() - t_all
    if baseline:
        print(f"baseline: {len(rows)} rows in {wall:.1f} s" + (f"; failed: {', '.join(bad)}" if bad else ""))
        return 1 if bad else 0
    verdict = "PASS" if not bad else "FAIL (" + ", ".join(bad) + ")"
    print(f"verdict: {verdict}; {len(rows)} rows in {wall:.1f} s")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
