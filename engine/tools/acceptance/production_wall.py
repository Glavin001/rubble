"""Compare production and candidate vehicle CPU behavior, including the default change."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import contact_review
import stock_vehicle

ENGINE = stock_vehicle.ENGINE
WALL = ("sedan", "kit_midsize", "kit_unguarded")
# Vehicle fields a base may predate. It would silently ignore them, so that the same file is
# another car there: see `shared_car`.
NEW_FIELDS = ("rubbleBreakAtExpansion",)
LENS_MM = 70  # how far a lamp's glass may reach into the wall
PAIRS = ("head100", "head130", "side90", "offset100", "pressed_head60", "pressed_side60",
         "head60", "side30", "side60", "pressed_head30", "ball100")
SAMPLES = 126  # -100 through +400 ms inclusive, every 4 ms
PR_PAIRS = ("offset100",)


def read_case(root, model, seed):
    stem = root / f"{model}-{seed}"
    record = json.loads(stem.with_suffix(".json").read_bytes())
    if (record["model"], record["seed"]) != (model, seed):
        raise ValueError(f"wrong case in {stem}")
    fields = ["depth_mm"]
    trace = None
    if model in WALL:
        nodes, beams, triangles = (record[k] for k in ("nodes", "beams", "triangles"))
        if not all(type(n) is int and n > 0 for n in (nodes, beams, triangles)):
            raise ValueError(f"invalid vehicle inventory in {stem}")
        if record["wall_contact"] is not (model == "kit_midsize") or type(record["stock_settings"]) is not bool:
            raise ValueError(f"invalid wall settings in {stem}")
        if model != "sedan" and seed == 0:
            fields.extend(("lens_mm", "stretch"))
        centre, half = record["wall"]
        if any(len(v) != 3 or not all(map(math.isfinite, v)) for v in (centre, half)) or min(half) <= 0:
            raise ValueError(f"invalid wall in {stem}")
        trace = stem.with_suffix(".bin").read_bytes()
        # Three position and velocity components, beam rest length and break
        # flag, and four wheel speeds. The Rust writer checks every scalar.
        size = SAMPLES * 4 * (6 * nodes + 2 * beams + 4)
        if len(trace) != size:
            raise ValueError(f"expected {size} bytes in {stem}, got {len(trace)}")
    else:
        fields.extend(("late_mm", "over_ms", "crossings", "unresolved", "energy_j", "dp", "dl", "jitter"))
        fields.extend(("initial_ke_j", "contact_de_j"))
        if record["initial_ke_j"] <= 0:
            raise ValueError(f"invalid initial energy in {stem}")
    if not all(math.isfinite(record[k]) for k in fields):
        raise ValueError(f"non-finite measurement in {stem}")
    return record, trace


def depth_limit(case, row):
    if -10 <= row["depth_mm"] < 1:
        return []
    return [f'{case} wall depth {row["depth_mm"]:.3f} mm outside [-10, 1)']


def shared_car(rig, base, folder):
    """The car both revisions can read, and the new fields left out of it.

    A same-car comparison needs one car. A field the base's engine has never heard of is taken out
    for both. The candidate's car with the field is then held to the absolute limits (`shipped`).
    Once the base knows the field nothing is taken out and this is the rig itself.
    """
    engine = "".join(p.read_text() for p in sorted((base / "crates/engine-softbody/src").rglob("*.rs")))
    unknown = [f for f in NEW_FIELDS if f'"{f}"' not in engine]
    if not unknown:
        return rig, {}
    shutil.copytree(rig, folder)
    dropped = {}
    for path in sorted(folder.rglob("*.jbeam")):
        text = path.read_text()
        for field in unknown:
            text, n = re.subn(rf',\s*"{field}"\s*:\s*true', "", text)
            dropped[field] = dropped.get(field, 0) + n
            if f'"{field}"' in text:
                raise ValueError(f"cannot take {field} out of {path.name}")
        path.write_text(text)
    return folder, {k: n for k, n in dropped.items() if n}


def shipped(results):
    """The candidate's own car, new fields and all, against the limits that need no base.

    How far a cover's paint stretches is printed only: this maximum counts triangles over a tear,
    which `kit_bumper` tells apart and limits.
    """
    issues = []
    for seed in range(8):
        row, _ = read_case(results, "kit_midsize", seed)
        case = f"shipped kit_midsize-{seed}"
        if not row["stock_settings"]:
            issues.append(f"{case} wrong default wall settings")
        issues.extend(depth_limit(case, row))
        if seed == 0:
            print(f'{case} lens {row["lens_mm"]:.3f} mm, cover {row["stretch"]:.3f}x, tears included')
            if row["lens_mm"] > LENS_MM:
                issues.append(f'{case} lens {row["lens_mm"]:.3f} mm')
    return issues


def compare(before, after, pairs=PAIRS):
    issues = []
    for model in WALL + pairs:
        peaks = [0., 0.]
        identical = 0
        for seed in range(8):
            old, a = read_case(before, model, seed)
            new, b = read_case(after, model, seed)
            case = f"{model}-{seed}"
            for i, run in enumerate((old, new)):
                peaks[i] = max(peaks[i], run["depth_mm"])
            if model in WALL:
                # Production main predates the Kit wall policy. Both modes
                # must match across revisions and the actual candidate
                # default must be the protected run, with no test override.
                was_stock = old.pop("stock_settings")
                is_stock = new.pop("stock_settings")
                if is_stock != (model != "kit_unguarded") or (model == "sedan" and not was_stock):
                    issues.append(f"{case} wrong default wall settings")
                if a == b and old == new:
                    identical += 1
                else:
                    issues.append(f"{case} changed same-car trace or measurements")
                if model == "kit_unguarded":
                    continue  # Negative control. Its actual trace still has to match.
                issues.extend(depth_limit(case, new))
                if model == "kit_midsize":
                    alternate, _ = read_case(before, "kit_unguarded", seed)
                    if was_stock == alternate["stock_settings"]:
                        issues.append(f"{case} missing unique production default")
                    production, _ = read_case(before, "sedan", seed)
                    if max(0, new["depth_mm"]) > max(0, production["depth_mm"]):
                        issues.append(f'{case} default penetration {max(0, production["depth_mm"]):.3f}'
                                      f' -> {new["depth_mm"]:.3f} mm')
                    if seed == 0 and (new["lens_mm"] > LENS_MM or not 0 < new["stretch"] <= 1.6):
                        issues.append(f'{case} lens {new["lens_mm"]:.3f} mm, cover {new["stretch"]:.3f}x')
            else:
                # Hard failures always block. A pre-existing visual miss (e.g.
                # ball100) is reported separately. Any worsening still blocks.
                if (new["crossings"] or new["unresolved"] or new["energy_j"] > .001
                        or new["dp"] >= .01 or new["dl"] >= 2):
                    issues.append(f"{case} outside continuous-contact limits {new}")
                if new["energy_j"] < old["energy_j"]:
                    issues.append(f'{case} response KE removed {-old["energy_j"]:.6g}'
                                  f' -> {-new["energy_j"]:.6g} J')
                # Position response, as in continuous_contact::energy. A
                # decrease in CCD kinetic energy can hide added beam energy.
                # Compare each direction separately so a sign flip can't
                # trade artificial heating against artificial damping.
                if new["initial_ke_j"] != old["initial_ke_j"]:
                    issues.append(f'{case} initial kinetic energy changed '
                                  f'{old["initial_ke_j"]} -> {new["initial_ke_j"]} J')
                for sign, action, limit in ((1, "added", .001), (-1, "removed", .01)):
                    prior, current = (max(0., sign * r["contact_de_j"]) / r["initial_ke_j"]
                                      for r in (old, new))
                    detail = f"{case} contact mechanical energy {action} {prior:.6%} -> {current:.6%}"
                    if current > prior:
                        issues.append(detail)
                    elif current > limit:
                        print(f"EXISTING {detail}, limit {limit:.2%}")
                for k, limit in (("depth_mm", 70), ("late_mm", 30), ("over_ms", 200)):
                    if new[k] > old[k]:
                        issues.append(f"{case} {k} {old[k]:.6g} -> {new[k]:.6g}")
                    elif new[k] > limit:
                        print(f"EXISTING {case} {k} {old[k]:.6g} -> {new[k]:.6g}, limit {limit}")
        detail = f", {identical}/8 identical sampled states and measurements" if model in WALL else ""
        print(f"{model} peak penetration {peaks[0]:.3f} -> {peaks[1]:.3f} mm{detail}")
    return issues


def stage(ref, directory):
    sha = subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options",
                                   ref + "^{commit}"], cwd=ENGINE, text=True).strip()
    print(f"{ref} {sha}", flush=True)
    directory.mkdir()
    archive = directory / "source.tar"
    subprocess.run(["git", "archive", "-o", archive, sha, "engine"], cwd=ENGINE.parent, check=True)
    subprocess.run(["tar", "-xf", archive, "-C", directory], check=True)
    archive.unlink()
    tree = directory / "engine"
    probe = tree / "crates/engine-softbody-authoring/tests/production_wall.rs"
    shutil.copyfile(Path(__file__).with_suffix(".rs"), probe)
    launch = probe.parent / "production_launch"
    launch.mkdir()
    shutil.copyfile(ENGINE / "crates/engine-softbody-authoring/tests/stock_kit/identity.rs", launch / "identity.rs")
    shutil.copyfile(ENGINE / "crates/engine-softbody-authoring/tests/stock_kit/launch.rs", launch / "mod.rs")
    shutil.copyfile(ENGINE / "crates/engine-softbody-authoring/tests/sedan_crush/poses.rs", launch / "poses.rs")
    shutil.copyfile(ENGINE / "crates/engine-softbody-authoring/tests/continuous_backs_apart/historical_launch.rs",
                    launch / "generated.rs")
    return tree, sha[:9]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/main")
    parser.add_argument("--candidate", default="HEAD")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--wall-only", action="store_true", help="omit the 88 legacy crash approaches")
    scope.add_argument("--pr", action="store_true", help="half-wall and all eight offset100 approaches")
    scope.add_argument("--reverse-only", action="store_true", help="four long impacts with powered withdrawal")
    scope.add_argument("--velocity-only", action="store_true", help="just the two V8 openings")
    parser.add_argument("--review", type=Path, help="save both standalone V8 HTML replays here")
    parser.add_argument("--paint", action="store_true", help="also package the weighted Kit body with --review")
    args = parser.parse_args()
    if args.paint and not args.review:
        parser.error("--paint needs --review DIR")
    if (args.wall_only or args.reverse_only) and args.review:
        parser.error("--review needs the velocity test")
    pairs = () if args.wall_only or args.velocity_only or args.reverse_only else PR_PAIRS if args.pr else PAIRS
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ("DAT_", "BARS_", "FE_", "RIG_", "KIT_", "RUBBLE_", "CC_", "CONTACT_", "CARGO_TARGET_DIR"))}
    out = ENGINE / "out"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp)
        base, old = stage(args.base, root / "base")
        candidate, new = stage(args.candidate, root / "candidate")
        rig = root / "kit_midsize_new"
        subprocess.run(["cargo", "run", "--locked", "--release", "-p", "engine-softbody-lab",
                        "--example", "vehicle_gen_rig", "--", "kit_midsize", "--out", rig],
                       cwd=candidate, env=env, check=True)
        stock_vehicle.verify(rig)
        if args.pr:
            # Reuse the PR's actual default export. A trial with forced mirrors
            # can pass these controls even when the shipped drawing is door-bound.
            import kit_mounts
            recording = root / "mirrors"
            subprocess.run(["cargo", "test", "--locked", "--release", "--no-default-features",
                            "-p", "engine-softbody-authoring", "--test", "kit_mirror",
                            "--test", "kit_mounts", "--", "--ignored", "--nocapture"],
                           cwd=candidate, check=True,
                           env=dict(env, KIT_CORNER_RIG=str(rig), RUBBLE_LAB_OUT=str(recording)))
            kit_mounts.render(recording)
        if args.review:
            env["CONTACT_REPLAY"] = "1"
        both, dropped = shared_car(rig, base, root / "shared" / rig.name)
        runs = [(base, base.parent / "results", both), (candidate, candidate.parent / "results", both)]
        for field, n in dropped.items():
            print(f"{old} does not know {field}: compared without it ({n} beams)", flush=True)
        if dropped and not args.velocity_only and not args.reverse_only:
            runs.append((candidate, root / "shipped", rig))
        for tree, dest, car in runs:
            dest.mkdir()
            cmd = ["cargo", "test", "--release", "--no-default-features",
                   "-p", "engine-softbody-authoring", "--test", "production_wall"]
            if (tree / "Cargo.lock").exists():
                cmd.append("--locked")
            else:
                # Older main did not track the workspace lock. Keep compatible
                # versions from the candidate and let Cargo reconcile manifests.
                shutil.copyfile(candidate / "Cargo.lock", tree / "Cargo.lock")
            # Each pair already spawns eight independent CPU workers.
            cmd.extend(["--", "--test-threads=1"])
            if car != both:
                cmd.extend(["--exact", "production_wall"])
            elif args.reverse_only:
                cmd.extend(["--exact", "production_reverse"])
            elif args.velocity_only:
                cmd.extend(["--exact", "production_velocity"])
            elif pairs != PAIRS:
                cmd.extend(["--exact", "production_wall", *pairs])
                if not args.wall_only:
                    cmd.append("production_velocity")
            subprocess.run(cmd, cwd=tree, check=True,
                           env=dict(env, DAT_ENERGY="1", KIT_CORNER_RIG=str(car), WALL_OUTPUT=str(dest)))
        roots = (base.parent / "results", candidate.parent / "results")
        issues = [] if args.velocity_only or args.reverse_only else compare(*roots, pairs)
        if (root / "shipped").exists():
            issues.extend(shipped(root / "shipped"))
        if not args.wall_only and not args.reverse_only:
            issues.extend(contact_review.compare(*roots))
        if args.reverse_only or pairs == PAIRS:
            issues.extend(contact_review.compare_reverse(*roots))
        if args.review:
            for model in contact_review.MODELS:
                contact_review.write_review(roots, (old, new), args.review, model)
        if args.paint:
            skin = root / "skin"
            subprocess.run(["cargo", "test", "--locked", "--release", "--no-default-features",
                            "-p", "engine-softbody-authoring", "--test", "sedan_flex",
                            "export_kit_skin", "--", "--ignored", "--exact", "--nocapture"],
                           cwd=candidate, check=True,
                           env=dict(env, KIT_CORNER_RIG=str(rig), RUBBLE_LAB_OUT=str(skin)))
            for directory, side, sha in zip(roots, ("base", "candidate"), (old, new)):
                contact_review.paint(directory, skin, args.review / side / "index.html", f"{side} · {sha}")
    for issue in issues:
        print("HOLD", issue)
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
