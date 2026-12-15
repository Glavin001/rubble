"""Inspect physical mirrors in a single 0.8 s Chrome kit-review capture.

From engine/ with NumPy:
  python3 -I tools/vehicle-kit/impact/detail/mirror_assembly.py RIG REVIEW corner50 frontal56
  python3 -I tools/vehicle-kit/impact/detail/mirror_assembly.py RIG REVIEW corner50 --json --require-release --intact R
  python3 -I tools/vehicle-kit/impact/detail/mirror_assembly.py RIG REVIEW frontal56 --intact both
  python3 -I tools/vehicle-kit/impact/detail/mirror_assembly.py RIG REVIEW clip50 clipR50 half108 --require-fold

Use KIT_CONTINUOUS=1 KIT_NODE_TRACE=1 KIT_WALL_CONTACT=1 with kit-review.sh.
Pass --ordinary for the matching control. All time labels start at launch.
The contact check samples vertices, not full triangles or swept volumes.
The packed paint assumes an uncut mirror. This does not measure energy or contact force.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import runpy

import numpy as np

post = runpy.run_path(str(Path(__file__).with_name("mirror.py")))
prep = post["prep"]
skin = prep["skin"]


def read(file):
    return json.loads(file.read_text())


def pieces(frame, count):
    """Zero identifies the main tensile component. Fragments may contain a door and mirror together."""
    retention = frame["retention"]
    fragments = retention.get("fragments", [])
    if (retention["bridgingTriangles"]
            or abs(sum(p["kg"] for p in fragments) - retention["outsideMainKg"]) > .001
            or fragments and not math.isclose(retention["sampledAtS"], frame["t"], abs_tol=1e-6)):
        raise ValueError("Stale or inconsistent fragment evidence")
    labels = np.zeros(count, dtype=int)
    for fragment in fragments:
        ids = fragment["nodeIds"]
        if (not ids or len(set(ids)) != len(ids) or len(ids) != fragment["nodes"]
                or ids[0] != fragment["firstNode"]
                or any(type(i) is not int or not 0 <= i < count or labels[i] for i in ids)):
            raise ValueError("Invalid fragment membership")
        labels[ids] = ids[0] + 1
    return labels


def hardware(parts, local):
    """Only named tensile groups can be observed via ReleaseMonitor. Never count push-only stops."""
    groups = Counter()
    anchors = set()
    untracked = 0
    for part in parts:
        for a, b, props in part.get("beams", [])[1:]:
            if ((a in local) == (b in local)) or props["beamType"] == "|SUPPORT":
                continue
            anchors.add(b if a in local else a)
            name = props.get("breakGroup")
            if isinstance(name, str) and name:
                groups[name] += 1
            else:
                untracked += 1
    return dict(groups), untracked, anchors


def remaining(groups, frame):
    damaged = {s["name"]: s for s in frame["retention"]["damaged"]}
    live = groups.copy()
    for name in groups.keys() & damaged.keys():
        site = damaged[name]
        if site["total"] != groups[name] or not 0 <= site["broken"] <= site["total"]:
            raise ValueError(f"Ambiguous release group {name}")
        live[name] -= site["broken"]
    return live


def relative_motion(nodes, door, axis, housing):
    """Fit local door motion first. Positive angle means right-handed about the rest axis.

    This measures projected swing of the housing, not a joint limit. Door
    deformation and mounting compliance can contribute. Report fit and
    axis displacement alongside the angle and exclude free-flight rotation.
    """
    current = nodes[:, door]
    rotation, offset = prep["fit"](current, current[:1])
    aligned = nodes @ rotation + offset
    errors = aligned[:, door] - current[:1]
    rms = np.sqrt(np.mean(np.sum(errors**2, axis=-1), axis=1))
    pivot = aligned[:, axis].mean(axis=1)
    normal = aligned[0, axis[1]] - aligned[0, axis[0]]
    if np.linalg.norm(normal) < 1e-6 or np.linalg.matrix_rank(current[0] - current[0].mean(axis=0)) < 2:
        raise ValueError("Degenerate mirror pivot or door reference")
    normal /= np.linalg.norm(normal)
    arm = aligned[:, housing].mean(axis=1) - pivot
    planar = arm - (arm @ normal)[:, None] * normal
    angle = np.degrees(np.arctan2(np.cross(planar[0], planar) @ normal, planar @ planar[0]))
    if np.linalg.norm(planar[0]) < 1e-6:
        raise ValueError("Degenerate housing arm")
    return rms, np.linalg.norm(pivot - pivot[0], axis=1), angle


def overlap(points, center, ids=None):
    if center is None or not points.shape[1]:
        return None
    depths = post["signed_depth"](points[1:], center)
    frame, point = np.unravel_index(np.argmax(depths), depths.shape)
    return dict(samples=int((depths.max(axis=1) > 0).sum()), peak_mm=float(max(0., depths.max()) * 1000),
                peak_sample=int(frame + 1) if depths.max() > 0 else None,
                witness=(int(point) if ids is None else ids[point]) if depths.max() > 0 else None,
                # Positive inside. Outside, the most violated plane is a lower bound on distance.
                max_plane_depth_mm=(1000 * depths.max(axis=1)).tolist())


def live_faces(sample, count):
    mask = sample["collisionFaces"]
    if len(mask) % 3 or any(type(i) is not int or not 0 <= i < count for i in mask):
        raise ValueError("Bad collision face mask")
    return [set(mask[i:i+3]) for i in range(0, len(mask), 3)]


def side_report(side, base, parts, rows, rest, nodes, frames, components, faces, center):
    index = {row[0]: i for i, row in enumerate(rows)}
    mesh = "mirror_" + side
    part = parts.get("kit_midsize_" + mesh.lower())
    local = [r[0] for r in part["nodes"][1:]] if part else []
    physical = [index[n] for n in local]
    colliders = [i for i in physical if rows[i][-1]["collision"]]
    door = [index[r[0]] for r in parts["kit_midsize_door_F" + side]["nodes"][1:]]
    material, positions, _ = prep["view"]["primitives"](base.with_suffix(".glb"), mesh)[0]
    binding = base.with_suffix(".rskin")
    all_layers = skin["hood_skin"](binding, index, mesh)
    packed = all_layers[:len(positions)]
    if material != "paint" or not positions or len(packed) != len(positions):
        raise ValueError("Expected packed mirror housing as first painted primitive")

    def check_host(name, layers, host):
        owners = {i for weights, _ in layers for i, a, u, v in weights if a or u or v}
        if not owners or not owners.issubset(host):
            raise ValueError(f"{name} follows nodes outside its host")

    check_host(mesh, all_layers, physical or door)
    if physical:
        pad = "mirror_base_F" + side
        check_host(pad, skin["hood_skin"](binding, index, pad), door)
    if np.linalg.norm(prep["draw"](rest[None], packed)[0] - positions, axis=1).max() >= .0001:
        raise ValueError(f"{mesh} rest paint disagrees with skin")
    paint = prep["draw"](nodes, packed)
    # A detached mirror can travel metres without changing shape. Remove
    # translation and rotation before measuring any local surface distortion.
    rot, shift = prep["fit"](paint, paint[:1])
    residual = np.linalg.norm(paint @ rot + shift - paint[:1], axis=-1)
    result = dict(nodes=len(physical), collidable=len(colliders), paint_vertices=len(positions),
                  peak_paint_residual_mm=float(1000 * residual.max()),
                  paint_post=overlap(paint, center),
                  node_post=overlap(nodes[:, colliders], center, [rows[i][0] for i in colliders]))
    if not physical:
        return result

    groups, unknown, carriers = hardware(parts.values(), set(local))
    axis = [index["m" + side.lower() + str(i)] for i in range(2)]
    housing = [i for i in physical if i not in axis]
    if not set(axis).issubset(physical) or not housing:
        raise ValueError(f"Missing {mesh} axis or housing")
    # Test the actual door hardpoints, including internal braces.
    anchors = sorted(index[name] for name in carriers)
    if len(anchors) < 3 or not set(anchors).issubset(door):
        raise ValueError("Expected three or more door anchors")
    rms, travel, angle = relative_motion(nodes, anchors, axis, housing)
    history = []
    domain = set(physical)
    for i, (frame, labels) in enumerate(zip(frames, components), 1):
        detached = set(labels[housing]).isdisjoint(labels[door])
        whole = len(set(labels[physical])) == 1
        live = remaining(groups, frame)
        if whole and groups and not unknown and detached == any(live.values()):
            raise ValueError("Fragment evidence disagrees with mirror mount links")
        history.append(dict(sample=i, ms=frame["t"]*1000, detached_from_door=detached, whole=whole,
                            detached_nodes=int(np.count_nonzero(labels[physical])),
                            door_fit_mm=rms[i]*1000, pivot_shift_mm=travel[i]*1000,
                            paint_residual_mm=1000 * residual[i].max(),
                            live_faces=sum(face <= domain for face in faces[i]),
                            swing_deg=float(angle[i]) if whole and not detached else None,
                            remaining=live))
    result.update(mass_kg=sum(rows[i][-1]["nodeWeight"] for i in physical),
                  mount_links=groups, untracked_links=unknown, door_reference=[rows[i][0] for i in anchors],
                  first_mount_damage_ms=next((r["ms"] for r in history if r["remaining"] != groups), None),
                  first_separated_ms=next((r["ms"] for r in history if r["detached_from_door"]), None),
                  peak_attached_swing_deg=max((abs(r["swing_deg"]) for r in history if r["swing_deg"] is not None), default=None),
                  samples=history)
    return result


def inspect(root, folder, scene, continuous):
    files = read(root / "files.json")
    digest = prep["rig_digest"](root, files)
    parts = {key: value for f in files if f.endswith(".jbeam") for key, value in read(root / f).items()}
    rows = [row for _, part, *_ in parts["kit_midsize"]["slots"][1:] for row in parts[part]["nodes"][1:]]
    rest = np.array([(x, z, -y) for _, x, y, z, _ in rows])
    trace, video, stats = [read(folder / f"{scene}.{suffix}.json") for suffix in ("nodes", "trace", "stats")]
    options, _ = prep["validate"](scene, trace, video, stats, digest, len(rows), continuous)
    nodes = np.array([skin["positions"](p["n"], len(rows)) for p in trace["data"]])
    if not np.isfinite(nodes).all():
        raise ValueError("Nonfinite node sample")
    skin["check_rest"](rest, nodes[0])
    center = post["post_center"](nodes[0], trace["query"]) if options["crashKind"] == ["pole"] else None
    components = [pieces(frame, len(rows)) for frame in video["frames"]]
    faces = [live_faces(sample, len(rows)) for sample in trace["data"]]
    base = root / "kit_midsize/kit_midsize"
    sides = {s: side_report(s, base, parts, rows, rest, nodes, video["frames"], components, faces, center)
             for s in ("L", "R")}
    return dict(rigDigest=digest, query=trace["query"], schedule=stats["stats"]["continuousSchedule"], sides=sides)


def folded(side, result):
    """Sampled regression envelope for a clip or severe offset, not a calibrated hinge limit."""
    stem = "mirror_" + side.lower() + "_"
    links = result.get("mount_links", {})
    pins = (stem + "lower", stem + "upper")
    detent = stem + "detent"
    history = result.get("samples", [])
    return bool(history and links.get(detent) and not result["untracked_links"]
                and all(links.get(pin) for pin in pins)
                and all(sample["whole"] and not sample["detached_from_door"]
                        and sample["swing_deg"] is not None and abs(sample["swing_deg"]) < 90
                        and all(sample["remaining"][pin] == links[pin] for pin in pins)
                        for sample in history)
                and history[-1]["remaining"][detent] == 0
                and any(sample["remaining"][detent] == 0 and abs(sample["swing_deg"]) > 15
                        for sample in history))


def issues(scene, side, result, *, require_physical=False, require_release=False,
           require_fold=False, intact=None, fail_on_overlap=False):
    """Share the same per-side acceptance checks between CLI and baseline reports."""
    struck = side == ("R" if scene == "clipR50" else "L")
    if require_physical and not result["collidable"]:
        yield "no independent collider"
    if require_release and struck and result.get("first_separated_ms") is None:
        yield "housing never released"
    if require_fold and (struck or scene == "half108") and not folded(side, result):
        yield "expected retained fold"
    if intact in (side, "both") and (
            not result.get("mount_links") or result["untracked_links"]
            or result["first_mount_damage_ms"] is not None or result["first_separated_ms"] is not None):
        yield "control mounts missing or damaged"
    if fail_on_overlap and any(d and d["samples"] for d in (result["paint_post"], result["node_post"])):
        yield "sampled housing overlap with post"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rig", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("scenes", nargs="+", choices=["corner50", "corner90", "corner130", "frontal56", "half108",
                                                    "clip50", "clipR50", "miss50"])
    parser.add_argument("--ordinary", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--require-physical", action="store_true", help="Both mirrors need independent collidable nodes")
    parser.add_argument("--require-release", action="store_true", help="Struck housing must disconnect from door (left unless clipR50)")
    parser.add_argument("--require-fold", action="store_true",
                        help="Open the detent, keep both pins and swing 15–90 degrees on the clipped side or both sides of half108")
    parser.add_argument("--intact", choices=["L", "R", "both"], help="Control side(s) must keep all mount links")
    parser.add_argument("--fail-on-overlap", action="store_true", help="Any sampled housing paint or node inside post")
    args = parser.parse_args()
    if args.require_fold and (args.require_release or any(s not in ("clip50", "clipR50", "half108") for s in args.scenes)):
        parser.error("Fold checks require isolated clips or half108 and exclude release checks")
    if args.fail_on_overlap and any(s in ("frontal56", "half108") for s in args.scenes):
        parser.error("Post overlap requires post scenes")
    try:
        report = {s: inspect(args.rig, args.review, s, not args.ordinary) for s in args.scenes}
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, allow_nan=False))
    failed = False
    for scene, run in report.items():
        for side, r in run["sides"].items():
            paint, nodes = r["paint_post"], r["node_post"]
            if not args.json:
                print(scene, side, "colliders", r["collidable"], "first mount damage ms", r.get("first_mount_damage_ms"),
                      "release ms", r.get("first_separated_ms"),
                      "peak attached swing deg", r.get("peak_attached_swing_deg"),
                      "paint/node peak inside post mm", *(round(d["peak_mm"], 2) if d else None for d in (paint, nodes)))
            for reason in issues(scene, side, r, require_physical=args.require_physical,
                                 require_release=args.require_release, require_fold=args.require_fold,
                                 intact=args.intact, fail_on_overlap=args.fail_on_overlap):
                failed = True
                if not args.json:
                    print(scene, side, reason)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
