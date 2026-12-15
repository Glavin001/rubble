#!/usr/bin/env python3
"""Inspect a Vehicle Kit export. From engine/ run
python3 tools/vehicle-kit/audit.py out/check --build kit_midsize
python3 tools/vehicle-kit/audit.py out/check --part fender_l

Reads only the kit emitter's explicit JSON rows. This is a static account of
assembly and release paths. Runtime constraints and crash outcomes need tests.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rig_files(root):
    # The manifest excludes old files left over from regenerating in place.
    rig = {}
    for filename in read(root / "files.json"):
        if filename.endswith(".jbeam"):
            for name, part in read(root / filename).items():
                if name in rig:
                    raise ValueError(f"Repeated part {name}")
                rig[name] = part
    return rig


def inspect(model, report, rig):
    car = report["car"]
    if model["name"] != car or car not in rig:
        raise ValueError("Mismatched model, reduction report or rig")
    prefix = car + "_"
    hosts, nodes, mounts, meshes = {}, {}, {}, {}
    yields = defaultdict(set)
    findings = []

    def review(code, subject, owner, detail):
        findings.append(dict(code=code, subject=subject, owner=owner, detail=detail))

    def rows(section):
        for key, data in sorted(rig.items()):
            # gen2::export emits section defaults before inner walls and
            # grouped faces. Zero air load leaves collision enabled. Defaults
            # belong to this part only. Reject unknown directives that might
            # change which rows count as collision geometry.
            defaults = {}
            for row in data.get(section, [])[1:]:
                if section == "triangles" and isinstance(row, dict):
                    if not row or row.keys() - {"dragCoef", "liftCoef", "breakGroup"}:
                        raise ValueError(f"Unexpected triangle defaults in {key}.{section}")
                    defaults.update(row)
                    continue
                if not isinstance(row, list):
                    raise ValueError(f"Expected explicit kit rows in {key}.{section}")
                if section == "triangles":
                    yield key.removeprefix(prefix), (row, defaults.get("dragCoef") == 0 and defaults.get("liftCoef") == 0)
                else:
                    yield key.removeprefix(prefix), row

    for host, (name, x, y, z, props) in rows("nodes"):
        if name in nodes:
            raise ValueError(f"Duplicate node {name}")
        nodes[name] = dict(host=host, xyz=[x, y, z])
        part = hosts.setdefault(host, dict(
            nodes=0, collidable=0, triangles=0, airless_triangles=0, internal=0, internal_breakable=0,
            internal_expansion_breaks=0, expansion_limits=[], mounts=[], supports=0, fixed_links=[]))
        part["nodes"] += 1
        part["collidable"] += int(props["collision"])
    if not nodes:
        raise ValueError("Empty physical rig")
    for _, (name, groups, *_) in rows("flexbodies"):
        meshes.setdefault(name, set()).update(g.removeprefix(prefix) for g in groups)
    for _, ((a, b, c, *_), airless) in rows("triangles"):
        groups = {nodes[n]["host"] for n in (a, b, c)}
        if len(groups) == 1:
            host = hosts[groups.pop()]
            host["triangles"] += 1
            host["airless_triangles"] += int(airless)
        else:
            review("shared_triangle", f"{a}/{b}/{c}", "skin", f"Spans {sorted(groups)}. Check retirement on release.")

    # Track source mounting sites separately since some beam groups (e.g. hubs)
    # are created by the running gear after the hardware pass.
    sites = {s["name"]: s for s in report["sites"]}
    damage = defaultdict(int)
    edges, followers = {}, []
    beams = 0
    for _, (a, b, props) in rows("beams"):
        beams += 1
        ha, hb = nodes[a]["host"], nodes[b]["host"]
        group = props.get("breakGroup")
        ruptures = props.get("rubbleBreakAtExpansion", False)
        if ruptures is not False:
            limit = props.get("deformLimitExpansion")
            if (ruptures is not True or props["beamType"] != "|NORMAL"
                    or type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0):
                raise ValueError(f"Invalid expansion failure rule on {a}/{b}")
        finite = props["beamStrength"] != "FLT_MAX" or ruptures
        if props.get("deformGroup"):
            damage[props["deformGroup"]] += 1
        if group and ruptures and ha == hb:
            if props.get("breakGroupType", 0) == 1:
                groups = [group] if isinstance(group, str) else group
                if (not isinstance(groups, list) or not 1 <= len(groups) <= 3
                        or any(not isinstance(g, str) or not g for g in groups)
                        or len(set(groups)) != len(groups)):
                    raise ValueError(f"Expected 1..3 distinct sheet sites on {a}/{b}")
                followers.append((ha, a, b, groups))
            else:
                if not isinstance(group, str) or group in edges:
                    raise ValueError(f"Invalid or duplicate sheet site on {a}/{b}")
                edges[group] = ha
                hosts[ha].setdefault("sheet_sites", {})[group] = [a, b]
        elif group:
            mount = mounts.setdefault(group, dict(site=sites.get(group), links=[]))
            mount["links"].append(dict(a=a, b=b, break_n=props["beamStrength"]))
        if ha == hb:
            hosts[ha]["internal"] += 1
            hosts[ha]["internal_breakable"] += int(finite)
            if ruptures:
                hosts[ha]["internal_expansion_breaks"] += 1
                hosts[ha]["expansion_limits"].append(limit)
            if isinstance(props.get("beamDeform"), (int, float)):
                yields[ha].add(props["beamDeform"])
            continue
        for h in (hosts[ha], hosts[hb]):
            if props["beamType"] == "|SUPPORT":
                h["supports"] += 1
            elif group:
                if group not in h["mounts"]:
                    h["mounts"].append(group)
            elif not finite:
                h["fixed_links"].append([a, b])
    for ha, a, b, groups in followers:
        for g in groups:
            if edges.get(g) != ha:
                raise ValueError(f"Missing local sheet site {g} on {a}/{b}")
        hosts[ha].setdefault("sheet_ties", []).append(dict(a=a, b=b, follows=groups))
    if edges.keys() & mounts.keys():
        raise ValueError("Sheet sites and mounts must have distinct groups")
    for name, h in hosts.items():
        h["expansion_limits"] = sorted(set(h["expansion_limits"]))
        h["internal_yield_n"] = sorted(yields[name])
        if h["mounts"] and h["fixed_links"]:
            review("fixed_link", name, "hardware", "Ungrouped unbreakable links remain across a mounted boundary.")
        if h["mounts"] and not h["triangles"] and h["collidable"]:
            review("node_contact", name, "skin", "Collidable nodes but no own triangles. Test contact after separation.")
    for name in sites.keys() - mounts.keys():
        review("missing_site", name, "hardware", "Reduction site has no emitted break group.")
    for name, mount in mounts.items():
        # Kit lateral coordinates are centered at x=0. A central bracket may
        # legitimately span both sides, so this is a review cue, not a failure.
        xs = [(nodes[e["a"]]["xyz"][0], nodes[e["b"]]["xyz"][0]) for e in mount["links"]]
        left = sum(min(pair) > 0 for pair in xs)
        right = sum(max(pair) < 0 for pair in xs)
        if left and right and left + right == len(xs):
            review("opposite_sides", name, "hardware",
                   f"{left} left and {right} right links share a release signal. Check site and mirror assignment.")
    decisions = {d["id"]: d for d in report["decisions"]}
    parts = {}
    for p in model["parts"]:
        d = decisions[p["id"]]
        name = p["name"]
        if name != d["name"] or name in parts:
            raise ValueError(f"Ambiguous or mismatched source part {name}")
        visual = sorted(meshes.get(name, []))
        if visual and d["host"] in hosts and visual != [d["host"]]:
            review("visual_owner", name, "kit_car", f'Physical host {d["host"]}, visual groups {visual}. Inspect bindings after release.')
        parts[name] = dict(host=d["host"], reason=d["reason"], classification=d["class"],
                           material=p["material"], thickness_m=p["thickness_m"], kg=d["kg"],
                           visual_groups=visual, joins=[])
    shared = Counter()
    for join in model["joins"]:
        a, b = (decisions[join[k]]["name"] for k in ("a", "b"))
        for x, y in ((a, b), (b, a)):
            parts[x]["joins"].append(dict(other=y, kind=join["kind"], count=join["count"]))
        if (join["kind"] in ("rigid_body", "joint", "extra_nodes")
                and parts[a]["host"] == parts[b]["host"] in hosts):
            shared[tuple(sorted((a, b))) + (join["kind"],)] += join["count"]
    for (a, b, kind), count in shared.items():
        review("shared_host", f"{a} / {b}", "classify",
               f'{kind} × {count} within {parts[a]["host"]}. Check whether independent motion is intended.')
    return dict(version=1, car=car, beams=beams, nodes=nodes, hosts=hosts, parts=parts,
                source_joins=len(model["joins"]), mesh_groups={k: sorted(v) for k, v in meshes.items()},
                mounts=mounts, damage_groups=dict(damage), mass=report["mass"],
                findings=sorted(findings, key=lambda f: (f["code"], f["subject"])))


def explain(data, part):
    p = data["parts"][part]
    host = data["hosts"].get(p["host"])
    assembly = None
    if host:
        assembly = dict(host)
        assembly["distinct_yield_count"] = len(assembly.pop("internal_yield_n"))
    return dict(part=part, source=p, assembly=assembly,
                findings=[f for f in data["findings"] if part in f["subject"].split(" / ")
                          or f["subject"] in [p["host"], *data["hosts"].get(p["host"], {}).get("mounts", [])]])


def check_hosts(data, a, b):
    x, y = (data["parts"][name]["host"] for name in (a, b))
    if x == y or not all(h in data["hosts"] for h in (x, y)):
        return f"Distinct physical hosts required for {a} ({x}) and {b} ({y})"


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("root", type=Path, help="local output directory for vehicle_gen_rig --audit")
    cli.add_argument("--build", metavar="DESIGN", help="regenerate this kit design first")
    cli.add_argument("--part", help="print one source part and its physical host as JSON")
    cli.add_argument("--separate", nargs=2, metavar=("PART", "CARRIER"), action="append", default=[],
                     help="require distinct populated hosts for these source parts (repeatable)")
    cli.add_argument("--baseline", type=Path, help="prior audit.json, exit 1 on new review items")
    args = cli.parse_args()
    root = args.root.resolve()
    folder = root / "audit"
    if args.build:
        if args.build.startswith("-"):
            cli.error("Expected a kit design name")
        subprocess.run(["cargo", "run", "--profile", "fast", "-p", "engine-softbody-lab",
                        "--example", "vehicle_gen_rig", "--", args.build, "--audit", "--out", str(root)],
                       cwd=Path(__file__).resolve().parents[2], check=True, stdout=sys.stderr, timeout=300)
    data = inspect(read(folder / "model.json"), read(folder / "reduce_report.json"), rig_files(root))
    errors = [msg for a, b in args.separate if (msg := check_hosts(data, a, b))]
    if args.baseline:
        if args.baseline.resolve() == folder / "audit.json":
            cli.error("Save the baseline outside the current report before comparing")
        old = read(args.baseline)
        if old["version"] != data["version"] or old["car"] != data["car"]:
            cli.error("Baseline vehicle or audit version differs")
        def ids(report):
            return {(f["code"], f["subject"]) for f in report["findings"]}
        for code, name in sorted(ids(data) - ids(old)):
            errors.append(f"New {code} on {name}")
        for code, name in sorted(ids(old) - ids(data)):
            print(f"No longer flagged: {code} on {name}", file=sys.stderr)
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True)
    template = Path(__file__).with_name("audit.html").read_text(encoding="utf-8")
    (folder / "index.html").write_text(template.replace("/*REPORT*/", encoded.replace("<", r"\u003c")), encoding="utf-8")
    (folder / "audit.json").write_text(encoded + "\n", encoding="utf-8")
    if args.part:
        print(json.dumps(explain(data, args.part), indent=2))
    else:
        print(f"{data['car']} · {len(data['parts'])} source parts · {len(data['hosts'])} populated groups · "
              f"{len(data['nodes'])} nodes · {data['beams']} beams")
        for code, n in sorted(Counter(f['code'] for f in data['findings']).items()):
            print(f"Review {code} × {n}")
        print(folder / "index.html")
        print(folder / "audit.json")
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        print(f"Kit audit could not run: {error}", file=sys.stderr)
        sys.exit(2)
