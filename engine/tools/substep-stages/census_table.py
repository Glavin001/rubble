#!/usr/bin/env python3
"""The census lines of a scenario-matrix log (explicit_replay's RUBBLE_STAGES_CENSUS or the
`streams` switch, docs/measurements/substep-stages.md) as markdown tables.

    python3 tools/substep-stages/census_table.py LOG [--sub N] [ROW ...]

Per row: substep N's launches (default 17, the second of window s16) in order, with the
module, workgroups, whether it did work, its time in sequence and alone, its writes and
its dependencies inside the substep (and on the substep before, in brackets), then the
substep's depth against its launches and its critical path against its sum.
"""
import re
import sys

args = sys.argv[1:]
log = args.pop(0)
sub = 17
if "--sub" in args:
    i = args.index("--sub")
    sub = int(args[i + 1])
    del args[i : i + 2]
rows = args

L = re.compile(
    r"^\[(?P<row>[\w]+)\]\s+census L(?P<i>\d+) s(?P<s>-?\d+) (?P<label>.*?) \[(?P<mod>[^\]]*)\] groups (?P<g>\S+) \| "
    r"seq (?P<seq>[\d.]+) alone (?P<alone>[\d.]+) twice (?P<twice>[\d.]+) zero (?P<zero>\S+) exact (?P<exact>\S+) reps2 (?P<reps2>\S+) us \| "
    r"level (?P<lv>\d+) sublevel (?P<slv>\d+) \| writes (?P<w>.*?) \| deps (?P<deps>.*)$"
)
S = re.compile(r"^\[(?P<row>[\w]+)\]\s+census substep s(?P<s>\d+): (?P<rest>.*)$")
by = {}
summ = {}
for line in open(log, errors="replace"):
    line = line.rstrip("\n")
    m = L.match(line)
    if m and int(m["s"]) == sub:
        # (A window's lines: the first window that holds this substep wins.)
        d = by.setdefault(m["row"], {})
        key = int(m["i"])
        d.setdefault("_first_i", key)
        if key < d["_first_i"]:
            continue
        d[key] = m.groupdict()
    m = S.match(line)
    if m and int(m["s"]) == sub:
        summ.setdefault(m["row"], m["rest"])

for row, d in by.items():
    if rows and row not in rows:
        continue
    items = sorted((k, v) for k, v in d.items() if k != "_first_i")
    first = {}
    for k, v in items:
        first.setdefault(v["i"], k)
    print(f"\n#### {row}, substep {sub}\n")
    print("| # | dispatch | module | workgroups | seq µs | alone µs | twice µs | zero µs | exact µs | writes | depends on (this substep; the one before) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    idx = {int(v["i"]): n for n, (k, v) in enumerate(items)}
    for n, (k, v) in enumerate(items):
        deps = []
        before = []
        for dd in v["deps"].split():
            if dd == "none":
                continue
            j, why = dd.split(":")
            j = int(j[1:])
            if j in idx:
                deps.append(f"{idx[j]}:{why}")
            else:
                before.append(why)
        wr = v["w"]
        wr = re.sub(r" \[\d+\.\.\d+\]", "", wr)
        bstr = f"; {len(before)} before" if before else ""
        g = v["g"]
        print(
            f"| {n} | {v['label'].replace('explicit ', '')} | {v['mod'].replace('explicit_beams_', '')} | {g}{'' if g not in ('0',) else ' (empty)'} | "
            f"{v['seq']} | {v['alone']} | {v['twice']} | {v['zero']} | {v['exact']} | {wr} | {' '.join(deps) or '-'}{bstr} |"
        )
    if row in summ:
        print(f"\n{summ[row]}")
