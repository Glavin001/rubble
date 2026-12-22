"""Plan independent CPU assignments from roadmap runs. No release credit."""
import argparse
from collections import Counter
import json
from pathlib import Path

from cpu import ENGINE, controls
from dependencies import current_task, graph
from replays import status
from roadmap import NEEDS_ORACLE, SCENES, scene_name


def observations(folders, rows, baseline=None):
    # A fresh run replaces a complete row, including failing or missing
    # checks. Never mix individual passes from two attempts at one row.
    previous = observations([baseline], rows) if baseline else {}
    states = {}
    for folder in folders:
        report = json.loads((folder / "results.json").read_text())
        revision, selection, *changes = (folder / "revision.txt").read_text().splitlines()
        if set(selection.split()) != set(report):
            raise ValueError(f"incomplete selection in {folder}")
        for row, checks in report.items():
            if row not in rows or row in states:
                raise ValueError(f"unknown or duplicate row {row} in {folder}")
            if not checks or any(c["status"] not in {"ERROR","FAIL","UNVERIFIED","MISSING","PASS"} for c in checks):
                raise ValueError(f"bad observations for {row}")
            expected = {(label+".log", name) for _,name,label,_ in controls(row)}
            observed = {(c.get("log"), c["test"]) for c in checks}
            result = status(checks)
            if not expected <= observed or (result == "PASS" and
                    (row in NEEDS_ORACLE or row not in SCENES or (None,scene_name(row)) not in observed)):
                result = "RERUN"
            states[row] = result
        print(folder.name, revision[:10], "dirty" if changes else "clean", selection)
    return previous | states


def plan(incoming, states):
    """Carry an open dependency through even a successful local scene."""
    memo = {}

    def gates(row):
        if row not in memo:
            pending = set().union(*(gates(p) for p in incoming[row]))
            memo[row] = pending or ({row} if states.get(row) != "PASS" else set())
        return memo[row]

    groups = {"Parallel CPU work": [], "Waiting on evidence": [], "CPU scene passed": []}
    for rank, row in enumerate(incoming, 1):
        blockers = [p for p in incoming if p != row and p in gates(row)]
        local = states.get(row, "UNRUN")
        if blockers:
            group, action = "Waiting on evidence", ", ".join(blockers)
        elif local == "PASS":
            group, action = "CPU scene passed", "Keep as a regression"
        else:
            group = "Parallel CPU work"
            action = {"UNVERIFIED":"Supply independent work prediction",
                      "MISSING":"Implement scene or measurement", "FAIL":"Investigate failed check",
                      "ERROR":"Repair execution"}.get(local, "Run current controls")
        groups[group].append((rank,row,local,action))
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+", help="disjoint roadmap output directories")
    parser.add_argument("--baseline", type=Path, help="use this run only for rows absent from the new selections")
    parser.add_argument("--html", type=Path, help="write a new linked assignment board")
    args = parser.parse_args()
    incoming, _ = graph((ENGINE.parent / "ROADMAP.md").read_text())
    states = observations(args.folders, incoming, args.baseline)
    print("Planning only · local results can span revisions and uncommitted changes")
    print(dict(Counter(states.values())))
    print("\nIndependent assignment from ROADMAP.md\n" + current_task()[1])
    groups = plan(incoming, states)
    if args.html:
        from queue_page import write
        sources = ([args.baseline] if args.baseline else []) + args.folders
        write(args.html, sources, groups)
        print(args.html.resolve().as_uri())
    for label, group in groups.items():
        print("\n"+label)
        for rank,row,local,next_step in group:
            print(f"{rank:2}  {row}  {local:7}  {next_step}")
    print("\nGet the brief with python3 -B engine/tools/acceptance/assignment.py ID")
