"""Print one v1 assignment, its synthetic record shape, or grade a local observation."""
import argparse
import inspect
import json
from pathlib import Path

from contracts import CHECKS
from cpu import ENGINE, controls
from dependencies import current_task, handoff
from evidence import COMPANIONS, grade
from roadmap import NEEDS_ORACLE, requirements


def brief(row):
    docs = (ENGINE / "docs/v1-acceptance.md").read_text()
    def description(heading):
        section = docs.split("## " + heading + "\n")[1].split("\n## ")[0]
        match, = [line for line in section.splitlines() if line.startswith(f"| {row} |")]
        return match.split("|")[-2].strip()
    companion_rule = description("Generate a contributor brief")
    criterion = description("Scope of each executable check")
    primary, companion = CHECKS[row], COMPANIONS[row]
    fields = list(inspect.signature(companion).parameters)[1:]
    names = [f"{label}  {name}" for _,name,label,_ in controls(row)]
    focus, task = current_task()
    return "\n".join([
        *([task, "", "Full integration requirements"] if row == focus else []),
        f"{row} · {requirements()[row]}",
        f"Criteria and evidence · engine/docs/v1-evidence.md#{row.lower()}",
        handoff(row),
        criterion,
        f"Primary     {primary.__name__}{inspect.signature(primary)}",
        f"Companion   {companion.__name__}({', '.join(fields)})",
        companion_rule,
        "CPU controls", *(names or ["No selected component control"]),
        f"python3 -B engine/tools/acceptance/roadmap.py {row}",
        "Start with engine/docs/destruction-validation.md#cpu-workflow.",
        "Name the player consequence, P0–P3, failure, independent prediction and justified error bound.",
        "Freeze a counterexample, command and stop condition. Rerun the integrated default against main.",
        *(["UNVERIFIED · needs independent work prediction · "+NEEDS_ORACLE[row]] if row in NEEDS_ORACLE else []),
        "FAIL · reproduce the recorded failure and preserve all controls.",
        "MISSING · build the experiment first. ERROR · repair the measurement.",
        "Freeze the fixture, units, resolution, observation window and held-out case before implementation.",
        "Return the raw trace, measured comparison, controls and first failing step.",
        "See engine/docs/v1-acceptance.md for the independent review and stopping rules."
    ])


def example(row):
    # Never imported by the actual acceptance runner.
    from test_contracts import trials
    from test_evidence import companions
    return dict(primary=next(p for key,p,_ in trials() if key == row),
                companion=next(c for key,c,_,_ in companions() if key == row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row", choices=CHECKS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--example", action="store_true", help="invented data for development only")
    group.add_argument("--check", type=Path, help="check a record locally without release credit")
    args = parser.parse_args()
    if args.example:
        print(json.dumps(example(args.row)))
    elif args.check:
        try:
            grade(args.row, **json.loads(args.check.read_text()))
        except (OSError, TypeError, ValueError) as e:
            parser.exit(1, f"Invalid or failing observation · {e}\n")
        print("Both local comparisons satisfied. No provenance or release credit.")
    else:
        print(brief(args.row))
