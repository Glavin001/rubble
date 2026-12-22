"""Pair two V6-34 recordings of the same two point launches on each door."""
import argparse
import json
from pathlib import Path


def strikes(folder):
    runs = json.loads((folder / "stock.json").read_text())
    for side in ("l", "r"):
        name = "glass_door_front_" + side
        run, = (r for r in runs if r["pane"] == name and not r["spring"] and not r["miss"])
        frames = run["frames"]
        if len(frames) != 181 or run["broken"] is not None:
            raise ValueError("expected an intact 90 ms point run")
        if any(len(f["particles"]) != 2 for f in frames):
            raise ValueError("expected two probes")
        if (run["axis"] != [1 if side == "l" else -1, 0, 0]
                or any(p["speed"] != -5 or abs(p["distance"]-d) > 1e-6
                       for p,d in zip(frames[0]["particles"], (.05,.4)))):
            raise ValueError("expected the standard two point launches")
        for i, p in ((32, 0), (180, 1)):
            if not frames[i]["sample"] or frames[i]["particles"][p]["outer_gap"] is None:
                raise ValueError("missing normal clearance sample")
        yield run


def paired(before, after):
    rows = list(zip(strikes(before), strikes(after), strict=True))
    for a, b in rows:
        if (any(a[k] != b[k] for k in ("axis", "origin", "target", "original", "pane"))
                or a["frames"][0]["particles"] != b["frames"][0]["particles"]):
            raise ValueError("pane or launch changed between recordings")
    return json.dumps(rows, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after", "out"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    raw = paired(args.before, args.after)
    page = Path(__file__).with_suffix(".html").read_text()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "index.html").write_text(page.replace("/*runs*/", raw))
    (args.out / "paired.json").write_text(raw)
