"""Package an eight-car CPU recording, including an unfinished prefix."""
import argparse
import json
import math
from pathlib import Path


def pack(folder):
    with (folder / "chain.jsonl").open() as source:
        header = json.loads(next(source))
        rows = []
        hits = []
        for step, line in enumerate(source):
            if not line.endswith("\n"):
                break  # recorder can still be writing
            row = json.loads(line)
            if row["step"] != step or len(row["cars"]) != 8 or not math.isfinite(row["work"]):
                raise ValueError(f"missing or invalid state at step {step}")
            for a, b in row["new"]:
                if not any(i == a and j == b and impulse > 0 for i, j, impulse in row["impulses"]):
                    raise ValueError("hit without a positive retained impulse")
                hits.append([step, a, b])
            rows.append(row)
    frames = [row for row in rows if "mesh" in row["cars"][0]]
    last = frames[-1]["step"]
    summary = dict(last=last, hits=hits, participants=sorted({i for _, *ids in hits for i in ids}),
                   isolated_steps=sum(row["matches"] is True for row in rows),
                   mismatches=[r["step"] for r in rows if r["matches"] is False],
                   crossed_steps=sum(r["crossings"] > 0 for r in rows),
                   peak_crossings=max(r["crossings"] for r in rows),
                   unresolved=sum(r["unresolved"] for r in rows),
                   peak_gain_j=max(r["delta"] for r in rows),
                   contact_work_j=rows[-1]["work"], recorded_step=rows[-1]["step"],
                   incident_j=header["incident"])
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    # Preserve the original f32 coordinates in the source recording.
    for row in frames:
        for car in row["cars"]:
            mesh = car["mesh"]
            mesh["xyz"] = [[round(v, 5) for v in point] for point in mesh["xyz"]]
    page = Path(__file__).with_name("chain.html").read_text()
    data = dict(**header, frames=frames, summary=summary)
    (folder / "index.html").write_text(page.replace("__RECORDING__", json.dumps(data, separators=(",", ":"))))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    pack(parser.parse_args().directory)
