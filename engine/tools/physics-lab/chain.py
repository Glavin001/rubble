"""Package an eight-car CPU recording, including an unfinished prefix."""
import argparse
import json
import math
import struct
from pathlib import Path


def check_offsets(report, header, frames):
    """Reject stale witness geometry before packaging an independent diagnostic."""
    if report["hz"] != header["hz"] or len(report["steps"]) != len(frames):
        raise ValueError("offset report sample cadence differs from the recording")
    for sample, row in zip(report["steps"], frames):
        if sample["step"] != row["step"] or sample["structural_hits"] != row["crossings"]:
            raise ValueError("offset report timeline differs from the recording")
    at = {row["step"]: row["cars"] for row in frames}
    for hit in [*report["first"], report["largest_straddle"], report["first_one_mm_straddle"]]:
        if not hit:
            continue
        if hit["nodes"] != header["faces"][hit["face"]]:
            raise ValueError("offset face topology differs from the recording")
        for step, geom in [(0, hit["step0"]), (hit["step"], hit["at_hit"])]:
            for car, nodes, points in [(hit["from"], hit["edge"], geom["edge_xyz"]),
                                       (hit["to"], hit["nodes"], geom["face_xyz"])]:
                xyz = at[step][car]["mesh"]["xyz"]
                # The Rust diagnostic promotes the recorded f32 vertices to f64.
                exact = [list(struct.unpack("3f", struct.pack("3f", *xyz[k]))) for k in nodes]
                if exact != points:
                    raise ValueError(f"offset witness differs from step {step}, car {car}")


def pack(folder, output=None):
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
    output = output or folder
    output.mkdir(parents=True, exist_ok=True)
    report = folder / "offset-crossings.json"
    offsets = json.loads(report.read_text()) if report.exists() else None
    if offsets:
        check_offsets(offsets, header, frames)
    last = frames[-1]["step"]
    summary = dict(design=header.get("design", "Legacy procedural sedan"), last=last, hits=hits, participants=sorted({i for _, *ids in hits for i in ids}),
                   isolated_steps=sum(row["matches"] is True for row in rows),
                   mismatches=[r["step"] for r in rows if r["matches"] is False],
                   crossed_steps=sum(r["crossings"] > 0 for r in rows),
                   peak_crossings=max(r["crossings"] for r in rows),
                   unresolved=sum(r["unresolved"] for r in rows),
                   peak_gain_j=max(r["delta"] for r in rows),
                   contact_work_j=rows[-1]["work"], recorded_step=rows[-1]["step"],
                   incident_j=header["incident"])
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    # A shallow cut can be smaller than a rounded display coordinate.
    page = Path(__file__).with_name("chain.html").read_text()
    data = dict(**header, frames=frames, summary=summary, offsets=offsets)
    (output / "index.html").write_text(page.replace("__RECORDING__", json.dumps(data, separators=(",", ":"))))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    pack(args.directory, args.output)
