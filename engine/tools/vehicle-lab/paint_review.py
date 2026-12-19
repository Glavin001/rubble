"""Validate a locked vehicle-lab-speckle capture and inspect matching PNGs offline."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image


def pixels(root, shot):
    name = shot["file"]
    if not re.fullmatch(r"[A-Za-z0-9.+_-]+\.png", name):
        raise ValueError("Unexpected screenshot name")
    data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != shot["sha256"]:
        raise ValueError(f"{name} differs from the original capture")
    with Image.open(io.BytesIO(data)) as im:
        if list(im.size) != shot["size"]:
            raise ValueError(f"{name} has the wrong viewport")
        return np.asarray(im.convert("RGB"))


def compare(images):
    page = images["page"]
    delta = {k: np.any(im != page, axis=2) for k, im in images.items() if k != "page"}
    counts = {k: int(mask.sum()) for k, mask in delta.items()}
    result = {"changedFromPage": counts}
    # The pink mask re-renders the old dark face. Its footprint is the
    # difference from the old rendering, including anti-aliased boundary pixels.
    if {"before", "closedBacks"} <= images.keys():
        marked = np.any(images["before"] != images["closedBacks"], axis=2)
        result["outsideMarked"] = int((delta["before"] & ~marked).sum())
        result["marked"] = int(marked.sum())
    return result


def inspect(root):
    doc = json.loads((root / "stats.json").read_text())
    if not doc.get("shots"):
        raise ValueError("Capture with --locked to record the sample, camera and PNG hashes")
    variants = doc["variants"]
    if ("page" not in variants or len(set(variants)) != len(variants) or len(variants) < 2
            or not all(re.fullmatch(r"[A-Za-z]+", v) for v in variants)):
        raise ValueError("Select page and at least one distinct shader variant")
    frames = {}
    for shot in doc["shots"]:
        key = shot["requested"], shot["view"]
        frame = frames.setdefault(key, {})
        if shot["variant"] in frame:
            raise ValueError(f"Duplicate variant at {key}")
        frame[shot["variant"]] = shot
    expected = [(t, v) for t in doc["times"] for v in range(len(doc["views"]))]
    if set(frames) != set(expected) or len(expected) != len(frames):
        raise ValueError("Missing or unexpected camera or time")
    report = []
    for key in expected:
        frame = frames[key]
        if set(frame) != set(variants):
            raise ValueError(f"Incomplete comparison at {key}")
        base = frame["page"]
        if (not re.fullmatch(r"[a-f0-9]{64}", base["sampleHash"]) or not math.isfinite(base["t"])
                or base["t"] < key[0] or any(shot[k] != base[k] for shot in frame.values()
                for k in ("t", "eye", "at", "size", "sampleHash"))):
            raise ValueError(f"Simulation or camera mismatch at {key}")
        measures = compare({k: pixels(root, v) for k, v in frame.items()})
        report.append(dict(t=base["t"], view=key[1], files={k: s["file"] for k, s in frame.items()},
                           **measures))
    return dict(variants=variants, rigDigest=doc.get("rigDigest"), frames=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--check-backs", action="store_true",
                        help="require a visible before/page difference and zero changes outside the closedBacks mask")
    args = parser.parse_args()
    try:
        doc = inspect(args.root)
        rows = doc["frames"]
        if args.check_backs and "outsideMarked" not in rows[0]:
            raise ValueError("--check-backs needs page,before,closedBacks")
        for row in rows:
            print(f'{row["t"]:.4f}s view {row["view"]}', row["changedFromPage"],
                  "outside mask", row.get("outsideMarked", "n/a"))
        data = json.dumps(doc, indent=2, allow_nan=False)
        template = Path(__file__).with_suffix(".html").read_text()
        (args.root / "paint.json").write_text(data + "\n")
        (args.root / "paint.html").write_text(template.replace("__REPORT__", data.replace("<", "\\u003c")))
        print(args.root / "paint.html")
        if args.check_backs:
            if any(r["outsideMarked"] for r in rows):
                print("Differences extend beyond the marked back faces")
                return 1
            if not any(r["changedFromPage"]["before"] for r in rows):
                print("No visible effect. Choose another frame or angle.")
                return 1
    except (KeyError, TypeError, OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
