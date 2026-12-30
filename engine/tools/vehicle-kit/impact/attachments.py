"""Measure kit wheel alignment against the recorded axles before adding wheel spin.

Run with one or more impact recording directories. Each sample compares the
distance of every tyre and rim vertex from its axle midpoint to that vertex's
rest distance. This is invariant to axle travel, rotation and camera motion.
It deliberately includes deformation of the physical hub tetrahedron.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def measure(run):
    film = run / "film"
    scene = json.loads((film / "scene.json").read_text())
    parts = {name.split(":")[-1]: (name.split(":")[0], slice(i, i + n))
             for name, i, n in scene["pieces"]}
    nodes = np.fromfile(film / "nodes.bin", "<f4").reshape(
        scene["frames"], scene["node_count"], 3)
    corners = ("FL", "FR", "RL", "RR")
    axles = scene["wheel_axles"]
    if len(axles) != len(corners):
        raise ValueError("Expected all four recorded axles")
    centres = nodes[:, axles, :].mean(axis=2)
    tracks = {}
    for k, corner in enumerate(corners):
        for prefix in ("wheel_", "rim_"):
            name = prefix + corner
            host, vertices = parts[name]
            tracks[name] = (vertices, centres[:, k], dict(
                host=host, max_change_mm=0., time_ms=scene["times_ms"][0]))
    initial = {}
    for frame, time in enumerate(scene["times_ms"]):
        points = np.memmap(film / f"frame_{frame:04d}.bin", "<f4", mode="r").reshape(-1, 3)
        for name, (vertices, centre, report) in tracks.items():
            radii = np.linalg.norm(points[vertices] - centre[frame], axis=1)
            if not np.all(np.isfinite(radii)):
                raise ValueError(f"Non-finite distance in {name} at {time} ms")
            if not frame:
                initial[name] = radii
            delta = float(np.abs(radii - initial[name]).max()) * 1000
            if delta > report["max_change_mm"]:
                report.update(max_change_mm=delta, time_ms=time)
    return {key: result for key, (_, _, result) in tracks.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({str(r): measure(r) for r in args.runs}, indent=2, allow_nan=False))
