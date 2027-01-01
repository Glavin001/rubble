#!/usr/bin/env python3
"""Metal that a recording shows drawn out further than metal goes: stretched.py REC.json [...]

A drawn triangle counts when one of its sides is over half a metre and over 1.5 times what it was. Glass that fell to
dice is left out, as nobody draws it. What is counted is the solver's or the recording's, for the paint is not looked
at. None is right; a few frames of a film do not show it, as most of it is thin and comes late.
"""
import base64
import json
import sys
import zlib
from pathlib import Path

import numpy as np

LONG, MORE = 0.5, 1.5


def stretched(r):
    """Each such triangle: its part, how long it was, how long it got (m), and when (s) it was first too long."""
    n, frames = r["points"], len(r["t"])
    b = np.frombuffer(zlib.decompress(base64.b64decode(r["pos"])), np.uint8).reshape(frames, 2, 3 * n).astype(np.uint16)
    at = np.cumsum(b[:, 0] + b[:, 1] * 256, axis=0, dtype=np.uint16).reshape(frames, n, 3)
    tris = np.array(r["tris"]).reshape(-1, 3)
    diced = [k for k, _, dice in r["broke"] if dice]
    first = most = when = None
    for f in range(frames):
        q = at[f][tris].astype(float) * r["unit"]
        side = np.linalg.norm(q - np.roll(q, 1, axis=1), axis=2).max(1)
        if f == 0:
            first, most, when = side, side.copy(), np.full(len(tris), np.inf)
        long = (side > LONG) & (side > MORE * first)
        when[long & np.isinf(when)] = r["t"][f]
        most = np.maximum(most, side)
    when[diced] = np.inf
    found = np.flatnonzero(np.isfinite(when))
    return [(r["parts"][r["part"][k]], first[k], most[k], when[k]) for k in found[np.argsort(-most[found])]]


def told(r):
    found = stretched(r)
    parts = ", ".join(sorted({p for p, *_ in found}))
    return f"{len(found)} triangles of {len(r['part'])} stretched" + (f", up to {found[0][2]:.1f} m: {parts}" if found else "")


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(f"{f}: {told(json.loads(Path(f).read_text()))}")
