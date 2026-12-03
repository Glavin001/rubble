#!/usr/bin/env python3
"""Crush strength along a car, the same measure for any node-beam car: at planes across it
(metres from the front axle, + ahead), the summed yield force of the beams crossing the plane,
each times the cosine of its angle to the car's axis (kN).

    python3 -I tools/vehicle-kit/plane_strength.py FILE [FILE ...]

FILE is a coarse car (`fe_convert`'s coarse.json: beams' `yield_n`) or a loaded JBeam
configuration (`jbeam_dump`'s JSON: beams' `deform`). Both in the car frame (x left, y up,
z forward). It is the nominal strength only: a beam chain that buckles gives way below it, and
bracing that stops the buckling holds above it. Standard library only; the output is local.
"""
import json
import sys

AT = [1.0, 0.9, 0.8, 0.7, 0.6, 0.45, 0.3, 0.15, 0.0, -0.15, -0.3, -0.45, -0.6, -0.8, -1.2, -1.6]


def load(f):
    d = json.load(open(f))
    if "position" in d["nodes"][0]:  # a loaded JBeam configuration
        P = [x["position"] for x in d["nodes"]]
        B = [(b["a"], b["b"], b["deform"]) for b in d["beams"] if b["kind"] == "normal" and b["deform"] < 1e30]
        return P, B, max(P[w["node1"]][2] for w in d["wheels"])
    ix = {x["name"]: i for i, x in enumerate(d["nodes"])}
    P = [x["pos"] for x in d["nodes"]]
    B = [(ix[b["a"]], ix[b["b"]], b["yield_n"]) for b in d["beams"] if b.get("yield_n")]
    return P, B, max(P[ix[w["hub"][0]]][2] for w in d["wheels"])


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print("from axle m      " + " ".join(f"{a:6.2f}" for a in AT))
    for f in sys.argv[1:]:
        P, B, zf = load(f)
        row = []
        for a in AT:
            z, s = zf + a, 0.0
            for i, j, y in B:
                if (P[i][2] - z) * (P[j][2] - z) < 0:
                    d = [P[j][k] - P[i][k] for k in range(3)]
                    s += y * abs(d[2]) / sum(x * x for x in d) ** 0.5
            row.append(s / 1000)
        print(f"{f[-16:]:16} " + " ".join(f"{v:6.0f}" for v in row))


if __name__ == "__main__":
    main()
