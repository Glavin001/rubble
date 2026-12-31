"""Inspect a paired CPU crossing log with KIT_PAIR_WITNESS=1 and NumPy.

    python3 -I offset_crossing_path.py cpu-witness2.log DEST/index.html

Only accepts reciprocal edge witnesses at the first failed step, with a
single interior turn and crossing. Endpoint coordinates are observations.
Everything between is the straight segment swept out by each node.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import parse_qs

import numpy as np


def reciprocal(hits):
    def through(e, f):
        return e["edge_car"] == f["face_car"] and set(e["edge"]) <= set(f["face"])
    for a in hits:
        for b in hits:
            if a["edge_car"] == 0 and b["edge_car"] == 1 and through(a,b) and through(b,a):
                for e,f in ((a,b),(b,a)):
                    for stage in ("before","after"):
                        for i,node in enumerate(e["edge"]):
                            if e[stage]["edge_m"][i] != f[stage]["face_m"][f["face"].index(node)]:
                                raise ValueError("Inconsistent shared vertex")
                return a,b
    raise ValueError("Need reciprocal edge and face witnesses")


def trajectory(start, end):
    """Oriented normal distance. Verify both feet stay inside the finite edges."""
    if any(v.shape != (4,3) or not np.isfinite(v).all() for v in (start,end)):
        raise ValueError("Need four finite world points at each endpoint")
    def unit(a):
        length=np.linalg.norm(a)
        if length<1e-12:
            raise ValueError("Collapsed or parallel edges")
        return a/length
    def solve(t):
        p,q,r,s=start+t*(end-start)
        n=unit(np.cross(q-p,s-r))
        u,v,g=np.linalg.solve(np.column_stack((q-p,r-s,n)),r-p)
        if not 0<u<1 or not 0<v<1:
            raise ValueError("Closest point outside edge")
        return float(g*1e6),float(u),float(v)
    rows=[solve(i/500) for i in range(501)]
    sign=1 if rows[0][0]>0 else -1
    gap=np.array([r[0]*sign for r in rows])
    top=int(gap.argmax())
    if (not 0<top<500 or not gap[0]>0>gap[-1] or
            np.any(np.diff(gap[:top+1]) < 0) or np.any(np.diff(gap[top:]) > 0)):
        raise ValueError("Expected initial separation followed by one crossing")
    # Interpolate between 1 µs samples to mark the estimated zero.
    zero=float(np.interp(0.,gap[top:][::-1],np.arange(top,501)[::-1]))
    p,q,r,s=start
    x=unit(q-p)
    y=unit(np.cross(unit(np.cross(x,s-r)),x))
    proj=np.column_stack((x,y))*1000
    return dict(turn=top,zero=zero,
                path=[[round(g*sign,6),round(u,8),round(v,8)] for g,u,v in rows],
                points=[((a-p)@proj).round(6).tolist() for a in (start,end)])


def read(log):
    raw=log.read_bytes()
    lines=raw.decode().splitlines()
    headers=[m.groups() for line in lines if (m:=re.fullmatch(r'"([a-f0-9]{64})"  "([^"]+)"',line))]
    events=[json.loads(l.split(" ",1)[1]) for l in lines if l.startswith("mesh_witness ")]
    rows=[json.loads(l) for l in lines if l.startswith("{") and '"contact_config"' in l]
    if len(headers)!=1 or len(rows)!=1 or not events or rows[0]["trial"] is not None:
        raise ValueError("Expected one completed recorded CPU control with a witness")
    h=events[0]
    if h["ms"] is None or h["count"]!=len(h["hits"]):
        raise ValueError("Missing timing or witnesses")
    a,b=reciprocal(h["hits"])
    data=trajectory(*(np.array(a[k]["edge_m"]+b[k]["edge_m"]) for k in ("before","after")))
    query=parse_qs(headers[0][1])
    cfg=rows[0]["contact_config"]
    if query["pairTest"]!=["offset"] or cfg["requested"].get("DAT_SLIDE") is None:
        raise ValueError("Need an offset sliding-contact trial")
    return dict(data,ms=h["ms"],step=h["step"],count=h["count"],
                kmh=float(query["startKmh"][0]),sweeps=int(cfg["requested"]["DAT_SLIDE"]),
                labels=[" — ".join(x["edge_names"]) for x in (a,b)],
                launch=headers[0][0],logHash=hashlib.sha256(raw).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    encoded=json.dumps(read(args.log),allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(Path(__file__).with_suffix(".html").read_text().replace("__DATA__",encoded))
