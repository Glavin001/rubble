"""Trace a body node through the road, centred damping and continuous contact.

From engine with the rig used by each 2 kHz offset trial:
    python3 -I tools/vehicle-kit/impact/detail/offset_sink.py RIG RUN --out sink.json

All signed distances are in mm, positive up. The origin is the flat road.
h * CC velocity change and actual CC position change can differ. Historical
captures lacking ccBeforeY can identify the former only. The strict
--require-clear check measures all ground-enabled body nodes through the
impact. A clean sampled trace does not prove clearance between samples.
"""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np

road = runpy.run_path(str(Path(__file__).with_name("offset_road.py")))
work = road["work"]
H = float(np.float32(.0005))


def pre_response(rows, after):
    """Sparse changes include position-only changes. Missing != unchanged."""
    if not any("ccBeforeY" in r for r in rows):
        return None
    before = after.copy()
    for r, dst in zip(rows,before,strict=True):
        if not isinstance(r.get("ccBeforeY"),list):
            raise ValueError("Incomplete pre-CC heights")
        last = -1
        for i, y in r["ccBeforeY"]:
            if (type(i) is not int or not last < i < len(dst) or
                    type(y) not in (float,int) or not np.isfinite(y) or y==dst[i]):
                raise ValueError("Invalid sparse pre-CC height")
            dst[i], last = y, i
    return before


def lift(depth, speed, impulse, mass):
    """explicit_beams_numerics.slang contactResponse + shiftDepth in metres.

    Only after a positive road reaction. impulse excludes the ground.
    """
    if impulse>=0:
        return .2*depth
    budget = max(0., .5*speed*(mass*speed+impulse)) if speed<0 else 0.
    return min(.2*depth, budget*H/-impulse)


def clearance(start, end, pre, ids, eligible):
    """No closing across the plane, no further descent when already below."""
    def stats(a):
        if a is None:
            return None
        valid = np.flatnonzero(eligible)
        t, k = np.unravel_index(np.argmin(a[:,valid]), (len(a),len(valid)))
        below = a[:,valid] < 0
        return dict(belowNodeSteps=int(below.sum()), nodes=int(below.any(axis=0).sum()),
                    deepestMm=float(max(0.,-1000*a[t,valid[k]])),
                    ms=float(t/2) if below.any() else None, node=ids[valid[k]] if below.any() else None)
    def violations(a):
        if a is None:
            return None
        return int(((a<np.minimum(start,0.)) & eligible).sum())
    return dict(preCC=stats(pre), after=stats(end),
                preWorsening=violations(pre), finalWorsening=violations(end),
                introducedByCC=None if pre is None else int(
                    ((pre>=np.minimum(start,0.)) & (end<np.minimum(start,0.)) & eligible).sum()))


def breakdown(start, end, pre, v0, v1, mass, impulse, friction, centred, cc):
    """Index 0 is the interval ending on the first opposed kick."""
    if not np.array_equal(start[1:],end[:-1]):
        raise ValueError("Discontinuous heights")
    response = np.zeros(len(end))
    rise = np.zeros(len(end))
    for t in np.flatnonzero(start<0):
        response[t] = road["ground"](v0[t],mass,impulse[t],friction)[1]
        if response[t]>0:
            rise[t] = lift(-start[t],v0[t,1],impulse[t,1],mass)
    free = v0[:,1]+impulse[:,1]/mass
    post = free+response/mass
    residual = v1-post-centred-cc
    peak = float(np.abs(residual).max()*mass)
    work["check_impulse"](peak, "vertical")
    # first decomposition: position-only terms are measured together.
    shift = end-start-H*v1
    terms = dict(postRoad=H*post, centred=H*centred, velocityResidual=H*residual,
                 ccVelocity=H*cc, combinedShift=shift)
    # second: replace ccVelocity and combinedShift with the actual CC move
    # and the independently predicted road lift plus any other pre-CC shift.
    stages = None
    if pre is not None:
        stages = dict(roadLift=rise, otherPreShift=pre-start-H*(v1-cc)-rise,
                      ccTravel=end-pre)
        if not np.allclose(sum(stages.values()),H*cc+shift,rtol=0,atol=1e-10):
            raise ValueError("Inconsistent displacement decomposition")
    fields = dict(start=start,end=end,free=H*free,roadImpulse=H*response/mass,**terms)
    if stages is not None:
        fields.update(preCC=pre,**stages)
    def interval(a,b):
        # Both decompositions are alternatives. Never add ccVelocity to ccTravel.
        def mm(items):
            return {k:round(float(1000*v[a:b].sum()),6) for k,v in items.items()}
        values = mm(terms)
        result = dict(steps=int(b-a),deltaMm=float(1000*(end[b-1]-start[a])) if b>a else 0.,
                      roadSteps=int((response[a:b]>0).sum()), velocityFormMm=values,
                      preCCFormMm=None)
        if stages is not None:
            result["preCCFormMm"] = dict(**{k:values[k] for k in ("postRoad","centred","velocityResidual")},
                                         **mm(stages))
            # Compare with the starting height of the SAME step. A violation
            # introduced late could not be avoided solely by the road impulse.
            bound = np.minimum(start,0.)
            result["ccIntroducedSteps"] = int(((pre>=bound)&(end<bound))[a:b].sum())
            result["preDownSteps"] = int((pre<bound)[a:b].sum())
            result["finalDownSteps"] = int((end<bound)[a:b].sum())
        return result
    low = np.flatnonzero(end<0)
    result = dict(peakErrorNs=peak,entryMs=None,peakMs=None,depthMm=0.,firstForceMs=None,
                  seriesMm={k:(v*1000).round(7).tolist() for k,v in fields.items()})
    force = np.flatnonzero(response>0)
    if len(force):
        result["firstForceMs"] = float(force[0]/2)
    if len(low):
        first, last = int(low[0]), int(np.argmin(end))
        result.update(entryMs=first/2,peakMs=last/2,depthMm=float(-1000*end[last]),
                      entryMm=float(end[first]*1000), entry=interval(first,first+1),
                      afterEntryToPeak=interval(first+1,last+1))
    return result


def audit(rig, folder, node):
    tr, b, frames, doc, ids, report = work["load"](rig,folder)
    eligible, friction, _ = road["vehicle"](doc,ids)
    i = ids.index(node)
    if not eligible[i]:
        raise ValueError("Selected node has no body-ground collision")
    report.update(node=node,startMs=0,stepMs=.5)
    for j in range(2):
        rows = [r["cars"][j] for r in frames]
        budget = [r["budget"] for r in rows]
        _, m = work["loads"]["snapshot"](tr["data"][0]["cars"][j])
        if len(m)!=len(ids) or abs(sum(m)-b["kg"])>1e-6:
            raise ValueError("Unmatched mass")
        y = np.array([r["after"] for r in rows])[:,1::3]
        if y.shape != (661,len(m)) or not np.isfinite(y).all():
            raise ValueError("Invalid after heights")
        pre = pre_response(rows,y)
        if pre is not None:
            pre = pre[60:]
        start,end = y[59:-1],y[60:]
        car = dict(clearance=clearance(start,end,pre,ids,eligible))
        v = np.array([r["velocity"] for r in budget]).reshape(661,len(m),3)
        # Validate all channels and ordering before selecting this node.
        work["split"](budget,m,v)
        # Independently measured in local float32 coordinates by the Rust
        # recorder. Allow 2 micrometres for world transform and f32 drift.
        offset = np.abs(end-start-H*v[60:,:,1]).max(axis=1)
        bound = np.array([r["maxOffsetM"] for r in budget[60:]])
        if not np.all(np.isfinite(bound) & (bound>=0) & (offset<=bound+2e-6)):
            raise ValueError("Vertical shift exceeds recorded displacement")
        cc = work["sparse"]("ccDv",budget[60:],len(m))[:,i,1]
        impulse = work["sparse"]("nextPairNs",budget[59:-1],len(m))[:,i,:].copy()
        def dense(field, batch):
            return np.array([r[field][3*i:3*i+3] for r in batch])
        impulse += dense("restartNs",budget[60:])+dense("beamNs",budget[60:])+dense("nextNonPairNs",budget[59:-1])
        centred = (dense("centredNs",budget[60:])[:,1]/m[i] if report["centredDamping"]
                   else np.zeros(len(end)))
        car.update(breakdown(start[:,i],end[:,i],None if pre is None else pre[:,i],
                             v[59:-1,i],v[60:,i,1],m[i],impulse,friction[i],centred,cc))
        report["cars"].append(car)
    if (report["cars"][0]["clearance"]["preCC"] is None) != (report["cars"][1]["clearance"]["preCC"] is None):
        raise ValueError("Incomplete paired pre-CC recording")
    return report


def require_clear(report):
    for car in report["cars"]:
        status = car["clearance"]
        if status["preCC"] is None:
            raise ValueError("Missing pre-CC observations")
        if status["preCC"]["belowNodeSteps"] or status["after"]["belowNodeSteps"]:
            raise ValueError("Body crosses the road plane")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rig",type=Path)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--node",default="bpf3l")
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--require-clear",action="store_true")
    args = ap.parse_args()
    report = audit(args.rig,args.folder,args.node)
    args.out.write_text(json.dumps(report,allow_nan=False)+"\n")
    for role,car in zip("AB",report["cars"],strict=True):
        print(role,report["node"],car["depthMm"],"mm",car.get("afterEntryToPeak"),car["clearance"])
    if args.require_clear:
        require_clear(report)
