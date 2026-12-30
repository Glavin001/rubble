"""Check the 7371 flat-track impulse balance against independent constraints.

Use the explicit_beams_numerics groundContact law in impulse units at the
start of each step. This float64 replay uses standard exp instead of the
kernel polynomial. No final node velocities enter that prediction.

The tyre model adds to the accumulator inside the member dispatch. Its
force is unavailable in the trace. Check the raycast axle mass division
by predicting the other endpoint's impulse from each endpoint in turn.
A successful division does not validate the tyre law or identify a slip loss.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np

work = runpy.run_path(str(Path(__file__).with_name("offset_work.py")))


def ground(v, m, impulse, friction):
    """Ground response for moving JBeam body nodes already below y=0."""
    normal = max(0., -impulse[1] - m*(v[1] + max(0., v[1])))
    if normal == 0:
        return np.zeros(3)
    slip, free = v[[0, 2]], impulse[[0, 2]]
    speed = np.linalg.norm(slip)
    direction = slip/speed if speed > 0 else slip
    grip = normal*friction
    static = .85*grip
    if speed < 3 and grip > 0 and free@free <= static**2:
        tangent = -direction*static*(1-np.exp(-speed/3)) - free
    else:
        mu = .6 + .25*np.exp(-(speed/3)**2) + min(.006*speed, 5.)
        tangent = -direction*grip*mu
    # noPositiveWork in N s. Solve the quadratic, then avoid reversing slip.
    a0 = normal*(2*v[1] + (impulse[1]+normal)/m)
    a1 = tangent@(2*slip + free/m)
    b = (tangent@tangent)/m
    factor = 1.
    if a0+a1+b > 0 and b > 0:
        d = a1*a1 - 4*b*a0
        factor = 0. if d < 0 else np.clip((np.sqrt(d)-a1)/(2*b),0.,1.)
    g, delta = slip@(slip+free/m), slip@tangent/m
    if delta < 0 and g + factor*delta < 0:
        factor = np.clip(-g/delta,0.,factor)
    return np.array([factor*tangent[0], normal, factor*tangent[1]])


def vehicle(doc, ids):
    parts = [doc[key] for _,key,*_ in doc["kit_midsize"]["slots"][1:]]
    nodes = [n for part in parts for n in part["nodes"][1:]]
    if [n[0] for n in nodes] != ids or len(set(ids)) != len(ids):
        raise ValueError("Unresolved generated node order")
    if any(type(n[4].get("collision")) is not bool for n in nodes):
        raise ValueError("Need explicit body collision flags")
    eligible = np.array([n[4]["collision"] for n in nodes], dtype=bool)
    friction = np.array([n[4]["frictionCoef"] for n in nodes])
    if (not np.isfinite(friction).all() or np.any(friction<0)
            or any(n[4].get("fixed") for n in nodes)):
        raise ValueError("Unsupported generated body settings")
    wheels = {}
    for part in parts:
        if "pressureWheels" not in part:
            continue
        header, *rows = part["pressureWheels"]
        for row in rows:
            if isinstance(row, list):
                if row[0] in wheels:
                    raise ValueError("Duplicate wheel name")
                wheels[row[0]] = [ids.index(row[header.index(field)]) for field in ("node1:", "node2:")]
    ends = [i for pair in wheels.values() for i in pair]
    if len(set(ends)) != 8 or len(ends) != 8 or eligible[ends].any():
        raise ValueError("Need four distinct raycast axles without overlapping body contact")
    return eligible, friction, wheels


def ledger(rows, masses, ids, model):
    eligible, friction, wheels = model
    n = len(masses)
    budget = [c["budget"] for c in rows]
    vel = np.array([b["velocity"] for b in budget]).reshape(len(rows),n,3)
    _, residual = work["split"](budget,masses,vel)
    pos = np.array([r["after"] for r in rows]).reshape(vel.shape)
    if not np.isfinite(pos).all() or len(rows) != 661:
        raise ValueError("Need the full flat-track recording")
    # row 60 ends at opposed impulse time zero. Include that interval.
    before = pos[59:-1,:,1]
    observed = residual[59:]
    mean = .5*(vel[59:-1]+vel[60:])
    external = work["sparse"]("nextPairNs",budget[59:-1],n)
    for field, batch in [("restartNs",budget[60:]),("beamNs",budget[60:]),
                         ("nextNonPairNs",budget[59:-1])]:
        external += np.array([r[field] for r in batch]).reshape(mean.shape)
    predicted = np.zeros_like(mean)
    for t, i in zip(*np.where((before<0)&eligible)):
        predicted[t,i] = ground(vel[59+t,i],masses[i],external[t,i],friction[i])
    ends = [i for pair in wheels.values() for i in pair]
    axle = np.zeros_like(mean)
    for pair in wheels.values():
        i, j = pair
        for a, b in ((i,j), (j,i)):
            axle[:,a] = observed[:,b]*(masses[a]/masses[b])
    rest = observed - axle - predicted
    body = np.ones(n,dtype=bool)
    body[ends] = False
    peak = np.linalg.norm(rest,axis=2).max(axis=0)
    body_error = float(peak[body].max())
    axle_error = float(peak[ends].max())
    work["check_impulse"](body_error, "flat-track body")
    work["check_impulse"](axle_error, "raycast axle")
    # Signed contributions to the same node kinetic change as offset_work.
    # Position changes and wheel spin are outside these nodal impulses.
    def energy(a):
        return np.sum(a*mean,axis=2)/1000
    measured, road, checked = map(energy,(observed,predicted,axle))
    def through(ms):
        end = 2*ms + 1
        return dict(measuredKj=float(measured[:end].sum()),
                    predictedGroundKj=float(road[:end].sum()),
                    measuredAxlesKj=float(measured[:end,ends].sum()),
                    axleCrossCheckKj=float(checked[:end].sum()),
                    discrepancyKj=float((measured-road-checked)[:end].sum()),
                    wheels={name:float(measured[:end,pair].sum()) for name,pair in wheels.items()})
    below = predicted[:,:,1] > 0
    def contact(i):
        y = pos[60:,i,1]
        normal = float(predicted[:,i,1]@mean[:,i,1]/1000)
        net = float(road[:,i].sum())
        return dict(workKj=net, normalKj=normal, tangentialKj=net-normal,
                    peakDepthMm=float(max(0.,-1000*y.min())),
                    depthAtMs=float(np.argmin(y)/2),
                    firstMs=float(np.argmax(below[:,i])/2),
                    steps=int(below[:,i].sum()))
    contacts = {ids[i]:contact(i) for i in np.where(below.any(axis=0))[0]}
    # Pick each car's greatest net loss independently. Only body-ground
    # response participates here. A wheel's raycast is a separate channel.
    dominant = min(contacts,key=lambda k:contacts[k]["workKj"],default=None)
    track = None
    if dominant and contacts[dominant]["workKj"] < 0:
        i = ids.index(dominant)
        y = pos[:,i,1]*1000
        low = np.flatnonzero(y<0)
        track = dict(node=dominant, firstBelowMs=float(low[0]/2-30),
                     startMs=-30, stepMs=.5, heightMm=y.tolist(),
                     workKj=[None]*60 + road[:,i].cumsum().tolist())
    return dict(**through(300), peakBodyErrorNs=body_error, peakAxleErrorNs=axle_error,
                timeline={t:through(t) for t in (20,42,64,94,134,170)},
                contacts=contacts, dominant=track)


def attachment(node, summary, doc, ids, rows):
    """Verify a single-link cover site against raw endpoints and retention."""
    clips = [(key, clip) for key, clip in summary.get("coverClips",{}).items()
             if key.startswith(node+"-")]
    if len(clips) != 1:
        return None
    key, clip = clips[0]
    target = key[len(node)+1:]
    site = clip["site"]
    spec = summary["sites"][site]
    if spec["links"] != 1:
        return None
    pair = {node, target}
    beams = [s for _,part,*_ in doc["kit_midsize"]["slots"][1:]
             for a,b,s in doc[part]["beams"][1:] if {a,b} == pair]
    if len(beams) != 1 or beams[0].get("breakGroup") != site or beams[0]["beamType"] != "|NORMAL":
        raise ValueError("Ambiguous cover link")
    ends = {ids.index(node),ids.index(target)}
    release = next((j/2-30 for j,r in enumerate(rows)
                    if any(set(edge)==ends for edge in r["budget"]["broken"])), None)
    damaged = {d["name"]: d["broken"] for d in summary["retention"]["damaged"]}
    if (clip["releaseMs"] != release or spec["released"] != release or
            spec["lost"] != int(release is not None) or
            (release is not None and not damaged.get(site))):
        raise ValueError("Cover release disagrees with recorded link")
    return dict(receiver=target, site=site, releasedMs=release)


def context(folder, report, frames, ids, doc):
    """Use the same C004 pose as the height sample. Keep camera depth."""
    cam = runpy.run_path(str(Path(__file__).with_name("offset_cabin_view.py")))
    trial, _ = cam["PEEL"]["TRIALS"]["verify"](folder)
    shot, = (s for s in trial["shots"] if s["ms"] == 134)
    frame = frames[60+134*2]
    image = (folder/"film/004-134.jpg").read_bytes()
    if (trial["nodesHash"] != report["nodesHash"] or frame["step"] != shot["step"] or
            hashlib.sha256(image).hexdigest() != shot["views"]["004"]):
        raise ValueError("Stale C004 frame")
    hood = [ids.index(n[0]) for n in doc["kit_midsize_hood"]["nodes"][1:]]
    for j,car in enumerate(report["cars"]):
        d = car["dominant"]
        if not d:
            continue
        xyz = np.array(frame["cars"][j]["after"]).reshape(-1,3)
        point = xyz[ids.index(d["node"])]
        floor = [point[0],0,point[2]]
        uv, _ = cam["PEEL"]["project"](np.vstack([xyz, floor]), trial["cameras"]["004"])
        cam["registration"](uv[hood], shot["tracks"][j]["views"]["004"]["nodes"])
        d["side134"] = (uv[[ids.index(d["node"]),-1]]/cam["SIZE"]).tolist()
    return image, shot["views"]["004"]


def publish(dest, report, photo):
    image, digest = photo
    if hashlib.sha256(image).hexdigest() != digest:
        raise ValueError("Wrong side frame")
    payload = json.dumps(report, allow_nan=False, separators=(",",":")).replace("<","\\u003c")
    template = Path(__file__).with_suffix(".html").read_text()
    page = template.replace("@@IMAGE@@",base64.b64encode(image).decode()).replace("@@REPORT@@",payload)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(page)


def audit(rig, folder, html=None):
    tr, b, frames, doc, ids, report = work["load"](rig,folder)
    report["windowMs"] = [0,300]
    report["launchKmh"] = b["launchKmh"]
    report["axleCheck"] = "Impulse inferred from opposite endpoint mass share. Tyre slip and spin not measured."
    model = vehicle(doc,ids)
    for j in range(2):
        _, masses = work["loads"]["snapshot"](tr["data"][0]["cars"][j])
        if len(masses)!=len(ids) or abs(sum(masses)-b["kg"])>1e-6:
            raise ValueError("Inconsistent node masses")
        rows = [f["cars"][j] for f in frames]
        car = ledger(rows,masses,ids,model)
        d = car["dominant"]
        if d:
            d["clip"] = attachment(d["node"], b["cars"][j], doc, ids, rows)
        report["cars"].append(car)
    if html:
        publish(html,report,context(folder,report,frames,ids,doc))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rig",type=Path)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--html",type=Path,help="Standalone ground review for a C004 trial")
    args = ap.parse_args()
    report = audit(args.rig,args.folder,args.html)
    args.out.write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    for name, car in zip("AB", report["cars"], strict=True):
        print(f"{name} through +300 ms · body {car['predictedGroundKj']:.3f} kJ · "
              f"axles {car['measuredAxlesKj']:.3f} kJ · discrepancy {car['discrepancyKj']*1000:.4f} J")
