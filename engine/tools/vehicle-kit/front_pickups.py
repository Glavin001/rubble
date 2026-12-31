"""Audit both *exported* midsize front hubs in the three-station trial.

From engine/ run python3 -I tools/vehicle-kit/front_pickups.py RIG.
The generator can decline its experimental fit. Verify the finished links,
including quantized coordinates, rather than trusting a trial label.
"""
import argparse
import json
import math
from pathlib import Path


def nodes(part):
    result = {}
    for name, x, y, z, *_ in part['nodes'][1:]:
        if name in result or not all(map(math.isfinite, (x,y,z))):
            raise ValueError(f'Invalid pickup position on {name}')
        result[name] = (x,y,z)
    return result


def inspect(body, part, hub, side):
    points = nodes(part)
    if len(points) != 4 or points.keys() & body.keys():
        raise ValueError(f'{hub} requires four distinct hub points')
    links = {name: [] for name in points}
    for a,b,params in part['beams'][1:]:
        if a in points and b in points:
            continue
        if b in points:
            a,b = b,a
        spring = params['beamSpring']
        if a not in points or b not in body or not math.isfinite(spring) or spring <= 0:
            raise ValueError(f'{hub} missing structural link {a} to {b}')
        links[a].append(b)
    anchors = sorted(set().union(*links.values()))
    if len(anchors) != 3 or any(sorted(v) != anchors for v in links.values()):
        raise ValueError(f'{hub} must use the same three stations once per point')
    # Exported JBeam has Z up and negative Y forward. The lower knuckle
    # sits ahead of the axle. Use the spindle centre for the axle plane.
    axle = points[hub+'_ai'][1]
    tower = max(anchors, key=lambda n:body[n][2])
    fore,aft = sorted(set(anchors)-{tower},key=lambda n:body[n][1])
    if not (body[fore][1] < axle < body[aft][1] and
            body[tower][2] > max(body[fore][2],body[aft][2],*(p[2] for p in points.values()))):
        raise ValueError(f'{hub} needs a tower and mounts bracketing the axle')
    lengths = []
    for name, point in points.items():
        rows = []
        for anchor in anchors:
            pos = body[anchor]
            length = math.dist(point,pos)
            if not (0 < side*pos[0] <= side*point[0]-.05 and .15 <= length <= .9):
                raise ValueError(f'{name} to {anchor} fails inboard or length limits')
            rows.append([(x-y)/length for x,y in zip(pos,point)])
            lengths.append(length)
        (a,b,c),(d,e,f),(g,h,i) = rows
        if abs(a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)) <= math.sqrt(math.ulp(1.)):
            raise ValueError(f'{name} lacks independent reaction directions')
    return dict(tower=tower,fore=fore,aft=aft,links=len(lengths),
                minLengthM=min(lengths), maxLengthM=max(lengths))


def audit(rig):
    def part(name):
        key = 'kit_midsize_'+name
        return json.loads((rig/'kit_midsize'/(key+'.jbeam')).read_bytes())[key]
    body = nodes(part('body'))
    return {hub:inspect(body,part(hub),hub,side) for hub,side in [('hub_fl',1),('hub_fr',-1)]}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('rig',type=Path)
    print(json.dumps(audit(cli.parse_args().rig),allow_nan=False,indent=2))
