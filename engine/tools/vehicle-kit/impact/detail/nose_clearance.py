"""Compare bumper reinforcement and cover on isolated, time-locked nose views.

Use offset_loads.py's validation and signed work. Cast the same camera ray
against both the packed drawing and the collision faces at that exact step.
Report ambiguous face loss between sparse snapshots separately. Strict
triangle crossings exclude coplanar overlap and do not prove contact forces.
The drawing is before shader detail, damage and cuts. A ray diagnoses the
order of these two layers, not the final material of a pixel.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np

here = Path(__file__).resolve().parent
loads = runpy.run_path(str(here / 'offset_loads.py'))
paint = runpy.run_path(str(here / 'pair_paint.py'))
pair = runpy.run_path(str(here.parents[1] / 'pair_crossings.py'))
prep = paint['prep']
PARTS = ('bumper_beam_F', 'bumper_F')


def axes(camera):
    if not 0 < camera['fov'] < np.pi:
        raise ValueError('Invalid FOV')
    eye = np.array(camera['eye'])
    f = prep['unit'](np.array(camera['at'])-eye)
    right = prep['unit'](np.cross(f, camera['up']))
    down = np.cross(f, right)
    return eye, f, right, down


def ray(camera, x, y):
    """Top-left origin, virtual 1536 × 1024 grid for the 3:2 isolated shots."""
    if not (0 <= x < 1536 and 0 <= y < 1024):
        raise ValueError('Ray outside frame')
    eye, f, right, down = axes(camera)
    screen = right*(x-768) + down*(y-512)
    return eye, prep['unit'](f+screen*np.tan(camera['fov']/2)/512)


def first_hit(points, faces, eye, direction):
    """Nearest two-sided face on a positive ray. Skip parallel and collapsed faces."""
    a, b, c = points[faces].transpose(1, 0, 2)
    n = np.cross(b-a, c-a)
    det = n @ direction
    ids = np.flatnonzero(abs(det) > 1e-14)
    t = ((a[ids]-eye)*n[ids]).sum(1)/det[ids]
    p = eye+t[:,None]*direction
    inside = t > 0
    for start, end in [(a,b), (b,c), (c,a)]:
        cross = np.cross(end[ids]-start[ids], p-start[ids])
        inside &= (cross*n[ids]).sum(1) >= 0
    if not inside.any():
        return None
    k = np.argmin(np.where(inside, t, np.inf))
    return dict(depthMm=round(float(t[k]*1000), 3), triangle=int(ids[k]))


def rest_offset(triangle, source, eye, direction, nodes, faces):
    """Track this material point back to local space and probe its own rest web."""
    # Exact intersection instead of using the rounded depth from first_hit.
    a, b, c = triangle
    u, v, _ = np.linalg.solve(np.column_stack((b-a, c-a, -direction)), eye-a)
    q = np.array([1-u-v, u, v]) @ source
    # Front is +z in load_rig's coordinates. Cast from ahead of all faces.
    z = max(q[2], nodes[:,2].max())+1.
    hit = first_hit(nodes, faces, np.array([q[0], q[1], z]), np.array([0.,0.,-1.]))
    lead = round(float(hit['depthMm']-1000*(z-q[2])), 3) if hit else None
    return dict(restXyzMm=(q*1000).round(3).tolist(), restLeadMm=lead)


def layers(meshes, camera, x, y):
    hits = {part: first_hit(*mesh, *ray(camera, x, y)) for part, mesh in zip(PARTS, meshes)}
    beam, cover = hits.values()
    hits['beamLeadMm'] = (round(cover['depthMm']-beam['depthMm'], 3) if beam and cover else None)
    return hits


def depth(view, points, faces):
    """Nearest surface along each ray through a 384 × 256 sample centre."""
    eye, forward, right, down = axes(view)
    offsets = points-eye
    z = offsets@forward
    if not np.all(z > 0):
        raise ValueError('Need both layers in front of the camera')
    width, height = 384, 256
    focal = .5*height/np.tan(view['fov']/2)
    uv = (offsets@np.stack((right,down)).T)*focal/z[:,None] + [.5*width-.5, .5*height-.5]
    return raster(uv, faces, z, perspective=True)


def raster(uv, faces, z, *, perspective):
    width, height = 384, 256
    lo = np.clip(np.ceil(uv[faces].min(1)).astype(int), [0,0], [width,height])
    hi = np.clip(np.floor(uv[faces].max(1)).astype(int)+1, [0,0], [width,height])
    size = (hi-lo).clip(0)
    i,j = paint['arch']['repeat_ids'](size[:,0]*size[:,1])
    # Sample the projected bounding box of each triangle, then reject
    # misses. Both windings participate. Perspective needs reciprocal depth.
    x, y = lo[i,0]+j%size[i,0], lo[i,1]+j//size[i,0]
    a,b,c = uv[faces[i]].transpose(1,0,2)
    u,v,w = b-a, c-a, np.stack([x,y],1)-a
    def cross(x,y):
        return x[:,0]*y[:,1]-x[:,1]*y[:,0]
    with np.errstate(invalid='ignore', divide='ignore'):
        alpha,beta = cross(w,v)/cross(u,v), cross(u,w)/cross(u,v)
        weights = np.stack((1-alpha-beta,alpha,beta),1)
    ok = weights.min(1) >= 0
    buffer = np.full((height,width), np.inf)
    z_face = z[faces[i[ok]]]
    samples = 1/(weights[ok]/z_face).sum(1) if perspective else (weights[ok]*z_face).sum(1)
    np.minimum.at(buffer, (y[ok],x[ok]), samples)
    return buffer


def rest_grid(physical, drawing):
    """Parallel rays along -z across a fixed 1.2 × 0.8 m midsize bar window."""
    def plane(points, faces):
        uv = (points[:,:2]-[0.,.475])*320 + [191.5,127.5]
        return raster(uv, faces, -points[:,2], perspective=False)
    def stats(a, b):
        valid = np.isfinite(a) & np.isfinite(b)
        if not valid.any():
            raise ValueError("No shared rays through the undeformed bar window")
        mm = np.quantile((a[valid]-b[valid])*1000,[0,.5,.95,1]).round(3)
        return dict(samples=int(valid.sum()), **dict(zip(('min','median','p95','max'), mm.tolist())))
    web = [plane(*mesh) for mesh in physical]
    packed = [plane(*mesh) for mesh in drawing]
    lead = {part:stats(w,p) for part,w,p in zip(PARTS,web,packed)}
    return dict(drawingLeadMm=lead, physicalGapMm=stats(*web), drawingGapMm=stats(*packed))


def rest_audit(rig):
    rest, owners = pair['load_rig'](rig)
    nodes = np.array(list(rest.values()))
    index = {name:i for i,name in enumerate(rest)}
    physical, drawing = [], []
    for part, k in zip(PARTS,(2,0)):
        faces = [[index[j] for j in tri] for tri, owner in owners.items() if owner == part]
        if not faces:
            raise ValueError(f'Missing {part} faces')
        physical.append((nodes,np.array(faces)))
        points, draw, _ = paint['arch']['arch']['mesh'](
            rig/'kit_midsize/kit_midsize', *paint['FRONT'][k], index, nodes[None])
        drawing.append((points[0],draw))
    return rest_grid(physical,drawing)


def projection(camera, meshes, surfaces=None):
    """Area proxy independent of triangle count. Exclude uncovered beam."""
    beam, cover = [depth(camera, points, faces) for points, faces in meshes]
    both = np.isfinite(beam) & np.isfinite(cover)
    exposed = both & (beam < cover)
    result = dict(shared=int(both.sum()), beamInFront=int(exposed.sum()))
    if surfaces is not None:
        # Count only the drawn reversals. Lack of a ray hit can also
        # mean a geometric offset. Retired faces are never treated as
        # contact. Project the original topology at this pose solely
        # to distinguish an opening from unrepresented returns.
        for label, pair in surfaces.items():
            bar, fascia = [depth(camera,points,faces) for points,faces in pair]
            has_bar, has_cover = np.isfinite(bar), np.isfinite(fascia)
            result[label] = dict(
                coverFaces=len(pair[1][1]),
                missingBar=int((exposed & ~has_bar).sum()),
                missingCover=int((exposed & ~has_cover).sum()),
                coverAhead=int((exposed & has_bar & has_cover & (fascia < bar)).sum()))
    return result


def bounds(timeline, step):
    """Only faces surviving the next snapshot are certain between snapshots."""
    steps = list(timeline)
    i = int(np.searchsorted(steps, step))
    if not 0 <= i < len(steps) or step < steps[0]:
        raise ValueError('Missing bracketing collision geometry')
    certain = timeline[steps[i]]
    possible = certain if step == steps[i] else timeline[steps[i-1]]
    return certain, possible


def surfaces(trace, vehicle, rest, owners, poses, first):
    timeline = {}
    previous = tuple({t for t,owner in owners.items() if owner == part} for part in PARTS)
    for sample in trace['data']:
        car = sample['cars'][vehicle]
        step = int(sample['t']*2000)
        xyz = loads['snapshot'](car)[0]
        if not timeline:
            prep['skin']['check_rest'](list(rest.values()), xyz)
        elif step <= max(timeline):
            raise ValueError('Stale collision snapshot')
        if 0 <= step-first < len(poses) and not np.array_equal(xyz, poses[step-first]):
            raise ValueError('Pose disagrees with 2 kHz sample')
        live = pair['panel']['surviving'](car, list(rest))
        current = tuple({t for t in live if owners.get(t) == part} for part in PARTS)
        if (not timeline and current != previous) or any(not a <= b for a,b in zip(current, previous)):
            raise ValueError('Missing or reactivated collision faces')
        timeline[step] = previous = current
    if min(timeline) != 0 or not all(timeline[0]):
        raise ValueError('Expected both intact assemblies at spawn')
    return timeline


def inspect(rig, folder, rays, against=None):
    budget = loads['audit'](rig, folder, trial=True)
    film = folder/'film'
    trace = json.loads((folder/'offset.nodes.json').read_bytes())
    meta = json.loads((film/'trial.json').read_bytes())
    with gzip.open(film/'loads.json.gz') as f:
        rec = json.load(f)
    rest, owners = pair['load_rig'](rig)
    index = {n:i for i,n in enumerate(rest)}
    drawing = against or rig
    files = json.loads((rig/'files.json').read_bytes())
    if against is not None:
        for name in ['files.json', *files]:
            if not name.endswith('.rskin') and (rig/name).read_bytes() != (against/name).read_bytes():
                raise ValueError(f'Frozen replay requires identical geometry and physics, changed {name}')
    base = drawing/'kit_midsize/kit_midsize'
    first = rec['frames'][0]['step']
    shots = [q for q in meta['shots'] if q['isolated']]
    steps = [q['step'] for q in shots]
    if (not shots or steps != sorted(set(steps)) or any(
            q['step'] != budget['kickStep']+2*q['ms'] for q in shots)):
        raise ValueError('Expected ordered isolated shots on the opposed-kick clock')
    result = dict(rigDigest=budget['rigDigest'], nodesHash=budget['nodesHash'],
                  signedWorkKj=loads['signed_work'](budget['cars']), cars=[])
    result['drawingRigDigest'] = prep['rig_digest'](drawing, files)
    pending = set(rays)
    local = np.array(list(rest.values()))
    for vehicle in [0,1]:
        poses = np.array([r['cars'][vehicle]['after'] for r in rec['frames']]).reshape(-1,len(index),3)
        timeline = surfaces(trace, vehicle, rest, owners, poses, first)
        def triangles(sets):
            return [np.array([[index[n] for n in tri] for tri in sorted(ts)], int).reshape(-1,3)
                    for ts in sets]
        def crossings(surfaces):
            return (paint['overlap']((xyz, xyz), triangles(surfaces), (spawn, spawn)) or {}).get('hits',0)
        spawn = loads['snapshot'](trace['data'][0]['cars'][vehicle])[0]
        rows = dict(samples=len(poses), confirmedMs=[], uncertainMs=[], shots=[])
        result['cars'].append(rows)
        for i, xyz in enumerate(poses):
            certain, possible = bounds(timeline, first+i)
            if crossings(certain):
                rows['confirmedMs'].append((first+i-budget['kickStep'])/2)
            elif certain != possible and crossings(possible):
                rows['uncertainMs'].append((first+i-budget['kickStep'])/2)
        selected = np.concatenate((local[None], poses[np.array(steps)-first]))
        drawings = [paint['arch']['arch']['mesh'](base, name, mat, index, selected)[:2]
                    for name,mat in [paint['FRONT'][2], paint['FRONT'][0]]]
        for i,q in enumerate(shots, start=1):
            ms = q['ms']
            camera, = [c for c in q['isolated'] if c['isolate'] == vehicle]
            name = f'nose-{vehicle}-{ms}.jpg'
            if camera['image'] != name or camera['hash'] != hashlib.sha256((film/name).read_bytes()).hexdigest():
                raise ValueError('Mismatched nose image')
            packed = [(pos[i], f) for pos,f in drawings]
            pierce = paint['overlap']([p for p,_ in packed], [f for _,f in packed], [p[0] for p,_ in drawings])
            row = dict(ms=ms, image=name, drawingEdgeHits=(pierce or {}).get('hits',0), rays=[])
            certain, possible = bounds(timeline, q['step'])
            geometry = {label: [(selected[i],f) for f in triangles(sets)] for label,sets in [
                ('surviving',certain), ('possible',possible), ('includingRetired',timeline[0])]}
            row['drawingGrid384x256'] = projection(camera, packed, geometry)
            rows['shots'].append(row)
            for key in rays:
                if key[:2] != (vehicle,ms):
                    continue
                pending.discard(key)
                x, y = key[2:]
                probe = dict(x=x, y=y, drawing=layers(packed,camera,x,y))
                for part, (pos, faces), web in zip(PARTS, drawings, triangles(timeline[0])):
                    hit = probe['drawing'][part]
                    if hit:
                        ids = faces[hit['triangle']]
                        hit.update(rest_offset(pos[i,ids], pos[0,ids], *ray(camera,x,y), local, web))
                for label, faces in [('physical',certain),('possible',possible)]:
                    if label == 'possible' and certain == possible:
                        continue
                    by_part = triangles(faces)
                    hits = layers([(selected[i], f) for f in by_part],camera,x,y)
                    for part, tris in zip(PARTS,by_part):
                        if hits[part]:
                            tri = tris[hits[part]['triangle']]
                            hits[part]['nodes'] = [list(index)[j] for j in tri]
                    probe[label] = hits
                row['rays'].append(probe)
    if pending:
        raise ValueError(f'Unknown shot(s) {pending}')
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('rig', type=Path)
    cli.add_argument('folder', type=Path, nargs='?', help='Omit for an undeformed geometry check')
    cli.add_argument('--against', type=Path, help='Evaluate a replacement skin on the same physical states')
    cli.add_argument('--ray', action='append', nargs=4, type=int, default=[],
                     metavar=('CAR','MS','X','Y'), help='0 striker, 1 target, virtual 1536 x 1024')
    args = cli.parse_args()
    if args.folder is None:
        if args.against or args.ray:
            cli.error('--against and --ray require a recorded trial folder')
        report = rest_audit(args.rig)
    else:
        report = inspect(args.rig,args.folder,list(map(tuple,args.ray)),args.against)
    print(json.dumps(report, allow_nan=False))
