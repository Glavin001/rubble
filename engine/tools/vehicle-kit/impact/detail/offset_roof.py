"""Stable kit midsize cabin stations in the authored, front-axle coordinate system.

Skin sampling numbers change with panel and contact geometry. In particular
bs19l has been on both the roof and the cowl. Use the same four bilateral
stations in every reduction, and reject missing or ambiguous locations.
"""
import numpy as np

STATIONS = np.array([[sign*x,y,z] for x,y,z in (
    (.6148,1.3549,-1.2174), (.5242,1.3925,-1.3051),
    (.5300,1.4262,-1.9672), (.4836,1.4112,-2.2376))
    for sign in (1,-1)])


def resolve(ids, rest):
    rest = np.asarray(rest)
    if rest.shape != (len(ids),3) or len(set(ids)) != len(ids) or not np.isfinite(rest).all():
        raise ValueError('Need unique midsize nodes in the authored coordinate system')
    # Stay within rounding of an exported station. Never choose a different
    # point simply because it is the nearest surviving one.
    matches = np.linalg.norm(STATIONS[:,None]-rest,axis=2) <= .0002
    if not np.all(matches.sum(axis=1)==1):
        raise ValueError('Missing or ambiguous roof station in midsize export')
    names = [ids[i] for i in matches.argmax(axis=1)]
    if not all(n.startswith('b') and n.endswith(s) for n,s in zip(names,'lr'*4)):
        raise ValueError('Expected bilateral midsize body stations')
    return names


def from_rows(rows):
    return resolve([r[0] for r in rows], [[x,z,-y] for _,x,y,z,*_ in rows])
