#!/usr/bin/env python3
"""Minimal cuts behind each ghost triangle's open edges (docs/measurements/ghost-triangles.md).

Input: `ghost_triangles <mod> --json FILE`. A *unit* is what breaks at once: a break group
(every holding beam of the group) or one holding beam with no group; beams that never break
join their nodes for good. For each open edge (p, q) of a ghost triangle: the fewest units
whose breaking separates p from q (max flow, unit capacities), and the units of one such cut.

    python3 tri_cuts.py FILE.json [--edges]
"""
import json
import sys
from collections import Counter, defaultdict, deque


def main():
    d = json.load(open(sys.argv[1]))
    show = "--edges" in sys.argv
    names, parts, beams, tris = d["names"], d["parts"], d["beams"], d["tris"]
    n = len(parts)
    par = list(range(n))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for a, b, holds, brk, g, kind, lb in beams:
        if holds and not brk:
            par[find(a)] = find(b)
    units = defaultdict(list)  # unit key -> beams
    for j, (a, b, holds, brk, g, kind, lb) in enumerate(beams):
        if holds and brk:
            units[("g", abs(g)) if g else ("b", j)].append(j)
    ukeys = list(units)

    def label(u):
        if u[0] == "g":
            j = units[u][0]
            a, b = beams[j][0], beams[j][1]
            return f"group{u[1]}({names[a]}-{names[b]},{len(units[u])}b)"
        a, b = beams[u[1]][0], beams[u[1]][1]
        return f"beam{u[1]}({names[a]}-{names[b]})"

    def mincut(p, q):
        # nodes: components, then 2 per unit
        comp = {}
        for i in range(n):
            comp.setdefault(find(i), len(comp))
        base = len(comp)
        cap = defaultdict(lambda: defaultdict(int))
        INF = 10**9
        for k, u in enumerate(ukeys):
            ui, uo = base + 2 * k, base + 2 * k + 1
            cap[ui][uo] = 1
            for j in units[u]:
                for e in (beams[j][0], beams[j][1]):
                    c = comp[find(e)]
                    cap[c][ui] = INF
                    cap[uo][c] = INF
        s, t = comp[find(p)], comp[find(q)]
        if s == t:
            return 0, []
        flow = 0
        while flow < 8:
            prev = {s: None}
            dq = deque([s])
            while dq and t not in prev:
                x = dq.popleft()
                for y, c in cap[x].items():
                    if c > 0 and y not in prev:
                        prev[y] = x
                        dq.append(y)
            if t not in prev:
                break
            y = t
            while prev[y] is not None:
                x = prev[y]
                cap[x][y] -= 1
                cap[y][x] += 1
                y = x
            flow += 1
        # the cut: units whose in-node is reachable and out-node not
        seen = {s}
        dq = deque([s])
        while dq:
            x = dq.popleft()
            for y, c in cap[x].items():
                if c > 0 and y not in seen:
                    seen.add(y)
                    dq.append(y)
        cut = [ukeys[k] for k in range(len(ukeys)) if base + 2 * k in seen and base + 2 * k + 1 not in seen]
        return flow, cut

    hist = Counter()
    for t in d["ghosts"]:
        nodes, kills = tris[t]
        kills = [k for k in kills if k != 4294967295]
        killu = set()
        for k in kills:
            g = beams[k][4]
            killu.add(("g", abs(g)) if g else ("b", k))
        for a, b in ((nodes[0], nodes[1]), (nodes[1], nodes[2]), (nodes[2], nodes[0])):
            f, cut = mincut(a, b)
            hist[f] += 1
            if show:
                print(f"tri {t} {names[a]}({parts[a]})-{names[b]}({parts[b]}): min cut {f}: "
                      + ", ".join(label(u) + ("*" if u in killu else "") for u in cut))
    print("edges of ghost triangles by min cut (units):", dict(sorted(hist.items())))


if __name__ == "__main__":
    main()
