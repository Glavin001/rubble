# wall_force.py OUTLINES MASSFILE BUMPER_PREFIX WHEELTRACE: from the nodes' motion (central differences, outlines at 2 ms),
# the external force on the car along it and up, and where along the car height the wall's push acts:
# F = dP/dt; the pitch torque about the COM = dL/dt; the tyres' vertical forces (k (max - len)) and gravity taken
# out leave the wall's: its along force, its vertical force (friction) and the height of its line of action.
import json, sys, math
d = json.load(open(sys.argv[1])); names = d["node_names"][0]; M = d["moments"]
mf = json.load(open(sys.argv[2])); pre = sys.argv[3]
if "position" in mf["nodes"][0]:
    mass = {n["name"]: n["mass"] for n in mf["nodes"]}
    for w in mf["wheels"]:
        for k in ("node1", "node2"): mass[mf["nodes"][w[k]]["name"]] += w["mass"] / 2
    wz = [mf["nodes"][w["node1"]]["name"] for w in mf["wheels"]]
else:
    mass = {n["name"]: n["mass"] for n in mf["nodes"]}
    for w in mf["wheels"]:
        for h in w["hub"]: mass[h] += w["mass"] / len(w["hub"])
    wz = [w["hub"][0] for w in mf["wheels"]]
m = [mass.get(n, 0.0) for n in names]; Mt = sum(m)
P0 = M[0]["positions"][0]
c0 = [sum(mi * p[i] for mi, p in zip(m, P0)) / Mt for i in range(3)]
bf = [P0[i] for i, n in enumerate(names) if n.startswith(pre)]; b = [sum(p[i] for p in bf) / len(bf) for i in range(3)]
f = [b[0] - c0[0], b[2] - c0[2]]; L = math.hypot(*f); f = [f[0] / L, f[1] / L]
A = lambda p: p[0] * f[0] + p[2] * f[1]
W = [l.split() for l in open(sys.argv[4]) if l.startswith("wheels")]
wi = [names.index(h) for h in wz]
ts = [mm["t"] for mm in M]; g0 = min(p[1] for p in P0)
def state(k):
    P = M[k]["positions"][0]; dt = ts[k + 1] - ts[k - 1]
    V = [[(a - b) / dt for a, b in zip(M[k + 1]["positions"][0][i], M[k - 1]["positions"][0][i])] for i in range(len(P))]
    c = [sum(mi * p[i] for mi, p in zip(m, P)) / Mt for i in range(3)]
    pa = sum(mi * A(v) for mi, v in zip(m, V)); py = sum(mi * v[1] for mi, v in zip(m, V))
    # pitch angular momentum about the COM: sum m (ra * vy - ry * va), + = nose up
    lp = sum(mi * ((A(p) - A(c)) * v[1] - (p[1] - c[1]) * A(v)) for mi, p, v in zip(m, P, V))
    return P, c, pa, py, lp
print(f"mass {Mt:.0f} kg; t ms: wall along kN, wall up kN, tyres up kN (front, rear), wall's line of action above the lowest rest node m, COM height m")
S = {k: state(k) for k in range(1, len(M) - 1)}
for k in range(2, len(M) - 2):
    dt = ts[k + 1] - ts[k - 1]
    _, c, _, _, _ = S[k]; P = S[k][0]
    Fa = (S[k + 1][2] - S[k - 1][2]) / dt; Fy = (S[k + 1][3] - S[k - 1][3]) / dt; Tp = (S[k + 1][4] - S[k - 1][4]) / dt
    row = W[min(len(W) - 1, int(round(ts[k] / 0.004)))]
    lens = [float(row[2 + 8 * j]) for j in range(4)]; kk = [float(row[5 + 8 * j]) for j in range(4)]; mx = [float(row[3 + 8 * j]) for j in range(4)]
    Ft = [kk[j] * (mx[j] - lens[j]) for j in range(4)]
    # tyres' torque about the COM: vertical forces at the hubs' along positions
    Tt = sum(Ft[j] * (A(P[wi[j]]) - A(c)) for j in range(4))
    Fwy = Fy - sum(Ft) + Mt * 9.81
    # wall: along force Fa at height h and up force Fwy at the front face (along a_f): Tp = Tt + Fwy (a_f - a_c) - Fa (h - c_y)... sign: force along -a at height h above COM gives nose-up when h<c? compute
    af = max(A(p) for p in P)
    Tw = Tp - Tt
    h = (Fwy * (af - A(c)) - Tw) / Fa + c[1] if abs(Fa) > 1e3 else float("nan")
    fr = [j for j in range(4) if A(P[wi[j]]) > A(c)]
    print(f"t {ts[k]*1e3:6.0f}: wall along {Fa/1e3:7.0f}  up {Fwy/1e3:6.0f}  tyres F {sum(Ft[j] for j in fr)/1e3:5.1f} R {sum(Ft[j] for j in range(4) if j not in fr)/1e3:5.1f}  line {h-g0:6.2f}  COM {c[1]-g0:.2f}")
