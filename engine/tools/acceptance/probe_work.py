"""Reconstruct the largest glazing impacts from the 2 kHz recording."""
from math import dist, isfinite

from contracts import require


def normal_balance(frames, links, j, tip_g):
    """Independent isolated-row balance for the mounted glazing fixture.

    The energy ledger uses velocities before the spring kick and after
    contact. The impulse responds to the *free* (post-kick) speed. They
    differ substantially on the second impact. Zero closing at the end
    predicts a stopping work, not a bound on all other contact laws.
    """
    row = frames[j]["contact"]["loss"]
    n, ids, weights = row["normal"], row["ids"], row["weights"]
    tip = ids[-1]
    require(5<=tip_g<=10 and ids==[0,1,2,tip] and tip in (6,9),
            "expected mounted glazing")
    mass = (.1,.1,.1,tip_g*.001)
    projection = {i:w/m for i,w,m in zip(ids,weights,mass)}
    mu = 1 / sum(w*w/m for w,m in zip(weights,mass))
    rest, old, p, end = [frames[k]["positions"] for k in (0,j-2,j-1,j)]

    def along(a,b):
        return sum(z*(v-u) for z,u,v in zip(n,a,b))

    def speed(a,b):
        return 2000*sum(w*along(a[i],b[i]) for i,w in zip(ids,weights))

    # Gravity cancels between the tip and the three mobile shard nodes.
    # Each zero-damping spring takes the actual length at j-1. A broken
    # tie had already stopped applying a force at that step.
    kicks = dict(Shard=0.,Glass=0.,Film=0.,Probe=0.)
    for k,(a,b,role) in enumerate(links):
        if k in frames[j-1]["broken"]:
            continue
        stiffness = dict(Shard=200000,Glass=200000,Film=5000,
                         Probe=3750 if tip in (a,b) else 100000)[role]
        length = dist(p[a],p[b])
        require(length>0, f"collapsed spring at {j}")
        normal_force = stiffness*(length-dist(rest[a],rest[b]))*along(p[a],p[b])/length
        kicks[role] += normal_force*(projection.get(a,0)-projection.get(b,0))/2000
    pre, post = speed(old,p), speed(p,end)
    free = pre+sum(kicks.values())
    predicted = mu*(post-free)
    # Same absolute resolution as the independent projectile momentum
    # check. This assumes no competing impulse on these four nodes.
    require(abs(predicted-row["impulse"])<.00006, f"unexplained normal impulse at {j}")
    return dict(mass_kg=mu, pre=pre, free=free, post=post, kicks=kicks,
                impulse_ns=predicted, stop_work_j=-.5*mu*pre*free if free<0 and pre<0 else None)


def impact(frames, j, tip_g):
    # Symplectic Euler drifts with the post-kick velocity. The five
    # projectile nodes are free. Gravity has no Z component and the probe
    # springs cancel in their sum. Validate the isolated tip/fragment row
    # only where the recorded loss is large enough to resolve reliably.
    def velocity(k, i):
        a, b = (frames[n]["positions"][i] for n in (k-1, k))
        return [(y-x)*2000 for x, y in zip(a, b)]

    def momentum(k):
        mass = tip_g / 1000
        return sum(m*velocity(k, i)[2] for i, m in enumerate([mass]+[(.5-mass)/4]*4, -5))

    row = frames[j]["contact"]["loss"]
    require(j >= 2 and row["split"] == 3 and row["ids"] == [0, 1, 2, len(frames[j]["positions"])-5],
            f"unexpected contact pair at {j}")
    n, weights = row["normal"], row["weights"]
    require(abs(dist(n, (0,0,0))-1) < 1e-5 and n[2] > 0 and
            len(weights)==4 and weights[-1]==1 and max(weights[:3])<=0 and abs(sum(weights))<1e-5,
            f"invalid contact direction or interpolation at {j}")
    def speed(k):
        return sum(w*sum(a*b for a,b in zip(n,velocity(k,i))) for w,i in zip(weights,row["ids"]))
    pre, post = speed(j-1), speed(j)
    impulse = (momentum(j)-momentum(j-1))/n[2]
    # f32 positions at <0.5 m have <=30 nm spacing. Differencing twice
    # at 2 kHz bounds momentum error on 0.5 kg by 0.00006 N s.
    require(abs(pre-row["pre"]) < .0002 and abs(post-row["post"]) < .0002 and
            impulse > 0 and abs(impulse-row["impulse"]) < .00006 and row["prior"] == 0,
            f"tip impulse disagrees with motion at {j}")
    work = .5*(pre+post)*impulse
    require(abs(work-row["work"]) <= .0002*abs(impulse)+.00003*abs(pre+post),
            f"wrong impulse work at {j}")
    return work


def verify(frames, tip_g, total, variant, links):
    require([f["step"] for f in frames] == list(range(181)), "missing glazing interval")
    ledger = [f["contact"]["work_j"] for f in frames]
    require(ledger[0] == 0 and all(map(isfinite, ledger)) and abs(ledger[-1]-total)<.0001,
            "inconsistent glazing work history")
    for j in range(1, len(frames)):
        change = ledger[j]-ledger[j-1]
        if change < -.001:
            work = impact(frames, j, tip_g)
            require(abs(work-change)<.001, f"unattributed tip loss at {j}")
            balance = normal_balance(frames, links, j, tip_g)
            stop = balance["stop_work_j"]
            stop_text = f"{stop:+.5f} J" if stop is not None else "not closing before kick"
            print(f"{variant} · step {j} · {j/2:g} ms · tip against centre face "
                  f"{work:+.5f} J · cumulative {ledger[j]:+.5f} J")
            print(f"  effective {1000*balance['mass_kg']:.4f} g · normal m/s "
                  f"{balance['pre']:+.5f} before kick, {balance['free']:+.5f} free, "
                  f"{balance['post']:+.5f} after contact · probe {balance['kicks']['Probe']:+.5f}, "
                  f"film {balance['kicks']['Film']:+.5f}")
            print(f"  reconstructed {balance['impulse_ns']:.6f} N s · stop work {stop_text} "
                  f"· remaining before step {.3125+ledger[j-1]:+.5f} J")
