"""B4. Native imported sections, an axial oscillator and paired pressure exposures."""
import json
from math import acos, cos, sin, sqrt

from contracts import require
from evidence import grade, inventory

# density, axial modulus, damping ratio and tensile limit in SI
STOCK = {"glass":(2500,70e9,.005,40e6), "brick":(1900,5e9,.01,1e6),
         "steel":(7850,200e9,.005,355e6)}


def authored(parts):
    # A 100 x thickness x 200 mm block each side of a single joint.
    rows = []
    for name,thickness in parts:
        density = STOCK.get(name,STOCK["brick"])[0]
        dims = [100,thickness,200]
        faces = []
        for i,dim in enumerate(dims):
            area = dims[i-1]*dims[i-2]
            for sign in (-1,1):
                axis = [0,0,0]
                axis[i] = sign
                faces.append(','.join(map(str,axis))+f"/{dim*500}/{area}")
        for i in range(2):
            key = f"{name}-{i}"
            rows.append([key,20*thickness*density,[key] if i==0 else [],
                         [f"{name}-0+{name}-1"],faces])
    return rows


def spring(stock,steps):
    """Closed form for the ramp-loaded axial spring before damage.

    y = k*x. The two roots of the kick-drift recurrence are r*exp(±iθ).
    The ramp particular solution is slope*h*(n-b). The homogeneous
    coefficients impose y(0)=y(1)=0 because the first kick has zero load.
    """
    rho,E,zeta,_ = stock
    h = 1e-6/steps
    w = sqrt(E/rho)/.2
    r = sqrt(1-2*zeta*w*h)
    theta = acos((1-.5*(w*h)**2-zeta*w*h)/r)
    b = 2*zeta/(w*h)
    c = ((b-1)/r-b*cos(theta))/sin(theta)

    def force(n):
        return 12e6*h*(n-b+r**n*(b*cos(n*theta)+c*sin(n*theta)))
    return force


def pull(run,thickness):
    parts = [("glass",thickness),("brick",160),("steel",4)]
    recipe = dict(authored=authored(parts),imported=run["inventory"])
    inventory({},**recipe)
    steps = run["steps"]
    require(run["name"]=="tension" and type(steps) is int and 1<=steps<=100,
            "invalid pull clock")
    failed = []
    for i,(name,width) in enumerate(parts):
        area = width*.0001
        _,E,_,limit = STOCK[name]
        force = spring(STOCK[name],steps)
        # Damage reads the spring at the beginning of a kick. Frame j
        # includes kicks with initial index (j-1)*steps through j*steps-1.
        crossing = next((n for n in range(2000*steps) if force(n)>=area*limit),None)
        expected = None if crossing is None else crossing//steps+1
        load = run["loads"][i]
        require(load==dict(type="point_force",body=name,chunk=1,direction=[0,0,1],point=None,
                           magnitude=dict(type="ramp",t0=0,t1=.002,value=24000)),
                "changed grip or loading curve")
        if crossing is not None:
            require(abs(run["peak"][i]/limit-1)<.005,"incorrect tensile capacity")
        first = None
        free = None
        for f in run["frames"]:
            n = f["step"]
            p,v,held = f["active"][i]
            if not held and first is None:
                first = n
                free = (p[2],v[2])
            if free:
                z,speed = free
                require(speed>0 and abs(speed-v[2])<1e-8 and
                        abs(p[2]-z-speed*(n-first)*1e-6)<1e-9,
                        "releasing a strip must leave it coasting")
            require(held==(first is None), "reconnected panel")
            require(abs(p[0]-.2*(i-1))<1e-10 and abs(p[1])<1e-10, "off-axis motion")
            applied = 12*(n-.5-.5/steps) if n and (first is None or n==first) else 0.
            require(abs(f["force"][i]-applied)<1e-6,"wrong applied load")
            if held:
                require(abs((p[2]-.2)*E*area/.2-force(n*steps))<.0001,
                        "wrong dynamic extension")
        require(first==expected,"failure differs from elastic limit crossing")
        failed.append(first)
    require([f["step"] for f in run["frames"]]==sorted(
        set(range(0,2001,10)) | {t for t in failed if t}),"incomplete pull")
    return failed,recipe


def pulse(run,pos):
    inventory({},authored([("left",160),("right",160)]),run["inventory"])
    require(run["name"]=="pulse" and run["loads"]==[
        dict(type="blast",time=0,tnt_mass=1,position=[*pos,.2])], "incorrect pressure input")
    failed = {}
    for f in run["frames"]:
        for i,(p,v,held) in enumerate(f["active"]):
            require(abs(p[0]-(4*i-2))<.001, "wrong pressure position")
            if not held:
                failed.setdefault(i,f["step"])
            require(held==(i not in failed), "support restored")
            if f["step"]<run["arrival"][i]:
                require(abs(f["impulse"][i])<1e-9 and abs(v[1])<1e-9,
                        "response before pressure arrival")
    require([f["step"] for f in run["frames"]]==sorted(
        set(range(0,3001,10))|set(failed.values())),"incomplete pressure record")
    for i,n in failed.items():
        require(0<run["arrival"][i]<n and run["frames"][-1]["active"][i][0][1]>.001,
                "no motion after local failure")
    return sorted(failed)


def measure(runs):
    require(len(runs)==5,"missing material control")
    (glass,brick,steel),recipe = pull(runs[0],2)
    thick,_ = pull(runs[1],8)
    require(thick==[None,brick,None],"wrong section control")
    a,b,c = runs[2:]
    near = pulse(a,(-2,-1))
    shifted = pulse(b,(2,-1))
    far = pulse(c,(0,-8))
    require(a["arrival"]==b["arrival"][::-1] and c["arrival"][0]==c["arrival"][1] and
            0<a["arrival"][0]<a["arrival"][1]<min(c["arrival"]),
            "wrong pressure travel order")
    for f,g in zip(a["frames"],b["frames"]):
        require(f["step"]==g["step"] and all(abs(x-y)<1e-8 for x,y in
                zip(f["impulse"],g["impulse"][::-1])), "asymmetric pressure control")
    j,k = a["frames"][-1]["impulse"]
    require(j>k>0 and min(c["frames"][-1]["impulse"])>0, "missing pressure exposure")
    record = dict(primary=dict(glass=glass,infill=brick,frame=steel,
                               near=near,shifted=shifted,far=far),companion=recipe)
    grade("B4",**record)
    return [record]


def challenge(runs):
    front,thick,left,right,far = runs
    for obj,key,value in [(front["inventory"][0],1,0),(front["inventory"][2],4,[]),
                          (front["frames"][30]["force"],0,0),
                          (front["frames"][30]["active"][0][0],2,.2),
                          (thick["frames"][-1]["active"][0],2,False),
                          (left,"arrival",[0,0]),(right,"loads",left["loads"]),
                          (far["frames"][-1]["active"][1],2,False)]:
        old,obj[key]=obj[key],value
        try:
            measure(runs)
        except ValueError:
            continue
        finally:
            obj[key]=old
        raise RuntimeError(f"accepted corrupted facade {key}")


def scene(folder):
    return measure(json.loads((folder/"B4-4/facade.json").read_text()))[0]
