"""Optional synthesized sound for the presentation film.

This is a sonification, not an acoustic simulation. Excite decaying modes from
the recorded force, additions to the yielded set and glass damage events.
No sound files, user recordings, procedural damage, or changes to solver inputs.
"""
import numpy as np

RATE = 48000


def band_noise(rng, n, lo, hi):
    """Sound with soft band edges, normalized to unit RMS."""
    f = np.fft.rfftfreq(n, 1/RATE)
    roll = 1 / np.sqrt((1+(f/hi)**6)*(1+(lo/(f+.01))**6))
    y = np.fft.irfft(np.fft.rfft(rng.standard_normal(n))*roll, n)
    return y/(np.sqrt(np.mean(y*y))+.00001)


def track(case, duration, start, dilation):
    rng = np.random.default_rng(30 + int(case['speed_kmh']))
    n = round(duration*RATE)
    t = np.arange(n)/RATE
    y = np.zeros(n)
    ms = np.array(case['times_ms'])
    time = start + (ms-ms[0]) * (.001*dilation)
    force = np.maximum(0,np.array(case['force']))
    scale = max(1.,force.max())
    weight = (scale/1250)**.25
    rise = np.interp(t,time,force/scale,left=0,right=0)
    deformed = np.array([row['bent'] for row in case['audit']['frames']])
    changes = np.maximum(0,np.diff(deformed, prepend=0))
    # A short rising roll before impact.
    motion = np.clip((t-start+.20)/.24,0,1)
    y += .016*band_noise(rng,n,80,880)*motion*np.exp(-np.maximum(0,t-time[ms>=0][0])*4/dilation)
    y += weight * rise**.61 * (.19*band_noise(rng,n,34,190)+.063*band_noise(rng,n,155,2150))
    # Excite different modes on the side and the front. A slowed replay has
    # a lower resonant sound, without a 10x pitch drop below audibility.
    pitch = dilation**(-.22)
    def ping(at, gain, freq, decay, metallic=False):
        lo = max(0,int(RATE*at))
        hi = min(lo+int(5*RATE*decay),n)
        if lo >= hi:
            return
        tt = np.arange(hi-lo)/RATE
        phase = 2*np.pi*freq*tt
        attack = np.minimum(1,tt*1800)
        tone = np.sin(phase)+.34*np.sin(phase*1.616)+.16*np.sin(phase*2.491)
        if metallic:
            tone += .36*rng.standard_normal(len(tt))*np.exp(-tt*75)
        y[lo:hi] += gain * attack * tone * np.exp(-tt/decay)
    for i, (sec, delta) in enumerate(zip(time, changes)):
        step = force[i]-(force[i-1] if i else 0)
        if step>.055*scale:
            gain = weight*np.sqrt(step/scale)
            ping(sec,gain*.58,rng.uniform(72,98)*pitch,.085/pitch)
            ping(sec,.24*gain,rng.uniform(210,430)*pitch,.046/pitch,True)
        if delta<1:
            continue
        for j in range(int(np.sqrt(delta))):
            ping(sec+rng.uniform(0,.004*dilation),.053*weight,rng.uniform(220,2650)*pitch,rng.uniform(.008,.034)/pitch,True)
    for u in case['units']:
        if u['broken_ms'] is None or u['kind'] not in ('tempered','laminated'):
            continue
        when = start+(u['broken_ms']-ms[0])*.001*dilation
        if when < 0:
            continue
        for j in range(38 if u['kind']=='tempered' else 10):
            delay = rng.exponential(.065/pitch)
            ping(when+delay,.029*np.exp(-delay*5),rng.uniform(1600,7300)*pitch,rng.uniform(.01,.055)/pitch)
    # Early reflections, staggered slightly between the two channels.
    out = np.stack([y,y],axis=1)
    for c in range(2):
        for delay in rng.uniform(.019,.42,41):
            m = int(delay*RATE)
            if m<n:
                out[m:,c] += y[:-m]*(.102*np.exp(-delay*8)*rng.choice([-1,1]))
    out *= np.minimum(1,np.minimum(t,duration-t)*7)[:,None]
    return np.tanh(out*1.4)*.73
