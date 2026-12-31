"""Side-by-side kit solver recordings. See solver_study.py and README.md."""
import argparse
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw
from solver_study import cases, TIMES
from study import label, LIGHT, MUTED, MINT, GOLD

INK = "#0b131d"
PANEL = "#131f2c"
BLUE = "#88bdff"
W, H = 1856,1080


def wire(r,i,w=864,h=266):
    # Top view from the actual node buffer. +Z forward is right, +X left is up.
    # A fixed origin relative to the box throughout each clip.
    k=r.ids[i]
    box=r.scene['obstacles'][0]['box']
    center,half=np.asarray(box['centre']),np.asarray(box['half'])
    scale=(47 if r.side else 61 if r.half else 78)*2
    x0,z0=(-.36,-1.5) if r.side else (-.58 if r.half else 0,center[2]-half[2]-2.0)
    def xy(a):
        return np.stack((w+(a[...,2]-z0)*scale,h-(a[...,0]-x0)*scale),-1).round().astype(int)
    im=Image.new('RGB',(2*w,2*h),PANEL)
    draw=ImageDraw.Draw(im)
    for x in range(w%scale,2*w,scale):draw.line((x,0,x,2*h),fill="#223244")
    for y in range(h%scale,2*h,scale):draw.line((0,y,2*w,y),fill="#223244")
    a,b=xy(center-half),xy(center+half)
    draw.rectangle((a[0],b[1],b[0],a[1]),fill="#394859",outline=GOLD,width=4)
    pts=xy(r.xyz[k])
    for tri in r.scene['skin']:
        draw.polygon([tuple(pts[j]) for j in tri],fill="#21384b",outline="#58788a",width=2)
    flags=r.flags[k]
    # Draw each broken connection only at its endpoints, never across the gap.
    beams=np.asarray(r.scene['beams'])
    for j in np.flatnonzero(flags&2):
        draw.line([tuple(p) for p in pts[beams[j]]], fill="#c18a56",width=2)
    for x,y in pts:
        draw.ellipse((x-3,y-3,x+3,y+3),fill="#b6d0e4")
    for j in np.unique(beams[(flags&1)!=0]):
        x,y=pts[j]
        draw.ellipse((x-7,y-7,x+7,y+7), fill="#ff5757",outline="#ffddbe",width=2)
    return im.resize((w,h),Image.Resampling.LANCZOS)


def data_image(run,i):
    file=run.path/'sequence'/f'f{run.ids[i]:04d}.png'
    with Image.open(file) as im:
        return im.convert('RGB').resize((864,486),Image.Resampling.LANCZOS)


def frame(pair,i,structural=False):
    left,right=pair
    title="50% overlap wall" if left.half else "75° side post" if left.side else "Full-width wall"
    metric="Peak left shortening" if left.half else "Peak side crush" if left.side else "Peak shortening"
    im=Image.new("RGB",(W,H),INK)
    d=ImageDraw.Draw(im)
    label(d,45,45,"RUBBLE",28,MINT,"bold")
    label(d,220,45,f"{title}     /     {left.speed} km/h",32,LIGHT,"bold")
    label(d,1811,45,f"{TIMES[i]:+d} ms",32,LIGHT,"mono","rm")
    d.rectangle((45,84,1811,87),fill="#31465b")
    d.rectangle((45,84,45+int(1766*i/(len(TIMES)-1)),87),fill=MINT)
    for n,r in enumerate(pair):
        x=46+n*900
        tint=BLUE if n else MINT
        text="Apple M3 Max GPU" if n else "CPU reference"
        contact="continuous" if r.mode=='ccd' else "edge"
        label(d,x,124,text,27,tint,"bold")
        label(d,x+864,124,contact+" contact",21,MUTED,'regular','rm')
        k=r.ids[i]
        if structural:
            im.paste(wire(r,i,864,486),(x,154))
        else:
            im.paste(data_image(r,i),(x,154))
        flags=r.flags[k]
        broken=int((flags&1).sum())
        label(d,x,680,f'{metric}   {r.peak:,.0f} mm',24,LIGHT,'bold')
        label(d,x+864,680,f'{int((flags&2!=0).sum()):,} bent    /    {broken} broken',23,GOLD if broken else MUTED,'regular','rm')
        if not structural:
            im.paste(wire(r,i),(x,717))
        else:
            label(d,x,784,'FINAL YAW',18,MUTED,'bold')
            label(d,x,845,f'{r.yaw:+.2f}°',36,LIGHT,'bold')
            label(d,x+315,784,'ALL-NODE DEPTH',18,MUTED,'bold')
            label(d,x+315,845,f'{r.depth:.2f} mm',36,LIGHT,'bold')
    dist=np.linalg.norm((right.xyz[right.ids[i]]-left.xyz[left.ids[i]]).astype(float),axis=1)*1000
    if structural:
        label(d,46,935,f'Largest node separation   {dist.max():.2f} mm',25,LIGHT,'mono')
    label(d,46,1030,'Top view',20,LIGHT,'bold')
    for x,color,text in [(168,'#b6d0e4','Nodes'), (308,'#c18a56','Bent beams'),(497,'#ff5757','Broken ends')]:
        d.ellipse((x,1023,x+14,1037),fill=color)
        label(d,x+24,1030,text,20,MUTED)
    label(d,1808,1030,f'Node RMS   {np.sqrt((dist**2).mean()):.2f} mm    /    0.10× replay',22,LIGHT,'mono','rm')
    return im


def movie(root, batch, key, structural=False):
    # Half-width recordings have both matched exterior films. Older shots have
    # the CPU continuous exterior. All matched CPU-edge samples have node data.
    left = 'cpu' if structural or key.startswith('half') else 'ccd'
    pair=(batch[left],batch['gpu'])
    title=('nodes-' if structural else '')+key
    if not structural:
        from solver_study import read
        cams=[read(r.path/'sequence/camera.json') for r in pair]
        for attr in ('location','quaternion','lens','sensor_width','shot'):
            a,b = cams[0][attr],cams[1][attr]
            same = (a==b) if attr=='shot' else np.allclose(a,b,rtol=0,atol=1e-5)
            if not same:
                raise ValueError(f'{key} cameras differ at {attr}')
    cmd=['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{W}x{H}','-r','25/2','-i','pipe:0','-vf',
         'tpad=start_mode=clone:start=5:stop_mode=clone:stop=12,fps=25,format=yuv420p',
         '-c:v','libx264','-preset','fast','-crf','15','-threads','3','-movflags','+faststart',
         str(root/(title+'.pending.mp4'))]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i,ms in enumerate(TIMES):
            im=frame(pair,i,structural)
            if ms in (96,160,296):
                im.save(root/f'{title}-{ms}.jpg',quality=94,subsampling=0)
            proc.stdin.write(im.tobytes())
        proc.stdin.close()
        if proc.wait(timeout=100):
            raise RuntimeError(title)
    (root/(title+'.pending.mp4')).replace(root/(title+'.mp4'))


def join(out,items,dest):
    listing=out/f'{dest}.txt'
    listing.write_text(''.join(f'file {k}.mp4\n' for k in items))
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-f','concat','-i',str(listing),
                    '-c','copy','-movflags','+faststart',str(out/(dest+'.mp4'))],timeout=90,check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('previous',type=Path,nargs='?',help='also include earlier full wall and side post captures')
    p.add_argument('--nodes',action='store_true')
    p.add_argument('--only',nargs='+')
    a=p.parse_args()
    studies=dict(cases(a.root,a.previous))
    out=a.root/'video'
    out.mkdir(exist_ok=True)
    for key in (a.only or studies):
        print(key,flush=True)
        movie(out,studies[key],key,a.nodes)
    if not a.only:
        if a.nodes:
            join(out,['nodes-'+k for k in studies],'Matched-structure')
        else:
            join(out,[k for k in studies if k.startswith("half")],'Half-wall')
            if a.previous:
                join(out,[k for k in studies if not k.startswith("half")],'Previous-vs-GPU')
