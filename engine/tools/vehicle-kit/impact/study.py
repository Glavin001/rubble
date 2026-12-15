#!/usr/bin/env python3
"""Compose a measurement film from stored track shots, without advancing physics.

Needs Pillow and numpy, ffmpeg and ffprobe. The clean track.mp4 is never
modified. The track shot runs at nominal and one tenth speed. An optional
close-up (detail.mp4 with corresponding PNGs) plays at one fifth speed.
Every point in the structural replay is projected from the same run.
"""
import argparse
import functools
import json
import os
from pathlib import Path
import subprocess
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sound import RATE, track
from review import case

W,H = 1600,900
FPS = 50
INK = '#11191e'
LIGHT = '#f3f6fb'
MUTED = '#b5c1cb'
MINT = '#8cebd4'
GOLD = '#ffbf6b'


@functools.lru_cache(None)
def font(size,style='regular'):
    choices = {
        'bold': ('/System/Library/Fonts/Avenir Next.ttc',0, 'DejaVuSans-Bold.ttf'),
        'regular': ('/System/Library/Fonts/Avenir Next.ttc',5, 'DejaVuSans.ttf'),
        'mono': ('/System/Library/Fonts/Menlo.ttc',0,'DejaVuSansMono.ttf')
    }
    path,index,alt = choices[style]
    if os.path.isfile(path):
        return ImageFont.truetype(path,size,index=index)
    return ImageFont.truetype(alt,size)


def label(draw,x,y,value,size=21,color=LIGHT,style='regular',anchor='lm'):
    draw.text((x,y),value,fill=color,font=font(size,style),anchor=anchor)


def projections(run,sc,cam):
    """Rubble world to recorded camera. Film fit is horizontal, pixel aspect 1."""
    pos = np.fromfile(run/'film/nodes.bin','<f4').reshape(sc['frames'],sc['node_count'],3)
    q,a,b,c=cam['quaternion']
    rot = np.array([[1-2*(b*b+c*c),2*(a*b-q*c),2*(a*c+q*b)],
                    [2*(a*b+q*c),1-2*(a*a+c*c),2*(b*c-q*a)],
                    [2*(a*c-q*b),2*(b*c+q*a),1-2*(a*a+b*b)]])
    xyz = (pos[:,:,[0,2,1]]*[1,-1,1]-cam['location']) @ rot
    f = W*cam['lens']/cam['sensor_width']
    return [W/2,H/2]+xyz[:,:,:2]*[-f,f]/xyz[:,:,2:]


class Shot:
    def __init__(self,run):
        self.run=run
        self.sc=json.loads((run/'film/scene.json').read_text())
        self.data=case(run)
        self.data.pop('flags')
        self.data.pop('positions')
        views=self.data.pop('views')
        self.close='detail' in views
        self.inside='inside' in views
        cam=views['track']['camera']
        self.points=projections(run,self.sc,cam)
        self.bars=np.asarray(self.sc['beams'])
        self.length=np.asarray(self.sc['beam_is_length'])
        self.flags=np.fromfile(run/'film/beam_flags.bin','u1').reshape(-1,len(self.bars))
        self.t=self.data['times_ms']
        self.n=len(self.t)
        self.side=self.sc['scenario']=='S13'
        self.title="Oblique side impact" if self.side else "Full-width frontal impact"
        self.test="254 mm square post   /   75°" if self.side else "Rigid wall"
        self.metric='car.side_crush_left_' if self.side else 'car.crush_'
        self.speed=self.sc['speed_kmh']

    def structure(self,img,k):
        bg = Image.blend(img,Image.new('RGB',img.size,INK),.70)
        # Two transparent layers avoid bright saturation in densely triangulated regions.
        for state,color in [(0,(112,222,219,119)),(2,(255,175,74,235))]:
            layer=Image.new("RGBA",(W*2,H*2))
            d=ImageDraw.Draw(layer)
            selected = self.length & (self.flags[k]==state)
            for seg in (self.points[k,self.bars[selected]]*2).astype('i4').reshape(-1,4).tolist():
                d.line(seg,fill=color,width=3 if state else 2)
            if not state:
                for x,y in (self.points[k]*2).astype('i4'):
                    d.ellipse((x-4,y-4,x+4,y+4),fill=(223,255,253,214))
            layer=layer.resize((W,H),Image.Resampling.BILINEAR)
            bg.paste(layer,mask=layer.getchannel('A'))
        return bg

    def frame(self,k,mode):
        source={'close':'detail','inside':'inside'}.get(mode,'track')
        img=Image.open(self.run/source/f'f{k:04d}.png').convert('RGB')
        if img.size!=(W,H):
            if img.width*H!=img.height*W:
                raise ValueError("Expected a 16:9 image")
            img=img.resize((W,H),Image.Resampling.LANCZOS)
        if mode=='bars':
            img=self.structure(img,k)
        if self.side and mode not in ('close','inside'):
            # Clear the lower third during peak intrusion. Translate the
            # projection and the plate together, never move the car by itself.
            img=img.crop((0,36,W,H+36))
        d=ImageDraw.Draw(img,'RGBA')
        m=self.data['metrics']
        rate={'realtime':'1.0×','slow':'0.1×','close':'0.2×','bars':'0.1×','inside':'0.1×'}
        # Camera slate and timer, kept clear of the vehicle.
        d.rounded_rectangle((32,28,367,79),radius=6,fill=(13,21,28,229))
        for a in (0,10,20):
            d.polygon([(47+a,63),(57+a,43),(64+a,43),(54+a,63)],MINT)
        label(d,94,54,'RUBBLE',20,LIGHT,'bold')
        label(d,199,54,'/   KIT MIDSIZE',17,MUTED,'mono')
        if mode!='end':
            d.rounded_rectangle((1310,28,1568,79),radius=6,fill=(13,21,28,229))
            label(d,1331,54,rate[mode],22,MINT,'mono')
            label(d,1545,54,f'{self.t[k]:+4.0f} ms',23,LIGHT,'mono','rm')
        if mode=='inside':
            d.rectangle((0,H-79,W,H),fill=(12,20,26,243))
            d.line((0,H-79,round(W*k/(self.n-1)),H-79),fill=MINT,width=3)
            label(d,36,H-38,"Structural cutaway",26,LIGHT,'bold')
            for x,color,name in [(410,'#ff8769','Rails and reinforcement'),
                                 (788,'#ffc763','Mechanical assemblies'),
                                 (1158,'#83dfdf','Body'),(1340,'#d7dce0','Cabin trim')]:
                d.rounded_rectangle((x,H-48,x+19,H-29),radius=4,fill=color)
                label(d,x+31,H-38,name,21,LIGHT)
            return img
        if mode=='close':
            # Keep the contact patch and rocker clear in this tighter shot.
            d.rounded_rectangle((32,H-72,344,H-24),radius=6,fill=(13,21,28,220))
            label(d,54,H-48,f"CLOSE-UP  /  {self.speed:g} km/h",20,MINT,'mono')
            return img
        # Keep a clock independent of the changing test-specific measurements.
        d.rectangle((0,H-115,W,H),fill=(12,20,26,242))
        d.line((0,H-115,round(W*k/(self.n-1)),H-115),fill=MINT,width=3)
        label(d,37,822,self.title,29,LIGHT,'bold')
        label(d,37,864,f"{self.sc['scenario']}   /   {self.speed:g} km/h   /   {self.test}",19,MUTED,'regular')
        row=self.data['audit']['frames'][k]
        if mode=='bars':
            label(d,652,822,"BENT BEAMS",17,GOLD,'mono')
            label(d,652,860,f"{row['bent']:,}  /  {self.length.sum():,}",28,LIGHT,'mono')
            label(d,940,822,"BROKEN",17,MUTED,'mono')
            label(d,940,860,str(row['broken']),28,LIGHT,'mono')
            label(d,1165,822,"GLASS TRIGGERS",17,MUTED,'mono')
            panes=[u for u in self.data['units'] if u['kind'] in ('tempered','laminated')]
            count=sum(u['broken_ms'] is not None and u['broken_ms']<=self.t[k] for u in panes)
            label(d,1165,860,f"{count}  /  {len(panes)}",28,LIGHT,'mono')
            d.rounded_rectangle((32,704,408,758),radius=5,fill=(13,21,28,227))
            label(d,52,731,'Permanent beam deformation',21,GOLD,'bold')
        elif mode=='end':
            for x,title,value in [(620,"PEAK SIDE CRUSH" if self.side else "PEAK LENGTH LOSS",f"{m[self.metric+'peak']*1000:.0f} mm"),
                                  (938,"RESIDUAL",f"{m[self.metric+'residual']*1000:.0f} mm"),
                                  (1228,"PLASTIC WORK",f"{m['all.plastic_work_j']/1000:.1f} kJ")]:
                label(d,x,822,title,17,MUTED,'mono')
                label(d,x,860,value,28,MINT,'mono')
        else:
            label(d,660,822,"FORCE ESTIMATE",17,MUTED,'mono')
            label(d,660,860,f"{round(self.data['force'][k]):,} kN",28,LIGHT,'mono')
            force=np.array(self.data['force'])
            xy=[(950+600*i/(self.n-1),872-60*v/max(force)) for i,v in enumerate(force)]
            d.line(xy,'#405258',width=3)
            if k:
                d.line(xy[:k+1],MINT,width=3)
            x,y=xy[k]
            d.ellipse((x-5,y-5,x+5,y+5),fill=LIGHT)
        return img

    def scene(self,mode):
        # 50 encoded frames per second. No interpolation: each slow-motion
        # frame is shown twice, full speed shows one of each five samples.
        if mode=='realtime':
            sequence=[(0,28)]+[(k,1) for k in range(0,self.n,5)]+[(self.n-1,35)]
            return sequence,28/FPS,1
        if mode=='close':
            return [(k,1) for k in range(self.n)]+[(self.n-1,24)],0,5
        return [(k,2) for k in range(self.n)]+[(self.n-1,70 if mode=='bars' else 14)],0,10


def compose(shots,dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as cache:
        movie=Path(cache)/'frames.mp4'
        audio=Path(cache)/'sound.wav'
        chapters=Path(cache)/'chapters.txt'
        titles={'realtime':'Full speed','slow':'Slow motion','close':'Close-up',
                'inside':'Cutaway','bars':'Beam deformation'}
        markers=[';FFMETADATA1','title=Rubble | Kit midsize impact study']
        offset=0
        cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24',
             '-s',f'{W}x{H}','-r',str(FPS),'-i','-','-threads','4','-c:v','libx264',
             '-preset','veryfast','-crf','15','-pix_fmt','yuv420p',str(movie)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder, wave.open(str(audio),'wb') as wav:
            wav.setparams((2,2,RATE,0,'NONE','not compressed'))
            for shot in shots:
                modes=['realtime','slow']
                if shot.close:
                    modes.append('close')
                if shot.inside:
                    modes.append('inside')
                for mode in modes+['bars']:
                    print(shot.run.name,mode,flush=True)
                    frames,at,scale=shot.scene(mode)
                    count=sum(n for _,n in frames)
                    length=count/FPS
                    label='Side post' if shot.side else 'Wall'
                    markers.extend(['[CHAPTER]', f'TIMEBASE=1/{FPS}', f'START={offset}',
                                    f'END={offset+count}', f'title={label} | {titles[mode]}'])
                    offset+=count
                    signal=track(shot.data,length,at,scale)
                    wav.writeframes((signal*32767*({'bars':.52,'inside':.67}.get(mode,1))).astype('<i2').tobytes())
                    for j,(k,n) in enumerate(frames):
                        view='end' if j==len(frames)-1 and mode=='bars' else mode
                        pixels=shot.frame(k,view).tobytes()
                        for _ in range(n):
                            encoder.stdin.write(pixels)
            encoder.stdin.close()
            if encoder.wait(timeout=60):
                raise RuntimeError('Film encoding failed')
        chapters.write_text('\n'.join(markers)+'\n')
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(movie),'-i',str(audio),
                        '-i',str(chapters),'-map','0:v:0','-map','1:a:0',
                        '-map_metadata','2','-map_chapters','2',
                        '-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart',
                        '-metadata','comment=Rubble CPU reference. Sound synthesized from force, beam and glass events.',
                        str(dest)],check=True,timeout=60)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest',type=Path)
    p.add_argument('runs',nargs='+',type=Path)
    args=p.parse_args()
    compose([Shot(run) for run in args.runs],args.dest)
