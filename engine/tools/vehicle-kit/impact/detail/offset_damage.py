"""Build a local NHTSA 7371 damage review from verified paired captures.

Run after offset_reference.py. Source files stay in the local study.
"""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def realign(src, dst, shift):
    """One millisecond per frame. Keep film at zero and shift only the simulation."""
    filt = (f"[0:v]split[r][s];[r]crop=iw/2:ih:0:0,trim=start_frame=20:end_frame=321,setpts=PTS-STARTPTS[a];"
            f"[s]crop=iw/2:ih:iw/2:0,trim=start_frame={20+shift}:end_frame={321+shift},setpts=PTS-STARTPTS[b];"
            "[a][b]hstack=inputs=2:shortest=1")
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(src),'-filter_complex',filt,'-an',
                    '-c:v','libx264','-threads','4','-crf','16','-preset','veryfast','-g','10',
                    '-bf','0','-r','30','-fps_mode','cfr','-movflags','+faststart',str(dst)], check=True)
    info = json.loads(subprocess.check_output(['ffprobe','-v','error','-of','json',
        '-show_entries','stream=nb_frames,nb_read_frames,r_frame_rate','-count_frames',str(dst)]))['streams'][0]
    if info['r_frame_rate'] != '30/1' or info.get('nb_frames') != '301' or info.get('nb_read_frames') != '301':
        raise ValueError('Rebased clip missing frames')


def travel(track, zero):
    pts = [p for p in track if p]
    if not pts or pts[0]['ms'] > zero or pts[-1]['ms'] < zero:
        raise ValueError('Missing target at onset')
    # Sub-frame zero by linear interpolation, threshold at first measured frame.
    start = next(i for i,p in enumerate(pts) if p['ms']>=zero)
    a, b = pts[max(0,start-1)], pts[start]
    origin = b['m']+(zero-b['ms'])*(b['m']-a['m'])
    return [next((p['ms']-zero for p in pts[start:] if p['m']-origin >= cm/100), None)
            for cm in (5,10,25,50,100)]


def build(run, control, reference, study):
    target = study/'damage'
    target.mkdir(exist_ok=True)
    fast = read(run/'film/budget.json')
    slow = read(control/'film/budget.json')
    movie = read(study/'fast/film.json')
    marks = read(study/'fast/motion.json')
    if (fast['rigDigest'] != slow['rigDigest'] or fast['launchKmh'] != 115 or slow['launchKmh'] != 50
            or any(fast[k]!=x[k] for x in (movie,marks) for k in ('nodesHash','zero'))
            or marks['movie'] != movie['movies']['009']['hash'] or movie['count'] != 321
            or not -20 <= fast['kickMs'] <= 0):
        raise ValueError('Wrong offset recordings')
    shift = round(fast['kickMs'])
    data = dict(fast=fast, slow=slow, shift=shift, hood=[],
                roof=[travel(marks[side]['cars'][1],zero) for side,zero in
                      [('real',0), ('sim',fast['kickMs'])]])
    for folder,record in [(control,slow),(run,fast)]:
        if digest(folder/'offset.nodes.json')!=record['nodesHash']:
            raise ValueError('Stale load data')
    for path in ['striker','hood']:
        track = read(study/'fast'/f'{path}.json')
        if track['nodesHash'] != fast['nodesHash'] or track['zero'] != fast['zero']:
            raise ValueError('Stale hood')
        frames = track['frames']
        data['hood'].append([[frames[i]['percent']['real'],frames[i+shift]['percent']['visible'],
                              frames[i+shift]['percent']['live']] for i in range(20,321)])
    for cam in ['004','009','010']:
        path = study/'fast'/f'film-{cam}.mp4'
        if digest(path) != movie['movies'][cam]['hash']:
            raise ValueError('Stale camera')
        realign(path, target/f'{cam}.mp4', shift)
    for cam in ['002','006','008','016']:
        name = f'v07371C{cam}.mp4'
        shutil.copyfile(reference/'media/videos'/name, target/name)
    for photo in [25,27,29,32,45]:
        name = f'v07371P{photo:03d}.jpg'
        shutil.copyfile(reference/'full'/name, target/name)
    data['tests'] = []
    for car in (1,2):
        test = read(reference/'api'/f'vehicle-detail-info-{car}.json')['results'][0]
        if test['vehicleNo']!=car or 'BUMPER REINFORCEMENT' not in test['vehicleCommentary']:
            raise ValueError('Expected bumper reinforcement measurements')
        data['tests'].append({k:float(v) for k,v in test.items() if k in
            ('maximumCrushDistance','vehicleTestWeight','vehicleLength','vehicleWidth','vehicleSpeed')
            or k.startswith('damageProfileDistances')})
    after = read(run/'inspect/after.json')
    if (after['nodesHash'] != fast['nodesHash'] or not after['isolated']
            or after['t'] != fast['cars'][0]['finalS'] or len(after['views'])!=8):
        raise ValueError('Stale inspection')
    for view in after['views']:
        path = run/'inspect'/view['image']
        if digest(path) != view['hash']:
            raise ValueError('Inspection image changed')
        shutil.copyfile(path, target/path.name)
    (target/'audit.json').write_text(json.dumps(data, allow_nan=False))
    shutil.copyfile(Path(__file__).with_suffix('.html'), target/'index.html')


if __name__ == '__main__':
    build(*map(Path,sys.argv[1:]))
