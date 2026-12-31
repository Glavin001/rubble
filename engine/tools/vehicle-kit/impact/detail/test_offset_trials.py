import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile
import unittest

trials = runpy.run_path(str(Path(__file__).with_name("offset_trials.py")))


class TrialTests(unittest.TestCase):
    def test_single_key_gap_survives_a_broken_streak(self):
        def frame(ms, real, visible, key=True):
            def line(width):
                return [[0., .5], [width/1152., .5]]
            return dict(ms=ms, section=dict(real=line(real), visible=line(visible)),
                        views={'009':dict(ref=dict(key=key))})
        samples = [frame(0,100,100),frame(20,50,82),frame(42,50,51),
                   frame(64,30,90,False),frame(94,28,82),frame(170,30,90)]
        trials['review'](samples, True)
        self.assertEqual([f['keyGap'] for f in samples], [None,32,None,None,54,None])
        self.assertFalse(any(f['review'] for f in samples))
        samples[2] = frame(42,50,80)
        trials['review'](samples, True)
        self.assertEqual([f['ms'] for f in samples if f['review']], [20,42,94])
        trials['review'](samples, False)
        self.assertTrue(all(f['keyGap'] is None and not f['review'] for f in samples))

    def test_single_key_gap_respects_manual_endpoint_error(self):
        def frame(ms, end):
            return dict(ms=ms, section=dict(real=[[0.,0.],[end/1152.,0.]],
                        visible=[[0.,0.],[40/1152.,0.]]), views={'009':dict(ref=dict(key=True))})
        samples = [frame(0,40), frame(20,30)]
        trials['review'](samples, True)
        self.assertIsNone(samples[1]['keyGap'])

    def test_mixed_or_unknown_render_controls_need_explicit_diagnosis(self):
        query = 'sheetFracture=1'
        settings = trials['render_settings']
        check = trials['check_render']
        current = settings(dict(query=query,rimTear=True,renderQuery=query+'&rimTear=1'))
        old = settings(dict(query=query,rimTear=True))
        self.assertFalse(current['legacy'])
        self.assertTrue(old['legacy'])
        self.assertFalse(check([current,old],False))
        unknown = settings(dict(query=query))
        self.assertIsNone(unknown['rimTear'])
        for pair in ([current, settings(dict(query=query,rimTear=False))], [current,unknown],
                     [unknown,unknown], [current,settings(dict(query='sheetFracture=0',rimTear=False))]):
            with self.assertRaisesRegex(ValueError,'diagnostic-render'):
                check(pair,False)
            self.assertTrue(check(pair,True))
        for bad in [dict(query=query,rimTear=True,renderQuery=query+'&rimTear=0'),
                    dict(query=query,renderQuery=query+'&rimTear=1'),dict(query=query,rimTear='0'),
                    dict(query='sheetFracture=0',rimTear=True),dict(query=query+'&rimTear=0'),
                    dict(query=query+'&'+query)]:
            with self.assertRaises(ValueError):
                settings(bad)

    def test_compare_local_hood_rim_only_when_declared(self):
        settings = trials['render_settings']
        old = dict(query='sheetFracture=1', rimTear=False, renderQuery='sheetFracture=1&rimTear=0')
        explicit = dict(old, hoodRim=True, renderQuery=old['renderQuery']+'&hoodRim=1')
        pair = [settings(old),settings(explicit)]
        self.assertTrue(trials['check_render'](pair,True))
        with self.assertRaises(ValueError):
            trials['check_render'](pair,False)
        for bad in (dict(old, hoodRim=True), dict(explicit, hoodRim=1),
                    dict(old, renderQuery=explicit['renderQuery']),
                    dict(query='sheetFracture=1&hoodRim=1',rimTear=False)):
            with self.assertRaises(ValueError):
                settings(bad)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'requires video tools')
    def test_reference_includes_last_decoded_frame(self):
        realign = runpy.run_path(str(Path(__file__).with_name('offset_damage.py')))['realign']
        with tempfile.TemporaryDirectory() as name:
            dest = Path(name)
            film = dest/'paired.mp4'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=black:s=64x32:r=30',
                            '-vf',"drawbox=w=32:h=32:color=white:t=fill:enable='eq(n,320)'",
                            '-frames:v','321','-c:v','libx264','-bf','0',str(film)],check=True)
            realign(film,dest/'shifted.mp4',-10)
            digest = hashlib.sha256(film.read_bytes()).hexdigest()
            frames = trials['reference_frames']
            frames(film,digest,dest,'009',[0,300])
            for i,bright in enumerate([False,True]):
                rgb = subprocess.check_output(['ffmpeg','-v','error','-i',str(dest/f'real-009-{i}.jpg'),
                                               '-f','rawvideo','-pix_fmt','gray','-'])
                self.assertEqual(rgb[0]>128,bright)
            with self.assertRaisesRegex(ValueError,'Incomplete'):
                frames(film,digest,dest,'009',[0,301])
            with self.assertRaisesRegex(ValueError,'Stale'):
                frames(film,'other',dest,'009',[0,300])

    def test_pulls_must_cover_both_sides_on_one_solver(self):
        cases = runpy.run_path(str(Path(__file__).resolve().parents[2]/'pull_check.py'))['cases']
        doc = dict(complete=True, binaryHash='solver', rigDigest='car', progressive=True,
                   checks=[dict(node=n, stroke=s, expected=e, error=None)
                           for n, group in cases(True, True, True) for s,e in group])
        doc['checks'][1]['error'] = 'early release'
        with tempfile.TemporaryDirectory() as name:
            one, two = Path(name)/'one', Path(name)/'two'
            one.write_text(json.dumps(doc))
            result = trials['pull_reports']([one])['car']
            self.assertEqual(result['total'],34)
            self.assertEqual(result['failed'],[doc['checks'][1]])
            with self.assertRaisesRegex(ValueError,'Duplicate'):
                trials['pull_reports']([one,one])
            doc.update(binaryHash='other',rigDigest='second')
            two.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError,'solver'):
                trials['pull_reports']([one,two])
            doc['checks'].pop()
            two.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError,'Missing'):
                trials['pull_reports']([two])
            two.write_text('{"complete":false}')
            with self.assertRaisesRegex(ValueError,'Incomplete'):
                trials['pull_reports']([two])

    def test_rear_rejects_wrong_clock_or_missing_sites(self):
        times = [(i-60)/2 for i in range(661)]
        cover = dict(proofBoundN={'bumper_R_bolt_1':6000},gapChangeMm=[[0,0]]*661)
        cover['gapChangeMm'][61]=[4,2]
        car = dict(rearCover=cover,series=dict(sinceKickMs=times),sites={'bumper_R_bolt_1':{}})
        self.assertEqual(trials['cover_report'](car)['peaks'],[4,2])
        car['sites'].clear()
        with self.assertRaisesRegex(ValueError,'ratings'):
            trials['cover_report'](car)
        times[60]=1
        with self.assertRaisesRegex(ValueError,'Misaligned'):
            trials['cover_report'](car)

    def test_partial_fastener_damage_is_not_release(self):
        links = dict(first=0, released=None, links=3, lost=1)
        car = dict(sites={'clip':links})
        self.assertEqual(trials['fasteners'](car), [dict(site='clip',first=0,release=None)])
        links.update(lost=3, released=42.5)
        self.assertEqual(trials['fasteners'](car)[0]['release'],42.5)
        car['coverCarriers'] = {'clip': 'fender_R'}
        self.assertEqual(trials['fasteners'](car)[0]['carrier'], 'fender_R')
        for t in (None, -1, 42.25, 301):
            links.update(released=t)
            with self.assertRaisesRegex(ValueError,'clip'):
                trials['fasteners'](car)

    def test_projection_disagreement_is_distinct_from_film_review(self):
        check = trials['section_disagreement']
        sample = dict(percent=dict(visible=48, live=75), fixed=dict(pct=42.5))
        self.assertEqual(check(sample), dict(paint=-27, points=-32.5))
        self.assertEqual(check(sample | dict(fixed=None)), dict(paint=-27))
        self.assertEqual(check(sample | dict(percent=dict(live=None, visible=90))), {})
        self.assertEqual(check(dict(percent=dict(live=50, visible=69.99))), {})
        self.assertEqual(check(dict(percent=dict(live=50, visible=70))), dict(paint=20))

    def test_review_requires_persistent_manual_disagreement_before_braking(self):
        def sample(ms, ratio, key=True):
            def line(length):
                return [[0,0],[.3*length,0]]
            return dict(ms=ms, views={'009':dict(ref=dict(key=key))},
                        section=dict(real=line(ratio), visible=line(1), live=line(.9)))
        rows=[sample(0,1),sample(20,.6),sample(42,.3),sample(64,.3,False),
              sample(94,.3),sample(170,.4)]
        trials['review'](rows, True)
        self.assertEqual([r['ms'] for r in rows if r['review']], [20,42,94])
        rows[1]=sample(20,.91)
        trials['review'](rows, True)
        self.assertFalse(any(r['review'] for r in rows))
        rows[1]=sample(20,.5)
        trials['review'](rows, False)
        self.assertFalse(any(r['review'] for r in rows))

    def test_motion_uses_the_impact_sample_and_rejects_partial_data(self):
        clock = [i*.5 for i in range(-60,601)]
        series = dict(mountedM=clock, cabinM=clock, massM=clock, sillM=clock, sinceKickMs=clock)
        budget = dict(cars=[dict(series=series),dict(series=series.copy())])
        tracks = trials['cabin_motion'](budget)
        self.assertEqual(tracks[1]['massM'], list(range(-20,301)))
        self.assertNotIn('sillM', tracks[0])
        self.assertEqual(tracks[1]['hingeFootM'], list(range(-20,301)))
        compact = trials['cabin_motion'](dict(budget, assembly='subcompact'))
        self.assertNotIn('hingeFootM', compact[0])
        self.assertIn('sillM', compact[1])
        budget['groups'] = dict(sill=['s1','s2'], hingeFoot=['a','b'])
        with self.assertRaisesRegex(ValueError, 'hinge pillar'):
            trials['cabin_motion'](budget)
        for car in budget['cars']:
            car['series']['hingeFootM'] = [2*v for v in clock]
        updated = trials['cabin_motion'](budget)
        self.assertEqual(updated[1]['sillM'][84], 64)
        self.assertEqual(updated[1]['hingeFootM'][84], 128)
        with self.assertRaisesRegex(ValueError, 'separate sill'):
            trials['cabin_motion'](dict(budget, groups=dict(sill=['s1','s2'], hingeFoot=['s2','a'])))
        series.pop('mountedM')
        with self.assertRaises(ValueError):
            trials['cabin_motion'](budget)

    def test_after_ignores_only_the_extra_lamp_readout(self):
        a = dict(t=.5, cars=[dict(n=[0]),dict(n=[1])])
        b = dict(t=.5, cars=[dict(n=[0],lamps={}),dict(n=[1])])
        trials['paired_poses']([a],[b])
        b['cars'][1]['n'][0]=2
        with self.assertRaisesRegex(ValueError,'crash poses'):
            trials['paired_poses']([a],[b])

    def test_disk_requires_an_independent_fit(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('Needs NumPy')
        locate = runpy.run_path(str(Path(__file__).with_name("offset_motion.py")))['locate']
        seed=dict(x=513,y=403,angle=0)
        image=np.zeros((768,1152,3),dtype=np.uint8)
        self.assertIsNone(trials['marker'](image.tobytes(),seed,locate))
        v,u=np.mgrid[-20:21,-20:21]
        image[380:421,480:521][(u*v<0)&(u*u+v*v<20**2)]=230
        p=trials['marker'](image.tobytes(),seed,locate)
        self.assertAlmostEqual(p['x'],500,delta=.5)
        self.assertAlmostEqual(p['y'],400,delta=.5)

    def test_both_cars_and_time_cut(self):
        series = {k: [v]*61 for k,v in dict(sinceKickMs=0, contactKj=-3, pairWorkKj=-2,
            workKj=-1, restReleaseKj=1, breakReleaseKj=.5, totalChangeKj=-5,
            positionKj=1,otherKj=-1.5,residualKj=-.5, pairNs=0, barMm=12, vz=2).items()}
        car = dict(series=series, sites={"bumper_F_bolt_1":dict(released=0),
            "hood_hinge_l":dict(first=0,released=None), "hood_latch":dict(first=.5,released=.5), "headlamp_l_bolt_0":dict(released=0),
            "headlamp_l_bond_1":dict(released=None)}, breaks=[["bpf1","bpf2",0],["bpf2","bpf3",1],["hd0l","hd1l",0],["hd0l","b1l",0]])
        budget = dict(cars=[car,car])
        row, = trials['stats'](budget,[0])
        self.assertEqual(row['contactKj'], -6)
        for c in row['cars']:
            self.assertEqual(c['mounts']['hinges'], dict(total=1, started=1, released=0))
            self.assertEqual(c['mounts']['latch'], dict(total=1, started=0, released=0))
            self.assertEqual(c['mounts']['cover'], dict(total=1, started=1, released=1))
            self.assertIsNone(c['mounts']['fender'])
            self.assertEqual(c['hoodLinks'], 1)
            self.assertEqual(c['clips'], ["bumper_F_bolt_1"])
            self.assertEqual((c['hood'], c['strips']), ([],1))
            self.assertEqual((c['lampBolts'], c['lampSeams'], len(c['bolts']),len(c['seams'])),(1,1,1,0))
        for k in ['sinceKickMs','residualKj','pairNs','pairWorkKj','positionKj']:
            series[k][60] += 1
            with self.assertRaises(ValueError):
                trials['stats'](budget,[0])
            series[k][60] -= 1

    def test_stale_camera_or_wrong_impact_clock(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            film=root/'film'
            film.mkdir()
            raw=b'{"query":"sheetFracture=1"}'
            (root/'offset.nodes.json').write_bytes(raw)
            digest=hashlib.sha256(b'{}').hexdigest()
            info=dict(trial=True, clock='opposed-5Ns', zero=81, kickStep=81,
                      rigDigest='test',nodesHash=hashlib.sha256(raw).hexdigest(),
                      query='sheetFracture=1&record=1&clean=1&survey=1')
            (film/'budget.json').write_text(json.dumps(info))
            shots=[]
            for ms in (0,20,42,64,94,134,145,170,250,300):
                step=81+2*ms
                views={cam:digest for cam in trials['CAMS']}
                for cam in views:
                    (film/f'{cam}-{ms}.jpg').write_bytes(b'{}')
                shots.append(dict(ms=ms,step=step,tracks=[dict(step=step)]*2,views=views))
            (film/'trial.json').write_text(json.dumps(dict(info,shots=shots,query='sheetFracture=0')))
            with self.assertRaisesRegex(ValueError,'Stale trial launch'):
                trials['verify'](root)
            (film/'trial.json').write_text(json.dumps(dict(info,shots=shots)))
            trials['verify'](root)
            (film/'010-145.jpg').write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError,'Stale camera'):
                trials['verify'](root)
            (film/'budget.json').write_text(json.dumps(dict(info,kickStep=82)))
            with self.assertRaisesRegex(ValueError,'clock'):
                trials['verify'](root)


class SurveyTests(unittest.TestCase):
    def test_rolling_both_cars_requires_checked_treads(self):
        check = trials['height_control']
        q = 'mode=drive&rideHeight=tyres&continuous=1'
        cars = [dict(spawnRims={i: dict(firstTreadMm=0) for i in range(4)}) for _ in range(2)]
        self.assertEqual(check(q,True,cars), ('mode=drive&continuous=1',True))
        for s, allowed in [(q,False),(q+'&rideHeight=tyres',True),(q.replace('tyres','auto'),True)]:
            with self.assertRaises(ValueError):
                check(s,allowed,cars)
        cars[1]['spawnRims'][2]['firstTreadMm'] = -1
        with self.assertRaises(ValueError):
            check(q,True,cars)

    def test_lateral_placement_requires_opt_in_and_preserves_all_other_flags(self):
        f=trials['placement']
        q='mode=drive&pairX=0.43735&continuous=1'
        self.assertEqual(f(q,True),('mode=drive&continuous=1',.43735))
        for flags,allowed in [(q,False),(q+'&pairX=0',True),(q.replace('0.43735','NaN'),True)]:
            with self.assertRaises(ValueError):
                f(flags,allowed)

    def test_identify_intact_comparison_without_masking_other_differences(self):
        normalize = trials['comparison_query']
        original = 'speed=115&sheetFracture=1&continuous=1'
        compact = 'speed=115&sheetFracture=0&intactSurvey=1&continuous=1'
        self.assertEqual(normalize(compact,'subcompact'),original)
        self.assertNotEqual(normalize(compact.replace('115','90'),'subcompact'),original)
        with self.assertRaises(ValueError):
            normalize(compact,None)
        self.assertEqual(normalize(original,'subcompact'),original)
        for bad in (original+'&intactSurvey=1', original+'&sheetFracture=0',
                    compact+'&sheetFracture=1', compact+'&intactSurvey=0',
                    compact.replace('&intactSurvey=1','')):
            with self.assertRaises(ValueError):
                normalize(bad,'subcompact')

    def test_projected_faces_skip_holes_and_never_double_count_folds(self):
        sample = dict(views={'009': dict(tape=[[.1,.5]], nodes=[
            [.1,.5],[.2,.8],[.3,.5],[.25,.5],[.4,.8],[.5,.5],[.7,.5],[.9,.5],[.8,.7]])},
            triangles=[[0,1,2],[3,4,5],[6,7,8]])
        self.assertEqual(trials['occupied'](sample),
                         [[[.1,.5],[.5,.5]],[[.7,.5],[.9,.5]]])
        sample['triangles'] = []
        self.assertEqual(trials['occupied'](sample), [])
        sample['triangles'] = [[0,1,-1]]
        with self.assertRaises(ValueError):
            trials['occupied'](sample)
