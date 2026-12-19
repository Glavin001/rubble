import runpy
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("Offset measurements require NumPy")

loads = runpy.run_path(str(Path(__file__).with_name("offset_loads.py")))
damage = runpy.run_path(str(Path(__file__).with_name("offset_damage.py")))


class OffsetTests(unittest.TestCase):
    def test_right_tab_tracks_the_same_receiver_after_release(self):
        xyz = np.array([[[0., 0., -3.], [.12, 0., -3.], [.25, 0., -3.]],
                        [[.24, 0., -3.], [-.08, 0., -3.], [.25, 0., -3.]]])
        camera = dict(eye=[0,0,0], at=[0,0,-1], up=[0,1,0], fov=1.)
        def sample(cover):
            return loads['wing_track']({'tab':'fender_R'}, {'tab':[(0,2),(1,0)]},
                {'tab':dict(released=.5)}, ['p','f','g'], cover, xyz, 0, camera)
        row = sample({'p'})
        self.assertEqual(row['names'], ['p','f'])
        self.assertEqual(row['changeMm'], [0.,200.])
        self.assertEqual(row['points'][0][0], [576.,384.])
        self.assertEqual(row['release'], .5)
        with self.assertRaises(ValueError):
            sample({'f','g'})

    def test_cover_tabs_follow_both_ends_even_when_declared_on_the_fender(self):
        classify = loads['cover_carriers']
        ids = ['p', 'l', 'r', 'b']
        parts = {name: dict(nodes=[[], [node]]) for name, node in
                 zip(['bumper_F', 'fender_L', 'fender_R', 'body'], ids)}
        sites = {'wing1': [(0, 1)], 'wing2': [(2, 0)], 'body': [(1, 3)]}
        self.assertEqual(classify(parts, ids, sites), {'wing1': 'fender_L', 'wing2': 'fender_R'})
        for other in [(0, 2), (1, 3), (0, 0), (0, -1), (0, 4)]:
            with self.assertRaises(ValueError):
                classify(parts, ids, {'wing1': [(0, 1), other]})

    def test_fitted_panels_follow_ownership_and_require_mirrored_sides(self):
        owners = loads['tracked_parts']
        parts = {'fender_L': {'nodes': ['header']}}
        self.assertEqual(owners(parts, True), ['bumper_F', 'bumper_beam_F', 'hood'])
        parts['fender_L']['nodes'].append('node')
        with self.assertRaisesRegex(ValueError, 'paired physical'):
            owners(parts, True)
        parts['fender_R'] = parts['fender_L']
        self.assertIn('fender_R', owners(parts, True))
        with self.assertRaisesRegex(ValueError, 'paired physical'):
            owners(parts, False)
        parts['headlamp_l'] = parts['headlamp_r'] = parts['fender_L']
        self.assertIn('headlamp_l', owners(parts, True))
        self.assertIn('bumper_R', owners(parts, False))

    def test_sill_and_hinge_follow_positions_even_when_body_ids_change(self):
        stations = loads['MIDSIZE_LOWER']
        body = {prefix + side: [sign*x, y, z]
                for prefix, (x, y, z) in zip(('b48', 'b66'), stations.values())
                for sign, side in ((-1, 'r'), (1, 'l'))}
        resolve = loads['position_pair']
        names = {k: resolve(body, station, k) for k, station in stations.items()}
        # The test deliberately swaps the current production names.
        self.assertEqual(names, dict(sill=['b48l', 'b48r'], hingeFoot=['b66l', 'b66r']))
        groups = {k: [list(body).index(n) for n in pair] for k, pair in names.items()}
        xyz = np.zeros((3, 4, 3))
        xyz[1, :, 2] = 2
        xyz[2, :, 2] = [2.2, 2.4, 2.8, 3.2]
        d = loads['lower_tracks'](xyz, groups, 1)
        np.testing.assert_allclose(d['sillM'], [-2, 0, .3])
        np.testing.assert_allclose(d['hingeFootM'], [-2, 0, 1.])
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            resolve(dict(body, b99r=body['b48r']), stations['sill'], 'sill')
        body.pop('b48l')
        with self.assertRaisesRegex(ValueError, 'Absent'):
            resolve(body, stations['sill'], 'sill')

    def test_rear_cover_removes_cabin_motion_and_detects_multiplied_clip_capacity(self):
        ids = ['a','b','b17l','b17r','bpr1l','bpr1r','bprs5c']
        ref = np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1],[1,0,-1],[-1,0,-1],[0,0,-2]])
        posed = ref.copy()
        posed[4,0] += .125
        poses = np.stack([ref,posed @ np.diag([-1,1,-1])+5])
        spec = dict(beamType='|NORMAL',beamDeform=6000,breakGroup='clip')
        part = dict(nodes=[[],*[ [n] for n in ids[4:]]],
                    beams=[[],['bpr1l','b',spec],['bprs5c','a',spec]])
        check = lambda: loads['rear_cover'](ref,poses,[0,1,2,3],ids,part,0)
        self.assertEqual(check()['travelMm'][1],[125,0,0])
        self.assertEqual(check()['gapChangeMm'][1][1],0)
        self.assertGreater(check()['gapChangeMm'][1][0],0)
        self.assertEqual(check()['proofBoundN'],{'clip':12000})
        spec['beamDeform'] = 3000
        self.assertEqual(check()['proofBoundN'],{'clip':6000})
        spec['breakGroup'] = ''
        with self.assertRaisesRegex(ValueError,'attachment'):
            check()

    def test_rupture_by_strain_is_counted_once_even_with_a_force_limit(self):
        force = dict(beamStrength=1000)
        stroke = dict(beamStrength='FLT_MAX',rubbleBreakAtExpansion=True,deformLimitExpansion=.32)
        self.assertEqual(loads['link_limits']([force,stroke,{**stroke,**force},dict(beamStrength='FLT_MAX')]),
                         dict(total=4,finite=2,expansion=2,breakable=3))
        for limit in (0,None,float('nan')):
            with self.assertRaisesRegex(ValueError,'strain'):
                loads['link_limits']([{**stroke,'deformLimitExpansion':limit}])

    def test_rim_excludes_diagonals_and_reports_post_break_separation(self):
        ids=['hd5l','hds1l','c','d']
        part=dict(nodes=[[],[ids[0],.4133,-.7252,.7728],[ids[1],.6294,-.6082,.7933],['c'],['d'],['hd2l',.733,-.47,.8294]],
                  beams=[[]], triangles=[[],ids[:3],['c','d','hd5l']])
        xyz=np.zeros((3,4,3))
        xyz[:,1,0]=[.2,.25,.3]
        args=(part,ids,xyz,np.array([-.5,0,.5]))
        rim=loads['hood_rim'](*args,{})
        self.assertEqual((rim['count'],len(rim['unsupported'])),(4,4))
        self.assertFalse(rim['shoulder']['supported'])
        part['beams'].append(['hds1l','hd5l',dict(beamType='|NORMAL')])
        rim=loads['hood_rim'](*args,{(0,1):.5})
        self.assertEqual(len(rim['unsupported']),3)
        self.assertEqual(rim['shoulder'],dict(nodes=('hd5l','hds1l'),supported=True,
                                              lostMs=.5,chordMm=[250.,300.]))
        part['nodes'][2][1:] = [.6294,-.5411,.8194]
        self.assertIsNone(loads['hood_rim'](*args,{})['shoulder'])
        part['nodes'][-1][1:] = [.733,-.4276,.8426]
        self.assertTrue(loads['hood_rim'](*args,{})['shoulder']['supported'])
        part['nodes'][1][1]+=.05
        self.assertIsNone(loads['hood_rim'](*args,{})['shoulder'])

    def test_subcompact_uses_its_own_proxies_and_checks_both_spawn_orders(self):
        parts = dict(hood=dict(nodes=[[], ['hd1c', 0, -.65, .81], ['hd5l', .48, -.5, .8]]),
                     bumper_F=dict(nodes=[[], ['cover', 0, -.8, .5]]),
                     bumper_beam_F=dict(nodes=[[], ['bar', 0, -.7, .4], ['bpbeam_frg1l', .3, -.4, .4]]),
                     body=dict(nodes=[[]]))
        for side, sign in [('l', 1), ('r', -1)]:
            for points in loads['COMPACT_ANCHORS'].values():
                for name, (x, y, z) in points.items():
                    parts['body']['nodes'].append([name+side, sign*x, -z, y])
            for end, y in [('f', 0), ('r', 2.539)]:
                hub = 'hub_'+end+side
                parts[hub] = dict(nodes=[[], [hub+'_ai', sign*.6, y, .3]])
        rest = np.array([(x,z,-y) for p in parts.values() for _,x,y,z in p['nodes'][1:]])
        def car(pts):
            return dict(n=np.r_[np.pad(pts, ((0,0),(0,9))).ravel(), [0.,0.,0.,0.]])
        turn = np.array([[0.,0,1], [0,1,0], [-1,0,0]])
        check = runpy.run_path(str(Path(__file__).with_name('prepare.py')))['skin']['check_rest']
        def groups(target):
            return loads['compact_groups'](parts, [car(rest), car(target)], check)
        result = groups(rest@turn + 10)
        self.assertEqual(result['sill'], ['b46l','b46r'])
        self.assertEqual(result['bar'], ['bar'])
        self.assertEqual(result['cover'], ['cover'])
        self.assertIn('bs19r', result['cabin'])
        parts['body']['nodes'][1][0] = 'bs18l'
        self.assertIn('bs18l', groups(rest)['cabin'])
        self.assertIn('b11l', result['web'])
        self.assertEqual(loads['contact_regions'](parts,compact=True)['hood'], [0,1])
        with self.assertRaisesRegex(ValueError, 'node order'):
            groups(rest[::-1])
        parts['hub_rr']['nodes'][1][2] = 2.75
        with self.assertRaisesRegex(ValueError, 'wheelbase'):
            groups(rest)
        parts['hub_rr']['nodes'][1][2] = 2.539
        parts['body']['nodes'][1][2] += .1
        with self.assertRaisesRegex(ValueError, 'proxy'):
            groups(rest)

    def test_system_work_counts_target_gain_and_preserves_sign(self):
        cars = [dict(series=dict(pairWorkKj=[0., -10.], workKj=[0., -2.], contactKj=[0., -12.])),
                dict(series=dict(pairWorkKj=[0., 4.], workKj=[0., 3.], contactKj=[0., 7.]))]
        self.assertEqual(loads['signed_work'](cars), dict(ordinary=-6., continuous=1., total=-5.))
        cars[1]['series']['contactKj'][-1] = -7.
        with self.assertRaisesRegex(ValueError, 'Signed'):
            loads['signed_work'](cars)

    def test_cover_clip_rotation_excludes_body_motion_and_free_flight(self):
        ids = ['c0', 'c1', 'c2', 'c3', 'receiver', 'grip']
        ref = np.array([[0.,0,0], [1,0,0], [0,1,0], [0,0,1], [1,0,0], [1,1,0]])
        turn = np.array([[0.,0,1], [0,1,0], [-1,0,0]])
        xyz = np.stack([ref, ref@turn + 2, ref.copy(), ref.copy()])
        xyz[0,5,1] = 4.   # before kick
        xyz[2,5] = [1, 0, 1.02]
        xyz[3,5] = [1, -20, 0]  # detached
        edge = (4, 5)
        groups = {'bumper_F_bolt_1': [edge], 'headlamp_l_bolt_1': [(1,2)]}
        def clips(release):
            return loads['cover_clips'](ref, xyz, [0,1,2,3], ids, {'grip'}, groups,
                                        {edge: release}, np.array([-.5, 0., .5, 1.]))
        result = clips(1.)
        self.assertEqual(list(result), ['grip-receiver'])
        row = result['grip-receiver']
        self.assertEqual(row['spawnAxis'], [0.,1.,0.])
        self.assertEqual(row['maxSwingDeg'], 90.)
        self.assertEqual(row['samples'], 2)
        self.assertEqual(row['releaseMs'], 1.)
        self.assertEqual(row['extensionMm'], [0.,20.])
        self.assertEqual(row['maxAbsRelativeXyzMm'], [0.,1000.,1020.])
        self.assertNotIn('maxSwingDeg', clips(0.)['grip-receiver'])
        groups['bumper_F_bolt_1'].append(edge)
        with self.assertRaises(ValueError):
            clips(1.)

    def test_paired_onset_rejects_one_car_braking(self):
        v = np.array([[10, 0], [9, 0], [9, .01], [8.98, .03]])
        self.assertEqual(loads["onset"](v, 1000), 3)
        with self.assertRaises(ValueError):
            loads["onset"](v[:3], 1000)

    def test_rotating_target_with_only_one_bar_end_crushed(self):
        ref = np.array([[0.,0,0], [1,0,0], [0,1,0], [0,0,1], [1,0,2], [-1,0,2]])
        p = ref.copy()
        p[4,2] -= .45
        turn = np.array([[0.,0,1],[0,1,0],[-1,0,0]])
        samples = np.stack([ref, p@turn + [8., 2., -10.]])
        result = loads["setback"](ref, samples, [0,1,2,3], [4,5])
        np.testing.assert_allclose(result, [[0,0],[450,0]], atol=1e-8)

    def test_side_path_removes_pitch_but_preserves_latch_opening_in_3d(self):
        ids = "hd3c hd8c hd1c hd0l hd4l hd5l b7c b11l b22l b10l bpbeam_f0l".split()
        ref = np.zeros((len(ids)+4, 3))
        ref[-3:] = np.eye(3)
        ref[ids.index("b7c"), 1] = -.09
        pose = ref.copy()
        pose[ids.index("hd1c"), 0] = .12
        pose[ids.index("hd5l")] = [0., -.1, -.4]
        turn = np.array([[1,0,0], [0,0,1], [0,-1,0]])
        result = loads["front_path"](ref, np.array([pose@turn+2]), [-4,-3,-2,-1], ids)
        self.assertEqual(result["fitRms"], [0])
        self.assertEqual(result["restGauge"], 90)
        self.assertEqual(result["gauge"], [150])
        self.assertEqual(result["points"][0][ids.index("hd5l")], [0,-100,-400])

    def test_mass_and_cabin_are_distinct_after_part_loss(self):
        ref = np.array([[0.,0,0], [1,0,0], [0,1,0], [0,0,1], [0,0,2]])
        turn = np.array([[0.,0,1],[0,1,0],[-1,0,0]])
        poses = np.stack([ref@turn, ref@turn+[2.,0,1.]])
        poses[1,4,2] -= 1.
        result = loads['motion'](ref, np.array([1.,1.,1.,1.,4.]), poses, [0,1,2,3], 0)
        np.testing.assert_allclose(result['mountedM'], [0.,1.])
        np.testing.assert_allclose(result['massM'], [0.,.5])
        result = loads['motion'](ref, np.ones(5), np.stack([ref,ref@turn]), [0,1,2,3], 0)
        np.testing.assert_allclose(result['mountedM'], [0.,-.4], atol=1e-8)

    def test_shift_origin_before_testing_travel(self):
        track = [dict(ms=i, m=i*.04) for i in range(-2,5)] + [None]
        values = damage['travel'](track, -1.5)
        self.assertEqual(values, [1.5, 2.5, None, None, None])
        with self.assertRaises(ValueError):
            damage['travel'](track, -3)

    def test_latch_and_shoulder_are_not_also_counted_in_sheet(self):
        parts = dict(hood=dict(nodes=[[], ['hd1c'], ['hd5l'], ['hd0l']]),
                     engine=dict(nodes=[[], ['eng1']]))
        regions = loads['contact_regions'](parts)
        self.assertEqual(regions, dict(latch=[0], shoulder=[1], hood=[2], engine=[3]))
        ordinary = np.zeros((3,4,3))
        ordinary[0,0,2] = 100
        ordinary[1,0,2] = 12
        ordinary[2,1,1] = -20
        continuous = np.zeros_like(ordinary)
        continuous[1:,2,0] = 3
        d = loads['regional_impulses'](ordinary,continuous,regions,0)
        self.assertEqual(d['latch']['pair'][-1],[0,0,12])
        self.assertEqual(d['shoulder']['pair'][-1],[0,-20,0])
        self.assertEqual(d['hood']['continuous'][-1],[3,0,0])
        self.assertEqual(d['hood']['pair'][-1],[0,0,0])
        with self.assertRaises(ValueError):
            loads['regional_impulses'](ordinary,continuous,dict(regions,extra=[2]),0)

    def test_ordinary_contact_consumed_on_next_update(self):
        v = np.zeros((3, 2, 1, 3))
        v[:, :, 0, 2] = [[8, 0], [4, 4], [13, -19]]
        cars = [[{"budget": {"nextPairNs": [[0, [0, 0, j]]] if j else []}}
                 for j in pair] for pair in [(-4, 4), (0, 0), (9, -9)]]
        work, impulse = loads["pair_work"](cars, v)
        np.testing.assert_allclose(work, [[0, 0], [-24, 8], [0, 0]])
        np.testing.assert_allclose(impulse.sum(axis=1), 0.)
        cars[0][0]["budget"]["nextPairNs"] *= 2
        with self.assertRaises(ValueError):
            loads["pair_work"](cars, v)
