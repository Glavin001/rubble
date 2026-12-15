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
