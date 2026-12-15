from pathlib import Path
import runpy
import unittest

import numpy as np

probe = runpy.run_path(str(Path(__file__).with_name('offset_floor.py')))
MS = probe['MS']


class FloorTest(unittest.TestCase):
    def setUp(self):
        self.times = (np.arange(601) / 2).tolist()
        self.rest = np.array([[.4, .2, -1.], [-.4, .2, -1.], [.1, .2, -1.]])
        self.xyz = np.repeat(self.rest[None], len(self.times), axis=0)
        self.names = ['left', 'right', 'inside']
        self.widths = {'mid': dict(nodes=['left', 'right'])}
        self.links = {'inside-left': dict(nodes=['inside', 'left'])}

    def measure(self, lost=None, world=None):
        return probe['measure'](self.xyz if world is None else world, self.xyz, self.names,
                                self.widths, self.links, lost or [], self.times)

    def test_rigid_motion_and_off_axis_change(self):
        rotation = np.eye(3)[[2, 0, 1]]
        world = self.xyz.copy()
        world[1:] = self.xyz[1:] @ rotation + 4
        row = self.measure(world=world)['widths']['mid']
        self.assertEqual(row['changeMm'], [0.] * len(MS))
        self.xyz[128, 0, 2] += .6
        row = self.measure()['widths']['mid']
        self.assertEqual(row['changeMm'][MS.index(64)], 200)
        self.assertEqual(row['lateralChangeMm'][MS.index(64)], 0)

    def test_peak_between_reports_and_release(self):
        self.xyz[125, 0, 0] -= .09
        self.xyz[128, 0, 0] += .06
        self.xyz[188, 0, 0] += .2
        result = self.measure([['left', 'inside', 94.]])
        beam = result['links']['inside-left']
        self.assertEqual(beam['changeMm'], [0, 0, 0, 60, None, None, None])
        self.assertEqual((beam['peakMs'], beam['peakChangeMm']), (62.5, -90))
        self.assertEqual(result['widths']['mid']['peakChangeMm'], 200)
        with self.assertRaisesRegex(ValueError, 'before onset'):
            self.measure([['inside', 'left', 0.]])

    def test_missing_frame_and_station_identity(self):
        self.times[17] += .5
        with self.assertRaisesRegex(ValueError, '2 kHz'):
            self.measure()
        self.times[17] -= .5
        self.names[:2] = self.names[1::-1]
        with self.assertRaisesRegex(ValueError, 'Reversed'):
            self.measure()

    def test_gauges_follow_renumbered_nodes(self):
        spec = probe['GAUGES']
        body = {str(i)+s: (sign*x, y, z) for i, (_, _, (x, y, z)) in enumerate(spec.values())
                for s, sign in [('l', 1), ('r', -1)]}
        hard = [dict(name=n, pos_m=p) for _, n, p in spec.values()]
        gauges = probe['CABIN']['gauges']
        self.assertEqual(len(gauges(body, hard, spec)), len(spec))
        hard[-1]['name'] = 'different_station'
        with self.assertRaisesRegex(ValueError, 'torque_box'):
            gauges(body, hard, spec)

    def test_filter_transverse_members_and_reject_duplicates(self):
        body = dict(zip(self.names, self.rest))
        body['aft'] = [.4, .2, -1.4]
        body['rail'] = [.1, 1., -1.]
        spec = dict(beamType='|NORMAL', beamDeform=1200, beamSpring=120000)
        rows = [('left', s, spec) for s in ('aft', 'rail', 'inside')]
        links = probe['transverse'](body, rows)
        self.assertEqual(list(links), ['inside-left'])
        self.assertEqual(links['inside-left']['restMm'], 300)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            probe['transverse'](body, rows + [('inside', 'left', spec)])

    def test_source_weld_correspondence(self):
        members = ['floor_cross_member_'+side+suffix for side in 'lr' for suffix in ('', '_2')]
        names = ['floor_pan_c', 'sill_l', 'tunnel_c', *members]
        model = dict(parts=[dict(id=i, name=n) for i, n in enumerate(names)],
                     joins=[dict(a=i, b=j, kind='spotweld', count=1, points_m=[[.1, .2, -1.15]])
                            for i in range(3, 7) for j in range(3)])
        body = dict(zip(self.names, self.rest))
        probe_welds = probe['source_members']
        weld, = probe_welds(model, body)[members[0]]['tunnelWelds']
        self.assertEqual((weld['nearest'], weld['gapMm']), ('inside', 150))
        model['joins'][2].update(count=3, points_m=[[.1, .2, -1.15], [.1, .2, -1.15], [.1, .2, -1.05]])
        row = probe_welds(model, body)[members[0]]
        self.assertEqual(len(row['tunnelWelds']), 2)
        self.assertEqual(row['tunnelCentroid']['gapMm'], 100)
        model['joins'][-1]['count'] = 2
        with self.assertRaisesRegex(ValueError, 'Invalid weld'):
            probe_welds(model, body)
        model['joins'].pop()
        with self.assertRaisesRegex(ValueError, 'tunnel welds'):
            probe_welds(model, body)


if __name__ == '__main__':
    unittest.main()
