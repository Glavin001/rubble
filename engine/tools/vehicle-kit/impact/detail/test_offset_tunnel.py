from pathlib import Path
import runpy
import unittest

import numpy as np

probe = runpy.run_path(str(Path(__file__).with_name('offset_tunnel.py')))
MS = probe['FLOOR']['MS']


class TunnelTest(unittest.TestCase):
    def setUp(self):
        # Hat with two 100 mm legs and 200 mm across the top. Extrude in
        # vehicle Z so an incorrect cut in vehicle X misses the section.
        side = np.array([[.1, .2, -1.2], [.1, .3, -1.2], [-.1, .3, -1.2], [-.1, .2, -1.2]])
        pts = np.vstack([side, side + [0, 0, .2]])
        self.tri = pts[[t for i in range(3) for t in ([i, i+1, i+4], [i+4, i+1, i+5])]]
        self.part = dict(name='tunnel_c_s3', kind='shell', area_m2=.08,
                         box_lo_m=[-.1, .2, -1.2], box_hi_m=[.1, .3, -1.])
        self.rest = np.array([[.13, .16, -1.1], [-.13, .16, -1.1]])
        self.xyz = np.repeat(self.rest[None], 601, axis=0)
        self.times = (np.arange(601)/2).tolist()
        self.check = dict(startMm=260., changeMm=[0.]*len(MS), lateralChangeMm=[0.]*len(MS))

    def test_developed_length_and_endpoint_offsets(self):
        report = probe['section'](self.part, self.tri[::-1], self.rest)
        self.assertEqual(report['stationMm'], -1100.)
        self.assertEqual(report['developedMm'], 400.)
        self.assertEqual(report['endpointOffsetsMm'], [50., 50.])
        self.assertEqual(report['reachMm'], 500.)
        self.assertEqual(report['chainMm'][0], [100., 200., -1100.])
        self.assertEqual(report['chainMm'][-1], [-100., 200., -1100.])

    def test_refuse_wrong_or_damaged_sheet_and_wrong_station(self):
        check = probe['section']
        for error in [dict(name='floor_pan_c'), dict(area_m2=.1), dict(box_lo_m=[-.2, .2, -1.2])]:
            with self.assertRaises(ValueError):
                check(self.part | error, self.tri, self.rest)
        for rest in [self.rest[::-1], self.rest + [0, 0, 2], self.rest + [0, 0, float('nan')]]:
            with self.assertRaises(ValueError):
                check(self.part, self.tri, rest)

    def test_require_exactly_one_open_chain(self):
        pts = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, 0, 0],
                        [0, -1, 0], [1, -1, 0]], dtype=float)
        links = [[0, 1], [2, 1]]
        np.testing.assert_array_equal(probe['chain'](pts[links]), pts[:3])
        for extra in [[[1, 0]], [[2, 0]], [[1, 3]], [[3, 4]], [[3, 4], [4, 5], [5, 3]], [[0, 0]]]:
            with self.assertRaises(ValueError):
                probe['chain'](pts[links + extra])

    def measure(self):
        return probe['measure'](self.xyz, self.times, 500., MS, self.check)

    def test_peak_at_half_millisecond_and_decomposition(self):
        self.xyz[128, 0] += [.04, 0, -.4]
        self.xyz[129, 0] += [.04, -.4, -.4]
        self.check['changeMm'][MS.index(64)] = 240.
        self.check['lateralChangeMm'][MS.index(64)] = 40.
        report = self.measure()
        self.assertEqual(report['peak'], dict(ms=64.5, spanMm=640.312, excessMm=140.312,
                                              lateralMm=300., verticalMm=-400., longitudinalMm=-400.))
        self.assertEqual(report['samples']['excessMm'][MS.index(64)], 0.)
        self.assertEqual(report['samplesAbove'], 1)
        self.assertEqual(report['firstAboveMs'], 64.5)

    def test_clock_and_gauge_consistency(self):
        self.assertIsNone(self.measure()['firstAboveMs'])
        self.times[85] = 42.
        with self.assertRaisesRegex(ValueError, '2 kHz'):
            self.measure()
        self.times[85] = 42.5
        self.check['changeMm'][-1] = 1.
        with self.assertRaisesRegex(ValueError, 'verified floor'):
            self.measure()
        self.check['changeMm'][-1] = 0.
        self.xyz[93] = np.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            self.measure()


if __name__ == '__main__':
    unittest.main()
