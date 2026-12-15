import runpy
import unittest
from pathlib import Path

trace = runpy.run_path(str(Path(__file__).with_name('lamp_seats.py')))['trace']


class LampSeats(unittest.TestCase):
    def setUp(self):
        self.points = [[i*.2, 0., 0.] for i in range(4)]
        self.sites = [dict(name=str(i), at=p, to_at=p) for i, p in enumerate(self.points)]
        self.links = [(f'l{i}', f'c{i}', dict(beamType='|NORMAL', breakGroup=str(i),
                       beamDeform=2000., beamStrength=2500., rubbleBreakAtExpansion=True))
                      for i in range(4)]
        self.lamp = {f'l{i}':[x, -.07, z] for i, (x, _, z) in enumerate(self.points)}
        self.cover = {f'c{i}':[x, .07, z] for i, (x, _, z) in enumerate(self.points)}

    def sample(self, paired=False):
        return trace(self.points, self.sites[::-1], self.links, self.lamp, self.cover, paired=paired)

    def test_paired_travel_and_axis(self):
        with self.assertRaisesRegex(ValueError, 'travel'):
            self.sample(True)
        for _, _, spec in self.links:
            spec['deformLimitExpansion'] = .1
        self.points[0][0] += .03
        row = self.sample(True)[0]
        self.assertEqual((row['armMm'], row['travelMm'], row['axisMissMm']), (140, 14, 30))
        self.points[0][0] += .06
        with self.assertRaisesRegex(ValueError, 'clustering'):
            self.sample(True)

    def test_paired_rejects_shared_anchors_and_remote_ends(self):
        for _, _, spec in self.links:
            spec['deformLimitExpansion'] = .1
        self.links[1] = ('l0', *self.links[1][1:])
        with self.assertRaisesRegex(ValueError, 'shares an anchor'):
            self.sample(True)
        self.cover['c0'][1] = .19
        with self.assertRaisesRegex(ValueError, 'local grips'):
            self.sample(True)

    def test_patch_and_outer_envelope(self):
        self.assertTrue(all(r['local'] for r in self.sample()))
        self.cover['c0'][1] = .2
        self.assertFalse(self.sample()[0]['local'])
        self.cover['c0'][1] = .25
        with self.assertRaisesRegex(ValueError, 'envelope'):
            self.sample()

    def test_stale_source_and_missing_links(self):
        self.sites[0]['to_at'] = self.points[2]
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            self.sample()
        self.links.pop()
        with self.assertRaisesRegex(ValueError, 'independent'):
            self.sample()

    def test_repeated_pair_and_unbreakable_grip(self):
        self.links[1] = (*self.links[0][:2], self.links[1][2])
        with self.assertRaisesRegex(ValueError, 'duplicates'):
            self.sample()
        self.links[0][2]['beamStrength'] = float('inf')
        with self.assertRaisesRegex(ValueError, 'active'):
            self.sample()
