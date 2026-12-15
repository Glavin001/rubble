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

    def sample(self):
        return trace(self.points, self.sites[::-1], self.links, self.lamp, self.cover)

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
