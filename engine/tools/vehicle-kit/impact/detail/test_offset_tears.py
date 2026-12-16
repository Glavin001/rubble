"""A local face loss can leave intact load paths around the opening."""
from pathlib import Path
import runpy
import unittest

import numpy as np

audit = runpy.run_path(str(Path(__file__).with_name('offset_tears.py')))


def sheet():
    # Two end triangles connected by a third face and an internal brace.
    spec = dict(beamType='|NORMAL', rubbleBreakAtExpansion=True, deformLimitExpansion=.25)
    return dict(nodes=[[]] + [[n, i, 0, 0] for i, n in enumerate('abcdef')],
                triangles=[[], 'abc', 'bcd', 'def'],
                beams=[[]] + [[a, b, spec.copy()] for a, b in ('ab', 'bc', 'cd', 'bd', 'de', 'ef', 'af')])


class TearAudit(unittest.TestCase):
    def events(self, *broken):
        return audit['history'](sheet(), dict(breaks=broken))

    def test_local_tear_and_released_mount(self):
        events = self.events(('a', 'external', 5), ('a', 'b', 21.5))
        self.assertEqual([row['ms'] for row in events], [0, 21.5])
        self.assertEqual(events[-1]['liveFaces'], 2)
        self.assertEqual(events[-1]['surfacePatches'], 1)
        self.assertEqual(events[-1]['structuralNodes'], [6])

    def test_surface_split_still_bridged_by_links(self):
        events = self.events(('d', 'b', 20), ('c', 'd', 20.5), ('f', 'a', 21))
        self.assertEqual([e['surfacePatches'] for e in events], [1, 2, 2, 2])
        self.assertEqual([e['structuralNodes'] for e in events], [[6], [6], [6], [3, 3]])
        self.assertEqual(events[-1]['failedEdges'], [('b', 'd'), ('c', 'd')])
        self.assertEqual(events[-1]['failedBraces'], 1)

    def test_simultaneous_isolation_includes_orphan(self):
        row = self.events(('f', 'a', 1.5), ('a', 'b', 1.5))[-1]
        self.assertEqual(row['structuralNodes'], [5, 1])
        self.assertEqual(row['surfacePatches'], 1)
        self.assertEqual(row['edgePatches'], 2)  # only node d joins bcd and def

    def test_no_intact_extension_from_open_lips(self):
        xyz = np.zeros((4, 6, 3))
        xyz[:, :, 0] = np.arange(6)
        xyz[:, 0, 0] = [-20, 0, -.2, -30]
        car = dict(breaks=[('b', 'a', 1)])
        result = audit['peak'](sheet(), car, list('abcdef'), xyz, np.arange(-.5, 1.5, .5))
        self.assertEqual(result, dict(edge=['a', 'b'], ms=.5, totalExtensionPct=20, plasticLimitPct=25))

    def test_wrong_breaks_and_unsupported_surfaces(self):
        for broken in [[('a', 'c', 2)], [('a', 'b', 0)], [('a', 'b', 2), ('b', 'a', 3)]]:
            with self.assertRaises(ValueError):
                self.events(*broken)
        part = sheet()
        del part['beams'][1]
        with self.assertRaisesRegex(ValueError, 'rupture edges'):
            audit['sheet'](part)
