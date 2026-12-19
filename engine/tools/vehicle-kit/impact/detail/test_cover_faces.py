"""The same missing triangle has different meanings at rest and during a tear."""
from pathlib import Path
import runpy
import unittest

import numpy as np

tool = runpy.run_path(str(Path(__file__).with_name('cover_faces.py')))


def spec(group):
    return dict(beamType='|NORMAL', beamStrength='FLT_MAX', rubbleBreakAtExpansion=True,
                breakGroup=group, deformLimitExpansion=.25)


class CoverFaces(unittest.TestCase):
    def test_rim_option_is_recorded_separately_from_launch_query(self):
        query = 'sheetFracture=1'
        self.assertTrue(tool['rim_tear'](dict(query=query, rimTear=True)))
        self.assertFalse(tool['rim_tear'](dict(query=query, rimTear=False)))
        self.assertIsNone(tool['rim_tear'](dict(query=query)))
        with self.assertRaises(ValueError):
            tool['rim_tear'](dict(query=query, rimTear='0'))

    def test_authoring_rejects_missing_side_ambiguous_and_passive_support(self):
        part = dict(triangles=[[], list('abc')], beams=[[], ['a', 'b', spec('x')], ['b', 'c', spec('y')]])
        with self.assertRaisesRegex(ValueError, 'Unsupported at rest'):
            tool['authoring'](part)
        part['beams'].append(['c', 'a', spec('z')])
        _, limits = tool['authoring'](part)
        self.assertEqual(limits[('a', 'c')], .25)
        for override in ({'breakGroup':'x'}, {'breakGroupType':1}, {'disableTriangleBreaking':True}):
            part['beams'][-1][2] = spec('z') | override
            with self.assertRaisesRegex(ValueError, 'primary edge'):
                tool['authoring'](part)

    def test_mask_earlier_than_break_or_after_expiration_is_a_failure(self):
        faces = {tuple('abc')}
        breaks = {('a', 'b'):5}
        timeline = {0:(None, faces), 4:(None, faces), 5:(None, faces), 6:(None, set())}
        tool['validate'](faces, timeline, breaks, 4, 6)
        timeline[5] = (None, set())
        tool['validate'](faces, timeline, breaks, 4, 6)
        with self.assertRaisesRegex(ValueError, 'Premature'):
            tool['validate'](faces, timeline | {4:(None, set())}, breaks, 4, 6)
        with self.assertRaisesRegex(ValueError, 'still live'):
            tool['validate'](faces, timeline | {6:(None, faces)}, breaks, 4, 6)

    def test_only_a_prior_broken_side_can_exclude_a_sparse_candidate(self):
        bar = {tuple('abc')}
        cover = {tuple('def')}
        xyz = np.array([[0., 0., 0.], [1, 0, 0], [0, 1, 0], [.1, .1, -1], [.1, .1, 1], [.1, .2, 1]])
        spawn = xyz.copy()
        spawn[3:, 2] += 2
        timeline = {0:(bar, cover), 3:(bar, set())}
        result = tool['pierces'](timeline, [xyz, xyz], spawn, list('abcdef'), 1, 0, {('d', 'f'):1})
        self.assertEqual(result['possibleMs'], [.5])
        self.assertEqual(result['onlyAfterPriorSideFailureMs'], [1.])

    def test_two_faces_retire_together_but_two_sides_of_each_survive(self):
        faces = {tuple('abc'), tuple('abd')}
        timeline = {0:(None, faces), 3:(None, set())}
        rest = dict(a=[0., 0., 0.], b=[1., 0., 0.], c=[0., 1., 0.], d=[0., -1., 0.])
        frames = [dict(step=k, cars=[dict(after=list(rest.values()),
                                        budget=dict(broken=[] if k < 2 else [[1, 0]]))])
                  for k in [1, 2, 3]]
        report, _ = tool['review'](faces, {('a', 'b'):.25}, timeline, frames, 0, rest, 1, [], [])
        event, = report['events']
        self.assertEqual(event['brokenMs'], .5)
        self.assertEqual(event['maskConfirmedMs'], 1.)
        self.assertEqual([t['remainingSides'] for t in event['retired']], [2, 2])

    def test_shared_corner_cannot_earn_a_majority_on_both_sides(self):
        fans = tool['islands']({tuple('abc'), tuple('cde'), tuple('def')})
        self.assertEqual(fans, [set('abc'), set('cdef')])
        rest = dict(a=[0., 0., 0.], b=[1., 0., 0.], c=[0., 1., 0.])
        points = np.array([[.2, .01, 0.], [.76, .01, 0.], [.55, .04, 0.]])
        votes = np.zeros((3, 6))
        mesh = [('cover', 0, points, np.array([[0, 1, 2]]), votes)]
        def paths():
            return tool['witnesses'](fans, ('a', 'b'), 'c', list('abcdef'), mesh, rest)
        votes[:, 2] = 1.
        self.assertEqual(paths(), [])
        votes[:, 2] = 0.
        votes[:, 0] = 1.
        self.assertEqual(len(paths()), 1)
