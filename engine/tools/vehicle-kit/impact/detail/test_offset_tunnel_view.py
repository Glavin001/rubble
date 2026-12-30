import json
from pathlib import Path
import runpy
import unittest

import numpy as np

viewer = runpy.run_path(str(Path(__file__).with_name('offset_tunnel_view.py')))
measure = viewer['TUNNEL']['measure']
MS = viewer['TUNNEL']['FLOOR']['MS']


class TunnelViewTest(unittest.TestCase):
    def report(self):
        # Both peaks fall between the regular checkpoints and have different
        # clocks. A peak jump must still index both vehicles at the same step.
        cars = {}
        for k, i in [('A', 141), ('B', 155)]:
            points = np.repeat([[[.1, 0., 0.], [-.1, 0., 0.]]], 601, axis=0)
            points[i, 0, 1] = -.3
            check = dict(startMm=200., changeMm=[0.]*len(MS), lateralChangeMm=[0.]*len(MS))
            args = (points, (np.arange(601)/2).tolist(), 300., MS, check)
            cars[k] = measure(*args, series=True)
            self.assertEqual(measure(*args), {n: v for n, v in cars[k].items() if n != 'series'})
        return dict(nodesHash='x', rigDigest='y', modelHash='z', cars=cars,
                    section=dict(reachMm=300.), gauge=dict(note='</script>'), sinceKickMs=MS)

    def test_embed_every_sample_and_escape_markup(self):
        original = self.report()
        page = viewer['render']([original])
        self.assertEqual(page.count('</script>'), 1)
        data = json.JSONDecoder().raw_decode(page.split('const reports=', 1)[1])[0]
        self.assertEqual(data, [original])
        a, b = data[0]['cars'].values()
        self.assertEqual(a['peak']['ms'], 70.5)
        self.assertEqual(b['peak']['ms'], 77.5)
        self.assertEqual(b['series']['verticalMm'][141], 0.)
        self.assertEqual(b['series']['verticalMm'][155], -300.)

    def test_reject_repeated_or_mismatched_inputs(self):
        render = viewer['render']
        report = self.report()
        with self.assertRaisesRegex(ValueError, 'distinct'):
            render([report, report])
        for key in ('section', 'rigDigest', 'gauge', 'modelHash'):
            with self.assertRaisesRegex(ValueError, key):
                render([report, report | {'nodesHash': 'second', key: None}])

    def test_strip_requires_matching_control_and_speed(self):
        a = self.report() | dict(approachKmh=112., coverOverlap=.5)
        b = a | dict(rigDigest='changed', nodesHash='changed')
        proof = dict(baseDigest='y', trialDigest='changed', modelHash='z')
        self.assertIn('Welds + strip', viewer['render']([a, b], strip=proof))
        for wrong in [dict(rigDigest='unknown'), dict(approachKmh=110.), dict(coverOverlap=.54)]:
            with self.assertRaisesRegex(ValueError, 'strip controls'):
                viewer['render']([a, b | wrong], strip=proof)

    def test_reject_missing_step_or_shifted_peak(self):
        record = self.report()
        record['cars']['A']['series']['verticalMm'].pop()
        with self.assertRaisesRegex(ValueError, 'A verticalMm'):
            viewer['render']([record])
        record = self.report()
        record['cars']['B']['peak']['ms'] += .5
        with self.assertRaisesRegex(ValueError, 'B spanMm'):
            viewer['render']([record])


if __name__ == '__main__':
    unittest.main()
