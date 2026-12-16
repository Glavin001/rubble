import runpy
import unittest
from pathlib import Path

report = runpy.run_path(str(Path(__file__).with_name('offset_lip_review.py')))


class TestLipReview(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(ms=10 + i / 2, **{k:dict(nearestPaintPierceMm=None)
                     for k in report['PAIRS']}) for i in range(21)]

    def test_one_hit_seen_twice(self):
        for key in ('innerInner', 'innerOuter'):
            self.rows[4][key]['nearestPaintPierceMm'] = [1, 0, -2]
        self.rows[5]['outerInner'] = None
        result = report['summarize'](dict(samples=self.rows))
        self.assertEqual((result['hits'], result['missing']), (1, 1))

    def test_incomplete_observation_is_not_clear(self):
        self.rows.pop()
        with self.assertRaises(ValueError):
            report['summarize'](dict(samples=self.rows))

    def test_global_crossing_outside_probes_still_fails(self):
        for r in self.rows:
            r['wholePaintPierced'] = r['ms']==16
        result = report['summarize'](dict(samples=self.rows))
        self.assertEqual(result['hits'],1)
        self.rows[0]['innerOuter']['nearestPaintPierceMm'] = [1,2,3]
        with self.assertRaisesRegex(ValueError,'missed'):
            report['summarize'](dict(samples=self.rows))

    def test_missing_global_sample_is_not_clear(self):
        self.rows[4]['wholePaintPierced'] = False
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            report['summarize'](dict(samples=self.rows))
