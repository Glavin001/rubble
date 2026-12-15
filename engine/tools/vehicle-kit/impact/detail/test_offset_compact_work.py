import runpy
import unittest
from pathlib import Path

work = runpy.run_path(str(Path(__file__).with_name('offset_compact_work.py')))


class CompactWorkTests(unittest.TestCase):
    def test_pass_change_is_not_signed_impulse_work(self):
        energy = dict(work_j=dict(ordinary=99, pair_normal=-42, pair_friction=-2,
                                  continuous=-1, unassigned=.003, self=-7),
                      continuous_pass_change_j=12, beam_dissipation_j=31,
                      net_mechanical_change_j=-80)
        end = dict(continuous=-1, ordinary=-44, self=-7, beam_loss=31, mechanical_change=-80)
        work['check_end'](end, energy)
        for key in end:
            with self.assertRaises(ValueError):
                work['check_end']({**end, key:12}, energy)
        energy['work_j']['unassigned'] = float('nan')
        with self.assertRaises(ValueError):
            work['check_end'](end, energy)

    def test_reject_launch_or_duration_mismatch(self):
        run = dict(header=('a','speed=115'), trace=[0,1], energy=dict(recorded_baseline_only=True))
        for bad in (dict(header=('b','speed=115')), dict(header=('a','speed=90')), dict(trace=[0])):
            with self.assertRaises(ValueError):
                work['compare']([run,{**run,**bad}])
        with self.assertRaises(ValueError):
            work['compare']([dict(run,energy=dict(recorded_baseline_only=False))])
