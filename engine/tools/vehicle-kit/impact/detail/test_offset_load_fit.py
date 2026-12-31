from pathlib import Path
import runpy
import unittest

import numpy as np

fit = runpy.run_path(str(Path(__file__).with_name('offset_load_fit.py')))
envelope = fit['envelope']
KIT = dict(mass_kg=1000, cg_aft_mm=1000, wheelbase_mm=2500)
TEST = dict(test_mass_kg=1200, cg_aft_mm=1250)


class FitTests(unittest.TestCase):
    def test_bounded_rear_station_interval(self):
        result = envelope(KIT, TEST, 1750, 3250)
        self.assertTrue(result['attainable'])
        self.assertEqual(result['total_kg_at_goal_cg'], [1125, 1500])
        self.assertEqual(result['at_test_mass'], dict(
            cg_aft_mm=[1125, 1375], rear_kg=[540, 660], front_kg=[540, 660],
            residual_moment_kg_m=0))
        for kg in (1124, 1125, 1500, 1501):
            outcome = envelope(KIT, TEST | dict(test_mass_kg=kg), 1750, 3250)
            self.assertEqual(outcome['attainable'], 1125 <= kg <= 1500)

    def test_forward_goal_and_single_station(self):
        ref = dict(test_mass_kg=1250, cg_aft_mm=800)
        self.assertEqual(envelope(KIT, ref, 0, 0)['total_kg_at_goal_cg'], [1250, 1250])
        self.assertEqual(envelope(KIT, ref, 0, 900)['total_kg_at_goal_cg'], [1250, None])
        aft = envelope(KIT, ref, 800, 1200)
        self.assertIsNone(aft['total_kg_at_goal_cg'])
        self.assertEqual(aft['at_test_mass']['residual_moment_kg_m'], 200)

    def test_overweight_or_no_addition(self):
        self.assertIsNone(envelope(KIT, TEST | dict(test_mass_kg=999), 0, 2000)['at_test_mass'])
        equal = dict(test_mass_kg=1000, cg_aft_mm=1000)
        result = envelope(KIT, equal, 2000, 2500)
        self.assertTrue(result['attainable'])
        self.assertEqual(result['total_kg_at_goal_cg'], [1000, 1000])
        self.assertFalse(envelope(KIT, equal | dict(cg_aft_mm=999), 0, 2500)['attainable'])

    def test_static_limits_and_invalid_input(self):
        heavy = TEST | dict(test_mass_kg=4000)
        result = envelope(KIT, heavy, -1000, 4000)
        self.assertEqual(result['at_test_mass']['rear_kg'], [0, 4000])
        self.assertIsNone(envelope(KIT, heavy, 3500, 4000)['at_test_mass'])
        for limits in [(2, 1), (float('nan'), 3)]:
            with self.assertRaises(ValueError):
                envelope(KIT, TEST, *limits)

    def test_compact_reference_loads_and_datum(self):
        state = dict(mass_kg=1258.4771, cg_aft_mm=1053.936, wheelbase_mm=2539)
        kit = state | dict(nose_mm=817.06, tail_mm=942.93, regions={
            'lump_powertrain': dict(tip_to_front_mm=450.86), 'firewall_c': dict(tip_to_front_mm=964.24)})
        ref = dict(source='fixture', sha256='test', test_mass_kg=1345, cg_aft_mm=1390,
                   landmarks=dict(engine=dict(tip_to_pre_mm=438), firewall=None))
        b = fit['compare'](kit, state, [], ref)
        self.assertFalse(b['body']['attainable'])
        self.assertEqual(b['body']['at_test_mass']['rear_kg'][1], 641.05)
        self.assertEqual(b['test_axles_nominal']['rear_kg'], 733.16)
        self.assertEqual(b['at_test_cg_on_kit']['rear_kg'], 736.33)
        self.assertEqual(b['nose_stations']['engine']['difference_mm'], 12.86)
        self.assertIsNone(b['nose_stations']['firewall']['difference_mm'])
        self.assertIsNone(b['rear_payload_span'])
        a = fit['compare'](kit, state, [1988, 3120], ref | dict(cg_aft_mm=1182))
        self.assertTrue(a['rear_payload_span']['attainable'])

    def test_hub_station_roundoff_swap_and_displacement(self):
        axle = dict(z_m=0, track_m=1.4847, wheel_centres_m=[[.74235, .3, 0], [-.74235, .3, 0]])
        model = dict(axles=[axle])
        points = np.array([[.6424, .3, 0], [.8424, .3, 0]])
        check = fit['wheel_geometry']
        self.assertEqual(check(model, points, [('FL', [0, 1])]), {'FL': .05})
        with self.assertRaisesRegex(ValueError, 'FR'):
            check(model, points, [('FR', [0, 1])])
        points[:, 2] -= .001
        with self.assertRaisesRegex(ValueError, 'FL'):
            check(model, points, [('FL', [0, 1])])


if __name__ == '__main__':
    unittest.main()
