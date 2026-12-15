"""Synthetic checks for source proportions and signed 7371 station comparisons."""
import json
from pathlib import Path
import runpy
import tempfile
import unittest

p = runpy.run_path(str(Path(__file__).with_name('offset_profile.py')))


def sedan():
    def part(name, rear, front):
        return {'name': name, 'box_lo_m': [0, 0, rear], 'box_hi_m': [0, 0, front], 'mass_kg': 3}

    # Offset frame: the axle is not the origin, a powertrain mount protrudes
    # ahead of the block, and the outer hood comprises multiple source parts.
    return {
        'axles': [{'track_m': 1.5, 'z_m': 2.0}, {'track_m': 1.49, 'z_m': -0.5}],
        'length_m': 4.2, 'wheelbase_m': 2.5, 'width_m': 1.7, 'height_m': 1.45,
        'mass': {'total_kg': 1200, 'cg_m': [0, .6, .95]},
        'parts': [part('hood_outer_l', 1.7, 1.9), part('hood_outer_c', 1.8, 2.6),
                  part('hood_inner_c', 1.8, 2.55), part('front_rail_r', 1.8, 2.6),
                  part('bumper_beam_front_c', 2.5, 2.72), part('bumper_cover_front_c', 2.5, 2.8),
                  part('firewall_c', 1.6, 1.8), part('lump_powertrain', 1.8, 2.3),
                  part('lump_powertrain_mount1', 2.3, 2.4), part('rear_cover', -1.4, -1.3)],
    }


class ProfileTests(unittest.TestCase):
    def test_zero_station_missing_but_zero_setback_measured(self):
        stations = p['landmarks']({
            'pretestTotalLengthofVehicleatcenterline': '4200',
            'postTestTotalLengthofVehicleatcenterline': '3800',
            'pretestRearSurfaceofVehicletoRightSideofFrontBumper': '4100',
            'postTestRearSurfaceofVehicletoRightSideofFrontBumper': '4190',
            'pretestRearSurfaceofVehicletoBottomofApostofLeftSide': '3000',
            'postTestRearSurfaceofVehicletoBottomofApostofLeftSide': '3000',
            'pretestRearSurfaceofVehicletoFirewall': '3400',
            'postTestRearSurfaceofVehicletoFirewall': '0',
            'pretestRearSurfaceofVehicletoFirewallRightSide': '3300',
            'postTestRearSurfaceofVehicletoFirewallRightSide': '4070',
            'pretestRearSurfaceofVehicletoFrontofEngine': '0',
            'postTestRearSurfaceofVehicletoFrontofEngine': '0',
        })
        self.assertEqual(stations['centerline']['setback_mm'], 400)
        self.assertEqual(stations['bumper_right']['setback_mm'], -90)
        self.assertEqual(stations['apost_left']['setback_mm'], 0)
        self.assertEqual(stations['firewall']['tip_to_pre_mm'], 800)
        self.assertIsNone(stations['firewall']['setback_mm'])
        self.assertTrue(stations['firewall_right']['flags'])
        self.assertIsNone(stations['engine'])

    def test_source_spans_and_moments_in_axle_frame(self):
        kit = p['assembly'](sedan())
        self.assertEqual((kit['nose_mm'], kit['tail_mm'], kit['cg_aft_mm']), (800, 900, 1050))
        self.assertEqual(kit['regions']['lump_powertrain']['tip_to_front_mm'], 500)
        self.assertEqual(kit['regions']['hood_outer']['span_mm'], 900)
        self.assertEqual(kit['regions']['hood_outer']['mass_kg'], 6)
        for change in (dict(wheelbase_m=2.4), dict(length_m=4.5), dict(parts=sedan()['parts'][1:-2])):
            with self.assertRaises(ValueError):
                p['assembly'](dict(sedan(), **change))

    def test_ballast_may_be_physically_impossible(self):
        def payload(mass, center):
            return p['payload'](p['assembly'](sedan()), {'test_mass_kg': mass, 'cg_aft_mm': center})

        self.assertEqual(payload(1300, 1150)['required_cg_aft_mm'], 2350)
        self.assertIn('inside body', payload(1300, 1150)['status'])
        self.assertIn('impossible', payload(1300, 1350)['status'])
        self.assertIn('overweight', payload(1100, 1350)['status'])
        self.assertIn('redistribution', payload(1200, 1300)['status'])

    def test_design_reports_rear_track_loss_and_rejects_wrong_summary(self):
        layout = {name: {'value': value} for name, value in {
            'track': 1.5, 'track_rear': 1.46, 'axle_front_z': 2, 'axle_rear_z': -.5}.items()}
        design = dict(json.loads(p['RECIPE'].read_bytes())['params'], fit={'layout': layout}, lumps=[1])
        kit = p['assembly'](sedan())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'fit.json'
            path.write_text(json.dumps(design))
            self.assertEqual(p['check_design'](path, kit)['generated_minus_fit_rear_track_mm'], 30)
            with self.assertRaises(ValueError):
                p['check_design'](path, dict(kit, wheelbase_mm=2600))
            path.write_text(json.dumps(dict(design, lumps=None)))
            with self.assertRaises(ValueError):
                p['check_design'](path, kit)


if __name__ == '__main__':
    unittest.main()
