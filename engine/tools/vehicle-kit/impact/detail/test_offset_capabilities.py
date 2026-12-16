"""Exercise the authoring preflight on tiny generated kit exports."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import runpy
import tempfile
import unittest

gate = runpy.run_path(str(Path(__file__).with_name('offset_capabilities.py')))
inspect = gate['inspect']
car = 'kit_midsize'


def front():
    slots = [['type', 'default']]
    rig = {car: dict(slots=slots)}
    for name, mesh in dict(body='roof', **gate['PANELS']).items():
        key = f'{car}_{name}'
        slots.append([key, key])
        a, b, c = ids = [name + str(i) for i in range(3)]
        sheet = name in gate['SHEETS']
        spec = dict(beamSpring=10, beamType='|NORMAL', beamStrength='FLT_MAX',
                    beamDeform=2, rubbleBreakAtExpansion=sheet, deformLimitExpansion=.35)
        rig[key] = dict(
            nodes=[[]] + [[n, int(i == 1), int(i == 2), 0, dict(collision=True, group=key)]
                          for i, n in enumerate(ids)],
            triangles=[[], [a, b, c]],
            beams=[[], [a, b, spec.copy()], [b, c, spec.copy()]],
            flexbodies=[[], [mesh, [key]]])
        if name != 'body':
            rig[key]['beams'].append([a, 'body0', dict(beamSpring=5, beamType='|NORMAL', beamStrength=7)])
    return rig


class TestFrontAssembly(unittest.TestCase):
    def setUp(self):
        self.rig = front()
        self.hood = self.rig[car + '_hood']
        self.body = self.rig[car + '_body']

    def test_point_joined_cover_is_two_sheets(self):
        count = gate['sheet_count']
        self.assertEqual(count([]), 0)
        pieces = [[0,1,2], [2,3,4]]
        self.assertEqual(count(pieces), 2)
        self.assertEqual(count(pieces + [[1,2,3]]), 1)

    def test_fitted_cover_checks_both_ends_even_for_reverse_fender_links(self):
        def issues():
            return inspect(self.rig, fitted_cover=True)['bumper_F']['issues']
        self.assertTrue(issues())
        self.rig[car + '_bumper_beam_F'] = dict(nodes=[[],
            ['beam0', 0, 0, 0, dict(collision=True, group=car + '_bumper_beam_F')]])
        self.rig[car]['slots'].append([car + '_bumper_beam_F']*2)
        cover = self.rig[car + '_bumper_F']['beams']
        spec = cover[-1][2]
        cover[-1][1] = 'beam0'
        for side in 'LR':
            part = 'fender_' + side
            self.rig[car + '_' + part]['beams'].append([part+'0', 'bumper_F1', spec])
        self.assertFalse(issues())
        cover.append(['bumper_F1', 'body1', spec])
        self.assertTrue(issues())

    def test_fitted_clip_fan_cannot_replace_a_missing_cover_corner(self):
        cover = self.rig[car + '_bumper_F']
        wing = self.rig[car + '_fender_R']
        cover['nodes'].append(['outer', 0, -1, 0, cover['nodes'][1][-1].copy()])
        cover['beams'].append(['outer', 'bumper_F0', cover['beams'][1][-1].copy()])
        clip = wing['beams'][-1][-1]
        wing['beams'].extend([['fender_R0', 'outer', clip], ['outer', 'fender_R1', clip]])
        wing['beams'].append(['fender_R2', 'bumper_F2', dict(clip, beamType='|SUPPORT')])

        def counts():
            row = inspect(self.rig, fitted_cover=True)['bumper_F']
            issue = ('fender_R grip outer has no local cover collision face '
                     '(nearest surface node 1000.0 mm away)')
            self.assertEqual(issue in row['issues'],
                             not row['fender_grip_faces']['fender_R']['outer'])
            return row['fender_grip_faces']['fender_R']

        self.assertEqual(counts(), {'outer': 0})
        # Foreign, collinear and contact-disabled triangles cannot fill the gap.
        wing['triangles'].append(['outer', 'fender_R0', 'fender_R1'])
        cover['triangles'].append(['outer', 'bumper_F0', 'bumper_F2'])
        self.assertEqual(counts(), {'outer': 0})
        cover['triangles'][-1][2] = 'bumper_F1'
        cover['nodes'][-1][-1]['collision'] = False
        self.assertEqual(counts(), {'outer': 0})
        cover['nodes'][-1][-1]['collision'] = True
        self.assertEqual(counts(), {'outer': 1})

    def test_support_stops_do_not_tie_down_a_panel(self):
        self.body['beams'].append(['body1', 'hood0', dict(beamType='|SUPPORT', beamStrength='FLT_MAX')])
        rows = inspect(self.rig)
        self.assertFalse(any(r['issues'] for r in rows.values()))
        self.assertEqual(rows['hood']['rupture'], 2)
        self.assertEqual(rows['hood']['ties'], 1)

    def test_external_finite_mount_does_not_enable_sheet_rupture(self):
        self.hood['beams'][1][2].pop('rubbleBreakAtExpansion')
        self.hood['beams'][2][2]['deformLimitExpansion'] = 0
        row = inspect(self.rig)['hood']
        self.assertEqual((row['release'], row['rupture'], row['bridge_risk']), (1, 0, 1))
        self.assertTrue(row['issues'])

    def test_brace_or_mount_emitted_under_another_part_is_checked(self):
        fixed = dict(beamType='|NORMAL', beamStrength='FLT_MAX', beamSpring=5)
        self.body['beams'].extend([['hood0', 'hood2', fixed], ['body1', 'fender_R0', fixed]])
        rows = inspect(self.rig)
        self.assertEqual(rows['hood']['bridge_risk'], 0)
        self.assertTrue(rows['hood']['issues'])
        self.assertTrue(rows['fender_R']['issues'])

    def test_parallel_links_do_not_supply_second_edge(self):
        self.hood['beams'][2][2]['disableTriangleBreaking'] = True
        self.hood['beams'].append(self.hood['beams'][1])
        self.assertEqual(inspect(self.rig)['hood']['bridge_risk'], 1)

    def test_slots_without_physics_and_inactive_lamps(self):
        self.rig[car + '_fender_L'] = {}
        self.rig[car]['slots'] = [r for r in self.rig[car]['slots'] if r[1] != car + '_headlamp_r']
        for mesh in ('fender_l', 'headlamp_r'):
            self.body['flexbodies'].append([mesh, [car + '_body']])
        rows = inspect(self.rig)
        self.assertIn('empty slot', rows['fender_L']['issues'])
        self.assertIn('no active slot', rows['headlamp_r']['issues'])
        self.assertEqual(rows['headlamp_r']['owners'], ['body'])

    def test_disconnected_nodes_wrong_skin_and_missing_contact(self):
        self.rig[car + '_headlamp_l']['beams'].pop(1)
        self.hood['flexbodies'][1][1] = [car + '_body']
        self.rig[car + '_fender_R']['nodes'][1][-1]['collision'] = False
        rows = inspect(self.rig)
        for name in ['headlamp_l', 'hood', 'fender_R']:
            self.assertTrue(rows[name]['issues'])

    def test_diagnostic_mode_never_overrides_bad_provenance(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            root = Path(tmp)
            (root / car).mkdir()
            (root / 'film').mkdir()
            name = f'{car}/parts.jbeam'
            (root / 'files.json').write_text(json.dumps([name]))
            (root / name).write_text(json.dumps(self.rig))
            digest = gate['check'](root)['rigDigest']
            (root / 'film/trial.json').write_text(json.dumps(dict(rigDigest=digest)))
            self.assertEqual(gate['main']([tmp, '--trial', tmp]), 0)
            self.hood['beams'].pop()
            (root / name).write_text(json.dumps(self.rig))
            self.assertEqual(gate['main']([tmp]), 1)
            self.assertEqual(gate['main']([tmp, '--report-only']), 0)
            with self.assertRaises(SystemExit) as err:
                gate['main']([tmp, '--report-only', '--trial', tmp])
            self.assertEqual(err.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
