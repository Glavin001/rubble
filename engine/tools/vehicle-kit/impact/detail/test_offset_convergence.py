"""Analytic 2 kHz paired history for the CPU contact comparison."""
import io
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from contextlib import redirect_stdout

P = runpy.run_path(str(Path(__file__).with_name('offset_convergence.py')))


class Convergence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def log(self, name='base', why=True, failed=False, rounds=8, omit=None, steps=301, digest='a',
            crossings=0, reported_visits=36):
        path = self.folder / name
        config = dict(ccd_rounds=rounds, response='impulses', requested={}, ground_guard=True, self_contact=True)
        lines = [f'"{digest*64}"  "pairTest=offset&startKmh=115"']
        for i in range(steps):
            hit = int(i in (0, 84, 188))
            bins = {k: 0 for k in P['WHY']}
            bins.update(loss_le4_mj=hit*500000, loss_gt4_mj=hit*2000000)
            c = dict.fromkeys(P['COUNTS'], 0)
            c.update(config=config, zone_why=bins if why else None, rigid_zones=hit*2,
                     zone_node_visits=hit*12, unresolved=int(failed and i == 265))
            for car in (0, 1):
                row = dict(car=car, ms=i/2, half_steps=i, total_mass_travel_mm=i*(1+car),
                           track_momentum_ns=i*(1-2*car))
                if not car:
                    row.update(pair_contact=c, pair_ledger_j=dict(ordinary=-10*i, continuous=rounds*i,
                                                                mechanical_change=-20*i))
                if i != omit:
                    lines.append(json.dumps(row))
        n = steps-1
        lines.extend([json.dumps(dict(initial_ke_j=100000, unresolved=int(failed), peak_sampled_crossings=crossings,
                                      steps=321, end_phase='brake')),
                      json.dumps(dict(contact_config=config, recorded_baseline_only=True, trial=None,
                                      contact_since_kick=dict(steps=steps, rigid_steps=3, zone_node_visits=reported_visits),
                                      work_j=dict(pair_normal=-6*n, pair_friction=-4*n, continuous=rounds*n))),
                      'test setback::compact::compact_hood ... ' + ('FAILED' if failed or crossings else 'ok')])
        path.write_text('\n'.join(lines))
        return path

    def test_inclusive_counts_signed_ledger_and_both_cars(self):
        report = P['compare']([self.log(), self.log('other', rounds=12)])
        a, b = report['runs']
        self.assertTrue(a['passed'])
        self.assertEqual([p['ms'] for p in a['points']], [42, 94, 150])
        p = a['points'][0]
        self.assertEqual((p['counts']['rigid_steps'], p['counts']['rigid_zones']), (2, 4))
        self.assertEqual(p['counts']['zone_node_visits'], 24)
        self.assertEqual(p['work_j']['ordinary_plus_continuous'], -168)
        self.assertEqual(p['A']['travel_mm'], 84)
        self.assertEqual(p['B']['momentum_ns'], -84)
        self.assertEqual(b['points'][1]['delta_work_j'], 4*188)
        with redirect_stdout(io.StringIO()) as text:
            P['table'](report)
        self.assertIn('1.00/4.00', text.getvalue())

    def test_keep_failure_with_no_sampled_crossings_and_no_loss_bins(self):
        r = P['compare']([self.log(), self.log('rows', why=False, failed=True)])['runs'][1]
        self.assertFalse(r['passed'])
        self.assertEqual(r['unresolved_ms'], [132.5])
        self.assertEqual([p['counts']['unresolved'] for p in r['points']], [0, 0, 1])
        self.assertIsNone(r['points'][1]['zone_why'])

    def test_keep_crossings_with_no_unresolved_contacts(self):
        trial = P['read'](self.log(crossings=3))
        self.assertFalse(trial['passed'])
        self.assertEqual((trial['peak_crossings'], trial['unresolved']), (3, 0))

    def test_refuse_missing_step_different_fixture_or_unequal_endpoint_delta(self):
        with self.assertRaisesRegex(ValueError, 'half-step'):
            P['read'](self.log(omit=1))
        with self.assertRaisesRegex(ValueError, 'counts disagree'):
            P['read'](self.log(reported_visits=42))
        with self.assertRaisesRegex(ValueError, 'control fixture'):
            P['compare']([self.log(), self.log('different', digest='b')])
        longer = self.log('longer', steps=302)
        points = P['compare']([self.log(), longer])['runs'][1]['points']
        self.assertIsNone(points[-1]['delta_work_j'])
