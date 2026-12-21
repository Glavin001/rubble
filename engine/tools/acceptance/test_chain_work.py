import unittest

from chain_work import audit


class ChainWork(unittest.TestCase):
    def setUp(self):
        self.header = dict(incident=100., hz=2000, end=600)
        self.rows = [dict(step=t, cars=[{}]*8, impulses=[[2, 1, 1.]] if t == 3 else [],
                          matches=True if t < 3 else None, work=-min(t, 2), delta=-int(t in (1, 2)))
                     for t in range(601)]
        self.phases = [dict(step=t, work=-t, delta=-1, rows=-4, zones=3) for t in (1, 2)]

    def test_phase_restitution_is_not_step_gain(self):
        result = audit(self.header, self.rows, self.phases)
        self.assertEqual(result['work_status'], 'UNVERIFIED')
        self.assertEqual(result['whole_step']['positive_J'], 0.)
        self.assertEqual(result['isolated_phases']['zones']['positive_J'], 6.)
        self.assertEqual(result['isolated_phases']['rows']['negative_J'], -8.)

    def test_early_excursion_and_recovered_loss(self):
        self.rows[3].update(work=-6, delta=-4)
        self.rows[4].update(delta=4)
        result = audit(self.header, self.rows, self.phases)
        self.assertEqual(result['work_status'], 'FAIL')
        self.assertEqual(result['final_J'], -2)
        self.assertEqual(result['whole_step']['negative_J'], -6)
        self.assertEqual(result['first_loss_over_5_pct'], (3, -6))
        self.assertEqual(result['steps_above_1e_4_J'], [(4, 4)])
        self.assertEqual(result['followers']['positive_J'], 4)

    def test_mismatched_prefix(self):
        with self.assertRaisesRegex(ValueError, 'prefix'):
            audit(self.header, self.rows, self.phases[:1])
        self.phases[-1]['work'] += 1e-10
        with self.assertRaisesRegex(ValueError, 'different run'):
            audit(self.header, self.rows, self.phases)

    def test_bad_work_or_delta(self):
        self.phases[0]['zones'] += .02
        with self.assertRaisesRegex(ValueError, 'unbalanced'):
            audit(self.header, self.rows, self.phases)
        self.rows[3]['delta'] = .0002
        with self.assertRaisesRegex(ValueError, 'bad delta'):
            audit(self.header, self.rows)

    def test_threshold_checked_on_whole_step(self):
        self.rows[-1].update(work=-1.999, delta=-1.999 + 2)
        result = audit(self.header, self.rows)
        self.assertEqual(result['work_status'], 'FAIL')
        self.assertIsNone(result['first_gain_over_0_1_pct'])
        self.assertIsNone(result['first_loss_over_5_pct'])

    def test_follower_steps_and_independent_meter(self):
        phases = [dict(step=r["step"], work=r["work"], delta=r["delta"],
                       rows=r["delta"], zones=0., independent=r["work"], rigid_count=0) for r in self.rows[1:]]
        with self.assertRaisesRegex(ValueError, 'vehicle'):
            audit(self.header, self.rows, phases, full=True)
        self.header["design"] = "kit_midsize"
        self.assertEqual(audit(self.header, self.rows, phases, full=True)["work_status"], "UNVERIFIED")
        with self.assertRaisesRegex(ValueError, '600 phases'):
            audit(self.header, self.rows, phases[:-1], full=True)
        phases[-1]["independent"] += .01
        with self.assertRaisesRegex(ValueError, 'ledger mismatch at 600'):
            audit(self.header, self.rows, phases, full=True)

    def test_strict_requires_every_projection_counter_even_for_zero_work(self):
        phases = [dict(step=r["step"], work=r["work"], delta=r["delta"],
                       rows=r["delta"], zones=0., independent=r["work"], rigid_count=0)
                  for r in self.rows[1:]]
        self.header["design"] = "kit_midsize"

        def grade():
            return audit(self.header, self.rows, phases, full=True, strict=True)

        with self.assertRaisesRegex(ValueError, "strict recording"):
            grade()
        self.header["require_deformable"] = True
        self.assertEqual(grade()["work_status"], "UNVERIFIED")
        for value in (1, -1, False, None):
            phases[75]["rigid_count"] = value
            with self.assertRaisesRegex(ValueError, "rigid count at 76"):
                grade()
        phases[75]["rigid_count"] = 1
        self.assertEqual(audit(self.header, self.rows, phases, full=True)["work_status"], "FAIL")
        del phases[75]["rigid_count"]
        with self.assertRaisesRegex(ValueError, "rigid count at 76"):
            grade()
