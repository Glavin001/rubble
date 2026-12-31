"""Counterexamples for the production comparison. No engine build required."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from unittest import TestCase

import production_wall as gate


class ProductionCheck(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base, self.head = (Path(temp.name) / k for k in ("base", "head"))
        for folder in (self.base, self.head):
            folder.mkdir()
            for model in gate.WALL + gate.PAIRS:
                for seed in range(8):
                    stem = folder / f"{model}-{seed}"
                    row = dict(model=model, seed=seed, depth_mm=0.)
                    if model in gate.WALL:
                        row.update(nodes=3, beams=3, triangles=1, wall=[[0, 1, 2], [1, 2, .5]])
                        row.update(wall_contact=model == "kit_midsize",
                                   stock_settings=model == "sedan" or (folder == self.head) == (model == "kit_midsize"))
                        if model != "sedan" and seed == 0:
                            row.update(lens_mm=12., stretch=1.2)
                        stem.with_suffix(".bin").write_bytes(bytes(28 * 4 * gate.SAMPLES))
                    else:
                        row.update(late_mm=0., over_ms=0., crossings=0, unresolved=0,
                                   energy_j=-100., dp=0., dl=0., jitter=.4,
                                   initial_ke_j=1e6, contact_de_j=-500.)
                    stem.with_suffix(".json").write_text(json.dumps(row))

    def change(self, root, case, **changes):
        path = root / f"{case}.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))

    def verdict(self):
        with redirect_stdout(StringIO()):
            return "\n".join(gate.compare(self.base, self.head))

    def test_same_good_runs(self):
        self.assertEqual(self.verdict(), "")

    def test_forced_options_cannot_substitute_for_a_stock_pass(self):
        self.change(self.head, "kit_midsize-3", stock_settings=False)
        self.assertIn("kit_midsize-3 wrong default", self.verdict())

    def test_production_default_cannot_be_missing(self):
        self.change(self.base, "kit_unguarded-2", stock_settings=False)
        self.assertIn("kit_midsize-2 missing unique production default", self.verdict())

    def test_alternate_settings_must_also_match(self):
        self.change(self.head, "kit_unguarded-4", depth_mm=3.)
        self.assertIn("kit_unguarded-4 changed", self.verdict())

    def shared(self, knows, body):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        engine, rig = root / "crates/engine-softbody/src", root / "rig"
        engine.mkdir(parents=True)
        rig.mkdir()
        (engine / "jbeam.rs").write_text('f.get("rubbleBreakAtExpansion")' if knows else "")
        (rig / "hood.jbeam").write_text(body)
        car, dropped = gate.shared_car(rig, root, root / "shared")
        return car == rig, (car / "hood.jbeam").read_text(), (rig / "hood.jbeam").read_text(), dropped

    def test_a_field_new_to_the_base_leaves_the_shared_car_only(self):
        body = '["a","b",{"beamStrength":9,"rubbleBreakAtExpansion":true}]'
        same, shared, own, dropped = self.shared(False, body)
        self.assertFalse(same)
        self.assertEqual(shared, '["a","b",{"beamStrength":9}]')
        self.assertEqual(own, body)
        self.assertEqual(dropped, {"rubbleBreakAtExpansion": 1})
        same, shared, _, dropped = self.shared(True, body)
        self.assertEqual((same, shared, dropped), (True, body, {}))

    def test_a_field_that_cannot_be_taken_out_stops_the_comparison(self):
        with self.assertRaises(ValueError):
            self.shared(False, '["a","b",{"rubbleBreakAtExpansion":0.4}]')

    def test_the_shipped_car_keeps_its_own_limits(self):
        def verdict():
            with redirect_stdout(StringIO()):
                return "\n".join(gate.shipped(self.head))
        self.assertEqual(verdict(), "")
        self.change(self.head, "kit_midsize-0", lens_mm=71.)
        self.change(self.head, "kit_midsize-5", depth_mm=1.)
        self.change(self.head, "kit_midsize-6", stock_settings=False)
        for text in ("kit_midsize-0 lens", "kit_midsize-5 wall depth", "kit_midsize-6 wrong default"):
            self.assertIn(text, verdict())

    def test_worse_seed_hidden_by_improved_peak(self):
        self.change(self.base, "head100-1", depth_mm=45.)
        self.change(self.head, "head100-3", depth_mm=2.)
        self.assertIn("head100-3 depth_mm", self.verdict())

    def test_same_kit_on_both_solvers_can_still_regress_as_default(self):
        for root in (self.base, self.head):
            self.change(root, "kit_midsize-2", depth_mm=.5)
        self.assertIn("kit_midsize-2 default penetration", self.verdict())

    def test_shared_failures_still_hit_absolute_limits(self):
        for root in (self.base, self.head):
            self.change(root, "kit_midsize-0", lens_mm=71.)
            self.change(root, "side90-7", energy_j=1.)
        issues = self.verdict()
        self.assertIn("kit_midsize-0 lens", issues)
        self.assertIn("side90-7 outside", issues)

    def test_improved_existing_paint_failure_is_visible_but_does_not_block(self):
        self.change(self.base, "ball100-2", depth_mm=110.)
        self.change(self.head, "ball100-2", depth_mm=90.)
        with redirect_stdout(StringIO()) as log:
            self.assertEqual(gate.compare(self.base, self.head), [])
        self.assertIn("EXISTING ball100-2 depth_mm", log.getvalue())
        self.change(self.head, "ball100-2", depth_mm=111.)
        self.assertIn("ball100-2 depth_mm", self.verdict())

    def test_same_maxima_different_trajectory(self):
        path = self.head / "sedan-7.bin"
        path.write_bytes(path.read_bytes()[:-4] + b"\x00\x00\x80\x3f")
        self.assertIn("sedan-7 changed", self.verdict())

    def test_less_overlap_cannot_buy_extra_energy_loss(self):
        self.change(self.base, "head60-5", depth_mm=6.)
        self.change(self.head, "head60-5", energy_j=-110.)
        self.assertIn("head60-5 response KE removed", self.verdict())

    def test_pr_catches_mechanical_gain_even_when_ccd_kinetic_energy_decreases(self):
        self.change(self.base, "offset100-1", contact_de_j=4150.)
        self.change(self.head, "offset100-1", contact_de_j=422617., energy_j=-90.)
        with redirect_stdout(StringIO()):
            issues = gate.compare(self.base, self.head, gate.PR_PAIRS)
            self.assertEqual(gate.compare(self.base, self.head, ()), [])
        self.assertEqual(len(issues), 1)
        self.assertIn("offset100-1 contact mechanical energy added", issues[0])

    def test_creation_and_dissipation_cannot_cancel_across_revisions(self):
        self.change(self.base, "head60-2", contact_de_j=20000.)
        self.change(self.head, "head60-2", contact_de_j=-100.)
        self.assertIn("head60-2 contact mechanical energy removed", self.verdict())

    def test_existing_mechanical_failure_reported_when_improved(self):
        self.change(self.base, "offset100-1", contact_de_j=4000.)
        self.change(self.head, "offset100-1", contact_de_j=2000.)
        with redirect_stdout(StringIO()) as log:
            self.assertEqual(gate.compare(self.base, self.head), [])
        self.assertIn("EXISTING offset100-1 contact mechanical energy added", log.getvalue())

    def test_invalid_mechanical_ledger(self):
        self.change(self.head, "offset100-1", contact_de_j=float("nan"))
        with self.assertRaises(ValueError):
            self.verdict()
        self.change(self.head, "offset100-1", contact_de_j=0., initial_ke_j=0.)
        with self.assertRaises(ValueError):
            self.verdict()

    def test_more_starting_energy_cannot_mask_a_larger_gain(self):
        self.change(self.base, "offset100-1", contact_de_j=500.)
        self.change(self.head, "offset100-1", contact_de_j=900., initial_ke_j=2e6)
        self.assertIn("offset100-1 initial kinetic energy changed", self.verdict())

    def test_truncation_even_if_both_traces_equal(self):
        for root in (self.base, self.head):
            (root / "sedan-0.bin").write_bytes(b"")
        with self.assertRaises(ValueError):
            self.verdict()

    def test_nonfinite_or_wrong_vehicle(self):
        for changes in [dict(depth_mm=float("nan")), dict(model="sedan", depth_mm=0.)]:
            self.change(self.base, "kit_midsize-1", **changes)
            with self.assertRaises(ValueError):
                self.verdict()

    def test_missing_run(self):
        (self.head / "pressed_head30-4.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.verdict()


class VelocityCheck(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.roots = [Path(temp.name) / k for k in ("base", "head")]
        for root in self.roots:
            root.mkdir()
            for model in gate.contact_review.MODELS:
                self.record(root, model, [1., 0., -8.])

    def record(self, root, model, work, initial=100.):
        row = dict(model=model, initial_ke_j=initial, work_j=work+[work[-1]]*(143-len(work)))
        (root / f"velocity-{model}.json").write_text(json.dumps(row))

    def issues(self):
        with redirect_stdout(StringIO()):
            return " ".join(gate.contact_review.compare(*self.roots))

    def test_peak_phases_are_diagnostics_only(self):
        path = self.roots[1] / "velocity-kit_midsize.json"
        data = json.loads(path.read_bytes())
        data["rows_zones_j"] = [[-70., 74.]] + [[0., 0.]] * 142
        path.write_text(json.dumps(data))
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(gate.contact_review.compare(*self.roots), [])
        self.assertIn("candidate peak step 1 rows -70 J zones +74 J remainder -3 J", out.getvalue())
        for bad in [None, [[0., 0.]] * 142, [[1.]] * 143, [[0., float("nan")]] * 143]:
            path.write_text(json.dumps(dict(data, rows_zones_j=bad)))
            with self.assertRaisesRegex(ValueError, "phase trace"):
                self.issues()

    def test_first_work_difference_is_a_locator_only(self):
        # Equal peak, positive sum and net loss. The first different step
        # is dissipative and the two cumulative histories later rejoin.
        self.record(self.roots[1], "kit_midsize", [1., -1., -8.])
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(gate.contact_review.compare(*self.roots), [])
        self.assertIn("kit_midsize velocity first different work at step 2 (1 ms): -1.0 -> -2.0 J",
                      out.getvalue())
        self.assertEqual(out.getvalue().count("first different work"), 1)

    def test_positive_work_hidden_by_loss(self):
        self.assertEqual(self.issues(), "")
        self.record(self.roots[1], "kit_midsize", [-4., -2., -8.])
        self.assertIn("kit_midsize velocity worst step", self.issues())
        self.record(self.roots[1], "sedan", [.75, 0., .75, -7.])
        self.assertIn("sedan velocity sum of positive steps", self.issues())

    def test_launch_and_excess_removal(self):
        self.record(self.roots[1], "kit_midsize", [-9.], initial=120.)
        self.assertIn("net removal", self.issues())
        self.assertIn("launch energy changed", self.issues())

    def test_invalid_history(self):
        for work in ([0.] * 144, [float("nan")]):
            self.record(self.roots[1], "kit_midsize", work)
            with self.assertRaises(ValueError):
                self.issues()


class WithdrawalCheck(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.roots = [Path(temp.name) / k for k in ("base", "head")]
        for root in self.roots:
            root.mkdir()
            for model in gate.contact_review.MODELS:
                for speed in (60, 100):
                    self.write(root, model, speed)

    def write(self, root, model="kit_midsize", speed=60, **changes):
        name = f"{model}-reverse-{speed}"
        record = dict(model=name, kmh_each=speed, offset_m=0.9 if speed == 60 else 0.,
                      distance_m=8., initial_ke_j=100., work_j=[-8.] * 1200)
        record.update(changes)
        (root / f"velocity-{name}.json").write_text(json.dumps(record))

    def issues(self):
        with redirect_stdout(StringIO()):
            return " ".join(gate.contact_review.compare_reverse(*self.roots))

    def test_reject_late_gain_despite_identical_opening_and_net(self):
        self.assertEqual(self.issues(), "")
        self.write(self.roots[1], work_j=[-8.] * 1198 + [-7., -8.])
        self.assertIn("kit_midsize-reverse-60 velocity worst step", self.issues())
        self.assertIn("sum of positive steps", self.issues())

    def test_separation_is_independent_of_work(self):
        self.write(self.roots[1], "sedan", 100, distance_m=6.)
        self.assertIn("sedan-reverse-100 candidate failed separation", self.issues())

    def test_reject_incomplete_or_incomparable_controls(self):
        for changes in (dict(offset_m=0.), dict(kmh_each=100), dict(distance_m=float("nan")),
                        dict(work_j=[0.] * 1199)):
            self.write(self.roots[1], **changes)
            with self.assertRaises(ValueError):
                self.issues()
