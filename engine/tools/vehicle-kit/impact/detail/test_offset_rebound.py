import runpy
import unittest
from pathlib import Path

import numpy as np

probe = runpy.run_path(str(Path(__file__).with_name('offset_rebound.py')))
TIE = dict(beamType='|NORMAL', beamSpring=8192., beamDamp=0., beamDeform=64.,
           rubbleTensionOnly=True, beamPrecompression=1.25)


class SpringbackTests(unittest.TestCase):
    def test_knee_peak_includes_unplotted_steps_and_excludes_preimpact(self):
        # Constant-length legs fold and open under translation and yaw.
        angles = np.radians([30., 150., 90., 120.])
        xyz = np.zeros((4, 3, 3))
        xyz[:, 0, 0] = .4
        xyz[:, 2, 0] = .4 * np.cos(angles)
        xyz[:, 2, 1] = .4 * np.sin(angles)
        xyz[2] = xyz[2] @ np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]) + 10
        args = np.array([-10., 0., 90.5, 300.]), np.array([False, True, False, True])
        result = probe['knee_history'](xyz, *args)
        self.assertEqual(result['minMs'], 90.5)
        self.assertEqual(result['minDeg'], 90.)
        self.assertEqual(result['reopenDeg'], 30.)
        self.assertEqual(result['angleDeg'], [150., 120.])
        self.assertEqual(result['frontLegMm'], [400., 400.])
        self.assertEqual(result['aftLegMm'], [400., 400.])
        self.assertEqual(result['diagonalMm'], [772.7, 692.8])
        xyz[2, 0] = xyz[2, 1]
        with self.assertRaisesRegex(ValueError, 'collapsed'):
            probe['knee_history'](xyz, *args)

    def test_compact_knee_skips_reassigned_names(self):
        report = probe['compact_knees'](np.zeros((1, 3)), None, ['b17l'], None, None)
        self.assertIn('b17l', report['unavailable'])

    def test_rope_only_holds_energy_past_current_plastic_rest(self):
        # Mirror engine-softbody/tests/jbeam_tension.rs. The ledger samples
        # the 1.5x proof extension *before* the new plastic rest takes effect.
        chord, developed, proof = .125, .15625, 64./8192.
        lengths = [chord, .04, developed, developed + .5*proof, developed + 1.5*proof,
                   developed, developed + .5*proof, developed + proof, developed + 3*proof]
        expected = [0., 0., 0., .0625, .5625, 0., 0., .0625, 0.]
        xyz = np.zeros((len(lengths), 2, 3))
        xyz[:, 1, 0] = lengths
        samples = [dict(budget=dict(broken=[], elasticJ=e)) for e in expected]
        samples[-1]['budget']['broken'] = [[1, 0]]
        for spec in (TIE, dict(TIE, beamPrecompression=.75, precompressionRange=developed-chord,
                               rubbleBreakAtExpansion=True, deformLimitExpansion=.05)):
            with self.subTest(spec=spec):
                stored, error = probe['reconstruct'](samples, xyz, xyz*90, xyz[0], [(0, 1, 'body', spec)])
                np.testing.assert_array_equal(stored[:, 0], expected)
                np.testing.assert_array_equal(error, 0.)

    def test_ropes_do_not_disable_compression_or_tensile_proof_on_other_links(self):
        plain = dict(TIE, rubbleTensionOnly=False, beamPrecompression=1., rubbleTensionYield=128.)
        beams = [(0, 1, 'body', TIE), (0, 2, 'body', plain)]
        rest = np.array([[0., 0., 0.], [.125, 0., 0.], [0., .125, 0.]])
        xyz = np.stack([rest.copy() for _ in range(3)])
        xyz[:, 1, 0] = [.125, .15625, .15625 + 1./128]
        xyz[:, 2, 1] += np.array([1., 1., -1.])/64
        expected = np.array([[0., 1.], [0., 1.], [.25, 1.]])
        samples = [dict(budget=dict(broken=[], elasticJ=e)) for e in expected.sum(1)]
        stored, _ = probe['reconstruct'](samples, xyz, xyz*0, rest, beams)
        np.testing.assert_array_equal(stored, expected)

    def test_unsupported_rope_rules_fail_even_if_unloaded(self):
        rest = np.array([[0., 0., 0.], [.125, 0., 0.]])
        for change in (dict(beamType='|SUPPORT'), dict(beamDamp=1.), dict(beamSpring=np.nan),
                       dict(rubbleTensionOnly=1), dict(beamPrecompression=.99),
                       dict(beamPrecompressionTime=1.), dict(precompressionRange=-.001),
                       dict(precompressionRange=np.inf), dict(rubbleTensionYield=65.),
                       dict(deformLimitExpansion=.2), dict(rubbleBreakAtExpansion=True),
                       dict(rubbleCrushPlateau=1.), dict(rubbleTensionOnly=False, rubbleTensionYield=-1.)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                probe['reconstruct']([dict(budget=dict(broken=[], elasticJ=0.))],
                                     [rest], [rest*0], rest, [(0, 1, 'body', dict(TIE, **change))])
        with self.assertRaisesRegex(ValueError, 'normal links'):
            probe['joint_limits'](rest, [(0, 1, 'engine.joints', TIE)])

    def test_ec_before_rest_update_and_hardening(self):
        # A 1 m plain link has shortened 0.2 m and exceeded a 100 N threshold.
        state = probe['evolution'](*map(np.array, [
            [.8], [0.], [1.], [100.], [100.], [1000.], [0.], [False], [True], [105.]]))
        np.testing.assert_allclose(np.asarray(state).ravel(), [20., .9, 105., 100.])

    def test_broken_and_open_support_have_no_load(self):
        stored, rest, tc, tt = probe['evolution'](*map(np.array, [
            [1.2, .75, .02], [0.] * 3, [1., 1., .08], [10.] * 3, [10.] * 3, [1000.] * 3,
            [0.] * 3, [True, False, True], [True, False, True], [np.inf] * 3]))
        np.testing.assert_allclose(stored, [0., 0., 1.8])
        np.testing.assert_allclose(rest, [1., 1., .08])
        np.testing.assert_allclose(tc, [10.] * 3)
        np.testing.assert_allclose(tt, [10.] * 3)

    def test_two_steps_unload_and_bad_ledger_fails(self):
        beams = [(0, 1, 'body.nose', dict(beamType='|NORMAL', beamSpring=1000.,
                                        beamDamp=0., beamDeform=100.))]
        samples = [dict(budget=dict(broken=[], elasticJ=e)) for e in [20., 0.]]
        rest = np.array([[0., 0., 0.], [1., 0., 0.]])
        xyz = np.stack([.8 * rest, .9 * rest])
        args = samples, xyz, np.zeros_like(xyz), rest, beams
        watched = {0: []}
        energy, error = probe['reconstruct'](*args, watch_rest=watched)
        np.testing.assert_allclose(watched[0], [.9, .9])
        np.testing.assert_allclose(error, 0., atol=1e-8)
        np.testing.assert_allclose(energy[:, 0], [20., 0.])
        samples[1]['budget']['elasticJ'] = 15.
        with self.assertRaisesRegex(ValueError, 'ledger'):
            probe['reconstruct'](*args)

    def test_reverse_plasticity_and_break_end_the_rest_trace(self):
        beams = [(0, 1, 'body.lower', dict(beamType='|NORMAL', beamSpring=1000.,
                                           beamDamp=0., beamDeform=100.))]
        samples = [dict(budget=dict(broken=[], elasticJ=e)) for e in [20., 20., 0.]]
        samples[-1]['budget']['broken'] = [[0, 1]]
        rest = np.array([[0., 0., 0.], [1., 0., 0.]])
        xyz = np.stack([.8 * rest, 1.1 * rest, 1.4 * rest])
        watched = {0: []}
        probe['reconstruct'](samples, xyz, np.zeros_like(xyz), rest, beams, watch_rest=watched)
        np.testing.assert_allclose(watched[0], [.9, 1.])

    def test_projected_fold_separates_rotation_from_shortening(self):
        rest = np.array([[0., 0., 1.], [0., 0., 0.]])
        turn = np.array([[1., 0., 0.], [0., 0., 0.]])
        result = probe['span'](np.stack([rest, .7*rest, turn]), rest)
        np.testing.assert_allclose(result['projectedMm'], [0, 300, 1000])
        np.testing.assert_allclose(result['axialMm'], [0, 300, 0])
        np.testing.assert_allclose(result['orientationMm'], [0, 0, 1000])
        with self.assertRaisesRegex(ValueError, 'Collapsed'):
            probe['span'](turn[None], rest * 0)

    def test_station_peak_keeps_same_corner_during_cabin_yaw(self):
        ids = ['bpbeam_f0l', 'bpbeam_f0r', 'b11l', 'b17l', 'b46l', 'c1', 'c2', 'c3']
        rest = np.array([[.5, .5, .7], [-.5, .5, .7], [.5, .5, .4], [.5, .5, 0],
                         [.65, .35, -.8], [-.5, 1., -1.], [.5, 1., -1.], [.5, 1., -2.]])
        tr = np.stack([rest.copy() for _ in range(3)])
        tr[1, 0, 2] -= .5
        tr[1, 2, 2] -= .2
        tr[2, 1, 2] -= .7  # other corner overtakes the struck one
        tr[2, 0, 2] -= .1
        tr[2] = tr[2] @ np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]) + 10
        report = probe['station_report'](rest, tr, [5, 6, 7], ids, np.array([0,94,300]),
                                         np.ones(3, dtype=bool))
        self.assertEqual(report['peakMs'], 94.)
        self.assertEqual(report['returnPeakTo300Mm'], 400.)
        self.assertEqual(report['intervals']['bpbeam_f0l–b11l']['return94To300Mm'], 200.)

    def test_joint_site_keeps_all_links_and_partial_release(self):
        rest = np.array([[0., 0., 0.], [1., 0., 0.], [0., 0., 1.]])
        spec = dict(beamType='|NORMAL', beamSpring=1000., beamDeform=2000., breakGroup='mount')
        beams = [(0, i, 'engine.joints', spec) for i in (1, 2)]
        samples = [dict(budget=dict(broken=[[2,0]])), dict(budget=dict(broken=[[2,0]]))]
        result = probe['joint_report'](samples, ['block', 'a', 'b'], beams, [0., .5],
                                       np.array([[5., 0.], [2., 0.]]), np.array([True, True]), rest)
        self.assertEqual(result['mount'], dict(links=2, lost=1, firstMs=0., releasedMs=None, to=['a', 'b'],
                                               elasticJ=[5., 2.], kZkNPerM=1., yieldBoundZkN=2.))

    def test_midsize_profile_uses_common_peak_and_opposite_end(self):
        pos = {key + side: [sign * x, y, z] for key, (x, y, z) in probe['MIDSIZE_PATH'].items()
               for side, sign in [('l', 1), ('r', -1)]}
        pos.update(c1=[0., 1., -1.], c2=[1., 1., -1.], c3=[1., 1., -2.])
        ids, rest = list(pos), np.array(list(pos.values()))
        tr = np.stack([rest.copy() for _ in range(4)])
        tr[:, ids.index('bpbeam_f0l'), 2] -= [0., .4, .6, .3]
        tr[:, ids.index('bpbeam_f0r'), 2] -= [0., .1, .5, .2]
        tr[:, ids.index('b50l'), 2] -= [0., .15, .22, .08]
        tr[3] = tr[3] @ np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]) + 3

        def measure():
            return probe['midsize_profile'](rest, tr, [-3, -2, -1], ids, np.array([0, 55, 94, 300]),
                                            np.array([True, False, True, True]))

        p = measure()
        self.assertEqual(p['peakMs'], 55.)
        self.assertEqual(p['differenceMm'], [0., 100., 100.])
        self.assertEqual(p['returnPeakTo300Mm'], 200.)
        self.assertEqual(p['intervals']['bpbeam_f0–b50']['returnPeakTo300Mm'], 130.)
        tip = p['intervals']['b50–b20']
        self.assertEqual(tip['returnPeakTo300Mm'], 70.)
        self.assertLess(tip['leftLengthMm'][-1], tip['leftLengthMm'][0])
        self.assertEqual(len(set(tip['rightLengthMm'])), 1)
        rest[ids.index('b50r'), 2] += .08
        with self.assertRaisesRegex(ValueError, 'landmark b50r'):
            measure()

    def test_compact_checks_rest_lengths_and_corner_identity(self):
        parts = dict(body=dict(nodes=[[]]), bumper_F=dict(nodes=[[]]), bumper_beam_F=dict(nodes=[[]]))
        for side, sign in [('l', 1), ('r', -1)]:
            for group in probe['LOADS']['COMPACT_ANCHORS'].values():
                for key, (x,y,z) in group.items():
                    parts['body']['nodes'].append([key + side, x*sign, -z, y])
            for axle, y in [('f', 0.), ('r', 2.539)]:
                key = f'hub_{axle}{side}_ai'
                parts[key] = dict(nodes=[[], [key, sign*.7, y, .3]])
            parts['bumper_beam_F']['nodes'].append(['bpbeam_f0'+side, sign*.497, -.6645, .4735])
        count = sum(len(p['nodes'])-1 for p in parts.values())
        car = dict(n=np.zeros(12*count+4))
        watch = lambda target: probe['compact_watch'](parts, [car,target], lambda r,p: None)
        self.assertIn('bpbeam_f0l', watch(car)[1])
        with self.assertRaisesRegex(ValueError, 'full slot'):
            watch(dict(n=car['n'][:-12]))
        parts['bumper_beam_F']['nodes'][1][2] += .1
        with self.assertRaisesRegex(ValueError, 'corner'):
            watch(car)

    def test_cannot_attribute_duplicate_edges(self):
        beam = (0, 1, 'body.nose', dict(beamType='|NORMAL'))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            probe['reconstruct']([], [], [], np.zeros((2, 3)), [beam, beam])


if __name__ == '__main__':
    unittest.main()
