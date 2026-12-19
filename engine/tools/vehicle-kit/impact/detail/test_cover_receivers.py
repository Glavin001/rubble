import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

import numpy as np

tool = runpy.run_path(str(Path(__file__).with_name('cover_receivers.py')))


class CoverReceivers(unittest.TestCase):
    def test_a_close_body_node_on_plastic_is_not_a_steel_receiver(self):
        rest = dict(grip=[0.,0.,0.], tab=[0.,.13,0.], rail=[.014,0.,0.], upper=[.14,.14,0.])
        links = dict(clip=[('grip','upper'), ('tab','upper'), ('tab','rail')])
        def check():
            return tool['receiver'](rest, links, np.zeros(3), np.zeros((1,3)), np.array([[.14,0.,0.]]))
        witness = check()
        self.assertEqual(witness['receiverToRailMm'], 126.)
        self.assertTrue(witness['belowMinimum'])
        self.assertFalse(witness['supported'])
        rest['rail'][0] = .14
        self.assertFalse(check()['supported'], 'still missing a direct link')
        links['clip'].append(('grip','rail'))
        self.assertTrue(check()['supported'])
        links['other'] = [('grip','rail')]
        with self.assertRaisesRegex(ValueError, 'unique'):
            check()

    def test_ignore_approach_and_free_flight_stop_at_first_site_failure(self):
        times = np.array([-.5,0.,.5,1.,1.5])
        seat = np.zeros((5,3))
        grip = seat.copy()
        grip[:,1] = [.6,.13,.14,.4,.5]
        measured = tool['movement'](times, grip, seat, 1.)
        self.assertEqual(measured['intactMaxMm'],140.)
        self.assertEqual(measured['growthMm'],10.)
        self.assertEqual(measured['peakMs'],.5)
        self.assertEqual(tool['movement'](times, grip, seat, None)['intactMaxMm'],500.)
        with self.assertRaises(ValueError):
            tool['movement'](times, grip, seat, 0.)

    def test_direct_link_can_be_compressed_as_the_diagonal_stretches(self):
        times = np.array([-.5, 0., .5, 1.])
        rest = dict(grip=[0., 0., 0.], seat=[.14, 0., 0.], diagonal=[-.15, 0., 0.])
        points = np.tile(list(rest.values()), (4, 1, 1))
        points[:, 0, 0] = [.90, .001, .004, .70]
        rows = tool['spokes'](times, 1., points, rest, dict(grip=0, seat=1, diagonal=2),
                              [('grip','seat'), ('grip','diagonal')])
        self.assertEqual([r['lastExtensionMm'] for r in rows], [-4., 4.])
        self.assertEqual([r['maxExtensionMm'] for r in rows], [-1., 4.])
        self.assertEqual([r['peakMs'] for r in rows], [0., .5])
        self.assertEqual(rows[0]['lastMs'], .5)

    def test_audit_rig_may_not_change_a_link(self):
        with TemporaryDirectory() as folder:
            a, b = [Path(folder)/name for name in ('a','b')]
            for rig in (a,b):
                rig.mkdir()
                (rig/'files.json').write_text(json.dumps(['one.jbeam','two.rskin']))
                (rig/'one.jbeam').write_text('same')
            tool['check_rebind'](a,b)
            (b/'one.jbeam').write_text('different')
            with self.assertRaisesRegex(ValueError,'audited physics'):
                tool['check_rebind'](a,b)
