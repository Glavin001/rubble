"""Synthetic unit checks for 2 kHz cover transfer estimates, without local files."""
from pathlib import Path
import runpy
import tempfile
import json
import unittest

import numpy as np


transfer = runpy.run_path(str(Path(__file__).with_name('offset_transfer.py')))
PLAIN = dict(beamSpring=1000., beamDamp=10., beamDeform=10., beamStrength='FLT_MAX',
             beamType='|NORMAL', breakGroup='test', deformLimitExpansion=.25,
             rubbleBreakAtExpansion=True)


class Transfer(unittest.TestCase):
    def test_only_two_mirrored_rupture_flags_may_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, trial = (Path(tmp)/tag for tag in ('base','trial'))

            def save(path,left,right,stiffness=1000.):
                (path/'kit_midsize').mkdir(parents=True,exist_ok=True)
                name = 'kit_midsize/kit_midsize_bumper_F.jbeam'
                (path/'files.json').write_text(json.dumps([name]))
                rows = [['a','b']]
                for side,flag in [('l',left),('r',right)]:
                    rows.append(['bpfs1'+side,'bpfs2'+side,
                                 dict(PLAIN,rubbleBreakAtExpansion=flag,beamSpring=stiffness)])
                (path/name).write_text(json.dumps(dict(kit_midsize_bumper_F=dict(beams=rows))))

            save(base,True,True)
            save(trial,False,False)
            transfer['verify_no_slit'](base,trial)
            for right,stiffness in [(True,1000.),(False,1001.)]:
                save(trial,False,right,stiffness)
                with self.assertRaisesRegex(ValueError,'mirrored'):
                    transfer['verify_no_slit'](base,trial)

    def test_diagonals_are_not_the_only_path(self):
        links = [('al','br'), ('al','cc'), ('cc','br')]
        broken = {frozenset(links[0]):16.5, frozenset(links[1]):36.}
        at = lambda t: transfer['connectivity'](links, broken, t, 'al')
        self.assertEqual(at(16.)['leftRight'], 1)
        self.assertEqual(at(16.5)['leftRight'], 0)
        self.assertEqual(at(16.5)['rightReachable'], 1)
        self.assertEqual(at(36.)['rightReachable'], 0)

    def test_ordinary_is_queued_continuous_is_immediate(self):
        rows = [dict(ccDv=[[0,[1.,0.,0.]]],nextPairNs=[[0,[0.,-3.,0.]]]),
                dict(ccDv=[[0,[0.,1.,0.]]],nextPairNs=[[0,[0.,0.,10.]]])]
        got = transfer['contact'](rows, np.array([2.]))
        np.testing.assert_allclose(got[:,0], [[2,0,0],[0,-1,0]])

    def test_signed_pull_plastic_return_and_damping(self):
        force = transfer['section_force']
        # 20 N trial tension, 10 N proof. Return to 1.01 m rest,
        # then unload. Compression raises its own hardening threshold.
        np.testing.assert_allclose(force(PLAIN,1.,[1.02,1.01,.99,1.],[0,0,0,0]),
                                   [15,0,-15,0], atol=1.e-10)
        np.testing.assert_allclose(force(PLAIN,1.,[1.,1.],[.8,-.4]), [8,-4])
        no_tear = dict(PLAIN,rubbleBreakAtExpansion=False)
        np.testing.assert_allclose(force(no_tear,1.,[1.27,1.25],[0,0]), [20,0])
        with self.assertRaisesRegex(ValueError,'Unsupported'):
            force(dict(PLAIN,beamType='|SUPPORT'),1.,[1.],[.2])
        with self.assertRaisesRegex(ValueError,'Unsupported'):
            force(dict(PLAIN,beamPrecompression=.9),1.,[1.],[.2])

    def test_buckling_does_not_limit_tension(self):
        force = transfer['section_force']
        sheet = dict(PLAIN, rubbleTensionYield=30.)
        np.testing.assert_allclose(force(sheet, 1., [1.02, 1., .98], [0]*3), [20., 0., -15.])
        np.testing.assert_allclose(force(sheet, 1., [1.04, 1.01], [0]*2), [35., 0.], atol=1e-10)
        for t in (False, 0., -1., float('inf'), float('nan'), '30'):
            with self.assertRaisesRegex(ValueError, 'tensile'):
                force(dict(sheet, rubbleTensionYield=t), 1., [1.], [0])

    def test_section_uses_incoming_state_and_omits_loss_step(self):
        # The right node is at x=0, the centre at +x. 5 N in tension
        # at -0.5 ms acts once at zero. At +0.5 the link is gone.
        times = np.array([-.5,0.,.5,1.])
        rest = np.array([[0.,0.,0.],[1.,0.,0.]])
        xyz = np.tile(rest,(len(times),1,1))
        xyz[:,1,0] += [.005,.006,.007,.008]
        dead = {frozenset(('r','c')):.5}
        for pair in [('r','c'),('c','r')]:
            out, _ = transfer['section']({pair:PLAIN},{'r'},str,dead,dict(r=0,c=1),
                                          rest,xyz,np.zeros_like(xyz),times)
            np.testing.assert_allclose(out['c'][0][:,0], [0,.0025,0,0])
            np.testing.assert_allclose(out['c'][1], [0,.0025,0,0])

    def test_arch_balance_reports_cancelling_residual(self):
        dp = np.array([[1.,0.,0.],[-1.,0.,0.]])
        zero = np.zeros_like(dp)
        rotation = np.tile(np.eye(3),(2,1,1))
        row = transfer['balance'](dp,zero,zero,{},rotation,slice(None))
        self.assertEqual(row['residualNs'], [0.,0.,0.])
        self.assertEqual(row['sumResidualNormNs'], 2.)


if __name__ == '__main__':
    unittest.main()
