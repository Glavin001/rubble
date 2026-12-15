"""Synthetic camera, attachment and paint checks. No downloaded media required."""
from pathlib import Path
import runpy
import unittest

import numpy as np

peel = runpy.run_path(str(Path(__file__).with_name('offset_peel.py')))


class Peel(unittest.TestCase):
    def test_c004_projection_and_target_side(self):
        camera = dict(eye=[10.,1.,0.],at=[0.,1.,0.],up=[0,1,0],fov=np.pi/2)
        xyz = np.array([[[1.,1.,0.],[-1.,1.,0.],[1.,10.,9.]]])
        uv,depth = peel['project'](xyz,camera)
        np.testing.assert_allclose(uv,[[[576,384],[576,384],[192,0]]],atol=1e-8)
        ids = dict(bpf3l=1,bpf3r=0)
        np.testing.assert_allclose(peel['check_depth'](depth,ids),[[9,11]])
        with self.assertRaisesRegex(ValueError,'nearer'):
            peel['check_depth'](np.vstack([depth,depth[:,[1,0,2]]]),ids)
        with self.assertRaisesRegex(ValueError,'depth'):
            peel['project'](np.array([[11.,0.,0.]]),camera)

    def test_reference_lamp_and_colour_uncertainty(self):
        frame = np.zeros((180,160,3),np.uint8)
        with self.assertRaisesRegex(ValueError,'lamp'):
            peel['reference_lamp'](frame,(80,80))
        frame[70:91,60:101] = 255
        anchor = peel['reference_lamp'](frame,(76,81))
        self.assertEqual(anchor,(80,80))
        frame[100:145] = [120,65,68]
        self.assertEqual(peel['sample'](frame,anchor,0)['low'],100)
        self.assertEqual(peel['sample'](frame,anchor,2)['high'],0)
        frame[100:145,80:] = [100,100,130]
        report = peel['sample'](frame,anchor,2)
        self.assertEqual(report['pct'],50)
        self.assertLess(report['low'],50)
        self.assertGreater(report['high'],50)
        frame[100:145] = [100,100,119]
        self.assertEqual(peel['sample'](frame,anchor,2)['low'],0)
        with self.assertRaisesRegex(ValueError,'Clipped'):
            peel['sample'](frame,(154,80),0)

    def test_link_roles_and_partial_loss(self):
        def link(a,b,name,kind='|NORMAL'):
            return (a,b,dict(beamType=kind,breakGroup=name))

        parts = dict(
            bumper_F=dict(nodes=[[],['bpf3r'],['bpf3l'],['bpf1r']],beams=[
                [],link('bpf3r','b13r','tab'),link('bpf1r','b12r','tab'),
                link('bpf3l','b13l','other'),link('bpf3r','bpf1r',['sheet']),
                link('bpf1r','b10r','','|SUPPORT')]),
            headlamp_r=dict(nodes=[[],['lamp']],beams=[[],link('lamp','bpf3r','clip')]))
        report = peel['tie_events'](parts,[['b13r','bpf3r',18.5],['bpf3r','lamp',21]])
        self.assertEqual(set(report),{'tab','clip'})
        self.assertEqual([row['lostMs'] for row in report['tab']['links']],[18.5,None])
        self.assertTrue(report['clip']['lamp'])
        self.assertEqual(report['clip']['links'][0]['lostMs'],21)
        parts['headlamp_r']['beams'].pop()
        with self.assertRaisesRegex(ValueError,'Missing right'):
            peel['tie_events'](parts,[])


if __name__ == '__main__':
    unittest.main()
