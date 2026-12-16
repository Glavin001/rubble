from pathlib import Path
import runpy
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest('Contact exchange checks need NumPy')

exchange = runpy.run_path(str(Path(__file__).with_name('offset_exchange.py')))


class TestExchange(unittest.TestCase):
    def setUp(self):
        self.m = np.array([2., 1.])
        self.v = np.zeros((2,2,3))
        self.v[1,:,0] = [2.,-1.]
        self.pair = np.zeros_like(self.v[1:])
        self.pair[0,0,0] = 6.
        self.cc = np.zeros_like(self.pair)
        self.cc[0,:,0] = [-1.,-1.]

    def test_stage_cross_term_and_whole_step_work(self):
        # Predictor [3,0], final [2,-1]. The predictor carries 9 J,
        # the actual final kinetic energy is 4.5 J.
        result = exchange['decompose'](self.v,self.m,self.pair,self.cc)
        a,b = result['ordinary'],result['continuous']
        self.assertEqual(a['signedJ'][0],6.)
        self.assertEqual(a['translationJ'][0],3.)
        self.assertEqual(a['relativeJ'][0],3.)
        self.assertEqual(b['signedJ'][0],-1.5)
        self.assertEqual(b['translationJ'][0],-1.5)
        self.assertEqual(b['relativeJ'][0],0.)
        self.assertEqual(b['stageKineticJ'][0],-4.5)
        self.assertEqual(b['crossJ'][0],-3.)
        self.assertEqual(result['other']['signedJ'][0],0.)

    def test_relative_and_cross_terms_ignore_a_uniform_boost(self):
        base = exchange['decompose'](self.v,self.m,self.pair,self.cc)
        moved = exchange['decompose'](self.v+[3.,2.,1.],self.m,self.pair,self.cc)
        for k in base:
            self.assertEqual(moved[k]['relativeJ'][0],base[k]['relativeJ'][0])
        self.assertEqual(moved['continuous']['crossJ'][0],base['continuous']['crossJ'][0])
        self.assertNotEqual(moved['ordinary']['signedJ'][0],base['ordinary']['signedJ'][0])

    def test_bad_input(self):
        for bad in (np.array([0.,1.]),np.array([1.,np.nan]),self.m[:1]):
            with self.assertRaises(ValueError):
                exchange['decompose'](self.v,bad,self.pair,self.cc)
        with self.assertRaises(ValueError):
            exchange['decompose'](self.v,self.m,self.pair[:0],self.cc)

    def test_first_kick_uses_previous_pair_and_current_cc(self):
        rows = [dict(impulseNs=[0.]*3,budget=dict(velocity=[0.]*6,ccDv=[],nextPairNs=[]))
                for _ in range(661)]
        rows[59]['budget']['nextPairNs'] = [[0,[6.,0.,0.]]]
        rows[60]['budget']['ccDv'] = [[0,[-1.,0.,0.]],[1,[-1.,0.,0.]]]
        rows[60]['impulseNs'] = [-3.,0.,0.]
        for r in rows[60:]:
            r['budget']['velocity'] = self.v[-1].ravel().tolist()
        s = dict(sinceKickMs=np.arange(-30,300.5,.5),pairWorkKj=[0.]*60+[.006]*601,
                 workKj=[0.]*60+[-.0015]*601)
        terms = exchange['car'](rows,self.m,s)
        out = exchange['summarize'](terms)
        self.assertEqual(out[300]['continuous']['crossKj'],-.003)
        self.assertEqual(out[10]['ordinary']['impulseNs'],[6.,0.,0.])
        rows[60]['impulseNs'][0] = 0.
        with self.assertRaisesRegex(ValueError,'CC impulses'):
            exchange['car'](rows,self.m,s)

    def test_windows_include_first_kick_once_and_shift_both_limits(self):
        clock = np.arange(-30,300.5,.5)
        s = dict(sinceKickMs=clock,sillM=clock*.002,mountedM=clock*.003)
        sensor = dict(m=np.arange(-20,301)**2*.0001)
        pulse = dict(ms=list(range(-20,301)),test=7371,cars=[{},dict(sillMean=sensor,cg=sensor)])
        target = dict(ordinary=dict(impulseNs=np.ones((601,3))))
        windows = exchange['intervals'](s,pulse,target)
        self.assertEqual(windows[0]['trackImpulseNs']['ordinary'],21.)
        self.assertEqual(windows[1]['trackImpulseNs']['ordinary'],20.)
        self.assertEqual(windows[0]['mounted']['leadRangeMps'],[1.8,2.2])
        self.assertEqual(windows[1]['sill']['leadMps'],-1.)
        self.assertEqual(sum(w['trackImpulseNs']['ordinary'] for w in windows),269.)
        pulse['ms'] = pulse['ms'][1:]
        with self.assertRaisesRegex(ValueError,'clock'):
            exchange['intervals'](s,pulse,target)
