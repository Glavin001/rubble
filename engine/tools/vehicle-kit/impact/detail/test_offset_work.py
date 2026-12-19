from pathlib import Path
import runpy
import unittest
try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest('Force checks need NumPy')

work = runpy.run_path(str(Path(__file__).with_name('offset_work.py')))


class TestChannels(unittest.TestCase):
    def setUp(self):
        self.m = np.array([2.,1.])
        self.v = np.zeros((3,2,3))
        self.v[:,0,0] = [0,3,2]
        self.rows = [dict(centredDamping=False, restartNs=[0.]*6, beamNs=[0.]*6, nextNonPairNs=[0.]*6,
                          nextPairNs=[], ccDv=[]) for _ in self.v]
        self.rows[0]['nextNonPairNs'][0] = 1.
        self.rows[0]['nextPairNs'] = [[0,[6.,0.,0.]]]
        self.rows[1]['ccDv'] = [[0,[-1.,0.,0.]]]
        self.rows[1]['restartNs'][0] = 1.
        self.rows[2]['beamNs'][0] = -2.
        self.rows[2]['nextNonPairNs'][0] = 500.  # after the observed window

    def test_force_timing(self):
        channels, rem = work['split'](self.rows,self.m,self.v)
        np.testing.assert_array_equal(rem,0.)
        for key,value in dict(ordinary=[9.,0], nonPair=[1.5,0], restart=[1.5,0],
                              beams=[0,-5], continuous=[-3.,0]).items():
            np.testing.assert_array_equal(channels[key][:,0],value)

    def test_unobserved_impulse_is_not_beam_loss(self):
        self.v[-1,1,1] = 2.
        w,r = work['split'](self.rows,self.m,self.v)
        self.assertEqual(w['remainder'][1,1],2.)
        self.assertEqual(w['beams'][1,1],0.)
        np.testing.assert_array_equal(r[1,1],[0.,2.,0.])

    def test_correction_on_current_step(self):
        self.rows[1]['centredDamping'] = True
        with self.assertRaises(ValueError):
            work['split'](self.rows,self.m,self.v)
        for row in self.rows:
            row.update(centredNs=[0.]*6,centredDamping=True)
        self.rows[1]['centredNs'][0] = -1.
        self.rows[1]['restartNs'][0] += 1.
        w,r = work['split'](self.rows,self.m,self.v)
        np.testing.assert_array_equal(w['centred'][:,0],[-1.5,0])
        np.testing.assert_array_equal(r,0.)

    def test_bad_capture_fails(self):
        for field,value in [('beamNs',[0.]*5), ('nextNonPairNs',[np.nan]*6),
                            ('nextPairNs',[[0,[1,0,0]]]*2), ('restartNs',[1.]*7)]:
            with self.assertRaises(ValueError):
                rows = [self.rows[0],{**self.rows[1],field:value},self.rows[2]]
                work['split'](rows,self.m,self.v)

    def test_road_partition_uses_pre_step_height_and_checks_free_nodes(self):
        base = 59
        rows = [dict(after=[0.,1.,0.]*2, workJ=0.,
                     budget=dict(self.rows[-1], velocity=[0.]*6, beamNs=[0.]*6,
                                 nextNonPairNs=[0.]*6, restReleaseJ=0.,
                                 breakReleaseJ=0., elasticJ=0., positionJ=0.))
                for _ in range(661)]
        for row in rows[base+1:]:
            row['budget']['velocity'] = [1.,0.,0.,0.,2.,0.]
        rows[base+1]['after'][1] = -0.01
        with self.assertRaisesRegex(ValueError, 'off-road'):
            work['ledger'](rows,self.m,[1],base)
        rows[base]['after'][1] = -0.01
        rows[base+1]['after'][1] = 1.
        table = work['ledger'](rows,self.m,[1],base)
        self.assertEqual(table[300]['remainderKj'],dict(low=.001,wheel=.002,other=0.))
        self.assertEqual(table[20]['kj']['kinetic'],.003)
        with self.assertRaises(ValueError):
            work['ledger'](rows[:-1],self.m,[1],base)

    def test_no_missing_correction_or_nonfinite_kick(self):
        for value in (np.nan, 12.93, -1.):
            with self.assertRaises(ValueError):
                work['check_impulse'](value, 'centred')
        self.rows[-1]['ccDv'] = [[0,[np.nan,0,0]]]
        with self.assertRaises(ValueError):
            work['split'](self.rows,self.m,self.v)
