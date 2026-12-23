import unittest
import numpy as np
from experiment import data, run, oracle, CASES, SPLITS


class Policies(unittest.TestCase):
    def test_limit_and_tie(self):
        x = np.array([[5, 6, 9], [4, 5, 5]])
        np.testing.assert_array_equal(run(x, 1, 5, 0)[0], [[1,0,0],[0,1,0]])
        self.assertFalse(run(x, 0, 0, 1)[0].any())
        np.testing.assert_array_equal((oracle(x, 1)*x).sum(1), [9,5])

    def test_feedback_reset_and_future(self):
        x = np.array([[5, 2, 1, 9], [5, 2, 9, 0]])
        a, t = run(x, 2, 5, 4)
        np.testing.assert_array_equal(t[:, :3], [[5,7,5]]*2)
        np.testing.assert_array_equal(a[:,:2], [[1,0]]*2)
        self.assertTrue(np.isnan(t[1,3]))

    def test_data(self):
        for c in CASES:
            parts = [data(c, s) for s in SPLITS]
            self.assertEqual(list(map(len,parts)), [120,40,40] if c=='retail' else [300,100,100])
            x = np.vstack(parts)
            self.assertEqual(len(np.unique(x,axis=0)),len(x))
            self.assertEqual(x.shape[1],100)
            self.assertTrue((x>0).all())
            if c in ['rise','fall']:
                self.assertTrue(((x[:,:50]<550)==(c=='rise')).all())
                self.assertTrue(((x[:,50:]<550)==(c=='fall')).all())
