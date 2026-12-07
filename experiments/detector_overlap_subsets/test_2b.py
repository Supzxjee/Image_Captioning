"""Statistical fixtures only, no model or scorer execution."""
from fractions import Fraction
import itertools
import unittest
import numpy as np
from analysis_2b import exact_mcnemar, holm, paired_flags, delta_pmf


class Checks(unittest.TestCase):
    def test_exact_known_binomial(self):
        self.assertEqual(exact_mcnemar(5,1),Fraction(7,32))
        self.assertEqual(exact_mcnemar(6,0),Fraction(1,32))
        self.assertEqual(exact_mcnemar(0,0),1)
        self.assertEqual(exact_mcnemar(3,3),1)
        self.assertEqual(exact_mcnemar(0,1),1)

    def test_swap_and_invalid(self):
        self.assertEqual(exact_mcnemar(44,2),exact_mcnemar(2,44))
        for b,c in [(-1,3),(1.5,2)]:
            with self.assertRaises(ValueError):exact_mcnemar(b,c)

    def test_holm_known_and_ties(self):
        self.assertEqual(holm([Fraction(3,100),Fraction(1,100),Fraction(4,100)]),[Fraction(6,100),Fraction(3,100),Fraction(6,100)])
        self.assertEqual(holm([Fraction(1,5),Fraction(1,5),Fraction(1)]),[Fraction(3,5),Fraction(3,5),Fraction(1)])

    def test_paired_ids(self):
        a=paired_flags([1,1,0,0],[1,0,1,0],[10,20,30,40])
        self.assertEqual([a['both_flagged'],a['b'],a['c'],a['both_clear']],[1,1,1,1])
        self.assertEqual(a['b_image_ids'],[20]);self.assertEqual(a['c_image_ids'],[30])
        with self.assertRaises(ValueError):paired_flags([1,0],[1,0],[10,10])

    def test_pmf_matches_explicit_bootstrap(self):
        values,p=delta_pmf(3,1,1)
        draws=[sum(x) for x in itertools.product([-1,0,1],repeat=3)]
        exact=np.array([draws.count(int(v))/27 for v in values])
        np.testing.assert_allclose(p,exact,atol=1e-15,rtol=0)
        self.assertAlmostEqual(float(p.sum()),1)
        self.assertAlmostEqual(float(values@p),0)

    def test_same_counts_not_same_images(self):
        a=paired_flags([1,0,0,0],[0,0,0,0],[10,20,30,40])
        b=paired_flags([0,1,0,0],[0,0,0,0],[10,20,30,40])
        self.assertNotEqual(a['b_image_ids'],b['b_image_ids'])
        np.testing.assert_array_equal(delta_pmf(4,a['b'],a['c'])[1],delta_pmf(4,b['b'],b['c'])[1])


if __name__=='__main__':unittest.main(verbosity=2)
