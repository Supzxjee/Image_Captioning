"""Numerical/ID fixtures only. No neural or metric package imports."""
import unittest
import numpy as np
from bootstrap import features,weighted_statistics,resample
from prepare_inputs import indexed


class Checks(unittest.TestCase):
    def test_ratio_of_totals_not_mean_ratios(self):
        rows=np.array([[[1,1,1]],[[3,0,9]]],float)
        got=weighted_statistics(features(rows),np.ones((1,2)),2)[0,0]
        np.testing.assert_allclose(got,[200,50,10])

    def test_zero_denominator_rejected(self):
        with self.assertRaises(ValueError):weighted_statistics(features(np.array([[[1,0,0]]],float)),np.ones((1,1)),1)

    def test_weighted_matches_explicit_resampled_rows(self):
        rows=np.array([[[1,0,1],[2,1,2]],[[3,1,3],[1,0,1]],[[2,0,2],[4,1,4]]],float)
        weights=np.array([[2,0,1],[0,2,1]])
        got=weighted_statistics(features(rows),weights,3)
        for j,w in enumerate(weights):
            repeated=np.repeat(rows,w,axis=0)
            direct=np.stack([repeated[...,0].mean(axis=0),(repeated[...,1]>0).mean(axis=0),repeated[...,1].sum(axis=0)/repeated[...,2].sum(axis=0)],axis=-1)*100
            np.testing.assert_allclose(got[j],direct,rtol=0,atol=1e-12)

    def test_pairing_and_batch_invariance(self):
        x=np.array([[[1,0,2]],[[2,1,3]],[[3,0,1]]],float);x=np.repeat(x,2,axis=1)
        a=resample(x,100,7,batch_size=5);b=resample(x,100,7,batch_size=13)
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(a[:,0],a[:,1])

    def test_invalid_counts_and_IDs(self):
        for x in (np.array([[[1,2,1]]],float),np.array([[[1,.5,2]]],float),np.array([[[np.nan,0,1]]])):
            with self.assertRaises(ValueError):features(x)
        with self.assertRaises(ValueError):indexed([{'id':1},{'id':1}],'id')
        a=indexed([{'id':2},{'id':1}],'id');self.assertEqual(sorted(a),[1,2])


if __name__=='__main__':unittest.main(verbosity=2)
