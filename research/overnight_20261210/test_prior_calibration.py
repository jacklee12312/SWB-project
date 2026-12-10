"""Paired opening and class-prior contracts for the frozen auxiliary scalar."""
import unittest
import numpy as np
from prior_calibration import estimate


class PriorCalibration(unittest.TestCase):
    def data(self):
        return dict(roll=np.full(8,3),stage=np.array([0,0,1,1,0,0,1,1]),
                    deck=np.array([0,1,0,1,0,1,0,1]),group=np.array([1,1,1,1,2,2,2,2]),
                    logits=np.array([1.,1.,-.5,2.,-1.,-1.,-2.,.5]),
                    centered=np.array([0.,0.,-1.5,1.,0.,0.,-1.,1.5]))

    def test_nonuniform_priors_exactly_recovered_at_indistinguishable_openings(self):
        for p in (.1,.5,.9):
            out=estimate(self.data(),(.8,.3),p)["opening"]
            for arm in ("prior","centered","calibrated"):
                self.assertAlmostEqual(out["metrics"][arm]["brier"],p*(1-p))
            self.assertGreater(out["metrics"]["raw"]["brier"],p*(1-p))

    def test_shift_preserves_label_weighted_binary_entropy(self):
        p=.1;out=estimate(self.data(),(1.,0.),p)["opening"]["metrics"]["prior"]
        self.assertAlmostEqual(out["nll"],-(p*np.log(p)+(1-p)*np.log(1-p)))

    def test_bootstrap_keeps_both_worlds_at_each_stage(self):
        out=estimate(self.data(),(1.,0.),.5)
        for stage in ("opening","later"):
            self.assertEqual(out[stage]["groups"],2)
            self.assertEqual(out[stage]["rows"],4)


if __name__=="__main__":unittest.main()
