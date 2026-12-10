import unittest
import numpy as np
import torch
from action_sampling import select


class SamplingTests(unittest.TestCase):
    def test_only_legal_and_reproducible(self):
        n=6000
        x=torch.tensor([[99.,0.,1.0986123]]).expand(n,-1)
        mask=torch.tensor([[False,True,True]]).expand(n,-1)
        def draw():
            rng=np.random.default_rng(11459)
            return select(x,mask,1.,[rng]*n)
        a=draw();np.testing.assert_array_equal(a,draw());self.assertFalse((a==0).any())
        self.assertAlmostEqual(np.mean(a==2),.75,delta=.02)
        self.assertTrue(np.all(select(x,mask,0,[])==2))

    def test_forced_actions_do_not_consume_stream(self):
        rng=np.random.default_rng(711);reference=np.random.default_rng(711)
        self.assertEqual(select(torch.zeros(1,2),torch.tensor([[False,True]]),1,[rng]).tolist(),[1])
        self.assertEqual(rng.random(),reference.random())
        with self.assertRaises(ValueError):select(torch.zeros(1,2),torch.ones(1,2,dtype=torch.bool),-1.,[rng])


if __name__=="__main__":unittest.main(verbosity=2)
