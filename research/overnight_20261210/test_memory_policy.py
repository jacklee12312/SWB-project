"""Parameter and information controls for the v5 actor branch."""
import json
import unittest
import torch
from model import SIZES,card_features
from policy_input import policy_class
from runtime import Matches,core_root

class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.printed=card_features(json.loads((core_root()/"data/bundle.json").read_bytes()))
        e=Matches(181,3,2,observation_version=5);cls.x=torch.from_numpy(e.obs.copy())
    def test_parameter_matched_initial_policy_and_gradient(self):
        for view in ("initial","remaining"):
            torch.manual_seed(92);a=policy_class(view,"masked")(self.printed,SIZES["tiny"])
            torch.manual_seed(92);b=policy_class(view,"visible")(self.printed,SIZES["tiny"])
            self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))
            x=self.x.clone();x[:,2822]=10;x[:,2824]=2
            y=self.x.clone();y[:,2822]=11;y[:,2824]=2
            self.assertTrue(torch.equal(a(x)[0],b(x)[0]))
            with torch.no_grad():a.policy_scale.fill_(1);b.policy_scale.fill_(1)
            self.assertTrue(torch.equal(a(x)[0],a(y)[0]))
            self.assertFalse(torch.equal(b(x)[0],b(y)[0]))
            (b(x)[0].mean()+b(x)[1].mean()).backward()
            self.assertTrue(torch.isfinite(b.memory.weight.grad).all())
            self.assertGreater(b.memory.weight.grad.norm().item(),0.)
    def test_unknown_card_sentinel_does_not_index_table(self):
        net=policy_class("initial","visible")(self.printed,SIZES["tiny"])
        x=self.x.clone();x[:,32:34]=255;x[:,1812:1814]=255
        logits,v=net(x)
        self.assertTrue(torch.isfinite(logits).all() and torch.isfinite(v).all())
        with self.assertRaises(ValueError):net(x[:,:2816])

if __name__=="__main__":unittest.main()
