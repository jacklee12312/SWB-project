import json
import unittest

import numpy as np
import torch

from leader_policy import leader_factory, leader_features
from model import SIZES, card_features
from ordered_board import ordered_factory
from policy_input import policy_class
from runtime import core_root, load_engine
from zoe_protection import position


class LeaderPolicyContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        core = load_engine()
        cls.x = torch.from_numpy(np.stack([np.frombuffer(position(core, 2843, active, True)[0].observation_v6(), np.uint8)
                                            for active in (False, True)]))
        cls.printed = card_features(json.loads((core_root() / "data/bundle.json").read_bytes()))

    def test_signed_values_and_both_flags(self):
        x = self.x[:1].clone()
        x[:, 2956:]=0
        x[0, 2956:2960]=torch.tensor([3, 254, 255, 1],dtype=torch.uint8)
        f=leader_features(x)
        self.assertEqual(tuple(f.shape),(1,24))
        self.assertEqual(f[0, :2].tolist(),[1,1])
        self.assertAlmostEqual(float(f[0,2]),-float(np.log(3)),places=6)
        self.assertEqual(f[0,7:].sum().item(),1.)
        with self.assertRaises(ValueError):
            leader_features(x[:,:2956])

    def test_real_pair_policy_value_and_gradient(self):
        for memory, order in (("none","none"),("visible","visible")):
            base = policy_class("remaining",memory)
            if order != "none":
                base = ordered_factory(base,order)
            torch.manual_seed(7)
            a=leader_factory(base,"masked")(self.printed,SIZES["tiny"])
            torch.manual_seed(7)
            b=leader_factory(base,"visible")(self.printed,SIZES["tiny"])
            self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))
            self.assertTrue(torch.equal(a(self.x)[0],b(self.x)[0]))
            # Inspect only the direct attack with the same source and two different public effects.
            x1,x2=self.x.split(1)
            self.assertTrue(torch.equal(x1[:,:2956],x2[:,:2956]))
            face=22
            with torch.no_grad():
                for network in (a,b):
                    network.adjustments.weight[3*3+2,:].fill_(1)
                    network.adjustments.weight[-1,:].fill_(1)
            for network, difference in ((a,0.),(b,1.)):
                score1,v1=network(x1);score2,v2=network(x2)
                self.assertAlmostEqual(float((score2[0,face]-score1[0,face]).detach()),difference,places=5)
                self.assertAlmostEqual(float((v2-v1).detach()),difference,places=5)
                self.assertAlmostEqual(float((score2[0,0]-score1[0,0]).detach()),0.,places=5)
            own_scores,own_value=b(x2)
            (own_scores[0,face]+own_value[0]).backward()
            self.assertGreater(b.adjustments.weight.grad.norm().item(),0.)


if __name__=="__main__":
    unittest.main()
