import copy
from dataclasses import replace
import json
import unittest

import numpy as np
import torch

from history_role_readout import build_pair
from model import EntityPolicy,SIZES,card_features
from runtime import core_root,load_engine
from target_slot_policy import TargetSlotPolicy


class TargetSlotPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);cls.engine=load_engine()
        cls.printed=card_features(json.loads((core_root()/"data/bundle.json").read_bytes()))

    def test_zero_init_and_mask_are_compatible_with_the_frozen_policy(self):
        torch.manual_seed(117);base=EntityPolicy(self.printed,SIZES["tiny"]).eval()
        obs=torch.from_numpy(build_pair(self.engine,17,"target")[0]);untouched=obs.clone()
        adapted=TargetSlotPolicy(copy.deepcopy(base),True)
        masked=TargetSlotPolicy(copy.deepcopy(base),False)
        with torch.no_grad():
            for old,new,control in zip(base(obs),adapted(obs),masked(obs)):
                torch.testing.assert_close(old,new,rtol=0,atol=0);torch.testing.assert_close(old,control,rtol=0,atol=0)
            adapted.policy.hist_kind.positions.normal_(std=.5)
            masked.load_state_dict(adapted.state_dict())
            for a,b in zip(masked(obs),base(obs)):torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertTrue(torch.equal(obs,untouched))
        _,v=adapted(obs)
        self.assertGreater(abs(float(v[0].detach()-v[1].detach())),1e-7)
        (v[0]-v[1]).backward()
        self.assertGreater(float(adapted.policy.hist_kind.positions.grad.abs().sum()),1e-6)

    def test_nonattack_reserved_byte_and_empty_history(self):
        torch.manual_seed(41);base=EntityPolicy(self.printed,SIZES["tiny"]).eval()
        model=TargetSlotPolicy(base,True)
        obs=torch.from_numpy(build_pair(self.engine,7,"target")[0]);obs2=obs.clone()
        hist=obs2[:,1408:1792].reshape(2,32,12)
        hist[...,11]=torch.where(hist[...,0]!=10,5,hist[...,11])
        with torch.no_grad():
            model.policy.hist_kind.positions.normal_()
            for a,b in zip(model(obs),model(obs2)):torch.testing.assert_close(a,b,rtol=0,atol=0)
            base.cfg=replace(base.cfg,history=0)
            for v in model(obs):
                torch.testing.assert_close(v[0],v[1],atol=2e-6,rtol=0)


if __name__=="__main__":unittest.main(verbosity=2)
