import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from model import EntityPolicy,SIZES,card_features
from runtime import Matches,core_root
from train import signed_gae


class TrainingContracts(unittest.TestCase):
    def test_action_opportunities_use_mask_and_learner_assignment(self):
        from train import action_opportunities
        mask=np.array([[[1,0,0],[0,1,0]],[[1,0,1],[1,1,1]]],dtype=np.uint8)
        owners=np.array([[True,True],[False,True]])
        result=action_opportunities(mask,owners,np.array([[0,1],[2,1]]),np.array([[1,-1],[0,1]]))
        self.assertEqual(result,dict(multi_action_decisions=2,learner_multi_action_decisions=1,
                                     forced_end_turns=1,forced_other_actions=1,same_actor_continuations=2,opponent_handoffs=1))
        with self.assertRaises(ValueError):
            action_opportunities(np.zeros_like(mask),owners,np.zeros((2,2)),np.zeros((2,2)))

    def test_gae_switches_sign_only_on_handoff_and_cuts_reset(self):
        reward=torch.tensor([[0.],[0.],[1.],[-1.]])
        signs=torch.tensor([[1.],[-1.],[0.],[0.]])
        adv,ret=signed_gae(reward,torch.zeros_like(reward),torch.tensor([99.]),signs,gamma=1.,lam=1.)
        self.assertEqual(ret.flatten().tolist(),[-1.,-1.,1.,-1.])
        self.assertTrue(torch.equal(adv,ret))

    def test_slot_reconstruction_across_autoreset(self):
        e=Matches(31,4,2)
        rng=np.random.default_rng(77)
        ends=0
        for _ in range(190):
            e.step(np.array([rng.choice(np.flatnonzero(m)) for m in e.mask],np.int64))
            ends+=int(e.done.sum())
        self.assertGreater(ends,0)
        restored=Matches(31,4,2,pairs=e.pairs,replay=e.state())
        for _ in range(15):
            a=np.array([rng.choice(np.flatnonzero(m)) for m in e.mask],np.int64)
            e.step(a);restored.step(a)
            self.assertEqual(e.digest(),restored.digest())
            np.testing.assert_equal(e.reward,restored.reward)

    def test_remaining_deck_ablation_has_same_parameters_and_uses_guaranteed_counts(self):
        from policy_input import RemainingDeckPolicy
        torch.set_num_threads(1);torch.manual_seed(17)
        bundle=json.loads((core_root()/"data/bundle.json").read_bytes())
        printed=card_features(bundle)
        base=EntityPolicy(printed,SIZES["tiny"]).eval()
        current=RemainingDeckPolicy(printed,SIZES["tiny"]).eval()
        current.load_state_dict(base.state_dict(),strict=True)
        x=torch.zeros(2,2816,dtype=torch.uint8)
        x[:,896]=9
        x[:,2704]=torch.tensor([3,8])
        expected=x.clone();expected[:,896:976]=x[:,2704:2784]
        with torch.no_grad():
            a,v=current(x);b,w=base(expected)
        torch.testing.assert_close(a,b);torch.testing.assert_close(v,w)
        self.assertNotEqual(v[0].item(),v[1].item())

    def test_shared_card_weights_follow_swapped_hand_slots(self):
        torch.manual_seed(7);torch.set_num_threads(1)
        data=json.loads((core_root()/"data/bundle.json").read_bytes())
        net=EntityPolicy(card_features(data),SIZES["tiny"]).eval()
        obs=torch.zeros(1,2816,dtype=torch.uint8)
        obs[0,32]=5;obs[0,40]=8
        for a,ref in [(1,3),(2,4)]:
            obs[0,1808+8*a:1810+8*a]=torch.tensor([2,ref])
        other=obs.clone()
        other[:,32:40]=obs[:,40:48];other[:,40:48]=obs[:,32:40]
        with torch.no_grad():
            q,v=net(obs);p,w=net(other)
        torch.testing.assert_close(q[:,[1,2]],p[:,[2,1]],rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(v,w,rtol=1e-5,atol=1e-6)

if __name__=="__main__":
    unittest.main()
