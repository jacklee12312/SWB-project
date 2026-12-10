"""Contracts for limited-horizon labels, information-set search, and the bounded tactical readout."""
import unittest
import torch
from model import EntityPolicy,ModelConfig
from tactical_overlay import TacticalOverlay
from tactical_teacher_bank import root_label
from topdeck_information_game import Tree


class TinyGame:
    def __init__(self,world,reveal=False,stage=0,winner=None):
        self.world=world;self.reveal=reveal;self.stage=stage;self.winner=winner
        self.decision_player=0
    def clone_game(self):return TinyGame(self.world,self.reveal,self.stage,self.winner)
    def legal_actions(self):return [1] if self.stage==0 else [2,3] if self.stage==1 else []
    def mask(self):
        choices=self.legal_actions();return bytes(i in choices for i in range(4))
    def step(self,a):
        assert a in self.legal_actions()
        if self.stage==1:self.winner=0 if a==2+self.world else 1
        self.stage+=1;return 0,self.winner is not None,False
    def player_information(self,viewer):
        return str((self.stage,self.world if self.reveal and self.stage else None))


class DecisionContracts(unittest.TestCase):
    def test_end_turn_counts_a_win_resolved_before_handoff(self):
        class EndTurn(TinyGame):
            def clone_game(self):return EndTurn(self.world)
            def legal_actions(self):return [0]
            def step(self,a):
                self.winner=0;return 1,True,False
        self.assertEqual(Tree(0).solve([(EndTurn(0),1)],1)[0],0)
        self.assertEqual(Tree(0,include_end=True).solve([(EndTurn(0),1)],1)[0],1)

    def test_distinguishes_proven_negative_from_search_cap(self):
        self.assertEqual(root_label(TinyGame(0),0,1,1)[:2],(-1,None))
        self.assertEqual(root_label(TinyGame(0),0,1,4)[:2],(1,[1,2]))
        w=TinyGame(0,stage=1)
        self.assertEqual(root_label(w,0,3,1)[:2],(0,None))

    def test_common_root_action_cannot_use_an_undisclosed_bit(self):
        for reveal,expected in ((False,1),(True,2)):
            w=[(TinyGame(i,reveal),1) for i in (0,1)]
            self.assertEqual(Tree(0).solve(w,2)[0],expected)
            self.assertEqual(sum(Tree(0).solve([x],2)[0] for x in w),2)
        self.assertEqual(Tree(0).solve([(TinyGame(0),3),(TinyGame(1),1)],2)[0],3)

    def test_gate_zero_initialization_value_and_frozen_parameters(self):
        torch.manual_seed(1551)
        base=EntityPolicy(torch.zeros(4,3),ModelConfig(16,1,4,1)).eval()
        policy=TacticalOverlay(base).eval();view=torch.zeros(5,2816,dtype=torch.uint8)
        view[:,1]=1;view[:,5]=8;features=view[:,1808:2704].reshape(5,112,8)
        features[:,0,0]=1;features[:,10,0]=3;features[:,10,1]=12;features[:,10,2]=2
        view[1,1]=2;view[2,5]=11;features[3,10,0]=0;features[4,0,0]=0
        self.assertEqual(policy.active(view).tolist(),[True,False,False,False,False])
        z,v=base(view);a,value=policy(view)
        self.assertTrue(torch.equal(a,z) and torch.equal(v,value))
        with torch.no_grad():policy.readout.weight[0,0]=1
        changed,value=policy(view)
        self.assertTrue(torch.equal(changed[1:],z[1:]) and torch.equal(value,v))
        self.assertFalse(torch.equal(changed[0],z[0]))
        self.assertLessEqual(float((changed-z).detach().abs().max()),3.00001)
        changed[0,10].backward()
        self.assertTrue(all(p.grad is None for p in base.parameters()))
        self.assertIsNotNone(policy.readout.weight.grad)


if __name__=="__main__":unittest.main()
