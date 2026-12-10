import json
import unittest
import numpy as np
import torch
from natural_tactics import normal
from runtime import core_root,load_engine
from train import signed_gae
from turn_discount import read_clock,elapsed_turns


class TurnDiscountTests(unittest.TestCase):
    def test_constant_schedule_recovers_command_gae_exactly(self):
        rew=torch.tensor([[0.,0.],[1.,-1.],[0.,1.]])
        val=torch.tensor([[.3,-.1],[.5,.2],[.7,-.4]])
        boot=torch.tensor([3.,7.]);sg=torch.tensor([[-1.,1.],[0.,0.],[1.,0.]])
        a=signed_gae(rew,val,boot,sg)
        b=signed_gae(rew,val,boot,sg,gamma=torch.full_like(val,.99))
        for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=0,rtol=0)

    def test_per_transition_return_and_terminal_cut(self):
        reward=torch.tensor([[0.],[0.],[0.],[1.],[1.]])
        sign=torch.tensor([[-1.],[-1.],[1.],[0.],[0.]])
        discount=torch.tensor([[1.],[.99],[1.],[.99],[.99]])
        values=torch.tensor([[.7],[-.5],[.1],[.2],[.8]])
        _,result=signed_gae(reward,values,torch.tensor([999.]),sign,gamma=discount,lam=1.)
        torch.testing.assert_close(result,torch.tensor([[.99],[-.99],[1.],[1.],[1.]]))

    def test_capped_counts_and_reset(self):
        prior=(np.array([510,510,435,26]),np.array([0,0,1,1]),np.array([1,1,1,0]))
        after=(np.array([510,510,436,0]),np.array([1,0,0,0]),np.array([1,1,1,0]))
        np.testing.assert_array_equal(elapsed_turns(prior,after,np.array([0,0,0,1])),[1,0,1,0])

    def test_matches_uncapped_public_information_in_normal_games(self):
        core=load_engine();decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
        counts={"same":0,"start":0,"handoff_within_turn":0,"terminal":0}
        rng=np.random.default_rng(7919)
        for i in range(14):
            g=normal(core,decks,i%7,(i+3)%7,300707+i)
            for _ in range(2000):
                def snapshot():
                    who=g.decision_player
                    public=json.loads(g.player_information(who))
                    turns=public["self"]["turns_started"]+public["opponent"]["turns_started"]
                    obs=np.frombuffer(g.observation_v6(),dtype=np.uint8)[None]
                    return read_clock(obs,np.array([who],np.uint8)),turns,who
                before,old,actor=snapshot()
                _,term,cut=g.step(int(rng.choice(g.legal_actions())))
                if term or cut:counts["terminal"]+=1;break
                after,new,nxt=snapshot()
                ticks=int(elapsed_turns(before,after,np.array([0]))[0])
                self.assertEqual(ticks,new-old)
                counts["start" if ticks else "same"]+=1
                if actor!=nxt and not ticks:counts["handoff_within_turn"]+=1
        self.assertEqual(counts["terminal"],14)
        self.assertTrue(all(n>0 for n in counts.values()),counts)


if __name__=="__main__":unittest.main()
