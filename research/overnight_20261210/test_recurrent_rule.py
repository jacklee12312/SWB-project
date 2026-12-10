"""Contracts for the public Reanimate readout and its whole-game uncertainty estimate."""
import unittest
import numpy as np
import torch
from fit_recurrent_rule import Registered,Stream,paired,rule
from recurrent_rule_bank import project
from fit_hidden_hand_order import sequences
from public_play_sequences import chronological


class PublicRuleForecasts(unittest.TestCase):
    def test_project_only_owners_public_deaths_after_chronological_cut(self):
        destroy={"kind":"follower_destroyed","owner":0,"card":222}
        other={"kind":"draw","owner":0,"card":99}
        history=[destroy]+[other]*24+[dict(destroy,owner=1),dict(destroy,card=333)]
        cards={222:7,333:8};eligible={7:1}
        self.assertEqual(project(history,cards,eligible),[3,1])
        self.assertEqual(project(history[-24:],cards,eligible),[1])

    def test_rule_retains_multiplicity_in_highest_eligible_cost(self):
        counts=torch.tensor([[0.,7.,1.,3.],[0.,0.,0.,0.],[0.,3.,0.,0.]])
        costs=torch.tensor([-1,1,2,2])
        expected=torch.tensor([[0.,0.,.25,.75],[1.,0.,0.,0.],[0.,1.,0.,0.]])
        torch.testing.assert_close(rule(counts,costs),expected)

    def test_gru_ignores_padding_and_observes_pre_query_prefix(self):
        torch.manual_seed(101);net=Stream(6)
        a=torch.tensor([[0,4,2,3],[0,3,5,1]])
        b=a.clone();b[0,2:]=1;b[1,3]=7
        lengths=torch.tensor([2,3])
        torch.testing.assert_close(net(a,lengths),net(b,lengths))
        self.assertFalse(torch.allclose(net(a,lengths),net(a,torch.tensor([3,3]))))

    def test_counter_pool_stays_finite_for_empty_registry(self):
        torch.manual_seed(103);net=Registered(4)
        result=net(torch.zeros((2,4)),None)
        self.assertEqual(tuple(result.shape),(2,4));self.assertTrue(result.isfinite().all())
        torch.testing.assert_close(result[0],result[1])

    def test_resampling_unit_is_whole_game(self):
        diff=np.array([1.,1.,1.,-1.]);groups=np.array([741,741,741,945])
        result=paired(diff,groups)
        self.assertEqual(result["games"],2);self.assertEqual(result["opportunities"],4)
        self.assertEqual(result["difference"],.5);self.assertEqual(result["paired_95"],[-1.,1.])

    def test_opponent_sequence_records_only_public_plays(self):
        pub={"observed_events":[{"owner":1,"kind":"card_drawn","card":7},
                                {"owner":1,"kind":"card_played","card":9},
                                {"owner":0,"kind":"card_played","card":7},
                                {"owner":1,"kind":"card_played","card":42}]}
        self.assertEqual(chronological(pub,{7:0,9:1}),[2,3])

    def test_order_control_preserves_multiplicity_and_hides_only_order(self):
        t=torch.tensor([[0,3,1,3,0],[0,1,3,3,0],[0,0,0,0,0]])
        n=torch.tensor([4,4,1]);canonical,cl=sequences(t,n,"sorted")
        self.assertEqual(canonical.tolist(),[[0,1,3,3,0],[0,1,3,3,0],[0,0,0,0,0]])
        self.assertTrue(torch.equal(n,cl));self.assertTrue(torch.equal(sequences(t,n,"ordered")[0],t))
        x,l=sequences(t,n,"counts");self.assertEqual(tuple(x.shape),(3,1));self.assertTrue((l==1).all())


if __name__=="__main__":unittest.main()
