import copy
import json
import unittest

import numpy as np
import torch

from archetype_aux import ArchetypePolicy,auxiliary_loss,deck_classes,opponent_labels
from model import EntityPolicy,SIZES,card_features
from runtime import core_root,load_engine


class ArchetypeAuxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);cls.core=load_engine()
        cls.decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
        cls.printed=card_features(json.loads((core_root()/"data/bundle.json").read_bytes()))

    def test_labels_follow_opposing_seat_and_ignore_unrelated_decks(self):
        mapping=deck_classes(self.decks);pairs=np.array([[3,4],[1,3],[4,6]])
        np.testing.assert_equal(opponent_labels(mapping[pairs],np.array([0,0,0])),[1,0,-1])
        np.testing.assert_equal(opponent_labels(mapping[pairs],np.array([1,1,1])),[0,-1,1])
        p=torch.tensor([1.,-2.,3.],requires_grad=True)
        loss=auxiliary_loss(p,torch.tensor([1,-1,0]),torch.tensor([True,True,False]));loss.backward()
        self.assertLess(float(p.grad[0]),0);self.assertEqual(p.grad[1:].tolist(),[0.,0.])
        zero=auxiliary_loss(p,torch.full((3,),-1),torch.ones(3,dtype=torch.bool))
        self.assertEqual(float(zero.detach()),0.)

    def test_hidden_archetype_only_changes_supervision_at_identical_opening(self):
        torch.manual_seed(271);base=EntityPolicy(self.printed,SIZES["tiny"]);model=ArchetypePolicy(copy.deepcopy(base),base.cfg)
        rows=[]
        for wrong in (3,4):
            p,q=self.decks[0],self.decks[wrong]
            game=self.core.Game(p["card_ids"],p["class_id"],q["card_ids"],q["class_id"],7419137)
            game.set_pov_recording(True);game.reset(7419137)
            rows.append((game.observation_v6(0),game.player_information(0)))
        self.assertEqual(rows[0],rows[1])
        x=torch.from_numpy(np.frombuffer(rows[0][0],np.uint8).copy())[None].repeat(2,1)
        logits,value,belief=model.forward_with_belief(x)
        for a,b in zip((logits,value),base(x)):torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertTrue(torch.equal(belief,torch.zeros_like(belief)))
        mask=torch.ones(1,dtype=torch.bool)
        losses=[auxiliary_loss(belief[:1],torch.tensor([y]),mask) for y in (0,1)]
        grads=[torch.autograd.grad(s,model.belief.bias,retain_graph=True)[0] for s in losses]
        self.assertEqual([float(t) for t in grads],[.5,-.5])
        with torch.no_grad():model.belief.weight.normal_();model.belief.bias.fill_(3.)
        for a,b in zip(model(x),base(x)):torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertFalse(model.base.output_norm._forward_hooks)


if __name__=="__main__":unittest.main(verbosity=2)
