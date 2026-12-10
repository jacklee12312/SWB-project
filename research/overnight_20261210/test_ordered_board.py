"""Opt-in slot features keep old policy outputs at initialization and survive state dict round trips."""
import copy
import unittest

import torch

from model import EntityPolicy,ModelConfig
from ordered_board import add_order


class OrderedBoardTests(unittest.TestCase):
    def test_control_matches_reference_and_can_train_the_visible_slots(self):
        torch.manual_seed(1841)
        cfg=ModelConfig(32,1,4,0)
        reference=EntityPolicy(torch.randn(19,9),cfg).eval()
        visible=add_order(copy.deepcopy(reference),"visible")
        masked=add_order(copy.deepcopy(reference),"masked")
        self.assertEqual(sum(p.numel() for p in visible.parameters()),sum(p.numel() for p in masked.parameters()))
        self.assertEqual(sum(p.numel() for p in visible.parameters())-sum(p.numel() for p in reference.parameters()),5*cfg.width)
        obs=torch.zeros((2,2816),dtype=torch.uint8)
        obs[:,104],obs[:,116]=1,2
        obs[:,106],obs[:,118]=4,5
        for copied in (visible,masked):
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(reference(obs),copied(obs))))
        _,v=visible(obs)
        v.sum().backward()
        self.assertGreater(visible.board_proj.positions.grad.abs().sum().item(),0)
        with torch.no_grad():visible.board_proj.positions[0].fill_(.1)
        restored=add_order(copy.deepcopy(reference),"visible")
        restored.load_state_dict(visible.state_dict())
        for x,y in zip(visible(obs),restored(obs)):self.assertTrue(torch.equal(x,y))

    def test_positions_share_across_sides_and_mask_stays_inactive(self):
        cfg=ModelConfig(16,1,4,0)
        ref=EntityPolicy(torch.randn(12,4),cfg)
        model=add_order(copy.deepcopy(ref),"visible")
        masked=add_order(copy.deepcopy(ref),"masked")
        board=torch.zeros(2,10,22)
        with torch.no_grad():
            model.board_proj.positions[1].fill_(.25)
            masked.board_proj.positions[1].fill_(.25)
        delta=model.board_proj(board)-ref.board_proj(board)
        self.assertTrue(torch.allclose(delta[:,1],torch.full_like(delta[:,1],.25)))
        self.assertTrue(torch.equal(delta[:,:5],delta[:,5:]))
        self.assertTrue(torch.equal(masked.board_proj(board),ref.board_proj(board)))


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
