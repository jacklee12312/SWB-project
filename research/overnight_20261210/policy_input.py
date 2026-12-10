"""Parameter-matched deck input ablation on the audited v4b encoding."""
import torch
from model import EntityPolicy

class RemainingDeckPolicy(EntityPolicy):
    def forward(self,obs):
        # Reuse the same 40-card multiset encoder. Buffer 2704 holds only guaranteed
        # counts. At unknown positions the input is padded, never filled from the engine.
        projected=torch.cat((obs[:,:896],obs[:,2704:2784],obs[:,976:]),dim=1)
        return super().forward(projected)

def policy_class(deck_view,rule_memory="none"):
    if rule_memory in ("visible","masked"):
        from memory_policy import construct
        return construct(deck_view,rule_memory)
    if rule_memory!="none":raise ValueError(rule_memory)
    if deck_view=="initial":return EntityPolicy
    if deck_view=="remaining":return RemainingDeckPolicy
    raise ValueError(deck_view)
