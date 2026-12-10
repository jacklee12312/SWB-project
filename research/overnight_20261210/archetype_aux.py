"""Training-only supervision for the ambiguous pair of Portalcraft tournament decks."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DECK_NAMES=("international_qr_portal_lishenna_20260728","international_qr_portal_myuu_20260728")


def deck_classes(decks):
    names=[deck["name"] for deck in decks]
    if any(names.count(name)!=1 for name in DECK_NAMES):
        raise ValueError("The two registered archetypes must each occur once")
    return np.asarray([DECK_NAMES.index(x) if x in DECK_NAMES else -1 for x in names],np.int8)


def opponent_labels(pair_classes,actor):
    return pair_classes[np.arange(len(actor)),1-actor]


def trunk(module):
    while not hasattr(module,"output_norm"):
        module=getattr(module,"policy",None) or module.base
    return module


class ArchetypePolicy(nn.Module):
    def __init__(self,base,cfg):
        super().__init__()
        self.base=base
        self.belief=nn.Linear(cfg.width,1)
        nn.init.zeros_(self.belief.weight);nn.init.zeros_(self.belief.bias)
        self.observation_version=getattr(base,"observation_version",4)
        self.requires_attack_positions=getattr(base,"requires_attack_positions",False)

    @property
    def score(self):return self.base.score

    def forward(self,obs):
        return self.base(obs)

    def forward_with_belief(self,obs):
        pool=[]
        hook=trunk(self.base).output_norm.register_forward_hook(lambda mod,args,result:pool.append(result[:,0]))
        try:logits,value=self.base(obs)
        finally:hook.remove()
        return logits,value,self.belief(pool[0]).squeeze(-1).float()


def factory(base):
    def create(printed,cfg):return ArchetypePolicy(base(printed,cfg),cfg)
    return create


def auxiliary_loss(logits,labels,learner):
    eligible=(labels>=0)&learner
    losses=F.binary_cross_entropy_with_logits(logits,labels.clamp_min(0).float(),reduction="none")
    return (losses*eligible).sum()/eligible.sum().clamp_min(1)
