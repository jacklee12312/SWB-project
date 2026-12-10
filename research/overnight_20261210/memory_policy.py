"""Optional public death counts modulate action scores and the value estimate."""
from functools import partial
import torch
from torch import nn
from model import EntityPolicy,card_ids
from policy_input import RemainingDeckPolicy

class DeathMemoryMixin:
    observation_version=5

    def __init__(self,printed,cfg,*,masked):
        super().__init__(printed,cfg)
        self.masked_deaths=masked
        rank=min(64,cfg.width)
        self.memory=nn.Linear(2*cfg.width+8,rank)
        self.query=nn.Linear(cfg.width,rank,bias=False)
        self.memory_value=nn.Linear(rank,1,bias=False)
        self.policy_scale=nn.Parameter(torch.tensor(0.))
        nn.init.zeros_(self.memory_value.weight)

    def forward(self,obs):
        if obs.shape[-1]!=2956:raise ValueError("Public death memory requires observation v5")
        logits,value=super().forward(obs[:,:2816])
        deaths=obs[:,2816:].reshape(len(obs),2,70)
        if self.masked_deaths:deaths=torch.zeros_like(deaths)
        counts=deaths[:,:,6:].reshape(len(obs),2,16,4)
        ids=card_ids(counts);weights=card_ids(counts[:,:,:,2:]).float()
        table=self.identity.weight+self.content(self.printed)
        sums=(table[ids]*weights[...,None]).sum(2)/weights.sum(2,keepdim=True).clamp_min(1).sqrt()
        flags=torch.stack((deaths[:,:,0].float(),deaths[:,:,1].float(),
                           card_ids(deaths[:,:,2:4]).float().log1p(),card_ids(deaths[:,:,4:6]).float().log1p()),dim=-1)
        context=torch.tanh(self.memory(torch.cat((sums.flatten(1),flags.flatten(1)),1)))
        actions=obs[:,1808:2704].reshape(len(obs),112,8)
        hand=card_ids(obs[:,32:104].reshape(len(obs),9,8))
        board=card_ids(obs[:,104:224].reshape(len(obs),10,12))
        source=torch.cat((torch.zeros_like(hand[:,:3]),hand,board),1)
        slot=actions[:,:,1].long()
        src=source.gather(1,slot.clamp_max(source.shape[1]-1))
        src=torch.where((slot<source.shape[1]) & (src<len(table)),src,0)
        target=card_ids(actions[:,:,4:6])
        target=torch.where(target<len(table),target,0)
        semantics=self.action_kind(actions[:,:,0].long())+table[src]+table[target]
        adjustment=(self.query(semantics)*context[:,None]).sum(-1)*(context.shape[-1]**-.5)
        return logits+self.policy_scale*adjustment.float(),value+self.memory_value(context).squeeze(-1).float()

class InitialMemoryPolicy(DeathMemoryMixin,EntityPolicy):pass
class RemainingMemoryPolicy(DeathMemoryMixin,RemainingDeckPolicy):pass

def construct(deck_view,rule_memory):
    base={"initial":InitialMemoryPolicy,"remaining":RemainingMemoryPolicy}[deck_view]
    return partial(base,masked=rule_memory=="masked")
