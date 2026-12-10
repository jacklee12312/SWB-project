"""Optional actor and critic readout for per-fuser, owner-observed recipe contributions."""
import torch
from torch import nn


def name_table(bundle):
    cards={c["card_id"]:i+1 for i,c in enumerate(bundle["cards"])}
    table=torch.zeros((len(cards)+1,15),dtype=torch.long)
    for source,definition in bundle["fusion_defs"]:
        f=definition["material_filter"]
        ids=set(f["card_ids"])
        if f["card_id"] is not None:ids.add(f["card_id"])
        for col,cid in enumerate(sorted(ids)[:15]):table[cards[source],col]=cards[cid]
    return table


class RecipePolicy(nn.Module):
    observation_version=7

    def __init__(self,base,names,visible):
        super().__init__()
        self.base=base
        self.visible=visible
        self.requires_attack_positions=getattr(base,"requires_attack_positions",False)
        self.base_width={4:2816,5:2956,6:2988}[getattr(base,"observation_version",4)]
        self.register_buffer("names",names,persistent=False)
        # 16 action kinds, each with independent source/target coefficients, plus one value.
        self.adjust=nn.Linear(21,33,bias=False)
        nn.init.zeros_(self.adjust.weight)

    @property
    def score(self):return self.base.score

    def features(self,obs):
        if obs.shape[1]!=3060:raise ValueError("Recipe input requires observation_v7")
        hand=obs[:,32:104].reshape(-1,9,8)
        ids=hand[:,:,0].long()+256*hand[:,:,1].long()
        rows=obs[:,2988:].reshape(-1,9,4,2).int()
        fields=rows[...,0]+256*rows[...,1]
        shift=torch.arange(16,device=obs.device)
        membership=((fields[...,3,None]>>shift)&1).bool()
        named=self.names[ids]
        held=((named[:,:,:,None]==ids[:,None,None,:]) & (named[:,:,:,None]!=0)).any(-1)
        new=(held & ~membership[...,:15]).sum(-1,keepdim=True)
        repeated=(held & membership[...,:15]).sum(-1,keepdim=True)
        features=torch.cat([fields[...,:3].float().log1p(),membership.float(),new.float(),repeated.float()],-1)
        if not self.visible:return torch.zeros_like(features)
        # Unknown or wholly inherited progress has no personally witnessed positive contribution.
        return features*(fields[...,0,None]>0)

    def forward(self,obs):
        logits,value=self.base(obs[:,:self.base_width])
        coeff=self.adjust(self.features(obs)).float()
        action=obs[:,1808:2704].reshape(-1,112,8).long()
        empty=coeff.new_zeros(len(obs),1,33)
        by_ref=torch.cat([empty,coeff],1)
        def hand_ref(role):
            ref=action[...,role]
            return torch.where((ref>=3)&(ref<=11),ref-2,0)
        batch=torch.arange(len(obs),device=obs.device)[:,None]
        kind=action[...,0]
        logits=logits+by_ref[batch,hand_ref(1),kind]+by_ref[batch,hand_ref(2),kind+16]
        return logits,value+coeff[...,32].sum(1)


def recipe_factory(base,mode,bundle):
    if mode not in ("visible","masked"):raise ValueError(mode)
    table=name_table(bundle)
    def create(printed,cfg):return RecipePolicy(base(printed,cfg),table,mode=="visible")
    return create
