"""Candidate and value adjustment for publicly observed board-form histories in v8."""
import torch
from torch import nn

WIDTHS={4:2816,5:2956,6:2988,7:3060}
FEATURES=16


def clocks(obs):
    if obs.ndim!=2 or obs.shape[1]!=3172:
        raise ValueError("Public board clocks require observation v8 (3172 bytes)")
    raw=obs[:,3060:3140].reshape(-1,10,8).long()
    values=raw[:,:,:6:2]+256*raw[:,:,1:6:2]
    age=values[:,:,0]
    flags=raw[:,:,6]
    parts=[age>0,(age-1).clamp_min(0).float().log1p()]
    for ticks in values[:,:,1:].unbind(-1):
        parts.extend((ticks==1,ticks==2,ticks==3,ticks>=4,(ticks-1).clamp_min(0).float().log1p()))
    parts.extend(((flags & 1)!=0,(flags & 2)!=0,(flags & 4)!=0))
    return torch.stack(parts,dim=-1).float()


class BoardClockPolicy(nn.Module):
    observation_version=8

    def __init__(self,base,visible):
        super().__init__()
        self.base=base
        self.base_width=WIDTHS[getattr(base,"observation_version",4)]
        self.visible=visible
        self.requires_attack_positions=getattr(base,"requires_attack_positions",False)
        from archetype_aux import trunk
        width=trunk(base).cfg.width
        self.identity_gate=nn.Linear(width,FEATURES,bias=False)
        self.side_readout=nn.Linear(FEATURES*2,17,bias=False)
        self.slot_readout=nn.Linear(FEATURES,32,bias=False)
        nn.init.zeros_(self.side_readout.weight)
        nn.init.zeros_(self.slot_readout.weight)

    @property
    def score(self):return self.base.score

    def adjustment(self,obs):
        from archetype_aux import trunk
        base=trunk(self.base)
        history=clocks(obs)
        board=obs[:,104:224].reshape(-1,10,12)
        ids=board[...,0].long()+256*board[...,1].long()
        ids=torch.where(ids<base.identity.num_embeddings,ids,0)
        card=base.identity(ids)+base.content(base.printed[ids])
        if not self.visible:history=torch.zeros_like(history)
        # Both arms can learn a common score from the ordinary public board objects.
        features=torch.cat([(ids!=0).unsqueeze(-1),history],dim=-1)
        features=features*(ids!=0).unsqueeze(-1)*(1+.5*self.identity_gate(card).tanh())
        # Positions only address their current objects. The two players' pooled summaries retain ownership.
        global_adjust=self.side_readout(features.reshape(-1,2,5,FEATURES).sum(2).flatten(1)).float()
        slot=self.slot_readout(features).float()
        pad=torch.cat([slot.new_zeros((len(obs),1,32)),slot],1)
        act=obs[:,1808:2704].reshape(-1,112,8).long()
        def reference(role):
            ref=act[...,role]
            return torch.where((ref>=12)&(ref<=21),ref-11,0)
        batch=torch.arange(len(obs),device=obs.device)[:,None]
        kind=act[...,0]
        change=global_adjust[:,:16].gather(1,kind)+pad[batch,reference(1),kind]+pad[batch,reference(2),kind+16]
        return change,global_adjust[:,16]

    def forward(self,obs):
        logits,value=self.base(obs[:,:self.base_width])
        delta,baseline=self.adjustment(obs)
        return logits+delta,value+baseline


def clock_factory(make_base,mode):
    if mode not in ("masked","visible"):raise ValueError(mode)
    def make(printed,cfg):return BoardClockPolicy(make_base(printed,cfg),mode=="visible")
    return make
