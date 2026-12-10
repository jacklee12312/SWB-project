"""A 256-weight deployment readout on the frozen Small candidate vectors for low-HP main decisions."""
import torch
from torch import nn
from torch.nn import functional as F


class TacticalOverlay(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base.requires_grad_(False)
        self.observation_version=getattr(base,"observation_version",4)
        self.width=base.score[-1].in_features
        self.readout=nn.Linear(self.width,1,bias=False)
        nn.init.zeros_(self.readout.weight)

    @staticmethod
    def active(obs):
        kinds=obs[:,1808:2704].reshape(-1,112,8)[:,:,0]
        return (obs[:,1]==1)&(obs[:,5]<=10)&(kinds[:,0]==1)&((kinds!=0).sum(1)>1)

    def components(self,obs):
        captured=[]
        def before(module,values):
            captured.append(values[0])
        hook=self.base.score[-1].register_forward_pre_hook(before)
        try:
            with torch.no_grad():logits,value=self.base(obs)
        finally:hook.remove()
        assert len(captured)==1
        feats=F.layer_norm(captured[0].float(),(self.width,))
        return logits,value,feats

    def delta(self,features):
        return 3*torch.tanh(self.readout(features).squeeze(-1)/3)

    def forward(self,obs):
        logits,value,features=self.components(obs)
        return logits+self.delta(features)*self.active(obs)[:,None],value


def tactical_factory(base):
    return lambda printed,config:TacticalOverlay(base(printed,config))
