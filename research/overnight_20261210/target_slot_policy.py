"""Opt-in attack-target position for the existing chronological event embeddings."""
import torch
from torch import nn
from torch.nn import functional as F

ATTACK=10
PRIVATE_BASE=248


class AttackTargetKind(nn.Module):
    def __init__(self,base,visible):
        super().__init__()
        self.base=base
        self.positions=nn.Parameter(base.weight.new_zeros(5,base.embedding_dim))
        self.visible=visible

    def forward(self,kind):
        with_target=(kind>=PRIVATE_BASE)&(kind<PRIVATE_BASE+5)
        original=torch.where(with_target,ATTACK,kind)
        token=self.base(original)
        if not self.visible:return token
        target=(kind-PRIVATE_BASE).clamp(min=0,max=4)
        return token+F.embedding(target,self.positions)*with_target.unsqueeze(-1)


class TargetSlotPolicy(nn.Module):
    """The transformed tag exists only inside this forward pass. The native inputs and old weights are preserved."""
    def __init__(self,base,visible):
        super().__init__()
        self.policy=base
        trunk=getattr(base,"base",base)
        trunk.hist_kind=AttackTargetKind(trunk.hist_kind,visible)
        self.observation_version=getattr(base,"observation_version",4)

    requires_attack_positions=True

    @property
    def cfg(self):return getattr(self.policy,"base",self.policy).cfg

    @property
    def score(self):return self.policy.score

    def forward(self,obs):
        if not self.cfg.history:return self.policy(obs)
        hist=obs[:,1408:1792].reshape(len(obs),32,12)
        kind=hist[...,0];slot=hist[...,11]
        valid=(kind==ATTACK)&(slot>=1)&(slot<=5)
        # Existing native event kind is in [0, 63]. The reserved internal range is 248..252.
        tag=torch.where(valid,PRIVATE_BASE+(slot.clamp(1,5)-1),kind)
        replaced=torch.cat([tag.unsqueeze(-1),hist[...,1:]],-1).flatten(1)
        return self.policy(torch.cat([obs[:,:1408],replaced,obs[:,1792:]],1))


def target_slot_factory(base,mode):
    if mode not in ("visible","masked"):raise ValueError(mode)
    def create(printed,cfg):return TargetSlotPolicy(base(printed,cfg),mode=="visible")
    return create


def require_attack_positions(core):
    import json
    side=dict(class_id=2,hp=10,turns_started=3,pp=3,deck=[10002120]*4,
              board=[dict(card=10201110,atk=1,hp=3,can_attack=True)])
    game=core.scenario(json.dumps(dict(seed=71301,turn=5,me=side,opp=side)))
    game.set_pov_recording(True)
    if not game.mask()[11]:raise RuntimeError("Attack-position preflight could not produce a legal attack")
    game.step(11)
    rows=json.loads(game.player_information(1))["observed_events"]
    ev=next(r for r in rows if r["kind"]=="attack_declared")
    if ev.get("source_board_slot")!=0 or ev.get("target_board_slot")!=0:
        raise RuntimeError("Attack-target history requires the qualified native slot encoder")

