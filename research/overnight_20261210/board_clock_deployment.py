"""Deploy a clock-trained readout only when the player's public field contains a clocked card type."""
import torch
from torch import nn


def listener_ids(bundle):
    return {c for c,listeners in bundle["listener_defs"] if any(
        v["zone"]=="board" and v["event"] in ("turn_started","turn_ended") and v.get("max_activations") is not None
        and not v.get("conditions") and v.get("event_filter") is None and v.get("source_relation")=="any"
        for v in listeners)}


class OnlyWithClock(nn.Module):
    observation_version=8

    def __init__(self,policy,bundle):
        super().__init__()
        self.policy=policy
        self.requires_attack_positions=policy.requires_attack_positions
        allowed=listener_ids(bundle)
        if not allowed:raise ValueError("No public clock listeners in this bundle")
        self.register_buffer("eligible",torch.tensor([False]+[c["card_id"] in allowed for c in bundle["cards"]]),persistent=False)

    def gate(self,x):
        board=x[:,104:164].reshape(-1,5,12).long()
        ids=board[...,0]+256*board[...,1]
        return self.eligible[torch.where(ids<len(self.eligible),ids,0)].any(1)

    def forward(self,obs):
        z,value=self.policy.base(obs[:,:self.policy.base_width])
        change,extra=self.policy.adjustment(obs)
        enabled=self.gate(obs)
        return z+change*enabled[:,None],value+extra*enabled
