"""Condition action scores and value on both leaders' publicly observable damage modifiers."""
import torch
from torch import nn


def leader_features(observation):
    if observation.shape[-1] != 2988:
        raise ValueError("Leader modifiers require observation v6")
    tail = observation[:, 2956:].reshape(-1, 2, 16)
    flags = tail[:, :, 0]
    fields = tail[:, :, 1:].reshape(-1, 2, 5, 3)
    unsigned = fields[..., 0].int() + 256 * fields[..., 1].int()
    signed = torch.where(unsigned >= 32768, unsigned - 65536, unsigned).float()
    magnitude = signed.sign() * signed.abs().log1p()
    return torch.cat(((flags & 1).unsqueeze(-1), ((flags >> 1) & 1).unsqueeze(-1),
                      magnitude, fields[..., 2].bool()), dim=-1).flatten(1)


class LeaderPolicy(nn.Module):
    observation_version = 6

    def __init__(self, base, masked):
        super().__init__()
        self.base = base
        self.masked = masked
        self.base_width = {4: 2816, 5: 2956}[getattr(base, "observation_version", 4)]
        # Candidate groups are (action kind, direct leader target). The final row is the value.
        self.adjustments = nn.Linear(24, 16 * 3 + 1, bias=False)
        nn.init.zeros_(self.adjustments.weight)

    @property
    def score(self):
        return self.base.score

    def forward(self, obs):
        logits, value = self.base(obs[:, :self.base_width])
        context = leader_features(obs)
        if self.masked:
            context = torch.zeros_like(context)
        adjustment = self.adjustments(context)
        actions = obs[:, 1808:2704].reshape(-1, 112, 8)
        target = actions[..., 2].long()
        leader = torch.where((target == 1) | (target == 2), target, 0)
        group = actions[..., 0].long() * 3 + leader
        return logits + adjustment[:, :-1].gather(1, group).float(), value + adjustment[:, -1].float()


def leader_factory(base, mode):
    if mode not in ("masked", "visible"):
        raise ValueError(mode)

    def create(printed, config):
        return LeaderPolicy(base(printed, config), masked=mode == "masked")

    return create
